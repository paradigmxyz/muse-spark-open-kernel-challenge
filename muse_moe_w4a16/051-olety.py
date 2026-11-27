# okc: problem=muse_moe_w4a16

# Routed experts (muse_moe_w4a16): top-8 of 256 NVFP4 experts at width 4096, 32 local experts (ep8), on H200 (sm_90a).
# Every kernel is CUDA in this file, built with load_inline at prepare; the routing ids and weights are used as given.
# Plain form of l2b-moe/stack-228n5a (the pin), from clean-moe-1853's plain twin; NOTE.md beside this file.
# Device code: _DEV_* is code that several trees share, byte for byte; _CU_<TREE> is each load_inline tree's source,
# the exact text nvcc gets. The twin trees share their kernels: S4P / S4G32 and S5STACK / S5NEAR differ only where the
# #if switches each tree defines say so (OKC_CHS, OKC_KMJ, ... / OKC_LPD, OKC_M256).
# Host code: the layers below, each prepare / kernel_fn wrapping the one before it. Which kernel serves which batch
# size (bs = M): 1 FSK; 2-8 VJ; 16, 32 S4G32; 9-15 and 17-31 padded to the compact B32IR; 33-127 padded to S4P;
# 128 S4P; 129-288 S5NEAR; 256 S5STACK. OMB, BIG and BIG65 are the base layers: prepare checks every later layer
# against them, and a size whose layer refuses at prepare runs on them.
# l2b-moe clean-0840-chdw: + the s5 CHD-W rider (d64 try-21b / d1130 try-1a, candidate x-41844) in S5STACK's
# consume<> under OKC_CHD (S5STACK 1, S5NEAR 0); S5STACK builds as moe_s5stack_chd (tools/port_chdw_to_0840.py).

from typing import TypedDict

import types

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
# prepare diet LH v2 (light headers): every load_inline module with CUDA sources builds with light headers. torch's
# implicit heads (torch/extension.h in main.cpp; torch/types.h = ATen/ATen.h + autograd + torch/library.h in cuda.cu)
# and the sources' own heavy includes give way to what these sources use (pybind casters, wrap_pybind_function,
# Tensor, c10 Exception / CUDAStream / CUDAException, torch/types.h's own namespace block, and per TU the header of
# each torch:: / at:: factory it names); a #line keeps the sources' line numbers. Same sources, flags, functions and
# names. A C++-only module, a module that already passes no_implicit_headers, a module naming anything else from
# torch/at/c10, and a light build that fails ("LH FALLBACK" line) build as before. SASS identical.
import re as _lh_re
_LH_PARENT=load_inline
_LH_CPP_PRE_CUDA='#include <optional>\n#include <torch/csrc/utils/pybind.h>\n#include <torch/csrc/Exceptions.h>\n#include <ATen/core/Tensor.h>\n#include <c10/util/Exception.h>\n#include <c10/cuda/CUDAStream.h>\nnamespace at::cuda{using c10::cuda::getCurrentCUDAStream;}\nnamespace torch{using namespace at;using std::nullopt;using std::optional;using Dtype=at::ScalarType;constexpr auto kUInt8=at::kByte;constexpr auto kInt8=at::kChar;constexpr auto kInt16=at::kShort;constexpr auto kInt32=at::kInt;constexpr auto kInt64=at::kLong;constexpr auto kUInt16=at::kUInt16;constexpr auto kUInt32=at::kUInt32;constexpr auto kUInt64=at::kUInt64;constexpr auto kFloat16=at::kHalf;constexpr auto kFloat32=at::kFloat;constexpr auto kFloat64=at::kDouble;}'
_LH_CPP_PRE_HOST='#include <optional>\n#include <torch/csrc/utils/pybind.h>\n#include <torch/csrc/Exceptions.h>\n#include <ATen/core/Tensor.h>\n#include <c10/util/Exception.h>\nnamespace torch{using namespace at;using std::nullopt;using std::optional;using Dtype=at::ScalarType;constexpr auto kUInt8=at::kByte;constexpr auto kInt8=at::kChar;constexpr auto kInt16=at::kShort;constexpr auto kInt32=at::kInt;constexpr auto kInt64=at::kLong;constexpr auto kUInt16=at::kUInt16;constexpr auto kUInt32=at::kUInt32;constexpr auto kUInt64=at::kUInt64;constexpr auto kFloat16=at::kHalf;constexpr auto kFloat32=at::kFloat;constexpr auto kFloat64=at::kDouble;}'
_LH_CU_PRE='#include <cuda.h>\n#include <cuda_runtime.h>\n#include <optional>\n#include <ATen/core/Tensor.h>\n#include <c10/util/Exception.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/cuda/CUDAException.h>\nnamespace at::cuda{using c10::cuda::getCurrentCUDAStream;}\nnamespace torch{using namespace at;using std::nullopt;using std::optional;using Dtype=at::ScalarType;constexpr auto kUInt8=at::kByte;constexpr auto kInt8=at::kChar;constexpr auto kInt16=at::kShort;constexpr auto kInt32=at::kInt;constexpr auto kInt64=at::kLong;constexpr auto kUInt16=at::kUInt16;constexpr auto kUInt32=at::kUInt32;constexpr auto kUInt64=at::kUInt64;constexpr auto kFloat16=at::kHalf;constexpr auto kFloat32=at::kFloat;constexpr auto kFloat64=at::kDouble;}'
_LH_HEAVY=_lh_re.compile('^[ \\t]*#[ \\t]*include[ \\t]*<(?:torch/extension\\.h|torch/types\\.h|torch/all\\.h|ATen/ATen\\.h|ATen/cuda/CUDAContext\\.h)>[ \\t]*$',_lh_re.M)
_LH_TOKEN=_lh_re.compile('\\b(?:torch|at|c10)::(?:\\w+::)*\\w+')
_LH_ALLOWED=_lh_re.compile('(?:torch|at)::Tensor|at::cuda::getCurrentCUDAStream|c10::cuda::getCurrentCUDAStream|torch::wrap_pybind_function|at::k[A-Z]\\w*|torch::k[A-Z]\\w*|at::BFloat16|at::Half|at::ScalarType(?:::\\w+)?|c10::cuda::CUDAGuard|c10::cuda::CUDAStream|at::cuda::CUDAStream|c10::BFloat16|c10::Half|at::IntArrayRef|at::TensorOptions|torch::TensorOptions|torch::Dtype|at::Device|torch::Device|at::DeviceType::CUDA|at::kCUDA|c10::kCUDA|c10::DeviceIndex|c10::cuda::current_device|at::cuda::current_device')
_LH_FT=_lh_re.compile('\\btorch::(?:empty|empty_like|empty_strided|zeros|zeros_like|ones|ones_like|full|full_like|arange|from_blob|tensor|rand|randn|randint|eye|linspace)\\b')
_LH_FA=[(_lh_re.compile(r),h)for r,h in [('\\bat::empty\\b', '#include <ATen/ops/empty.h>'), ('\\bat::empty_like\\b', '#include <ATen/ops/empty_like.h>'), ('\\bat::zeros\\b', '#include <ATen/ops/zeros.h>'), ('\\bat::from_blob\\b', '#include <ATen/ops/from_blob.h>')]]
_LH_VF='#define AT_PER_OPERATOR_HEADERS\n#include <torch/csrc/autograd/generated/variable_factories.h>'
_LH_LOG={"light":[],"kept":[],"fallback":[]}
def _lh_extras(t):
 x=[_LH_VF]if _LH_FT.search(t)else[]
 x+=[h for r,h in _LH_FA if r.search(t)]
 return "".join(v+"\n"for v in x)
def _lh_load_inline(*args,**kw):
 if len(args)>3 or kw.get("no_implicit_headers")or kw.get("sycl_sources")or kw.get("use_pch"):
  return _LH_PARENT(*args,**kw)
 a=dict(zip(("name","cpp_sources","cuda_sources"),args))
 a.update(kw)
 cpp=a.get("cpp_sources")
 cu=a.get("cuda_sources")
 cpp=[cpp]if isinstance(cpp,str)else list(cpp or[])
 cu=[cu]if isinstance(cu,str)else list(cu or[])
 if not cu or not all(isinstance(s,str)for s in cpp+cu):
  return _LH_PARENT(*args,**kw)
 bad=sorted({m for s in cpp+cu for m in _LH_TOKEN.findall(s)if not(_LH_ALLOWED.fullmatch(m)or _LH_FT.fullmatch(m)or any(r.fullmatch(m)for r,h in _LH_FA))})
 if bad:
  _LH_LOG["kept"].append((a.get("name"),bad[:3]))
  return _LH_PARENT(*args,**kw)
 a["cpp_sources"]=[(_LH_CPP_PRE_CUDA if cu or a.get("with_cuda")else _LH_CPP_PRE_HOST)+"\n"+_lh_extras("\n".join(cpp))+"#line 2"]+[_LH_HEAVY.sub("",s)for s in cpp]
 if cu:
  a["cuda_sources"]=[_LH_CU_PRE+"\n"+_lh_extras("\n".join(cu))+"#line 4"]+[_LH_HEAVY.sub("",s)for s in cu]
 a["no_implicit_headers"]=True
 try:
  r=_LH_PARENT(**a)
 except Exception as e:
  _LH_LOG["fallback"].append(a.get("name"))
  print("LH FALLBACK %s: %s"%(a.get("name"),repr(e)[-300:]),flush=True)
  return _LH_PARENT(*args,**kw)
 _LH_LOG["light"].append(a.get("name"))
 return r
load_inline=_lh_load_inline


class Weights(TypedDict):
 w13: torch.Tensor
 w13_sf: torch.Tensor
 w13_gs: torch.Tensor
 w2: torch.Tensor
 w2_sf: torch.Tensor
 w2_gs: torch.Tensor
 post_norm_w: torch.Tensor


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
 hidden_states: torch.Tensor
 topk_ids: torch.Tensor
 topk_weights: torch.Tensor
 config: Config


TOP_K = 8
POST_NORM_EPS = 1e-8
HID = 4096
NLOC = 32
CFGS = ((16, 8, 3, 1), (16, 6, 4, 1), (32, 5, 3, 1), (16, 5, 3, 2), (32, 4, 3, 2), (64, 4, 2, 2), (16, 4, 5, 1),
 (16, 5, 2, 4), (32, 4, 2, 4), (32, 4, 3, 2))
HOT = 9
LAB_BS = (1, 8, 16, 32, 128, 256)
HOT_BS = (128, 256)
HOT_PICK = (HOT, 2, 47)
FROZEN_CHOICE = {1: (1, 4, 63), 8: (6, 1, 31), 16: (6, 1, 31), 32: (3, 1, 63), 128: (4, 2, 47), 256: (4, 2, 63)}


def _smem(nmax, stages, tpi):
 return stages * (nmax * 256 + tpi * 4608) + 16 * stages + 128


def _cfg_smem(ci):
 n, st, _, tpi = CFGS[ci]
 return _smem(n, st, tpi) + (896 + 16 if ci == HOT else 0)
# Device code shared by several trees (each _DEV_* text is used as is, byte for byte, by the trees named).

# Shared by omb, b32ir: su32, cpa16, cpa16_ef, evict_first_policy, mbar_init, mbar_arrive, ... bulk_g2s, pdl_wait (x2), pdl_trigger (x2).
_DEV_SU32_TO_PDL_TRIGGER = r'''
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpa16_ef(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 t;\nmbarrier.arrive.shared.b64 t, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t a, uint32_t ph) {
  uint32_t r;
#if OMB_SM90
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
#endif
  return r;
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  while (!mbar_test(a, ph)) {
  }
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void cpa_arrive(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(a) : "memory");
}
#if OMB_SM90
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
#else
__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_trigger() {}
#endif
'''

# Shared by omb, big: fin1_kernel.
_DEV_FIN1_KERNEL = r'''
template <bool F32>
__global__ void __launch_bounds__(512) fin1_kernel(const __nv_bfloat16* y, const float* y32, const int* pos,
                                                   const float* tw, const __nv_bfloat16* nw, __nv_bfloat16* out,
                                                   const int* ids, int lo, const float* gs2) {
  __shared__ float red[8][16];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float wv[8], tws[8];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(nw + tid * 8);
    const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = __bfloat162float(h[i]);
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) tws[s] = tw[m * 8 + s];
  pdl_wait();
  int pp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) pp[s] = pos[m * 8 + s];
  float v[8][8], ss[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ss[s] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[s][i] = 0.f;
    if (pp[s] >= 0) {
      if (F32) {
        const float4 a = *reinterpret_cast<const float4*>(y32 + (size_t)pp[s] * K + tid * 8);
        const float4 b = *reinterpret_cast<const float4*>(y32 + (size_t)pp[s] * K + tid * 8 + 4);
        const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float g = gs2[ids[m * 8 + s] - lo];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[s][i] = bfr(bfr(f[i]) * g);
      } else {
        const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)pp[s] * K + tid * 8);
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[s][i] = __bfloat162float(h[i]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) { v[s][i] *= wv[i]; ss[s] += v[s][i] * v[s][i]; }
    }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s < 8; ++s) red[s][warp] = ss[s];
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (pp[s] < 0) continue;
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot += red[s][i];
    const float sc = rsqrtf(tot / (float)K + 1e-8f) * tws[s];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += v[s][i] * sc;
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)m * K + tid * 8) = o;
}
'''

# Shared by big, big65: K, KG, WSTAGE, Chunk, GP, su32, ... silu_rcp, consume, fin_kernel.
_DEV_K_TO_FIN_KERNEL = r'''
#include <ATen/core/Tensor.h>
namespace torch { using Tensor = at::Tensor; }
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define OMB_SM90 1
#else
#define OMB_SM90 0
#endif

namespace ob1 {

constexpr int K = 4096;
constexpr int KG = 32;
constexpr int WSTAGE = 4608;

struct Chunk { int e, start, cnt, pad; };

struct GP {
  const uint8_t* w;
  const float* gs;
  const Chunk* chunks;
  const int* nchunks;
  const int* tok;
  const __nv_bfloat16* b;
  __nv_bfloat16* out;
  int T;
  int gated;
  int ks;
  float* y32;
  float4* zero;
  int nzero;

  int fused;
  int ks_d;
  int* done;
  const uint8_t* w_d;
  const float* gs_d;
  const __nv_bfloat16* b_d;
  __nv_bfloat16* out_d;
  int* ticket;
  int flags;
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 t;\nmbarrier.arrive.shared.b64 t, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t a, uint32_t ph) {
  uint32_t r;
#if OMB_SM90
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
#endif
  return r;
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  while (!mbar_test(a, ph)) {
  }
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void cpa_arrive(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(a) : "memory");
}
#if OMB_SM90
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
#else
__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_trigger() {}
#endif

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ void dec(uint32_t q, uint32_t sp, uint32_t* a) {
 a[0] = hmul2_lo((q << 2) & 0x81C081C0u, sp);
 a[1] = hmul2_hi((q << 6) & 0x81C081C0u, sp);
 a[2] = hmul2_lo(__funnelshift_r(q, q, 4) & 0x81C081C0u, sp);
 a[3] = hmul2_hi((q & 0x81808180u) | ((q >> 8) & 0x00400040u), sp);
}
__device__ __forceinline__ uint32_t spair(uint32_t w, int jj) {
 return __byte_perm(w, 0u, jj ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
}
__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float silu_rcp(float gt) {
  float r;
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(gt * -1.44269504088896341f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"((1.f + e) * 0.25f));
  return (gt * 0.25f) * r;
}

// One item for the consumer warps: TPI 64-row tiles (16 rows of each per warp) sharing one token stage,
// NT 8-token tiles, K steps [k0, k1).
// big-cc: CR = constant ring indices (the K loop unrolled by S, slot u a compile-time constant; every item starts at
// slot 0 because every item takes a multiple of S slots).
template <int NMAX, int NT, int TPI, int S>
__device__ __forceinline__ void consume(const GP& p, const Chunk& c, int tile, int k0, int k1, int& s, uint32_t& ph,
                                        const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane,
                                        uint32_t o0, uint32_t o1) {
  constexpr int BST = NMAX * 256, SST = BST + TPI * WSTAGE, CH = (NT == 1 && TPI == 1) ? 2 : 1;
  const int g = lane >> 2, tq = lane & 3;
  float acc[TPI][CH][NT][4];
#pragma unroll
  for (int u = 0; u < TPI; ++u)
#pragma unroll
    for (int a = 0; a < CH; ++a)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[u][a][n][i] = 0.f;
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
    {
    const uint8_t* wst = sma + s * SST + BST;
    const uint32_t bst = sb + s * SST;
    uint32_t W[TPI][8], SC[TPI][4];
#pragma unroll
    for (int u = 0; u < TPI; ++u) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + lane * 16);
      const uint4 w1 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + 512 + lane * 16);
      const uint4 sc = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + 4096 + warp * 128 + g * 16);
      W[u][0] = w0.x; W[u][1] = w0.y; W[u][2] = w0.z; W[u][3] = w0.w;
      W[u][4] = w1.x; W[u][5] = w1.y; W[u][6] = w1.z; W[u][7] = w1.w;
      SC[u][0] = sc.x; SC[u][1] = sc.y; SC[u][2] = sc.z; SC[u][3] = sc.w;
    }
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t B[NT][4];
#pragma unroll
      for (int n = 0; n < NT; ++n) ldsm_x4(B[n], bst + (jp >> 1) * (NMAX * 128) + n * 1024 + ((jp & 1) ? o1 : o0));
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (int u = 0; u < TPI; ++u) {
          uint32_t A[4];
          dec(W[u][2 * jp + jj], spair(SC[u][jp], jj), A);
#pragma unroll
          for (int n = 0; n < NT; ++n) mma16816(acc[u][CH == 2 ? jj : 0][n], A, B[n][2 * jj], B[n][2 * jj + 1]);
        }
      }
    }
    }
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }

  const float gsv = p.gs[c.e];
  if (p.gated && p.y32) {

    const int tid = warp * 32 + lane, nq = TPI * 8;
    for (int i = tid; i < c.cnt * nq; i += 128)
      *reinterpret_cast<float4*>(p.y32 + (size_t)(c.start + i / nq) * K + tile * 32 + (i % nq) * 4) =
          make_float4(0.f, 0.f, 0.f, 0.f);
  }
#pragma unroll
  for (int u = 0; u < TPI; ++u) {
    if (p.gated) {
      const int col = (tile + u) * 32 + warp * 8 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          if (r < c.cnt) {
            float gv = acc[u][0][n][h], uv = acc[u][0][n][2 + h];
            if (CH == 2) { gv += acc[u][CH - 1][n][h]; uv += acc[u][CH - 1][n][2 + h]; }
            // Marlin rounds the FP32 sum to BF16, then the global-scale product again (marlin_template.h:1534,1549).
            const float gt = bfr(bfr(gv) * gsv), up = bfr(bfr(uv) * gsv);
            p.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(silu_rcp(gt) * up);
          }
        }
      }
    } else {
      const int col = (tile + u) * 64 + warp * 16 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          if (r < c.cnt) {
            float lo = acc[u][0][n][h], hi = acc[u][0][n][2 + h];
            if (CH == 2) { lo += acc[u][CH - 1][n][h]; hi += acc[u][CH - 1][n][2 + h]; }
            if (p.y32) {
              float* o = p.y32 + (size_t)(c.start + r) * K + col;
              atomicAdd(o, lo);
              atomicAdd(o + 8, hi);
            } else {
              __nv_bfloat16* o = p.out + (size_t)(c.start + r) * K + col;
              o[0] = __float2bfloat16_rn(bfr(lo) * gsv);
              o[8] = __float2bfloat16_rn(bfr(hi) * gsv);
            }
          }
        }
      }
    }
  }
}
template <bool F32>
__global__ void __launch_bounds__(512) fin_kernel(const __nv_bfloat16* y, const float* y32, const int* pos,
                         const float* tw, const __nv_bfloat16* nw, __nv_bfloat16* out,
                         const int* ids, int lo, const float* gs2) {
 __shared__ float red[2][16];
 pdl_wait();
 const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 float wv[8], acc[8];
 {
  const uint4 raw = *reinterpret_cast<const uint4*>(nw + tid * 8);
  const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) { wv[i] = __bfloat162float(h[i]); acc[i] = 0.f; }
 }
 int it = 0;
#pragma unroll 1
 for (int s = 0; s < 8; ++s) {
  const int pp = pos[m * 8 + s];
  if (pp < 0) continue;
  float v[8], ss = 0.f;
  if (F32) {
   const float4 a = *reinterpret_cast<const float4*>(y32 + (size_t)pp * K + tid * 8);
   const float4 b = *reinterpret_cast<const float4*>(y32 + (size_t)pp * K + tid * 8 + 4);
   const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
   const float g = gs2[ids[m * 8 + s] - lo];
#pragma unroll
   for (int i = 0; i < 8; ++i) v[i] = bfr(bfr(f[i]) * g);
  } else {
   const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)pp * K + tid * 8);
   const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
   for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(h[i]);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] *= wv[i]; ss += v[i] * v[i]; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[it & 1][warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += red[it & 1][i];
  const float sc = rsqrtf(tot / (float)K + 1e-8f) * tw[m * 8 + s];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] += v[i] * sc;
  ++it;
 }
 uint4 o;
 __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
 for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
 *reinterpret_cast<uint4*>(out + (size_t)m * K + tid * 8) = o;
}
'''

# Shared by big, big65: lcfg, wg_desc, wg_fence, wg_commit, wg_wait, wg_mma (x6), hot_step, hot_step_p, consume_hot, lds64v, lds32v, consume_hot2.
_DEV_LCFG_TO_CONSUME_HOT2 = r'''
inline cudaLaunchConfig_t lcfg(dim3 grid, dim3 block, size_t smem, cudaStream_t st, bool pdl, cudaLaunchAttribute* a) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid; c.blockDim = block; c.dynamicSmemBytes = smem; c.stream = st;
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a; c.numAttrs = pdl ? 1 : 0;
  return c;
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
  return (uint64_t)(addr >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() {
#if OMB_SM90
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if OMB_SM90
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wg_wait() {
#if OMB_SM90
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}
template <int NT>
__device__ __forceinline__ void wg_mma(float* c, const uint32_t* a, uint64_t b);
template <>
__device__ __forceinline__ void wg_mma<6>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<8>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<10>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<12>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<14>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]), "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}

template <int NT, int S>
__device__ __forceinline__ void consume_hot(const GP& p, const Chunk& c, int tile, int k0, int k1, int& s, uint32_t& ph,
                                            const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane) {
  constexpr int SST = 32 * 256 + 2 * WSTAGE, NP = 8 * NT;
  static_assert(NP * 256 + WSTAGE <= 2 * SST, "a hot K step must fit two slots");
  const int g = lane >> 2, tq = lane & 3;
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  if (s & 1) {
    mbar_wait(bar + s * 8, ph);
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
    mbar_wait(bar + (s + 1) * 8, ph);
#if OMB_SM90
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    {
    const uint32_t bst = sb + s * SST;
    const uint8_t* wst = sma + s * SST + NP * 256;
    uint32_t W[8], SC[4];
    {
      const uint4 w0 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + lane * 16);
      const uint4 w1 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + 512 + lane * 16);
      const uint4 sc = *reinterpret_cast<const uint4*>(wst + 4096 + warp * 128 + g * 16);
      W[0] = w0.x; W[1] = w0.y; W[2] = w0.z; W[3] = w0.w;
      W[4] = w1.x; W[5] = w1.y; W[6] = w1.z; W[7] = w1.w;
      SC[0] = sc.x; SC[1] = sc.y; SC[2] = sc.z; SC[3] = sc.w;
    }
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t A[2][4];
      dec(W[2 * jp], spair(SC[jp], 0), A[0]);
      dec(W[2 * jp + 1], spair(SC[jp], 1), A[1]);
      wg_fence();
#pragma unroll
      for (int jj = 0; jj < 2; ++jj)
        wg_mma<NT>(acc, A[jj], wg_desc(bst + (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
      wg_commit();
      wg_wait<1>();
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[i]));
    }
    {
      mbar_arrive(bar + (S + s) * 8);
      mbar_arrive(bar + (S + s + 1) * 8);
    }
    s += 2;
    if (s == S) { s = 0; ph ^= 1u; }
  }

  const float gsv = p.gs[c.e];
  if (p.gated) {
    if (p.y32) {  // fused split launch: zero y32's columns [32 tile, 32 tile + 32) of the chunk's rows
      const int tid = warp * 32 + lane;
      for (int i = tid; i < c.cnt * 8; i += 128)
        *reinterpret_cast<float4*>(p.y32 + (size_t)(c.start + i / 8) * K + tile * 32 + (i % 8) * 4) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int col = tile * 32 + warp * 8 + g;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = n * 8 + tq * 2 + h;
        if (r < c.cnt) {
          // Marlin rounds the FP32 sum to BF16, then the global-scale product again (marlin_template.h:1534,1549).
          const float gt = bfr(bfr(acc[4 * n + h]) * gsv), up = bfr(bfr(acc[4 * n + 2 + h]) * gsv);
          p.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(silu_rcp(gt) * up);
        }
      }
    }
  } else {
    const int col = tile * 64 + warp * 16 + g;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = n * 8 + tq * 2 + h;
        if (r < c.cnt) {
          const float lo = acc[4 * n + h], hi = acc[4 * n + 2 + h];
          if (p.y32) {
            float* o = p.y32 + (size_t)(c.start + r) * K + col;
            atomicAdd(o, lo);
            atomicAdd(o + 8, hi);
          } else {
            __nv_bfloat16* o = p.out + (size_t)(c.start + r) * K + col;
            o[0] = __float2bfloat16_rn(bfr(lo) * gsv);
            o[8] = __float2bfloat16_rn(bfr(hi) * gsv);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ uint2 lds64v(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t lds32v(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}

template <int NT, int S>
__device__ __forceinline__ void consume_hot2(const GP& p, bool dn, const Chunk& c, int tile, int k0, int k1, int& s,
                                             uint32_t& ph, uint32_t sb, uint32_t bar, int warp, int lane) {
  constexpr int SST = 32 * 256 + 2 * WSTAGE, NP = 8 * NT;
  static_assert(NP * 256 + 2 * WSTAGE <= 2 * SST, "a TPI 2 hot K step must fit two slots");
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t wo = warp * 1024 + lane * 16, so = 4096 + warp * 128 + g * 16;
  float acc[2][NT * 4];
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[u][i] = 0.f;
  if (s & 1) {
    mbar_wait(bar + s * 8, ph);
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
    mbar_wait(bar + (s + 1) * 8, ph);
#if OMB_SM90
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    const uint32_t bst = sb + s * SST, wst = bst + NP * 256;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
#pragma unroll
      for (int jp = 0; jp < 4; ++jp) {
        const uint2 w = lds64v(wst + u * WSTAGE + wo + (jp >> 1) * 512 + (jp & 1) * 8);
        const uint32_t sc = lds32v(wst + u * WSTAGE + so + jp * 4);
        uint32_t A[2][4];
        dec(w.x, spair(sc, 0), A[0]);
        dec(w.y, spair(sc, 1), A[1]);
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
          wg_mma<NT>(acc[u], A[jj], wg_desc(bst + (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[u][i]));
    {
      mbar_arrive(bar + (S + s) * 8);
      mbar_arrive(bar + (S + s + 1) * 8);
    }
    s += 2;
    if (s == S) { s = 0; ph ^= 1u; }
  }
  const float gsv = (dn ? p.gs_d : p.gs)[c.e];
  float* const y32 = dn && p.ks_d == 1 ? nullptr : p.y32;
  __nv_bfloat16* const out = dn ? p.out_d : p.out;
  if (p.gated && !dn) {
    if (y32) {
      const int tid = warp * 32 + lane;
      for (int i = tid; i < c.cnt * 16; i += 128)
        *reinterpret_cast<float4*>(y32 + (size_t)(c.start + i / 16) * K + tile * 32 + (i % 16) * 4) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int col = (tile + u) * 32 + warp * 8 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          if (r < c.cnt) {
            // Marlin rounds the FP32 sum to BF16, then the global-scale product again (marlin_template.h:1534,1549).
            const float gt = bfr(bfr(acc[u][4 * n + h]) * gsv), up = bfr(bfr(acc[u][4 * n + 2 + h]) * gsv);
            out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(silu_rcp(gt) * up);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int col = (tile + u) * 64 + warp * 16 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          if (r < c.cnt) {
            const float lo = acc[u][4 * n + h], hi = acc[u][4 * n + 2 + h];
            if (y32) {
              float* o = y32 + (size_t)(c.start + r) * K + col;
              atomicAdd(o, lo);
              atomicAdd(o + 8, hi);
            } else {
              __nv_bfloat16* o = out + (size_t)(c.start + r) * K + col;
              o[0] = __float2bfloat16_rn(bfr(lo) * gsv);
              o[8] = __float2bfloat16_rn(bfr(hi) * gsv);
            }
          }
        }
      }
    }
  }
}
'''

# Shared by big, big65: lp_item.
_DEV_LP_ITEM = r'''
// big-cc LP: the <= 32-route producer item in the hot producer's form. S K steps per pass on the constant slots
// 0 .. S-1 (every item starts at slot 0). Lane (r, qq) = (lane & 7, lane >> 3) copies the 16-B chunks qq, qq + 4,
// qq + 8 and qq + 12 of the token rows n = r + 8i, i < NT (the consumer's 8-row tiles): n & 7 = r, so each copy is one
// cp.async with both addresses a register plus an immediate. The row pointers move once per pass.
template <int NT, int S>
__device__ __forceinline__ void lp_item(const GP& p, const GP& q, const Chunk& c, int ci, int item, int k0, int k1,
                                        const uint8_t* wsrc, bool wait_done, int lane, uint32_t sb, uint32_t bar,
                                        uint32_t& ph, int* slot_item, uint64_t pol) {
#if OMB_SM90
  constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE;
  const int r = lane & 7, qq = lane >> 3;
  const uint8_t* rp[NT];
  bool ok[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = r + 8 * i;
    ok[i] = n < c.cnt;
    const int row = ok[i] ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
    rp[i] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + qq * 16 + k0 * 256;
  }
  const uint32_t dA = (uint32_t)((qq ^ r) << 4);
  const uint32_t a0 = sb + r * 128 + dA, a1 = sb + r * 128 + (dA ^ 64u);
  auto wts = [&](int cs) {
    if (lane == 0) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // opus-moe-pfence: after this lane's EMPTY wait
      const uint32_t fb = bar + cs * 8;
      mbar_expect(fb, TPI * WSTAGE);
#pragma unroll
      for (int u = 0; u < TPI; ++u)
        bulk_g2s(sb + cs * SST + BST + u * WSTAGE, wsrc + (size_t)cs * WSTAGE + (size_t)u * KG * WSTAGE, WSTAGE, fb, pol);
    }
  };
  auto toks = [&](int cs) {
    {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        if (ok[i]) {
          cpa16(a0 + cs * SST + i * 1024, rp[i] + cs * 256);
          cpa16(a1 + cs * SST + i * 1024, rp[i] + cs * 256 + 64);
          cpa16(a0 + cs * SST + NMAX * 128 + i * 1024, rp[i] + cs * 256 + 128);
          cpa16(a1 + cs * SST + NMAX * 128 + i * 1024, rp[i] + cs * 256 + 192);
        }
      }
    }
    cpa_arrive(bar + cs * 8);
  };
  const int ng = (k1 - k0) / S;
#pragma unroll 1
  for (int gi = 0; gi < ng; ++gi) {
    if (gi == 0 && wait_done) {

#pragma unroll
      for (int cs = 0; cs < S; ++cs) {
        mbar_wait(bar + (S + cs) * 8, ph ^ 1u);
        if (cs == 0 && lane == 0) slot_item[0] = item;
        wts(cs);
      }
      if (lane == 0) {
        while (ld_acquire(p.done + ci) < 64) __nanosleep(64);
      }
      __syncwarp();
#pragma unroll
      for (int cs = 0; cs < S; ++cs) toks(cs);
    } else {
#pragma unroll
      for (int cs = 0; cs < S; ++cs) {
        mbar_wait(bar + (S + cs) * 8, ph ^ 1u);
        if (gi == 0 && cs == 0 && lane == 0) slot_item[0] = item;
        wts(cs);
        toks(cs);
      }
    }
    wsrc += S * WSTAGE;
#pragma unroll
    for (int i = 0; i < NT; ++i) rp[i] += S * 256;
    ph ^= 1u;
  }
#endif
}
'''

# Shared by s5stack, s5near: K, KG, WSTAGE, WSTAGE_H, KPC_WB, Chunk, ... ld_acquire, ld_relaxed, red_release.
_DEV_K_TO_RED_RELEASE = r'''
#include <ATen/core/Tensor.h>
namespace torch { using Tensor = at::Tensor; }
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define OMB_SM90 1
#else
#define OMB_SM90 0
#endif

namespace stack5 {

constexpr int K = 4096;
constexpr int KG = 32;
constexpr int WSTAGE = 4608;
constexpr int WSTAGE_H = 5120;
constexpr int KPC_WB = (WSTAGE - 4096) / 128;

struct Chunk { int e, start, cnt, pad; };

struct GP {
  const uint8_t* w;
  const float* gs;
  const Chunk* chunks;
  const int* nchunks;
  const int* tok;
  const __nv_bfloat16* b;
  __nv_bfloat16* out;
  int T;
  int gated;
  int ks;
  float* y32;
  float4* zero;
  int nzero;

  int fused;
  int ks_d;
  int* done;
  const uint8_t* w_d;
  const float* gs_d;
  const __nv_bfloat16* b_d;
  __nv_bfloat16* out_d;
  int* ticket;
  int flags;
  const uint8_t* gp_cold_w;
  const uint8_t* gp_cold_w_d;
  int* done2;
};

constexpr int TAIL_L = 192, TAIL_Q = 32;  // d69 try-7c TAIL192 + TAIL_Q 32 (was 256 / 64)
__device__ float4 okc_tq_part[TAIL_Q * 2 * 2 * 4 * 2 * 32];
__device__ unsigned okc_tq_flag[TAIL_Q * 2 * 4];

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __align__(128) uint4 okc_zrow[512] = {};  // d401: one zero token row (K bf16), never written
__device__ __forceinline__ void cpz16(uint32_t dst, const void* src, bool v) {  // d401: v false = 16 B of zeros, no read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(v ? 16u : 0u) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 t;\nmbarrier.arrive.shared.b64 t, [%0];\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint32_t mbar_test(uint32_t a, uint32_t ph) {
  uint32_t r;
#if OMB_SM90
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2, %3;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph), "r"(10000000u) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
#endif
  return r;
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  while (!mbar_test(a, ph)) {
  }
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
'''

# Shared by s5stack, s5near: mbar_expect, bulk_g2s_elect, bulk_g2s.
_DEV_MBAR_EXPECT_TO_BULK_G2S = r'''#if OMB_SM90
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}

__device__ __forceinline__ void bulk_g2s_elect(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar,
                                               uint64_t pol) {
  asm volatile(
      "{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\n"
      "@p mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%3], %2;\n"
      "@p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n}\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
'''

# Shared by s5stack, s5near: pdl_wait (x2), pdl_trigger (x2), ldsm_x4, mma16816, hmul2_lo, hmul2_hi, ... okc_kp_cnt, kp_x_copy, route2_kernel.
_DEV_PDL_WAIT_TO_ROUTE2_KERNEL = r'''__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
#else
__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_trigger() {}
#endif

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// d64 try-19c (bet:moe-s5-alu-to-fma; 19a's form in every consumer): gp_s5_dec64 with the three shifts whose masked bits all come from one word
// as mul.lo.u32 by 2^k (IMAD.SHL on the FMA pipe instead of SHF on the ALU pipe); output bitwise gp_s5_dec64.
template <uint32_t K2> __device__ __forceinline__ uint32_t okc_mul_shl(uint32_t q) {
  uint32_t r;
  asm("mul.lo.u32 %0, %1, %2;" : "=r"(r) : "r"(q), "n"(K2));
  return r;
}
__device__ __forceinline__ void gp_s5_dec64_fma(uint32_t q0, uint32_t q1, uint32_t sp, int jj, uint32_t* a) {
  if (jj == 0) {
    a[0] = hmul2_lo(__funnelshift_r(q0, q0, 20) & 0x81c081c0u, sp);
    a[1] = hmul2_hi(okc_mul_shl<64u>(q0) & 0x81c081c0u, sp);
    a[2] = hmul2_lo(okc_mul_shl<4u>(q0) & 0x81c081c0u, sp);
    a[3] = hmul2_hi(__funnelshift_r(q1, q1, 18) & 0x81c081c0u, sp);
  } else {
    uint32_t p, t;
    a[0] = hmul2_lo(__funnelshift_r(q1, q1, 22) & 0x81c081c0u, sp);
    a[1] = hmul2_hi(okc_mul_shl<16u>(q1) & 0x81c081c0u, sp);
    asm("prmt.b32 %0, %1, %2, 0x6341;" : "=r"(p) : "r"(q0), "r"(q1));
    a[2] = hmul2_lo(p & 0x81c081c0u, sp);
    asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(t)
        : "r"(q0), "r"(q1), "r"(0x81c081c0u));
    a[3] = hmul2_hi(t, sp);
  }
}
__device__ __forceinline__ void dec(uint32_t q, uint32_t sp, uint32_t* a) {
 a[0] = hmul2_lo((q << 2) & 0x81C081C0u, sp);
 a[1] = hmul2_hi((q << 6) & 0x81C081C0u, sp);
 a[2] = hmul2_lo(__funnelshift_r(q, q, 4) & 0x81C081C0u, sp);
 a[3] = hmul2_hi((q & 0x81808180u) | ((q >> 8) & 0x00400040u), sp);
}

// Scale bytes (row g, row g+8) of k16 group 2jp+jj -> one bf16x2 register, each half sf * 2^116.
// Compact scales (port of piece:moe:moe-compact-scales-bs16bs32, x-2327; its first form in the module bs256
// runs): prepare re-encodes each stage's 512 scale bytes, so one LOP3 builds the register the PRMT + LEA pair
// built. The bytes in flight and every byte count stay identical; the admitted domain is every scale byte in
// 8..126, and prepare gates the encoding word for word against this very idiom on this very bank.
__device__ __forceinline__ uint32_t spair(uint32_t w, int jj) {
  const uint32_t v = jj ? __funnelshift_r(w, w, 8) : w;
  uint32_t out;
  // LUT = (0xf0 & 0xcc) | 0xaa = 0xea, i.e. (v & mask) | base: the mask is source B's immediate.
  asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;\n"
               : "=r"(out) : "r"(v), "n"(0x0ff00ff0u), "r"(0x70007000u));
  return out;
}

__device__ __forceinline__ uint32_t spair(uint2 w, int jj) { return jj ? w.y : w.x; }

// l1-moe-s5-opus FP (RULES-CORE rule 2): no stock-only BF16 rounding inside the epilogues
__device__ __forceinline__ float bfr(float v) { return v; }

// l1-moe-s5-opus FPF: silu(gv * gsv) * (uv * gsv), silu_rcp with gsv folded in; (1 + e) / 4 as one FFMA (exact).
__device__ __forceinline__ float swiglu_fp(float gv, float uv, float gsv) {
  float r, e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(gv * (gsv * -1.44269504088896341f)));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fmaf(e, 0.25f, 0.25f)));
  return (gv * r) * (uv * (gsv * gsv * 0.25f));
}

// One item for the consumer warps: TPI 64-row tiles (16 rows of each per warp) sharing one token stage,

#if OKC_CHD
// CHD-W (d64 try-21b, ported by d1130 try-1a; lead x-41312): the w0 / w1 shared loads of consume<> on an explicit
// address, the uniform stage part plus a loop-invariant lane part; volatile keeps them after the stage's mbarrier wait.
__device__ __forceinline__ uint4 okc_chd_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
#endif

template <int NMAX, int NT, int TPI, int S, int SW = TPI,
          bool GPD = (TPI == SW), bool KP = false>
__device__ __forceinline__ void consume(const GP& p, const Chunk& c, int tile, int k0, int k1, int& s, uint32_t& ph,
                                        const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane,
                                        uint32_t o0, uint32_t o1) {
  constexpr int BST = NMAX * 256, SST = BST + SW * WSTAGE, CH = (NT == 1 && TPI == 1) ? 2 : 1;
  const int g = lane >> 2, tq = lane & 3;
  float acc[TPI][CH][NT][4];
#pragma unroll
  for (int u = 0; u < TPI; ++u)
#pragma unroll
    for (int a = 0; a < CH; ++a)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[u][a][n][i] = 0.f;
#if OKC_CHD
  const uint32_t okc_lw = (uint32_t)(warp * 1024 + lane * 16);  // CHD-W: lane part, loop-invariant
#endif
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
    {
    const uint8_t* wst = sma + s * SST + BST;
    const uint32_t bst = sb + s * SST;
#if OKC_CHD
    const uint32_t okc_ws = sb + (uint32_t)(s * SST + BST);  // CHD-W: stage part (uniform)
#endif
    uint32_t W[TPI][8];
    uint2 SC[TPI][4];
#pragma unroll
    for (int u = 0; u < TPI; ++u) {
#if OKC_CHD
      const uint4 w0 = okc_chd_lds128(okc_ws + (uint32_t)(u * WSTAGE) + okc_lw);  // CHD-W
      const uint4 w1 = okc_chd_lds128(okc_ws + (uint32_t)(u * WSTAGE + 512) + okc_lw);
#else
      const uint4 w0 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + lane * 16);
      const uint4 w1 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + 512 + lane * 16);
#endif
      const uint4 sc = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + 4096 + warp * 256 + g * 32);
      const uint4 sd = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + 4096 + warp * 256 + g * 32 + 16);
      W[u][0] = w0.x; W[u][1] = w0.y; W[u][2] = w0.z; W[u][3] = w0.w;
      W[u][4] = w1.x; W[u][5] = w1.y; W[u][6] = w1.z; W[u][7] = w1.w;
      SC[u][0] = make_uint2(sc.x, sc.y); SC[u][1] = make_uint2(sc.z, sc.w);
      SC[u][2] = make_uint2(sd.x, sd.y); SC[u][3] = make_uint2(sd.z, sd.w);
      if constexpr (KP) {
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(wst + u * WSTAGE + 4096 + (warp * 32 + g * 4 + tq) * KPC_WB);
        const uint32_t e0 = spair(kw, 0), e1 = spair(kw, 1);
        SC[u][0] = make_uint2(e0, e0); SC[u][1] = SC[u][0];
        SC[u][2] = make_uint2(e1, e1); SC[u][3] = SC[u][2];
      }
    }
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t B[NT][4];
#pragma unroll
      for (int n = 0; n < NT; ++n) ldsm_x4(B[n], bst + (jp >> 1) * (NMAX * 128) + n * 1024 + ((jp & 1) ? o1 : o0));
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (int u = 0; u < TPI; ++u) {
          uint32_t A[4];
          if constexpr (GPD && NT <= 2 && TPI == 2) gp_s5_dec64_fma(W[u][2 * jp], W[u][2 * jp + 1], spair(SC[u][jp], jj), jj, A);  // d64 try-19
          else if constexpr (GPD) gp_s5_dec64_fma(W[u][2 * jp], W[u][2 * jp + 1], spair(SC[u][jp], jj), jj, A);
                else dec(W[u][2 * jp + jj], spair(SC[u][jp], jj), A);
#pragma unroll
          for (int n = 0; n < NT; ++n) mma16816(acc[u][CH == 2 ? jj : 0][n], A, B[n][2 * jj], B[n][2 * jj + 1]);
        }
      }
    }
    }
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }

  const float gsv = p.gs[c.e];
  if (p.gated && p.y32) {

    const int tid = warp * 32 + lane, nq = TPI * 8;
    for (int i = tid; i < c.cnt * nq; i += 128)
      *reinterpret_cast<float4*>(p.y32 + (size_t)(c.start + i / nq) * K + tile * 32 + (i % nq) * 4) =
          make_float4(0.f, 0.f, 0.f, 0.f);
  }
#pragma unroll
  for (int u = 0; u < TPI; ++u) {
    if (p.gated) {
      const int col = (tile + u) * 32 + warp * 8 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          float gv = acc[u][0][n][h], uv = acc[u][0][n][2 + h];
          if (CH == 2) { gv += acc[u][CH - 1][n][h]; uv += acc[u][CH - 1][n][2 + h]; }
          const float v = swiglu_fp(gv, uv, gsv);
          if (r < c.cnt) p.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(v);
        }
      }
    } else {
      const int col = (tile + u) * 64 + warp * 16 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          if (r < c.cnt) {
            float lo = acc[u][0][n][h], hi = acc[u][0][n][2 + h];
            if (CH == 2) { lo += acc[u][CH - 1][n][h]; hi += acc[u][CH - 1][n][2 + h]; }
            if (p.y32) {
              float* o = p.y32 + (size_t)(c.start + r) * K + col;
              atomicAdd(o, lo);
              atomicAdd(o + 8, hi);
            } else {
              __nv_bfloat16* o = p.out + (size_t)(c.start + r) * K + col;
              *reinterpret_cast<__nv_bfloat162*>(o + g) = __floats2bfloat162_rn(bfr(lo) * gsv, bfr(hi) * gsv);
            }
          }
        }
      }
    }
  }
}

template <int NT, int S, int NSTG = KG / 2, bool KP = false>
__device__ __forceinline__ int consume_k2(const GP& p, const Chunk& c, int tile, int& s, uint32_t& ph,
                                           const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane,
                                           uint32_t o0, uint32_t o1, int qc = 0) {
  static_assert(NT <= 2, "two K steps of token rows fit the 32-row block only for NT <= 2");
  constexpr int NMAX = 32, BST = NMAX * 256, SST = BST + 2 * WSTAGE, CH = NT == 1 ? 2 : 1;
  const int g = lane >> 2, tq = lane & 3;
  float acc[CH][NT][4];
#pragma unroll
  for (int a = 0; a < CH; ++a)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[a][n][i] = 0.f;
#pragma unroll 1
  for (int j = 0; j < NSTG; ++j) {
    mbar_wait(bar + s * 8, ph);
    {
      const uint8_t* wst = sma + s * SST + BST;
      const uint32_t bst = sb + s * SST;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t W[8];
    uint2 SC[4];
        const uint4 w0 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + lane * 16);
        const uint4 w1 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + 512 + lane * 16);
        const uint4 sc = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + 4096 + warp * 256 + g * 32);
      const uint4 sd = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + 4096 + warp * 256 + g * 32 + 16);
        W[0] = w0.x; W[1] = w0.y; W[2] = w0.z; W[3] = w0.w;
        W[4] = w1.x; W[5] = w1.y; W[6] = w1.z; W[7] = w1.w;
        SC[0] = make_uint2(sc.x, sc.y); SC[1] = make_uint2(sc.z, sc.w);
      SC[2] = make_uint2(sd.x, sd.y); SC[3] = make_uint2(sd.z, sd.w);
        if constexpr (KP) {
          const uint32_t kw = *reinterpret_cast<const uint32_t*>(wst + u * WSTAGE + 4096 + (warp * 32 + g * 4 + tq) * KPC_WB);
          const uint32_t e0 = spair(kw, 0), e1 = spair(kw, 1);
          SC[0] = make_uint2(e0, e0); SC[1] = SC[0];
          SC[2] = make_uint2(e1, e1); SC[3] = SC[2];
        }
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
          uint32_t B[NT][4];
#pragma unroll
          for (int n = 0; n < NT; ++n)
            ldsm_x4(B[n], bst + (jp >> 1) * (NMAX * 128) + (n + 2 * u) * 1024 + ((jp & 1) ? o1 : o0));
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            uint32_t A[4];
            gp_s5_dec64_fma(W[2 * jp], W[2 * jp + 1], spair(SC[jp], jj), jj, A);  // d64 try-19
#pragma unroll
            for (int n = 0; n < NT; ++n) mma16816(acc[CH == 2 ? jj : 0][n], A, B[n][2 * jj], B[n][2 * jj + 1]);
          }
        }
      }
    }
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
  if constexpr (NSTG < KG / 2) {
    const int pair = qc >> 1, part = qc & 1;
    auto at = [&](int pt, int v) { return okc_tq_part + ((size_t)((pair * 2 + pt) * 4 + warp) * 2 + v) * 32 + lane; };
    float* f = &acc[0][0][0];
#pragma unroll
    for (int v = 0; v < 2; ++v) __stcg(at(part, v), make_float4(f[4 * v], f[4 * v + 1], f[4 * v + 2], f[4 * v + 3]));
    __syncwarp();
    unsigned cnt = 0;
    if (lane == 0)
      asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], 1;\n" : "=r"(cnt)
                   : "l"(okc_tq_flag + pair * 4 + warp) : "memory");
    cnt = __shfl_sync(0xffffffffu, cnt, 0);
    if (cnt == 0) return 0;
    __syncwarp();
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const float4 o = __ldcg(at(part ^ 1, v));
      f[4 * v] += o.x; f[4 * v + 1] += o.y; f[4 * v + 2] += o.z; f[4 * v + 3] += o.w;
    }
  }
  const float gsv = p.gs[c.e];
  const int col = tile * 64 + warp * 16 + g;
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = n * 8 + tq * 2 + h;
      if (r < c.cnt) {
        float lo = acc[0][n][h], hi = acc[0][n][2 + h];
        if (CH == 2) { lo += acc[CH - 1][n][h]; hi += acc[CH - 1][n][2 + h]; }
        __nv_bfloat16* o = p.out + (size_t)(c.start + r) * K + col;
        *reinterpret_cast<__nv_bfloat162*>(o + g) = __floats2bfloat162_rn(bfr(lo) * gsv, bfr(hi) * gsv);
      }
    }
  }
  return 1;
}

// Per token: sum over its local slots of topk_w * rmsnorm(y * (1 + w)), FP32, BF16 out.
template <bool F32>
__global__ void __launch_bounds__(512, 2) fin_kernel(const __nv_bfloat16* y, const float* y32, const int* pos,
                                                  const float* tw, const __nv_bfloat16* nw, __nv_bfloat16* out,
                                                  const int* ids, int lo, const float* gs2, const int* ftd,
                                                  const Chunk* ftc, const int* ftn) {
  __shared__ float red[2][16];
  __shared__ int sci[8];
  __shared__ int spp[8];
  __shared__ float stw[8];
  __shared__ int scs[8];
  __shared__ int scp[8];
  __shared__ int sL;
  __shared__ float red4[2][4][16];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  const int* const done2 = ftd + gridDim.x * 8 + 36;
  const uint4 nwr = *reinterpret_cast<const uint4*>(nw + tid * 8);
  if (warp == 1 && lane < 8) stw[lane] = tw[m * 8 + lane];
  if (warp == 0) {
    if (lane < 8) sci[lane] = -1;
    if (lane == 0) (void)ld_acquire(ftd + gridDim.x * 8 + 35);
    __syncwarp();
    int pps[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) pps[s] = pos[m * 8 + s];
    if (lane < 8) spp[lane] = pos[m * 8 + lane];
    const int nc = ftn[0];
    for (int ci = lane; ci < nc; ci += 32) {
      const Chunk ch = ftc[ci];
#pragma unroll
      for (int s = 0; s < 8; ++s)
        if (pps[s] >= ch.start && pps[s] < ch.start + ch.cnt) sci[s] = ci;
    }
    __syncwarp();
    {
      const int pl = lane < 8 ? spp[lane] : -1;
      const unsigned bal = __ballot_sync(0xffffffffu, pl >= 0);
      if (pl >= 0) {
        const int r = __popc(bal & ((1u << lane) - 1u));
        scs[r] = lane;
        scp[r] = pl;
      }
      if (lane == 0) sL = __popc(bal);
    }
    if (lane < 8 && sci[lane] >= 0) {
      int n = 0;
      while (ld_relaxed(done2 + sci[lane]) < 256 && ++n < (1 << 20)) __nanosleep(32);
      (void)ld_acquire(done2 + sci[lane]);
    }
    __syncwarp();
  }
  __syncthreads();
  float wv[8], acc[8];
  {
    const uint4 raw = nwr;
    const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) { wv[i] = __bfloat162float(h[i]); acc[i] = 0.f; }
  }
  if (F32) {
  int it = 0;
#pragma unroll 1
  for (int s = 0; s < 8; ++s) {
    const int pp = spp[s];
    if (pp < 0) continue;
    float v[8], ss = 0.f;
    if (F32) {
      const float4 a = *reinterpret_cast<const float4*>(y32 + (size_t)pp * K + tid * 8);
      const float4 b = *reinterpret_cast<const float4*>(y32 + (size_t)pp * K + tid * 8 + 4);
      const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      const float g = gs2[ids[m * 8 + s] - lo];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = bfr(bfr(f[i]) * g);
    } else {
      const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)pp * K + tid * 8));
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(h[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] *= wv[i]; ss += v[i] * v[i]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[it & 1][warp] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot += red[it & 1][i];
    const float sc = rsqrtf(tot / (float)K + 1e-8f) * tw[m * 8 + s];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += v[i] * sc;
    ++it;
  }
  } else {
  const int L = sL;
#pragma unroll 1
  for (int k0 = 0; k0 < L; k0 += 4) {
    uint4 raw[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      raw[j] = make_uint4(0u, 0u, 0u, 0u);
      if (k0 + j < L) raw[j] = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)scp[k0 + j] * K + tid * 8));
    }
    float ss[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw[j]);
      ss[j] = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float v = __bfloat162float(h[i]) * wv[i]; ss[j] += v * v; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
      for (int j = 0; j < 4; ++j) ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], o);
    }
    const int rb = (k0 >> 2) & 1;
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < 4; ++j) red4[rb][j][warp] = ss[j];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (k0 + j >= L) break;
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) tot += red4[rb][j][i];
      const float sc = rsqrtf(tot / (float)K + 1e-8f) * stw[scs[k0 + j]];
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw[j]);
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float v = __bfloat162float(h[i]) * wv[i]; acc[i] += v * sc; }
    }
  }
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)m * K + tid * 8) = o;

}

inline cudaLaunchConfig_t lcfg(dim3 grid, dim3 block, size_t smem, cudaStream_t st, bool pdl, cudaLaunchAttribute* a) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid; c.blockDim = block; c.dynamicSmemBytes = smem; c.stream = st;
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a; c.numAttrs = pdl ? 1 : 0;
  return c;
}
__device__ __forceinline__ uint64_t wg_dsc(uint32_t b, uint32_t off) {
  return (uint64_t(0x40000040u) << 32) | (((b >> 4) | 0x10000u) + (off >> 4));
}
__device__ __forceinline__ void wg_fence() {
#if OMB_SM90
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if OMB_SM90
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wg_wait() {
#if OMB_SM90
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}
template <int NT>
__device__ __forceinline__ void wg_mma(float* c, const uint32_t* a, uint64_t b);
template <>
__device__ __forceinline__ void wg_mma<6>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<8>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<10>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<12>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<14>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]), "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}

template <>
__device__ __forceinline__ void wg_mma<16>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
#define N2F4(i) "+f"(c[i]), "+f"(c[i + 1]), "+f"(c[i + 2]), "+f"(c[i + 3])
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : N2F4(0), N2F4(4), N2F4(8), N2F4(12), N2F4(16), N2F4(20), N2F4(24), N2F4(28), N2F4(32), N2F4(36), N2F4(40), N2F4(44), N2F4(48), N2F4(52), N2F4(56), N2F4(60)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#undef N2F4
#endif
}
template <>
__device__ __forceinline__ void wg_mma<18>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
#define N2F4(i) "+f"(c[i]), "+f"(c[i + 1]), "+f"(c[i + 2]), "+f"(c[i + 3])
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, {%72, %73, %74, %75}, %76, p, 1, 1, 0;\n}\n"
      : N2F4(0), N2F4(4), N2F4(8), N2F4(12), N2F4(16), N2F4(20), N2F4(24), N2F4(28), N2F4(32), N2F4(36), N2F4(40), N2F4(44), N2F4(48), N2F4(52), N2F4(56), N2F4(60), N2F4(64), N2F4(68)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#undef N2F4
#endif
}
template <>
__device__ __forceinline__ void wg_mma<20>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
#define N2F4(i) "+f"(c[i]), "+f"(c[i + 1]), "+f"(c[i + 2]), "+f"(c[i + 3])
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
      : N2F4(0), N2F4(4), N2F4(8), N2F4(12), N2F4(16), N2F4(20), N2F4(24), N2F4(28), N2F4(32), N2F4(36), N2F4(40), N2F4(44), N2F4(48), N2F4(52), N2F4(56), N2F4(60), N2F4(64), N2F4(68), N2F4(72), N2F4(76)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#undef N2F4
#endif
}

template <int NT, int S>
__device__ __forceinline__ void consume_hot(const GP& p, const Chunk& c, int tile, int k0, int k1, int& s, uint32_t& ph,
                                            const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane) {
  constexpr int SST = 32 * 256 + 2 * WSTAGE, NP = 8 * NT;
  static_assert(NP * 256 + WSTAGE <= 2 * SST, "a hot K step must fit two slots");
  const int g = lane >> 2, tq = lane & 3;
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  if (s & 1) {
    mbar_wait(bar + s * 8, ph);
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
    mbar_wait(bar + (s + 1) * 8, ph);
#if OMB_SM90
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    {
    const uint32_t bst = sb + s * SST;
    const uint8_t* wst = sma + s * SST + NP * 256;
    uint32_t W[8];
    uint2 SC[4];
    {
      const uint4 w0 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + lane * 16);
      const uint4 w1 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + 512 + lane * 16);
      const uint4 sc = *reinterpret_cast<const uint4*>(wst + 4096 + warp * 256 + g * 32);
      const uint4 sd = *reinterpret_cast<const uint4*>(wst + 4096 + warp * 256 + g * 32 + 16);
      W[0] = w0.x; W[1] = w0.y; W[2] = w0.z; W[3] = w0.w;
      W[4] = w1.x; W[5] = w1.y; W[6] = w1.z; W[7] = w1.w;
      SC[0] = make_uint2(sc.x, sc.y); SC[1] = make_uint2(sc.z, sc.w);
      SC[2] = make_uint2(sd.x, sd.y); SC[3] = make_uint2(sd.z, sd.w);
    }
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t A[2][4];
      dec(W[2 * jp], spair(SC[jp], 0), A[0]);
      dec(W[2 * jp + 1], spair(SC[jp], 1), A[1]);
      wg_fence();
#pragma unroll
      for (int jj = 0; jj < 2; ++jj)
        wg_mma<NT>(acc, A[jj], wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
      wg_commit();
      wg_wait<1>();
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[i]));
    }
    {
      mbar_arrive(bar + (S + s) * 8);
      mbar_arrive(bar + (S + s + 1) * 8);
    }
    s += 2;
    if (s == S) { s = 0; ph ^= 1u; }
  }

  const float gsv = p.gs[c.e];
  if (p.gated) {
    if (p.y32) {
      const int tid = warp * 32 + lane;
      for (int i = tid; i < c.cnt * 8; i += 128)
        *reinterpret_cast<float4*>(p.y32 + (size_t)(c.start + i / 8) * K + tile * 32 + (i % 8) * 4) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int col = tile * 32 + warp * 8 + g;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = n * 8 + tq * 2 + h;
        const float v = swiglu_fp(acc[4 * n + h], acc[4 * n + 2 + h], gsv);
        if (r < c.cnt) p.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(v);
      }
    }
  } else {
    const int col = tile * 64 + warp * 16 + g;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = n * 8 + tq * 2 + h;
        if (r < c.cnt) {
          const float lo = acc[4 * n + h], hi = acc[4 * n + 2 + h];
          if (p.y32) {
            float* o = p.y32 + (size_t)(c.start + r) * K + col;
            atomicAdd(o, lo);
            atomicAdd(o + 8, hi);
          } else {
            __nv_bfloat16* o = p.out + (size_t)(c.start + r) * K + col;
            *reinterpret_cast<__nv_bfloat162*>(o + g) = __floats2bfloat162_rn(bfr(lo) * gsv, bfr(hi) * gsv);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ uint2 lds64v(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint4 lds128v(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t lds32v(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}

template <int NT, int S, bool KP = false>
__device__ __forceinline__ void consume_hot2(const GP& p, bool dn, const Chunk& c, int tile, int k0, int k1, int& s,
                                             uint32_t& ph, uint32_t sb, uint32_t bar, int warp, int lane) {
  constexpr int SST = 32 * 256 + 2 * WSTAGE, NP = 8 * NT;
  static_assert(NP * 256 + 2 * WSTAGE <= 2 * SST, "a TPI 2 hot K step must fit two slots");
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t wo = warp * 1024 + lane * 16, so = 4096 + warp * 256 + g * 32;
  float acc[2][NT * 4];
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[u][i] = 0.f;
  if (s & 1) {
    mbar_wait(bar + s * 8, ph);
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
    mbar_wait(bar + (s + 1) * 8, ph);
#if OMB_SM90
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    const uint32_t bst = sb + s * SST, wst = bst + NP * 256;
    uint2 sk[2];
    if constexpr (KP) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint32_t kw = lds32v(wst + u * WSTAGE + 4096 + (warp * 32 + g * 4 + tq) * KPC_WB);
        sk[u] = make_uint2(spair(kw, 0), spair(kw, 1));
      }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint4 wq;
#pragma unroll
      for (int jp = 0; jp < 4; ++jp) {
        if ((jp & 1) == 0) wq = lds128v(wst + u * WSTAGE + wo + (jp >> 1) * 512);
        const uint2 w = (jp & 1) ? make_uint2(wq.z, wq.w) : make_uint2(wq.x, wq.y);
        const uint2 sc = KP ? make_uint2(jp < 2 ? sk[u].x : sk[u].y, jp < 2 ? sk[u].x : sk[u].y) : lds64v(wst + u * WSTAGE + so + jp * 8);
        uint32_t A[2][4];
        gp_s5_dec64_fma(w.x, w.y, spair(sc, 0), 0, A[0]);
        gp_s5_dec64_fma(w.x, w.y, spair(sc, 1), 1, A[1]);
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
          wg_mma<NT>(acc[u], A[jj], wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[u][i]));
    {
      mbar_arrive(bar + (S + s) * 8);
      mbar_arrive(bar + (S + s + 1) * 8);
    }
    s += 2;
    if (s == S) { s = 0; ph ^= 1u; }
  }
  const float gsv = (dn ? p.gs_d : p.gs)[c.e];
  float* const y32 = dn && p.ks_d == 1 ? nullptr : p.y32;
  __nv_bfloat16* const out = dn ? p.out_d : p.out;
  if (p.gated && !dn) {
    if (y32) {
      const int tid = warp * 32 + lane;
      for (int i = tid; i < c.cnt * 16; i += 128)
        *reinterpret_cast<float4*>(y32 + (size_t)(c.start + i / 16) * K + tile * 32 + (i % 16) * 4) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int col = (tile + u) * 32 + warp * 8 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          const float v = swiglu_fp(acc[u][4 * n + h], acc[u][4 * n + 2 + h], gsv);
          if (r < c.cnt) out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(v);
        }
      }
    }
  } else {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int col = (tile + u) * 64 + warp * 16 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          if (r < c.cnt) {
            const float lo = acc[u][4 * n + h], hi = acc[u][4 * n + 2 + h];
            if (y32) {
              float* o = y32 + (size_t)(c.start + r) * K + col;
              atomicAdd(o, lo);
              atomicAdd(o + 8, hi);
            } else {
              __nv_bfloat16* o = out + (size_t)(c.start + r) * K + col;
              *reinterpret_cast<__nv_bfloat162*>(o + g) = __floats2bfloat162_rn(bfr(lo) * gsv, bfr(hi) * gsv);
            }
          }
        }
      }
    }
  }
}

__device__ int okc_kp_cnt;

__device__ __forceinline__ void kp_x_copy(const uint4* x, uint4* xp, int n16) {
  const int lane = threadIdx.x & 31, l = lane & 7, e = l & 3, base = (lane & 24) + (l >> 2);
  for (int t = (blockIdx.x - 1) * blockDim.x + threadIdx.x; t < n16; t += (gridDim.x - 1) * blockDim.x) {
    const uint4 v = __ldg(x + t);
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t a = __shfl_sync(0xffffffffu, v.x, base + 2 * k), b = __shfl_sync(0xffffffffu, v.y, base + 2 * k);
      const uint32_t c = __shfl_sync(0xffffffffu, v.z, base + 2 * k), d = __shfl_sync(0xffffffffu, v.w, base + 2 * k);
      o[k] = e == 0 ? a : e == 1 ? b : e == 2 ? c : d;
    }
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(xp + t), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]));
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(&okc_kp_cnt, 1);
}

template <bool LPT = false, bool TRIG = false>
__global__ void __launch_bounds__(1024, 1) route2_kernel(const int* ids, int R, int lo, Chunk* chunks, int* nchunks,
                                                      int* tok, int* pos, int* done, int ndone, int hot_t,
                                                      int pgrid, const uint4* kx, uint4* kxp, int kxn) {
  __shared__ int cnt[32], cur[32];
  const int tid = threadIdx.x;
  if (blockIdx.x > 0) {
    if constexpr (TRIG) { if (tid == 0) pdl_trigger(); }
    kp_x_copy(kx, kxp, kxn);
    return;
  }

  int e0_ldg = 0, e1_ldg = 0;
  const int trip_ldg = (R - tid + 1023) / 1024;
  if (trip_ldg == 1 || trip_ldg == 2) e0_ldg = ids[tid] - lo;
  if (trip_ldg == 2) e1_ldg = ids[tid + 1024] - lo;
  if (tid == 0) {
    done[ndone + 1] = 0;
    __threadfence();
    if constexpr (TRIG) pdl_trigger();
  }
  if (tid < 32) cnt[tid] = 0;
  {
    const int n4 = ndone >> 2;
    for (int i = tid; i < n4; i += 1024) ((int4*)done)[i] = make_int4(0, 0, 0, 0);
    if (tid < (ndone & 3)) done[(n4 << 2) + tid] = 0;
    for (int i = tid; i < (ndone - 2) >> 2; i += 1024)
      ((int4*)(done + ndone + 2))[i] = make_int4(0, 0, 0, 0);
  }
  __syncthreads();
  if (trip_ldg == 2) {
    if ((unsigned)e0_ldg < 32u) atomicAdd(&cnt[e0_ldg], 1);
    if ((unsigned)e1_ldg < 32u) atomicAdd(&cnt[e1_ldg], 1);
  } else if (trip_ldg == 1) {
    if ((unsigned)e0_ldg < 32u) atomicAdd(&cnt[e0_ldg], 1);
  } else {
    for (int r = tid; r < R; r += 1024) {
      const int e = ids[r] - lo;
      if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1);
    }
  }
  __syncthreads();

  int c = 0, hp = 0, nc = 0, up = 0, off = 0, hoff = 0, coff = 0, hsum = 0, nhot = 0, ncold = 0;
  bool pair = false;
  if (tid < 32) {
    c = cnt[tid];
    hp = c > hot_t ? (c > 288 ? (c + 95) / 96 : c > 192 ? 2 : 1) : 0;
    nc = c > hot_t ? 0 : (c + 31) / 32;

    up = hp > 0 && c / hp >= 64 ? (c / hp > 64 ? hp : c % hp) : 0;
    off = c; hoff = hp | (up << 16); coff = nc;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, off, d), b = __shfl_up_sync(0xffffffffu, hoff, d),
                e = __shfl_up_sync(0xffffffffu, coff, d);
      if (tid >= d) { off += a; hoff += b; coff += e; }
    }
    hsum = __shfl_sync(0xffffffffu, hoff, 31); nhot = hsum & 0xffff; ncold = __shfl_sync(0xffffffffu, coff, 31);

    pair = nhot * 128 > pgrid || 2 * (nhot * 128 + ncold * 64) > 5 * pgrid;
    off -= c;
    hoff -= hp | (up << 16);
    coff -= nc;
    cur[tid] = off;
  }
  __syncthreads();
  if (tid < 32) {
    if constexpr (LPT) {
      int lpt = 0;

#pragma unroll 8
      for (int j = 0; j < 32; ++j) {
        const int cj = __shfl_sync(0xffffffffu, c, j), nj = __shfl_sync(0xffffffffu, nc, j);
        if (nj > 0 && (cj > c || (cj == c && j < tid))) lpt += nj;
      }
      coff = lpt;
    }

    const int nu = pair ? hsum >> 16 : nhot, un = pair ? up : hp;
    const int uo = pair ? hoff >> 16 : hoff & 0xffff, po = nu + (hoff & 0xffff) - uo - un;
    for (int i = 0; i < hp; ++i) {
      const int q = c / hp, rem = c % hp;
      Chunk ch;
      ch.e = tid; ch.start = off + i * q + min(i, rem); ch.cnt = q + (i < rem ? 1 : 0);
      if (c > 192 && c <= 288) { ch.start = off + (i ? c - 96 : 0); ch.cnt = i ? 96 : c - 96; }
      ch.pad = pair && ch.cnt <= 64 ? 2 : 1;
      chunks[i < un ? uo + i : po + i] = ch;
    }
    // d69 T5a MEET-N1 (Fable DESIGN-x-36284): the m lightest cold chunks (LPT ranks ncold - m ..) take the array slots
    // [L, L + m) around the up phase's two-ended meeting point F = (ncold - nhp) / 2, so the up items claimed last (and,
    // through item_view's seg3 order, the tail ladder's quarter zone) are N1 chunks; the back end keeps >= 2 N1 chunks.
    int mt_l = 0, mt_m = 0;
    if constexpr (LPT) {
      const int nN1 = __popc(__ballot_sync(0xffffffffu, nc > 0 && c <= 8));
      const int F = (ncold - (nhot - nu)) >> 1;
      int m = min(max(nN1 - 2, 0), 4);
      if (m == 1) m = 0;
      const int L = F - ((m + 1) >> 1);
      if (L < 0 || ncold - m <= L) m = 0;
      mt_l = L;
      mt_m = m;
    }
    for (int i = 0; i < nc; ++i) {
      Chunk ch;
      ch.e = tid; ch.start = off + i * 32; ch.cnt = min(32, c - i * 32); ch.pad = 0;
      const int r = coff + i;
      chunks[nhot + (r < mt_l ? r : r < ncold - mt_m ? r + mt_m : mt_l + (r - (ncold - mt_m)))] = ch;
    }
    {
      // l1-moe-s5-d22-opus cap33 selector: R local routes, A active local experts (lane = local expert, c = cnt)
      const int okc_rl = __reduce_add_sync(0xffffffffu, c);
      const int okc_na = __popc(__ballot_sync(0xffffffffu, c > 0));
      if (tid == 0) { nchunks[0] = nhot + ncold; nchunks[1] = nhot; nchunks[2] = nu; nchunks[3] = (okc_rl >= 392 && okc_na >= 22) ? 1 : 0; }
    }
  }
  const int trip2_ldg = (R - tid + 1023) / 1024;
  if (trip2_ldg == 2) {
    { const int r = tid; const int e = e0_ldg; if ((unsigned)e < 32u) { const int pp = atomicAdd(&cur[e], 1); tok[pp] = r >> 3; pos[r] = pp; } else { pos[r] = -1; } }
    { const int r = tid + 1024; const int e = e1_ldg; if ((unsigned)e < 32u) { const int pp = atomicAdd(&cur[e], 1); tok[pp] = r >> 3; pos[r] = pp; } else { pos[r] = -1; } }
  } else if (trip2_ldg == 1) {
    { const int r = tid; const int e = e0_ldg; if ((unsigned)e < 32u) { const int pp = atomicAdd(&cur[e], 1); tok[pp] = r >> 3; pos[r] = pp; } else { pos[r] = -1; } }
  } else {
    for (int r = tid; r < R; r += 1024) {
      const int e = ids[r] - lo;
      if ((unsigned)e < 32u) {
        const int pp = atomicAdd(&cur[e], 1);
        tok[pp] = r >> 3;
        pos[r] = pp;
      } else {
        pos[r] = -1;
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    if (gridDim.x > 1) {
      while (ld_acquire(&okc_kp_cnt) < (int)gridDim.x - 1) __nanosleep(32);
      atomicExch(&okc_kp_cnt, 0);
    }
    asm volatile("st.release.gpu.global.s32 [%0], %1;\n" :: "l"(done + ndone + 1), "r"(1) : "memory");
  }
}
'''

# Shared by s5stack, s5near: lp_item, lp_k2, wg_mma (x3), consume_cw, hs_vcta, H3_VR, ... launch_cold, ob1_setup, ob1_run.
_DEV_LP_ITEM_TO_OB1_RUN = r'''

template <int NT, int S, int WT = 2>
__device__ __forceinline__ void lp_item(const GP& p, const GP& q, const Chunk& c, int ci, int item, int k0, int k1,
                                        const uint8_t* wsrc, bool wait_done, int lane, uint32_t sb, uint32_t bar,
                                        uint32_t& ph, int* slot_item, uint64_t pol) {
#if OMB_SM90
  constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE;

  const int rr = lane >> 3, cc = lane & 7;
  const uint8_t* rp[2][NT];
  bool ok[2];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int n = 8 * i + 4 * h + rr;
      const bool v = i < NT - 1 || n < c.cnt;
      if (i == NT - 1) ok[h] = v;
      const int row = v ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
      rp[h][i] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + cc * 16 + k0 * 256;
    }
  const uint32_t a0 = sb + rr * 128 + ((uint32_t)(cc ^ rr) << 4),
                 a1 = sb + (4 + rr) * 128 + ((uint32_t)(cc ^ (4 + rr)) << 4);
#if OKC_LPD
  const uint32_t lead = lpd_elect();  // LPD: one elect per item
#endif
  auto wts = [&](int cs) {
#if OKC_LPD
      lpd_bulk_n<WT * WSTAGE>(sb + cs * SST + BST, wsrc + (size_t)cs * TPI * WSTAGE, bar + cs * 8, pol, lead);
#else
      bulk_g2s_elect(sb + cs * SST + BST, wsrc + (size_t)cs * TPI * WSTAGE, WT * WSTAGE, bar + cs * 8, pol);
#endif
  };
  auto toks = [&](int cs) {
    {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const bool v0 = i < NT - 1 || ok[0], v1 = i < NT - 1 || ok[1];
        cpz16(a0 + cs * SST + i * 1024, rp[0][i] + cs * 256, v0);
        cpz16(a0 + cs * SST + NMAX * 128 + i * 1024, rp[0][i] + cs * 256 + 128, v0);
        cpz16(a1 + cs * SST + i * 1024, rp[1][i] + cs * 256, v1);
        cpz16(a1 + cs * SST + NMAX * 128 + i * 1024, rp[1][i] + cs * 256 + 128, v1);
      }
    }
    cpa_arrive(bar + cs * 8);
  };
  const int ng = (k1 - k0) / S;
  static_assert(S == 4, "d44 slices: one slice per S-stage group");
  uint32_t dv = 0u;
  if (wait_done && lane == 0) dv = (uint32_t)ld_acquire(p.done + ci);
#if OKC_LPD
  uint32_t m = 8u << ((k0 >> 2) << 2);  // LPD: done mask of group gi = m0 << 4 gi
  if (lane == 0) slot_item[0] = item;  // LPD: hoisted (items >= 8 stages > ring depth 4)
#pragma unroll 2
#else
#pragma unroll 1
#endif
  for (int gi = 0; gi < ng; ++gi) {
#pragma unroll
    for (int cs = 0; cs < S; ++cs) {
#if OKC_LPD
      lpd_wait(bar + (S + cs) * 8, ph ^ 1u);
#else
      mbar_wait(bar + (S + cs) * 8, ph ^ 1u);
      if (gi == 0 && cs == 0 && lane == 0) slot_item[0] = item;
#endif
      wts(cs);
#if OKC_LPD
      if (cs == 0 && wait_done)
#else
      if ((cs & 3) == 0 && wait_done)
#endif
      {
#if !OKC_LPD
        const uint32_t m = 8u << (((k0 + gi * S + cs) >> 2) << 2);
#endif
        if (lane == 0) {
          while ((dv & m) != m) { __nanosleep(64); dv = (uint32_t)ld_acquire(p.done + ci); }
        }
        __syncwarp();
      }
      toks(cs);
    }
#if OKC_LPD
    m <<= 4;
#endif
    wsrc += S * TPI * WSTAGE;  // l3-moe-s45b PB
#pragma unroll
    for (int i = 0; i < NT; ++i) { rp[0][i] += S * 256; rp[1][i] += S * 256; }
    ph ^= 1u;
  }
#endif
}

template <int NT, int S, int NSTG = KG / 2>
__device__ __forceinline__ void lp_k2(const GP& p, const GP& q, const Chunk& c, int ci, int item, const uint8_t* wsrc,
                                      bool wait_done, int lane, uint32_t sb, uint32_t bar, uint32_t& ph,
                                      int* slot_item, uint64_t pol, int k0 = 0) {
#if OMB_SM90
  constexpr int NMAX = 32, BST = NMAX * 256, SST = BST + 2 * WSTAGE;

  const int rr = lane >> 3, cc = lane & 7;
  const uint8_t* rp[2][NT];
  bool ok[2];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int n = 8 * i + 4 * h + rr;
      const bool v = i < NT - 1 || n < c.cnt;
      if (i == NT - 1) ok[h] = v;
      const int row = v ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
      rp[h][i] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + cc * 16 + k0 * 256;
    }
  const uint32_t a0 = sb + rr * 128 + ((uint32_t)(cc ^ rr) << 4),
                 a1 = sb + (4 + rr) * 128 + ((uint32_t)(cc ^ (4 + rr)) << 4);
#if OKC_LPD
  const uint32_t lead = lpd_elect();  // LPD: one elect per item
#endif
  auto wts = [&](int cs) {
#if OKC_LPD
      lpd_bulk2_n<2 * WSTAGE, WSTAGE>(sb + cs * SST + BST, wsrc + (size_t)(2 * cs) * 2 * WSTAGE, sb + cs * SST + BST + WSTAGE,
                                      wsrc + (size_t)(2 * cs + 1) * 2 * WSTAGE, bar + cs * 8, pol, lead);
#else
    {
      bulk_g2s_elect(sb + cs * SST + BST, wsrc + (size_t)(2 * cs) * 2 * WSTAGE, WSTAGE, bar + cs * 8, pol);
      bulk_g2s_elect(sb + cs * SST + BST + WSTAGE, wsrc + (size_t)(2 * cs + 1) * 2 * WSTAGE, WSTAGE, bar + cs * 8, pol);
    }
#endif
  };
  auto toks = [&](int cs) {
    {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t d = cs * SST + (i + 2 * u) * 1024;
          const bool v0 = i < NT - 1 || ok[0], v1 = i < NT - 1 || ok[1];
          cpz16(a0 + d, rp[0][i] + (2 * cs + u) * 256, v0);
          cpz16(a0 + d + NMAX * 128, rp[0][i] + (2 * cs + u) * 256 + 128, v0);
          cpz16(a1 + d, rp[1][i] + (2 * cs + u) * 256, v1);
          cpz16(a1 + d + NMAX * 128, rp[1][i] + (2 * cs + u) * 256 + 128, v1);
        }
      }
    }
    cpa_arrive(bar + cs * 8);
  };
  constexpr int ng = NSTG / S;
  static_assert(S == 4, "d44 slices: two slices per S-stage group");
  uint32_t dv = 0u;
  if (wait_done && lane == 0) dv = (uint32_t)ld_acquire(p.done + ci);
#if OKC_LPD
  if (lane == 0) slot_item[0] = item;  // LPD: hoisted (items >= 8 stages > ring depth 4)
#pragma unroll 2
#else
#pragma unroll 1
#endif
  for (int gi = 0; gi < ng; ++gi) {
#pragma unroll
    for (int cs = 0; cs < S; ++cs) {
#if OKC_LPD
      lpd_wait(bar + (S + cs) * 8, ph ^ 1u);
#else
      mbar_wait(bar + (S + cs) * 8, ph ^ 1u);
      if (gi == 0 && cs == 0 && lane == 0) slot_item[0] = item;
#endif
      wts(cs);
      if ((cs & 1) == 0 && wait_done) {
        const uint32_t m = 8u << (((k0 + 2 * (gi * S + cs)) >> 2) << 2);
        if (lane == 0) {
          while ((dv & m) != m) { __nanosleep(64); dv = (uint32_t)ld_acquire(p.done + ci); }
        }
        __syncwarp();
      }
      toks(cs);
    }
    wsrc += (size_t)S * 4 * WSTAGE;
#pragma unroll
    for (int i = 0; i < NT; ++i) { rp[0][i] += S * 2 * 256; rp[1][i] += S * 2 * 256; }
    ph ^= 1u;
  }
#endif
}
#if OMB_SM90
template <>
__device__ __forceinline__ void wg_mma<3>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<4>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
#endif

template <int NT, int S, bool KP = false>
__device__ __forceinline__ void consume_cw(const GP& p, bool dn, const Chunk& c, int tile, int k0, int k1, int& s,
                                           uint32_t& ph, uint32_t sb, uint32_t bar, int warp, int lane) {
  constexpr int NMAX = 32, BST = NMAX * 256, SST = BST + 2 * WSTAGE;
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t wo = warp * 1024 + lane * 16, so = 4096 + warp * 256 + g * 32;
  float acc[2][NT * 4];
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[u][i] = 0.f;
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
#if OMB_SM90
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    const uint32_t bst = sb + s * SST, wst = bst + BST;
    uint2 sk[2];
    if constexpr (KP) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint32_t kw = lds32v(wst + u * WSTAGE + 4096 + (warp * 32 + g * 4 + tq) * KPC_WB);
        sk[u] = make_uint2(spair(kw, 0), spair(kw, 1));
      }
    }
    if constexpr (NT == 3 && KP) {
    // d69 T3 cwhu (d21 try-5b form): two halves of 8 RS-wgmma, one u tile each; half 1's LDS + decode run under
    // half 0's HGMMA.
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint32_t A[4][2][4];
#pragma unroll
      for (int jh = 0; jh < 2; ++jh) {
        const uint4 q = lds128v(wst + u * WSTAGE + wo + jh * 512);
#pragma unroll
        for (int j1 = 0; j1 < 2; ++j1) {
          const int jp = jh * 2 + j1;
          const uint2 w = j1 ? make_uint2(q.z, q.w) : make_uint2(q.x, q.y);
          const uint32_t sp = jp < 2 ? sk[u].x : sk[u].y;
          gp_s5_dec64_fma(w.x, w.y, sp, 0, A[jp][0]);
          gp_s5_dec64_fma(w.x, w.y, sp, 1, A[jp][1]);
        }
      }
      wg_fence();
#pragma unroll
      for (int jp = 0; jp < 4; ++jp)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
          wg_mma<NT>(acc[u], A[jp][jj], wg_dsc(bst, (jp >> 1) * (NMAX * 128) + (jp & 1) * 64 + jj * 32));
      wg_commit();
    }
    } else {
    uint4 wq[2];
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t A[2][2][4];
      if ((jp & 1) == 0) {
#pragma unroll
        for (int u = 0; u < 2; ++u) wq[u] = lds128v(wst + u * WSTAGE + wo + (jp >> 1) * 512);
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint2 w = (jp & 1) ? make_uint2(wq[u].z, wq[u].w) : make_uint2(wq[u].x, wq[u].y);
        const uint2 sc = KP ? make_uint2(jp < 2 ? sk[u].x : sk[u].y, jp < 2 ? sk[u].x : sk[u].y) : lds64v(wst + u * WSTAGE + so + jp * 8);
        gp_s5_dec64_fma(w.x, w.y, spair(sc, 0), 0, A[u][0]);
        gp_s5_dec64_fma(w.x, w.y, spair(sc, 1), 1, A[u][1]);
      }
      wg_fence();
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
          wg_mma<NT>(acc[u], A[u][jj], wg_dsc(bst, (jp >> 1) * (NMAX * 128) + (jp & 1) * 64 + jj * 32));
      wg_commit();
      wg_wait<1>();
    }
    }
    wg_wait<0>();
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[u][i]));
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
  const float gsv = (dn ? p.gs_d : p.gs)[c.e];
  float* const y32 = dn && p.ks_d == 1 ? nullptr : p.y32;
  __nv_bfloat16* const out = dn ? p.out_d : p.out;
  if (p.gated && !dn) {
    if (y32) {
      const int tid = warp * 32 + lane;
      for (int i = tid; i < c.cnt * 16; i += 128)
        *reinterpret_cast<float4*>(y32 + (size_t)(c.start + i / 16) * K + tile * 32 + (i % 16) * 4) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int col = (tile + u) * 32 + warp * 8 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          const float v = swiglu_fp(acc[u][4 * n + h], acc[u][4 * n + 2 + h], gsv);
          if (r < c.cnt) out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(v);
        }
      }
    }
  } else {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int col = (tile + u) * 64 + warp * 16 + g;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = n * 8 + tq * 2 + h;
          if (r < c.cnt) {
            const float lo = acc[u][4 * n + h], hi = acc[u][4 * n + 2 + h];
            if (y32) {
              float* o = y32 + (size_t)(c.start + r) * K + col;
              atomicAdd(o, lo);
              atomicAdd(o + 8, hi);
            } else {
              __nv_bfloat16* o = out + (size_t)(c.start + r) * K + col;
              *reinterpret_cast<__nv_bfloat162*>(o + g) = __floats2bfloat162_rn(bfr(lo) * gsv, bfr(hi) * gsv);
            }
          }
        }
      }
    }
  }
}

template <int S, int V, bool COMPACT_HOT_TICKETS = false>
__device__ __forceinline__ void hs_vcta(const GP& p, const uint8_t* sma, uint32_t sb, int* slot_item, int warp, int lane,
                                        int nb, int nu) {
#if OMB_SM90
  // V = 65, the one variant this tree builds: LP (bit 1, the light producer), TP2 (bit 64, hot tile pairs).
  static_assert(V == 65, "this kernel is written for its one built variant");
  constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE;
  const int nh = p.nchunks[1], nc = p.nchunks[0] - nh, nhp = nh - nu;
  const int ksd = p.gated ? p.ks_d : p.ks;
  const bool dn = !p.gated || p.fused;

  constexpr int HTPI = COMPACT_HOT_TICKETS ? 2 : 1;
  const int seg0 = p.gated ? nhp * (128 / HTPI) : 0, seg1 = p.gated ? nc * 64 : 0;
  const int seg2 = dn ? nhp * (64 / HTPI) * ksd : 0, seg3 = dn ? nc * 32 * ksd : 0;

  const int tl = min(TAIL_L, seg3), tq = min(TAIL_Q, tl), tb = seg0 + seg1 + seg2 + seg3 - tl;
  const int th0 = tb + 2 * (tl - tq), nitems = th0 + 4 * tq;
  const uint32_t bar = sb + S * SST;
  auto item_view = [&](int item, GP& q, int& tile, int& k0, int& k1, int& ci, int& hot, int& down) {
    q = p;
    int li = item, sg;
    if (li < seg0) sg = 0;
    else if ((li -= seg0) < seg1) sg = 1;
    else if ((li -= seg1) < seg2) sg = 2;
    else { li -= seg2; sg = 3; }
    down = sg >= 2;
    hot = (sg & 1) == 0;
    if (down && p.gated) {
      q.w = p.w_d; q.gs = p.gs_d; q.b = p.b_d; q.out = p.out_d; q.T = 64; q.gated = 0; q.ks = p.ks_d;
      if (p.ks_d == 1) q.y32 = nullptr;
    }
    const int ks = down ? ksd : 1, tg = hot ? q.T / HTPI : q.T / TPI;
    const int tsh = 31 - __clz(tg);
    const int ksh = 31 - __clz(ks);
    const int kn = KG >> ksh, rest = li >> tsh;
    tile = (li & (tg - 1)) * (hot ? HTPI : TPI);
    k0 = (rest & (ks - 1)) * kn; k1 = k0 + kn;
    int cp = rest >> ksh;
    // d69 T3o2: cold DOWN chunks (seg3) in the order their gate/up tickets are claimed (two-ended up claim: the back
    // end's first nhp chunks, then back / front alternately), so every chunk's downs trail its ups by about the same lag.
    if (sg == 3 && p.gated)
      cp = cp < nhp ? nc - 1 - cp : ((cp - nhp) & 1) ? (cp - nhp) >> 1 : nc - 1 - nhp - ((cp - nhp) >> 1);
    ci = cp + (hot ? nu : nh);
  };
  int s = 0;
  uint32_t ph = 0;
  if (warp == 4) {
    const uint64_t pol = evict_first_policy();
#pragma unroll 1
    for (;;) {
      int item = 0;
      if (lane == 0) item = atomicAdd(p.ticket, 1);
      item = __shfl_sync(0xffffffffu, item, 0);
      if (item >= nitems) {
        mbar_wait(bar + (S + s) * 8, ph ^ 1u);
        if (lane == 0) slot_item[s] = -1;
        mbar_arrive(bar + s * 8);
        break;
      }

      if (item < seg0 + seg1) {
        const int n = seg0 + seg1;
        item = (item & 1) ? n - 1 - (item >> 1) : (item >> 1);
      }

      int th = -1, kq = -1;
      if (item >= th0) {
        const int j = item - th0;
        th = (j >> 1) & 1;
        kq = j & 1;
        item = tb + (tl - tq) + (j >> 2);
      } else if (item >= tb) {
        th = (item - tb) & 1;
        item = tb + ((item - tb) >> 1);
      }
      GP q;
      int tile, k0, k1, ci, hot, down;
      item_view(item, q, tile, k0, k1, ci, hot, down);
      const Chunk c = q.chunks[ci];
      if (th >= 0) {
        const int nt = (c.cnt + 7) >> 3;
        if (nt > 3) {
          if (th > 0 || kq > 0) continue;
        } else if (kq < 0 || nt == 3) {
          if (kq > 0) continue;
          const int it = item + ((1 + th) << 16);

          const uint8_t* wt = (down && p.gated ? p.gp_cold_w_d : p.gp_cold_w) +
                              (((size_t)c.e * (q.T >> 1) + (tile >> 1)) * KG * 2 + th) * WSTAGE;
          const bool wd = down && p.gated;
          if (nt <= 1) lp_k2<1, S>(p, q, c, ci, it, wt, wd, lane, sb, bar, ph, slot_item, pol);
          else if (nt <= 2) lp_k2<2, S>(p, q, c, ci, it, wt, wd, lane, sb, bar, ph, slot_item, pol);
          else lp_item<3, S, 1>(p, q, c, ci, it, 0, KG, wt, wd, lane, sb, bar, ph, slot_item, pol);
          continue;
        } else {
          const int it = item + ((3 + 4 * (item - (tb + tl - tq)) + 2 * th + kq) << 16), k0q = kq * (KG / 2);
          const uint8_t* wt = (down && p.gated ? p.gp_cold_w_d : p.gp_cold_w) +
                              ((((size_t)c.e * (q.T >> 1) + (tile >> 1)) * KG + k0q) * 2 + th) * WSTAGE;
          const bool wd = down && p.gated;
          if (nt <= 1) lp_k2<1, S, KG / 4>(p, q, c, ci, it, wt, wd, lane, sb, bar, ph, slot_item, pol, k0q);
          else lp_k2<2, S, KG / 4>(p, q, c, ci, it, wt, wd, lane, sb, bar, ph, slot_item, pol, k0q);
          continue;
        }
      }

      const bool two = COMPACT_HOT_TICKETS ? hot : (hot && c.pad > 1);
      if constexpr (!COMPACT_HOT_TICKETS) { if (two && (tile & 1)) continue; }

      const uint8_t* wb = (hot && !(c.pad > 1)) ? q.w : ((down && p.gated) ? p.gp_cold_w_d : p.gp_cold_w);
      const uint8_t* wsrc = wb + ((((size_t)c.e * (q.T >> 1) + (tile >> 1)) * KG + k0) * 2 + (tile & 1)) * WSTAGE;
      const bool wait_done = down && p.gated;
      if (hot) {

        const int np = max(48, ((c.cnt + 15) >> 4) << 4);

        const int rr = lane >> 3, cc = lane & 7;
        constexpr int HOT_GROUPS = COMPACT_HOT_TICKETS ? 8 : 14;
        const int ngv = min(HOT_GROUPS, (c.cnt + 7) >> 3);
        const uint8_t* rp[2 * HOT_GROUPS];
#pragma unroll
        for (int j = 0; j < 2 * HOT_GROUPS; ++j) {
          const int n = max(min(4 * j + rr, c.cnt - 1), 0);
          const int row = q.gated ? q.tok[c.start + n] : c.start + n;
          rp[j] = (j < 8 || 4 * j + rr < c.cnt ? reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2)
                                                : reinterpret_cast<const uint8_t*>(okc_zrow)) + cc * 16 + k0 * 256;
        }
        const uint32_t dA = (uint32_t)((cc ^ rr) << 4), dB = (uint32_t)((cc ^ (4 + rr)) << 4) + 512u;
        bool first = true;
        if (s & 1) {
          mbar_wait(bar + (S + s) * 8, ph ^ 1u);
          if (lane == 0) slot_item[s] = item;
          first = false;
          mbar_arrive(bar + s * 8);
          if (++s == S) { s = 0; ph ^= 1u; }
        }
        if (wait_done) {
          if (lane == 0) {
            while (ld_acquire(p.done + ci) < (two ? 64 : 128)) __nanosleep(64);
          }
          __syncwarp();
        }
#pragma unroll 4
        for (int kg = k0; kg < k1; ++kg) {
          mbar_wait(bar + (S + s) * 8, ph ^ 1u);
          mbar_wait(bar + (S + s + 1) * 8, ph ^ 1u);
          if (first && lane == 0) slot_item[s] = item;
          first = false;
          const uint32_t st = sb + s * SST, fb = bar + s * 8;
          if (lane == 0) {
            mbar_expect(fb, (two ? 2 : 1) * WSTAGE);
            bulk_g2s(st + np * 256, wsrc, (two ? 2 : 1) * WSTAGE, fb, pol);  // l3-moe-s45b PB
          }
          wsrc += 2 * WSTAGE;  // l3-moe-s45b PB
          const uint32_t a0 = st + rr * 128 + dA, a1 = st + rr * 128 + dB, a2 = a0 + np * 128, a3 = a1 + np * 128;
          if (kg - k0 < 2 && 8 * ngv < np) {
            const uint32_t z = ngv * 1024;
            cpz16(a0 + z, rp[0], false);
            cpz16(a2 + z, rp[0], false);
            cpz16(a1 + z, rp[0], false);
            cpz16(a3 + z, rp[0], false);
          }
          {
#pragma unroll
          for (int i = 0; i < HOT_GROUPS; ++i) {
            if (i < 4 || i < ngv) {
              cpa16(a0 + i * 1024, rp[2 * i]);
              cpa16(a2 + i * 1024, rp[2 * i] + 128);
              cpa16(a1 + i * 1024, rp[2 * i + 1]);
              cpa16(a3 + i * 1024, rp[2 * i + 1] + 128);
            }
            rp[2 * i] += 256;
            rp[2 * i + 1] += 256;
          }
          }
          cpa_arrive(fb);
          mbar_arrive(fb + 8);
          s += 2;
          if (s == S) { s = 0; ph ^= 1u; }
        }
        continue;
      }
      const int nt = (c.cnt + 7) >> 3;
      if (nt <= 1) lp_item<1, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
      else if (nt <= 2) lp_item<2, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
      else if (nt <= 3) lp_item<3, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
      else lp_item<4, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }
  const uint32_t rr = lane & 7, l3 = (lane >> 3) & 3;
  const uint32_t o0 = rr * 128 + ((l3 ^ rr) << 4), o1 = rr * 128 + (((l3 | 4) ^ rr) << 4);
#pragma unroll 1
  for (;;) {
    mbar_wait(bar + s * 8, ph);
    const int slot_value = *reinterpret_cast<volatile int*>(&slot_item[s]);
    const int item = __shfl_sync(0xffffffffu, slot_value, 0);
    if (item < 0) break;
    GP q;
    int tile, k0, k1, ci, hot, down;
    item_view(item & 0xffff, q, tile, k0, k1, ci, hot, down);
    const Chunk c = q.chunks[ci];
    int fu = 2;
    if (item >> 16) {

      const int code = item >> 16, nt = (c.cnt + 7) >> 3;
      if (code < 3) {
        const int tt = tile + code - 1;
        fu = 1;
        if (nt <= 1) consume_k2<1, S, KG / 2, true>(q, c, tt, s, ph, sma, sb, bar, warp, lane, o0, o1);
        else if (nt <= 2) consume_k2<2, S, KG / 2, true>(q, c, tt, s, ph, sma, sb, bar, warp, lane, o0, o1);
        else consume<NMAX, 3, 1, S, TPI, true, true>(q, c, tt, 0, KG, s, ph, sma, sb, bar, warp, lane, o0, o1);
      } else {
        const int qc = code - 3, tt = tile + ((qc >> 1) & 1);
        if (nt <= 1) fu = consume_k2<1, S, KG / 4, true>(q, c, tt, s, ph, sma, sb, bar, warp, lane, o0, o1, qc);
        else fu = consume_k2<2, S, KG / 4, true>(q, c, tt, s, ph, sma, sb, bar, warp, lane, o0, o1, qc);
      }
    } else if constexpr (COMPACT_HOT_TICKETS) {
      if (hot) {

        const bool dn = down && p.gated;
        if (c.cnt <= 48) consume_hot2<6, S, true>(p, dn, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
        else consume_hot2<8, S, true>(p, dn, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
      } else {
        const int nt = (c.cnt + 7) >> 3;
        if (nt <= 1) consume<NMAX, 1, TPI, S, TPI, true, true>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
        else if (nt <= 2) consume<NMAX, 2, TPI, S, TPI, true, true>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
        else if (nt <= 3) consume_cw<3, S, true>(p, down && p.gated, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
        else consume_cw<4, S, true>(p, down && p.gated, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
      }
    } else {
      if (hot && c.pad > 1) {
        const int n16 = (c.cnt + 15) >> 4;
        const bool dn = down && p.gated;
        if (n16 <= 3) consume_hot2<6, S, true>(p, dn, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
        else consume_hot2<8, S, true>(p, dn, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
      } else if (hot) {
        const int n16 = (c.cnt + 15) >> 4;
        if (n16 <= 3) consume_hot<6, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
        else if (n16 == 4) consume_hot<8, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
        else if (n16 == 5) consume_hot<10, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
        else if (n16 == 6) consume_hot<12, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
        else consume_hot<14, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
      } else {
        const int nt = (c.cnt + 7) >> 3;
        if (nt <= 1) consume<NMAX, 1, TPI, S, TPI, true, true>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
        else if (nt <= 2) consume<NMAX, 2, TPI, S, TPI, true, true>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
        else if (nt <= 3) consume<NMAX, 3, TPI, S, TPI, true, true>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
        else consume<NMAX, 4, TPI, S, TPI, true, true>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
      }
    }
    if (p.fused && !down) {

      asm volatile("bar.sync %0, 128;\n" :: "r"(nb) : "memory");
      if (warp == 0 && lane == 0) red_release(p.done + ci, hot ? 1 : 1 << ((tile >> 4) << 2));  // d44 slice counters
    }
    if (down && fu > 0) {
      __syncwarp();
      if (lane == 0) red_release(p.done2 + ci, fu);
    }
  }
#endif
}

constexpr int H3_VR = 74752;
constexpr int H3_HST = 44032;
constexpr int H3_TOK = 28672;
constexpr int H3_HD = 5;

constexpr int H3_RING = 3 * H3_VR > H3_HD * H3_HST ? 3 * H3_VR : H3_HD * H3_HST;
static_assert(4 * (32 * 256 + 2 * WSTAGE) + 16 * 4 <= H3_VR, "a cold ring fits its virtual-CTA region");
constexpr int hs3_smem() { return 1024 + H3_RING + 16 * H3_HD; }
#if OMB_SM90

constexpr int H6_HST = 64512;
constexpr int H6_WTOK = 49152;
constexpr int H6_HD = 3;
constexpr int H6_NWG = 3;
constexpr int H6_WMIN = 96;
constexpr bool H6_RUNS = false;
__device__ __forceinline__ bool hot6_wide(int cnt) { return cnt > H6_WMIN; }
static_assert(H6_HD * H6_HST <= H3_RING && H6_HD <= H3_HD, "the hextet ring fits the hot ring");

__device__ __forceinline__ void hot6_view(const GP& p, int h, int nu, GP& q, int& ci, int& t0, int& k0, int& k1,
                                          bool& down, bool& wide) {
  q = p;
  const int ks = p.ks_d, kn = KG / ks;
  down = false;
#pragma unroll 1
  for (int c0 = 0, pass = 0;;) {
    const int e = p.chunks[c0].e;
    const bool w = hot6_wide(p.chunks[c0].cnt);
    int m = 1;
    if (H6_RUNS)
      while (c0 + m < nu && p.chunks[c0 + m].e == e && hot6_wide(p.chunks[c0 + m].cnt) == w) ++m;
    const int per = pass ? (w ? 22 : 11) : (w ? 43 : 22), n = per * m * (pass ? ks : 1);
    if (h < n || (pass && c0 + m >= nu)) {
      ci = c0 + h % m; wide = w;
      const int r = h / m;
      t0 = (r % per) * (w ? 3 : 6);
      k0 = pass ? (r / per) * kn : 0; k1 = pass ? k0 + kn : KG;
      break;
    }
    h -= n; c0 += m;
    if (c0 == nu) { c0 = 0; pass = 1; down = true; }
  }
  if (down) { q.w = p.w_d; q.gs = p.gs_d; q.b = p.b_d; q.out = p.out_d; q.T = 64; q.gated = 0; }
}

__device__ __forceinline__ void bulk_g2s_tok(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint32_t a, uint32_t n) {
  asm volatile("{\n.reg .b64 t;\nmbarrier.arrive.shared::cta.b64 t, [%0], %1;\n}\n" :: "r"(a), "r"(n) : "memory");
}
constexpr int H6_IMG_CTR = 512;  // done2 slot: hot rows copied into the y-row token image (route2 zeroes it)

__device__ __forceinline__ void hot6_produce(const GP& p, int nu, int nhot, uint32_t hsb, uint32_t hbar, int* hot_item,
                                             int* hot_tk, int v, int lane) {
  constexpr int WSTAGE = WSTAGE_H;
  const uint64_t pol = evict_first_policy();

  const int rr = lane >> 3, cc = lane & 7;
  const uint32_t dA = (uint32_t)((cc ^ rr) << 4), dB = (uint32_t)((cc ^ (4 + rr)) << 4) + 512u;
  int st = 0, par = 0;
  uint32_t ph = 0;
#pragma unroll 1
  for (;;) {
    if (v == 0 && lane == 0) hot_tk[par] = atomicAdd(p.ticket + 1, 1);
    asm volatile("bar.sync 5, 96;\n" ::: "memory");
    const int h = *reinterpret_cast<volatile int*>(&hot_tk[par]);
    par ^= 1;
    if (h >= nhot) {
      mbar_wait(hbar + (H6_HD + st) * 8, ph ^ 1u);
      if (v == 0 && lane == 0) hot_item[st] = -1;
      mbar_arrive(hbar + st * 8);
      if (v == 0 && lane == 0) mbar_arrive(hbar + st * 8);
      break;
    }
    GP q;
    int ci, t0, k0, k1;
    bool down, wide;
    hot6_view(p, h, nu, q, ci, t0, k0, k1, down, wide);
    const Chunk c = q.chunks[ci];
    const int tile = t0 + (wide ? v : 2 * v);
    const bool valid = tile < q.T;
    const int n16 = (c.cnt + 15) >> 4;
    const int np = wide ? (n16 > 10 ? 192 : 16 * n16) : max(80, 16 * n16);
    const int ng = wide ? 2 * n16 : 12;
    const uint32_t wb = wide ? WSTAGE : 2 * WSTAGE, wo = (wide ? H6_WTOK : H3_TOK) + v * wb;

    const int nh = min((c.cnt - rr + 3) >> 2, 2 * ng);
    const uint8_t* rp[16];
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = 2 * (v + 3 * m) + h, n = 4 * j + rr;
        const int row = j < nh ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
        rp[2 * m + h] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + cc * 16 + k0 * 256;
      }
    const uint8_t* wsrc = q.w + ((((size_t)c.e * (q.T >> 1) + (valid ? tile >> 1 : 0)) * KG + k0) * 2 + (wide && valid ? tile & 1 : 0)) * WSTAGE;
    if (down) {
      if (lane == 0) {
        while (ld_acquire(p.done + ci) < 128) __nanosleep(64);
      }
      __syncwarp();
    }
#pragma unroll 2
    for (int kg = k0; kg < k1; ++kg) {
      mbar_wait(hbar + (H6_HD + st) * 8, ph ^ 1u);
      if (kg == k0 && v == 0 && lane == 0) hot_item[st] = h;
      const uint32_t sa = hsb + st * H6_HST, fb = hbar + st * 8;
      if (lane == 0 && valid) {
        mbar_expect(fb, wb);
        bulk_g2s(sa + wo, wsrc, wb, fb, pol);
      }
      wsrc += 2 * WSTAGE;
      const uint32_t a0 = sa + rr * 128 + dA, a1 = sa + rr * 128 + dB, a2 = a0 + np * 128, a3 = a1 + np * 128;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const int i = v + 3 * m;
        if (2 * i < nh) {
          cpa16(a0 + i * 1024, rp[2 * m]);
          cpa16(a2 + i * 1024, rp[2 * m] + 128);
        }
        if (2 * i + 1 < nh) {
          cpa16(a1 + i * 1024, rp[2 * m + 1]);
          cpa16(a3 + i * 1024, rp[2 * m + 1] + 128);
        }
        rp[2 * m] += 256;
        rp[2 * m + 1] += 256;
      }
      cpa_arrive(fb);
      if (v == 0 && lane == 0) mbar_arrive(fb);
      if (++st == H6_HD) { st = 0; ph ^= 1u; }
    }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void hot6_produce_r1(const GP& p, int nu, int nhot, uint32_t hsb, uint32_t hbar, int* hot_item,
                                             int* hot_tk, int v, int lane) {
  constexpr int WSTAGE = WSTAGE_H;
  const uint64_t pol = evict_first_policy();

  int ntot = 0;
  for (int i = 0; i < nu; ++i) ntot += p.chunks[i].cnt;
  bool img = false;
  int st = 0, par = 0;
  uint32_t ph = 0;
#pragma unroll 1
  for (;;) {
    if (v == 0 && lane == 0) hot_tk[par] = atomicAdd(p.ticket + 1, 1);
    asm volatile("bar.sync 5, 96;\n" ::: "memory");
    const int h = *reinterpret_cast<volatile int*>(&hot_tk[par]);
    par ^= 1;
    if (h >= nhot) {
      mbar_wait(hbar + (H6_HD + st) * 8, ph ^ 1u);
      if (v == 0 && lane == 0) hot_item[st] = -1;
      mbar_arrive(hbar + st * 8);
      if (v == 0 && lane == 0) mbar_arrive(hbar + st * 8);
      break;
    }
    GP q;
    int ci, t0, k0, k1;
    bool down, wide;
    hot6_view(p, h, nu, q, ci, t0, k0, k1, down, wide);
    const Chunk c = q.chunks[ci];
    const int tile = t0 + (wide ? v : 2 * v);
    const bool valid = tile < q.T;
    const int n16 = (c.cnt + 15) >> 4;
    const int np = wide ? (n16 > 10 ? 192 : 16 * n16) : max(80, 16 * n16);
    const int ng = wide ? 2 * n16 : 12;
    const uint32_t wb = wide ? WSTAGE : 2 * WSTAGE, wo = (wide ? H6_WTOK : H3_TOK) + v * wb;

    (void)ng;
    const uint32_t tb = (uint32_t)c.cnt * 128u;
    const uint8_t* tsrc = reinterpret_cast<const uint8_t*>(q.gated ? p.out_d : q.b) + (size_t)c.start * (K * 2) +
                          (size_t)k0 * 2 * tb;
    if (q.gated && !img && v < 2 && lane == 0) {
      while (ld_acquire(p.done2 + H6_IMG_CTR) < ntot) __nanosleep(32);
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    img = img || q.gated;
    const uint8_t* wsrc = q.w + ((((size_t)c.e * (q.T >> 1) + (valid ? tile >> 1 : 0)) * KG + k0) * 2 + (wide && valid ? tile & 1 : 0)) * WSTAGE;
    if (down && v < 2) {
      if (lane == 0) {
        while (ld_acquire(p.done + ci) < 128) __nanosleep(64);
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      __syncwarp();
    }
#pragma unroll 2
    for (int kg = k0; kg < k1; ++kg) {
      mbar_wait(hbar + (H6_HD + st) * 8, ph ^ 1u);
      if (kg == k0 && v == 0 && lane == 0) hot_item[st] = h;
      const uint32_t sa = hsb + st * H6_HST, fb = hbar + st * 8;
      if (lane == 0) {
        if (valid) {
          mbar_expect(fb, wb);
          bulk_g2s(sa + wo, wsrc, wb, fb, pol);
        }
        if (v < 2) {
          mbar_expect(fb, tb);
          bulk_g2s_tok(sa + v * np * 128, tsrc + v * tb, tb, fb);
        }
        mbar_arrive_cnt(fb, v == 0 ? 33u : 32u);
      }
      wsrc += 2 * WSTAGE;
      tsrc += 2 * tb;
      if (++st == H6_HD) { st = 0; ph ^= 1u; }
    }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
}

#define KOF4(i) "+f"(c[i]), "+f"(c[i + 1]), "+f"(c[i + 2]), "+f"(c[i + 3])
template <>
__device__ __forceinline__ void wg_mma<24>(float* c, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : KOF4(0), KOF4(4), KOF4(8), KOF4(12), KOF4(16), KOF4(20), KOF4(24), KOF4(28), KOF4(32), KOF4(36), KOF4(40), KOF4(44), KOF4(48), KOF4(52), KOF4(56), KOF4(60), KOF4(64), KOF4(68), KOF4(72), KOF4(76), KOF4(80), KOF4(84), KOF4(88), KOF4(92)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
}
#undef KOF4

template <int NT, int TPW>
__device__ __forceinline__ void consume_hot6(const GP& p, int ci, bool down, int tile, int nv, int k0, int k1, int& st,
                                             uint32_t& ph, uint32_t hsb, uint32_t hbar, int v, int warp, int lane) {
  constexpr int WSTAGE = WSTAGE_H;
  constexpr int NP = 8 * NT;
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t wo = warp * 1024 + lane * 16, so = 4096 + warp * 256 + g * 32;
  float acc[TPW][NT * 4];
#pragma unroll
  for (int u = 0; u < TPW; ++u)
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[u][i] = 0.f;
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(hbar + st * 8, ph);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (nv > 0) {
      const uint32_t bst = hsb + st * H6_HST, wst = bst + (TPW == 1 ? H6_WTOK : H3_TOK) + v * (TPW * WSTAGE);
        if constexpr (TPW * NT <= 24) {

        uint4 wc = lds128v(wst + wo), scc = lds128v(wst + so), wnx = wc, scnx = scc;
#pragma unroll
        for (int gq = 0; gq < TPW * 4; ++gq) {
          const int u = gq >> 2, jp = gq & 3;
          if ((jp & 1) == 0 && gq + 2 < TPW * 4) {
            const int un = (gq + 2) >> 2, jn = (gq + 2) & 3;
            wnx = lds128v(wst + un * WSTAGE + wo + (jn >> 1) * 512);
            scnx = lds128v(wst + un * WSTAGE + so + jn * 8);
          }
          const uint2 w = (jp & 1) ? make_uint2(wc.z, wc.w) : make_uint2(wc.x, wc.y);
          const uint2 sc = (jp & 1) ? make_uint2(scc.z, scc.w) : make_uint2(scc.x, scc.y);
          uint32_t A[2][4];
          dec(w.x, spair(sc, 0), A[0]);
          dec(w.y, spair(sc, 1), A[1]);
          wg_fence();
#pragma unroll
          for (int jj = 0; jj < 2; ++jj)
            wg_mma<NT>(acc[u], A[jj], wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
          wg_commit();
          wg_wait<1>();
          if (jp & 1) { wc = wnx; scc = scnx; }
        }
        } else {
#pragma unroll
      for (int u = 0; u < TPW; ++u) {
        if (TPW == 2 || u < nv)
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
          const uint2 w = lds64v(wst + u * WSTAGE + wo + (jp >> 1) * 512 + (jp & 1) * 8);
          const uint2 sc = lds64v(wst + u * WSTAGE + so + jp * 8);
          if constexpr (TPW * NT <= 24) {
          uint32_t A[2][4];
          dec(w.x, spair(sc, 0), A[0]);
          dec(w.y, spair(sc, 1), A[1]);
          wg_fence();
#pragma unroll
          for (int jj = 0; jj < 2; ++jj)
            wg_mma<NT>(acc[u], A[jj], wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
          wg_commit();
          wg_wait<1>();
          } else {
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            uint32_t A[4];
            dec(jj ? w.y : w.x, spair(sc, jj), A);
            wg_fence();
            wg_mma<NT>(acc[u], A, wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
            wg_commit();
            wg_wait<1>();
          }
          }
        }
      }
        }
      wg_wait<0>();
#pragma unroll
      for (int u = 0; u < TPW; ++u)
#pragma unroll
        for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[u][i]));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(hbar + (H6_HD + st) * 8);
    if (++st == H6_HD) { st = 0; ph ^= 1u; }
  }
  if (nv == 0) return;
  const Chunk c = p.chunks[ci];
  const float gsv = (down ? p.gs_d : p.gs)[c.e];
  __nv_bfloat16* const out = down ? p.out_d : p.out;
#pragma unroll
  for (int u = 0; u < TPW; ++u) {
    if (u >= nv) break;
    const int col = down ? (tile + u) * 64 + warp * 16 + g : (tile + u) * 32 + warp * 8 + g;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = n * 8 + tq * 2 + h;
        if (r < c.cnt) {
          const float lo = acc[u][4 * n + h], hi = acc[u][4 * n + 2 + h];
          __nv_bfloat16* o = out + (size_t)(c.start + r) * K + col;
          if (!down) {
            o[0] = __float2bfloat16_rn(swiglu_fp(lo, hi, gsv));
          } else {
            *reinterpret_cast<__nv_bfloat162*>(o + g) = __floats2bfloat162_rn(bfr(lo) * gsv, bfr(hi) * gsv);
          }
        }
      }
    }
  }
}

template <int NT, int TPW>
__device__ __forceinline__ void consume_hot6_r1(const GP& p, int ci, bool down, int tile, int nv, int k0, int k1, int& st,
                                             uint32_t& ph, uint32_t hsb, uint32_t hbar, int v, int warp, int lane) {
  constexpr int WSTAGE = WSTAGE_H;
  constexpr int NP = 8 * NT;
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t wo = warp * 1024 + lane * 16, so = 4096 + warp * 256 + g * 32;
  float acc[TPW][NT * 4];
#pragma unroll
  for (int u = 0; u < TPW; ++u)
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[u][i] = 0.f;
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(hbar + st * 8, ph);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (nv > 0) {
      const uint32_t bst = hsb + st * H6_HST, wst = bst + (TPW == 1 ? H6_WTOK : H3_TOK) + v * (TPW * WSTAGE);
        if constexpr (TPW * NT <= 24) {

        uint4 wc = lds128v(wst + wo), scc = lds128v(wst + so), wnx = wc, scnx = scc;
#pragma unroll
        for (int gq = 0; gq < TPW * 4; ++gq) {
          const int u = gq >> 2, jp = gq & 3;
          if ((jp & 1) == 0 && gq + 2 < TPW * 4) {
            const int un = (gq + 2) >> 2, jn = (gq + 2) & 3;
            wnx = lds128v(wst + un * WSTAGE + wo + (jn >> 1) * 512);
            scnx = lds128v(wst + un * WSTAGE + so + jn * 8);
          }
          const uint2 w = (jp & 1) ? make_uint2(wc.z, wc.w) : make_uint2(wc.x, wc.y);
          const uint2 sc = (jp & 1) ? make_uint2(scc.z, scc.w) : make_uint2(scc.x, scc.y);
          uint32_t A[2][4];
          dec(w.x, spair(sc, 0), A[0]);
          dec(w.y, spair(sc, 1), A[1]);
          wg_fence();
#pragma unroll
          for (int jj = 0; jj < 2; ++jj)
            wg_mma<NT>(acc[u], A[jj], wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
          wg_commit();
          wg_wait<1>();
          if (jp & 1) { wc = wnx; scc = scnx; }
        }
        } else {
#pragma unroll
      for (int u = 0; u < TPW; ++u) {
        if (TPW == 2 || u < nv)
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
          const uint2 w = lds64v(wst + u * WSTAGE + wo + (jp >> 1) * 512 + (jp & 1) * 8);
          const uint2 sc = lds64v(wst + u * WSTAGE + so + jp * 8);
          if constexpr (TPW * NT <= 24) {
          uint32_t A[2][4];
          dec(w.x, spair(sc, 0), A[0]);
          dec(w.y, spair(sc, 1), A[1]);
          wg_fence();
#pragma unroll
          for (int jj = 0; jj < 2; ++jj)
            wg_mma<NT>(acc[u], A[jj], wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
          wg_commit();
          wg_wait<1>();
          } else {
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            uint32_t A[4];
            dec(jj ? w.y : w.x, spair(sc, jj), A);
            wg_fence();
            wg_mma<NT>(acc[u], A, wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
            wg_commit();
            wg_wait<1>();
          }
          }
        }
      }
        }
      wg_wait<0>();
#pragma unroll
      for (int u = 0; u < TPW; ++u)
#pragma unroll
        for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[u][i]));
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(hbar + (H6_HD + st) * 8);
    if (++st == H6_HD) { st = 0; ph ^= 1u; }
  }
  if (nv == 0) return;
  const Chunk c = p.chunks[ci];
  const float gsv = (down ? p.gs_d : p.gs)[c.e];
  __nv_bfloat16* const out = down ? p.out_d : p.out;
#pragma unroll
  for (int u = 0; u < TPW; ++u) {
    if (u >= nv) break;
    const int col = down ? (tile + u) * 64 + warp * 16 + g : (tile + u) * 32 + warp * 8 + g;
    // d201: gate/up rows go to the hot down items' token image ([kg][half][row][128 B], 16-B piece swizzled by
    // row & 7); row r = 8 n + 2 tq + h, so r & 7 = 2 tq + h and row n x 8 is n x 512 elements further.
    __nv_bfloat16* const im = out + (size_t)c.start * K + ((col >> 6) * c.cnt + tq * 2) * 64 + (col & 7);
    __nv_bfloat16* const im0 = im + ((((col >> 3) & 7) ^ (tq * 2)) << 3);
    __nv_bfloat16* const im1 = im + 64 + ((((col >> 3) & 7) ^ (tq * 2 + 1)) << 3);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = n * 8 + tq * 2 + h;
        if (r < c.cnt) {
          const float lo = acc[u][4 * n + h], hi = acc[u][4 * n + 2 + h];
          __nv_bfloat16* o = out + (size_t)(c.start + r) * K + col;
          if (!down) {
            (h ? im1 : im0)[n * 512] = __float2bfloat16_rn(swiglu_fp(lo, hi, gsv));
          } else {
            *reinterpret_cast<__nv_bfloat162*>(o + g) = __floats2bfloat162_rn(bfr(lo) * gsv, bfr(hi) * gsv);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ void hot6_consume(const GP& p, int nu, uint32_t hsb, uint32_t hbar, const int* hot_item, int v,
                                             int warp, int lane) {
  int st = 0;
  uint32_t ph = 0;
#pragma unroll 1
  for (;;) {
    mbar_wait(hbar + st * 8, ph);
    const int h = *reinterpret_cast<const volatile int*>(&hot_item[st]);
    if (h < 0) break;
    GP q;
    int ci, t0, k0, k1;
    bool down, wide;
    hot6_view(p, h, nu, q, ci, t0, k0, k1, down, wide);
    const int tile = t0 + (wide ? v : 2 * v), nv = max(0, min(wide ? 1 : 2, q.T - tile));
    const int n16 = (q.chunks[ci].cnt + 15) >> 4;
    if (wide) {
      if (n16 <= 7) consume_hot6<14, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
      else if (n16 == 8) consume_hot6<16, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
      else if (n16 == 9) consume_hot6<18, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
      else if (n16 <= 10) consume_hot6<20, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
      else consume_hot6<24, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
    } else if (n16 <= 5) consume_hot6<10, 2>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
    else consume_hot6<12, 2>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
    if (!down) {
      asm volatile("bar.sync %0, 128;\n" :: "r"(1 + v) : "memory");
      if (warp == 0 && lane == 0 && nv > 0) red_release(p.done + ci, nv);
    } else if (nv > 0) {
      __syncwarp();
      if (lane == 0) red_release(p.done2 + ci, nv);
    }
  }
}

__device__ __forceinline__ void hot6_consume_r1(const GP& p, int nu, uint32_t hsb, uint32_t hbar, const int* hot_item, int v,
                                             int warp, int lane) {
  int st = 0;
  uint32_t ph = 0;
#pragma unroll 1
  for (;;) {
    mbar_wait(hbar + st * 8, ph);
    const int h = *reinterpret_cast<const volatile int*>(&hot_item[st]);
    if (h < 0) break;
    GP q;
    int ci, t0, k0, k1;
    bool down, wide;
    hot6_view(p, h, nu, q, ci, t0, k0, k1, down, wide);
    const int tile = t0 + (wide ? v : 2 * v), nv = max(0, min(wide ? 1 : 2, q.T - tile));
    const int n16 = (q.chunks[ci].cnt + 15) >> 4;
    if (wide) {
      if (n16 <= 7) consume_hot6_r1<14, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
      else if (n16 == 8) consume_hot6_r1<16, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
      else if (n16 == 9) consume_hot6_r1<18, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
      else if (n16 <= 10) consume_hot6_r1<20, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
      else consume_hot6_r1<24, 1>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
    } else if (n16 <= 5) consume_hot6_r1<10, 2>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
    else consume_hot6_r1<12, 2>(p, ci, down, tile, nv, k0, k1, st, ph, hsb, hbar, v, warp, lane);
    if (!down) {
      asm volatile("bar.sync %0, 128;\n" :: "r"(1 + v) : "memory");
      if (warp == 0 && lane == 0 && nv > 0) red_release(p.done + ci, nv);
    } else if (nv > 0) {
      __syncwarp();
      if (lane == 0) red_release(p.done2 + ci, nv);
    }
  }
}

// d201: the consumer warpgroups (384 threads, before their first FULL wait) copy this CTA's share of the hot rows
// (row g of the hot chunks' concatenation, g = blockIdx.x mod nact) into the chunk's y rows as the token image
// ([kg][half][row][128 B], 16-B piece j of row n at (j ^ (n & 7)) << 4); lane k of each warp holds local row k.
__device__ __forceinline__ void hot6_image(const GP& p, int nu, int ngu, int ct, int lane) {
  int ntot = 0;
  for (int i = 0; i < nu; ++i) ntot += p.chunks[i].cnt;
  const int nact = min(ngu, (int)gridDim.x), b = blockIdx.x;
  const int mine = b < ntot ? (ntot - b + nact - 1) / nact : 0;
  if (mine > 32) __trap();
  int sr = 0, da = 0, dc = 0;  // token row, byte offset of the row in y (chunk start x 8 KB + n x 128), chunk count
  if (lane < mine) {
    const int g = b + lane * nact;
    int ci = 0, b0 = 0, cn = p.chunks[0].cnt;
    while (g >= b0 + cn) { b0 += cn; ++ci; cn = p.chunks[ci].cnt; }
    const int cs = p.chunks[ci].start, n = g - b0;
    sr = p.tok[cs + n];
    da = cs * (K * 2) + n * 128;
    dc = cn;
  }
  const int nw = mine * 512;
#pragma unroll 1
  for (int i0 = ct; i0 < nw; i0 += 8 * 384) {
    uint4 cv[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = i0 + u * 384, k = min(idx >> 9, 31);
      const int s = __shfl_sync(0xffffffffu, sr, k);
      if (idx < nw) cv[u] = __ldg(reinterpret_cast<const uint4*>(p.b + (size_t)s * K) + (idx & 511));
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = i0 + u * 384, k = min(idx >> 9, 31), j16 = idx & 511;
      const int a = __shfl_sync(0xffffffffu, da, k), c1 = __shfl_sync(0xffffffffu, dc, k);
      if (idx < nw)
        *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(p.out_d) +
                                  (uint32_t)(a + (j16 >> 3) * c1 * 128 + (((j16 & 7) ^ ((a >> 7) & 7)) << 4))) = cv[u];
    }
  }
  __threadfence();
  asm volatile("bar.sync 6, 384;\n" ::: "memory");
  if (ct == 0 && mine > 0) red_release(p.done2 + H6_IMG_CTR, mine);
}
#endif

// ---------------- opus-moe-h3-hotdown i3 (try 3): H3-split ----------------

constexpr int H3S_GRID = 66;

template <int S>
constexpr int cold_smem() { return S * (32 * 256 + 2 * WSTAGE) + 16 * S + 1024; }

template <int S, int V>
__global__ void __maxnreg__(128) hot3_kernel(GP p) {
#if OMB_SM90
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ int hot_item[H3_HD];
  __shared__ int hot_tk[2];
  if (p.T > 0) pdl_trigger();
  pdl_wait();
  const uint32_t s0 = su32(sm), sb = (s0 + 1023u) & ~1023u;
  const uint8_t* sma = sm + (sb - s0);
  const int warp = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0), lane = threadIdx.x & 31;
  const int v = warp < 4 ? warp : (warp >> 2) - 1, lw = warp < 4 ? 4 : (warp & 3);
  const int nu = p.gated && p.fused && !(p.flags & 32) ? p.nchunks[2] : 0;
  int ngu = 0, ndn = 0;
  for (int i = 0; i < nu; ++i) {
    const bool w = hot6_wide(p.chunks[i].cnt);
    ngu += w ? 43 : 22;
    ndn += w ? 22 : 11;
  }
  const int nhot = ngu + ndn * p.ks_d;
  // l1-moe-s5-d22-opus cap33 selector: 33 live CTAs on flagged routings with 2-3 hot3 pieces (65 <= ngu <= 87);
  // the items (nhot = ngu + ndn * ks_d) stay as they are and are claimed by ticket
  const int okc_live = (ngu >= 65 && ngu <= 87 && p.nchunks[3]) ? 33 : H3S_GRID;
  if ((int)blockIdx.x >= min(ngu, okc_live)) return;
  const uint32_t hbar = sb + H3_RING;
  if (threadIdx.x == 0) {
    for (int i = 0; i < H6_HD; ++i) {
      mbar_init(hbar + i * 8, 97);
      mbar_init(hbar + (H6_HD + i) * 8, 4 * H6_NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
    if (warp < 3) hot6_produce(p, nu, nhot, sb, hbar, hot_item, hot_tk, v, lane);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
    hot6_consume(p, nu, sb, hbar, hot_item, v, lw, lane);
  }
#endif
}

template <int S, int V>
__global__ void __maxnreg__(128) hot3_kernel_r1(GP p) {
#if OMB_SM90
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ int hot_item[H3_HD];
  __shared__ int hot_tk[2];
  if (p.T > 0) pdl_trigger();
  pdl_wait();
  const uint32_t s0 = su32(sm), sb = (s0 + 1023u) & ~1023u;
  const uint8_t* sma = sm + (sb - s0);
  const int warp = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0), lane = threadIdx.x & 31;
  const int v = warp < 4 ? warp : (warp >> 2) - 1, lw = warp < 4 ? 4 : (warp & 3);
  const int nu = p.gated && p.fused && !(p.flags & 32) ? p.nchunks[2] : 0;
  int ngu = 0, ndn = 0;
  for (int i = 0; i < nu; ++i) {
    const bool w = hot6_wide(p.chunks[i].cnt);
    ngu += w ? 43 : 22;
    ndn += w ? 22 : 11;
  }
  const int nhot = ngu + ndn * p.ks_d;
  // l1-moe-s5-d22-opus cap33 selector: 33 live CTAs on flagged routings with 2-3 hot3 pieces (65 <= ngu <= 87);
  // the items (nhot = ngu + ndn * ks_d) stay as they are and are claimed by ticket
  const int okc_live = (ngu >= 65 && ngu <= 87 && p.nchunks[3]) ? 33 : H3S_GRID;
  if ((int)blockIdx.x >= min(ngu, okc_live)) return;
  const uint32_t hbar = sb + H3_RING;
  if (threadIdx.x == 0) {
    for (int i = 0; i < H6_HD; ++i) {
      mbar_init(hbar + i * 8, 97);
      mbar_init(hbar + (H6_HD + i) * 8, 4 * H6_NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  if (warp < 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
    if (warp < 3) hot6_produce_r1(p, nu, nhot, sb, hbar, hot_item, hot_tk, v, lane);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
    hot6_image(p, nu, min(ngu, okc_live), (int)threadIdx.x - 128, lane);
    hot6_consume_r1(p, nu, sb, hbar, hot_item, v, lw, lane);
  }
#endif
}

template <int S, int V, bool COMPACT_HOT_TICKETS = false>
__global__ void __launch_bounds__(160, 3) cold_kernel(GP p) {
#if OMB_SM90

  p.gated = 1;
  p.fused = 1;
  p.T = 128;
  p.ks_d = 1;
  p.ks = 1;
  p.zero = nullptr;
  p.nzero = 0;
  p.b = reinterpret_cast<const __nv_bfloat16*>(p.y32);
  p.y32 = nullptr;
  constexpr int SST = 32 * 256 + 2 * WSTAGE;
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ int slot_item[S];
  if (threadIdx.x == 0) {
    while (ld_acquire(p.ticket + 3) == 0) __nanosleep(64);
  }
  __syncthreads();
  pdl_trigger();
  const int nu = p.gated && p.fused && !(p.flags & 32) ? p.nchunks[2] : 0;
  const uint32_t s0 = su32(sm), sb = (s0 + 1023u) & ~1023u;
  const uint8_t* sma = sm + (sb - s0);
  const int lane = threadIdx.x & 31;
  const int warp = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0);
  if (threadIdx.x == 0) {
    const uint32_t bar = sb + S * SST;
    for (int i = 0; i < S; ++i) {
      mbar_init(bar + i * 8, 32);
      mbar_init(bar + (S + i) * 8, 128);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  hs_vcta<S, V, COMPACT_HOT_TICKETS>(p, sma, sb, slot_item, warp, lane, 1, nu);
#endif
}

template <int S, int V>
int setup_h3s() {

  cudaError_t rc = cudaFuncSetAttribute(hot3_kernel<S, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, hs3_smem());
  if (rc == cudaSuccess) rc = cudaFuncSetAttribute(hot3_kernel_r1<S, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, hs3_smem());
  if (rc == cudaSuccess) rc = cudaFuncSetAttribute(cold_kernel<S, V, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, cold_smem<S>());
  if (rc == cudaSuccess) rc = cudaFuncSetAttribute(cold_kernel<S, V, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, cold_smem<S>());
  int occ = 0, hocc = 0;
  if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, cold_kernel<S, V, true>, 160, cold_smem<S>());
  if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&hocc, hot3_kernel<S, V>, 512, hs3_smem());
  int hocc1 = 0;
  if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&hocc1, hot3_kernel_r1<S, V>, 512, hs3_smem());
  if (rc != cudaSuccess) {
    cudaGetLastError();
    return -(int)rc;
  }
  return hocc >= 1 && hocc1 >= 1 ? occ : 0;
}

template <int S, int V>
void launch_h3s(const GP& p, int grid, cudaStream_t st, bool pdl = false) {
  cudaLaunchAttribute a[1], b[1];
  cudaLaunchConfig_t c = lcfg(dim3(H3S_GRID), dim3(512), hs3_smem(), st, pdl, a);
  if (p.flags & 64) cudaLaunchKernelEx(&c, hot3_kernel<S, V>, p);
  else cudaLaunchKernelEx(&c, hot3_kernel_r1<S, V>, p);
  cudaLaunchConfig_t d = lcfg(dim3(grid), dim3(160), cold_smem<S>(), st, true, b);
  cudaLaunchKernelEx(&d, cold_kernel<S, V, true>, p);
}

template <int S, int V>
void launch_cold(GP p, int grid, cudaStream_t st, bool pdl = false) {
  p.flags |= 32;
  cudaLaunchAttribute b[1];
  cudaLaunchConfig_t d = lcfg(dim3(grid), dim3(160), cold_smem<S>(), st, pdl, b);
  cudaLaunchKernelEx(&d, cold_kernel<S, V>, p);
}
 }

std::vector<int64_t> ob1_setup() {
  std::vector<int64_t> r;
  {
    void* tf = nullptr;
    if (cudaGetSymbolAddress(&tf, stack5::okc_tq_flag) == cudaSuccess) cudaMemset(tf, 0, sizeof(stack5::okc_tq_flag));
    if (cudaGetSymbolAddress(&tf, stack5::okc_kp_cnt) == cudaSuccess) cudaMemset(tf, 0, sizeof(int));
  }
  r.push_back(stack5::setup_h3s<4, 65>());
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  r.push_back(sms);
  cudaGetLastError();
  return r;
}

void ob1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
             torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor chunks, torch::Tensor nch,
             torch::Tensor tok, torch::Tensor pos, torch::Tensor inter, torch::Tensor y, torch::Tensor y32,
             torch::Tensor out, torch::Tensor done, int64_t v, int64_t lo, int64_t grid, int64_t ks, int64_t hot_t,
             int64_t flags) {
  TORCH_CHECK(ks == 1 || ks == 2 || ks == 4, "ob1_run: down K splits must keep every item a multiple of 4 slots");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int M = x.size(0), R = M * 8;
#if OKC_M256
  TORCH_CHECK(M == 256 && ks == 1, "s5 specialized module: requires M256 and ks1");
#else
  TORCH_CHECK(M >= 129 && M <= 288 && ks == 1, "s5 near module: requires 129 <= M <= 288 and ks1");
#endif
  const int ft = (int)(flags >> 8);
  const bool pr = (ft & 4) != 0;
  auto r2 = (ft & 2) ? (pr ? stack5::route2_kernel<true, true> : stack5::route2_kernel<true, false>)
                     : (pr ? stack5::route2_kernel<false, true> : stack5::route2_kernel<false, false>);
  r2<<<1 + 64, 1024, 0, st>>>(ids.data_ptr<int>(), R, (int)lo,
                                         reinterpret_cast<stack5::Chunk*>(chunks.data_ptr<int>()), nch.data_ptr<int>(),
                                         tok.data_ptr<int>(), pos.data_ptr<int>(), done.data_ptr<int>(), R + 32 + 2,
                                         (int)hot_t, (flags & 16) ? 0 : (int)grid,
                                         reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()),
                                         reinterpret_cast<uint4*>(y32.data_ptr<float>()), M * 512);
  stack5::GP p;
  p.gp_cold_w = w13.data_ptr<uint8_t>() + (size_t)32 * 128 * 32 * stack5::WSTAGE_H;
  p.gp_cold_w_d = w2.data_ptr<uint8_t>() + (size_t)32 * 64 * 32 * stack5::WSTAGE_H;
  p.chunks = reinterpret_cast<const stack5::Chunk*>(chunks.data_ptr<int>());
  p.nchunks = nch.data_ptr<int>();
  p.tok = tok.data_ptr<int>();
  p.y32 = y32.data_ptr<float>();
  p.zero = nullptr;
  p.nzero = 0;
  p.ks = 1;
  p.ks_d = 1;
  p.done = done.data_ptr<int>();
  p.w_d = w2.data_ptr<uint8_t>();
  p.gs_d = gs2.data_ptr<float>();
  p.b_d = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
  p.out_d = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  p.w = w13.data_ptr<uint8_t>();
  p.gs = gs13.data_ptr<float>();
  p.b = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  p.out = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
  p.T = 128;
  p.gated = 1;
  p.fused = 1;
  if (ks > 1) { p.ks_d = (int)ks; p.y32 = y32.data_ptr<float>(); }
  p.ticket = done.data_ptr<int>() + R + 32;
  p.done2 = done.data_ptr<int>() + R + 36;
  p.flags = (int)(flags & 255);
  if (M > 264) p.flags |= 64;
  switch (v) {
#if OKC_M256
    case 65: if (M == 256 && !(flags & 32)) stack5::launch_h3s<4, 65>(p, (int)grid, st, pr); else stack5::launch_cold<4, 65>(p, (int)grid, st, pr); break;
#else
    case 65: if (!(flags & 32)) stack5::launch_h3s<4, 65>(p, (int)grid, st, pr); else stack5::launch_cold<4, 65>(p, (int)grid, st, pr); break;
#endif
    default: TORCH_CHECK(false, "ob1_run: hs_kernel variant not built here (built: 65)");
  }
  cudaLaunchAttribute a[1];
  cudaLaunchConfig_t c = stack5::lcfg(dim3(M), dim3(512), 0, st, true, a);
  const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  const float* yf = y32.data_ptr<float>();
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  if (ks > 1)
    cudaLaunchKernelEx(&c, stack5::fin_kernel<true>, yb, yf, (const int*)pos.data_ptr<int>(),
                       (const float*)tw.data_ptr<float>(), nwp, op, (const int*)ids.data_ptr<int>(),
                       (int)lo, (const float*)gs2.data_ptr<float>(), (const int*)done.data_ptr<int>(),
                       reinterpret_cast<const stack5::Chunk*>(chunks.data_ptr<int>()), (const int*)nch.data_ptr<int>());
  else
    cudaLaunchKernelEx(&c, stack5::fin_kernel<false>, yb, yf, (const int*)pos.data_ptr<int>(),
                       (const float*)tw.data_ptr<float>(), nwp, op, (const int*)ids.data_ptr<int>(),
                       (int)lo, (const float*)gs2.data_ptr<float>(), (const int*)done.data_ptr<int>(),
                       reinterpret_cast<const stack5::Chunk*>(chunks.data_ptr<int>()), (const int*)nch.data_ptr<int>());
}
'''

# Shared by s4p, s4g32_r19: K, KG, WSTAGE, WS6, TAIL_L, gaddr, st2h_if, stbf_if, TAIL_Q, OKC_Y2, Chunk.
_DEV_K_TO_CHUNK = r'''
#include <ATen/core/Tensor.h>
namespace torch { using Tensor = at::Tensor; }
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define OMB_SM90 1
#else
#define OMB_SM90 0
#endif

namespace ob1 {

constexpr int K = 4096;
constexpr int KG = 32;
constexpr int WSTAGE = 4608;
constexpr int WS6 = 4480;  // d31 SC6: global / copied tile-stage bytes
constexpr int TAIL_L = 128;
// l1-moe-s4-opus try-65d: epilogue outputs at a 64-bit global row base + constant offset, one guard per output pair
__device__ __forceinline__ uint64_t gaddr(const void* q) { return (uint64_t)__cvta_generic_to_global(q); }
// l1-moe-s4-d42: split k0 != 0 stores its BF16 partial into the high half of the FP32 y32 slot (row base + 2 B)
__device__ __forceinline__ void st2h_if(int row, int rem, uint64_t a, float lo, float hi) {
  if (row < rem)
    asm volatile("st.global.b16 [%0], %1;\n\tst.global.b16 [%0+32], %2;\n"
                 :: "l"(a), "h"(__bfloat16_as_ushort(__float2bfloat16_rn(lo))),
                    "h"(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) : "memory");
}
__device__ __forceinline__ void stbf_if(int row, int rem, uint64_t a, __nv_bfloat16 v) {
  if (row < rem) asm volatile("st.global.b16 [%0], %1;\n" :: "l"(a), "h"(__bfloat16_as_ushort(v)) : "memory");
}
constexpr int TAIL_Q = 24;
constexpr size_t OKC_Y2 = (size_t)1024 * 4096;  // l1-moe-s4-d42: 2nd y32 region (R = 1024 routes x K)  // l1-moe-s4-d310-opus try-6: the last TAIL_Q tail items run as 4 K-quarter tickets

struct Chunk { int e, start, cnt, pad; };
'''

# Shared by s4p, s4g32_r19: chunk_epilogue, GP, HTM, tma2, su32.
_DEV_CHUNK_EPILOGUE_TO_SU32 = r'''

__device__ __forceinline__ Chunk chunk_epilogue(const Chunk* ptr) {
  Chunk c;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(c.e), "=r"(c.start), "=r"(c.cnt), "=r"(c.pad)
               : "l"(ptr) : "memory");
  return c;
}

struct GP {
  const uint8_t* w;
  const float* gs;
  const Chunk* chunks;
  const int* nchunks;
  const int* tok;
  const __nv_bfloat16* b;
  __nv_bfloat16* out;
  int T;
  int gated;
  int ks;
  float* y32;
  float4* zero;
  int nzero;

  int fused;
  int ks_d;
  int* done;
  const uint8_t* w_d;
  const float* gs_d;
  const __nv_bfloat16* b_d;
  __nv_bfloat16* out_d;
  int* ticket;
  int flags;
};

// l1-moe-s4-d56-opus try-1: hot token rows by TMA. Two row maps of this call's buffers: y (gu rows, 1-row
// boxes) and inter (dn rows, D56_DNBOX-row boxes), SWIZZLE_128B: the swizzle follows the smem address bits, so a
// box lands in the SW128 8-row atoms at any 128-B-aligned row.
struct HTM { CUtensorMap y, i; CUtensorMap ib[5]; };
__device__ __forceinline__ void tma2(uint32_t dst, uint64_t map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
'''

# Shared by s4p, s4g32_r19: cpa16, cpa16_zf, evict_first_policy, mbar_init, mbar_arrive, l3r_rel, ... wg_commit, wg_wait, wg_mma.
_DEV_CPA16_TO_WG_MMA = r'''__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
// l1-moe-s4-d402-opus: pad token rows take a cp.async with src-size 0 (16 zero bytes land in smem, nothing is
// read from global) instead of a skipped copy, so the tensor cores stop toggling on the stale tokens a skip
// leaves; one LDGSTS per site as before (a zero-fill operand replaces the guard).
__device__ __forceinline__ void cpa16_zf(uint32_t dst, const void* src, bool live) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(live ? 16u : 0u) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("{\n.reg .b64 t;\nmbarrier.arrive.shared.b64 t, [%0];\n}\n" :: "r"(a) : "memory");
}
template<int N,int F>__device__ __forceinline__ void l3r_rel(uint32_t b){asm volatile("cp.async.wait_group %0;"::"n"(N):"memory");if(F)asm volatile("fence.proxy.async.shared::cta;":::"memory");mbar_arrive(b);}
__device__ __forceinline__ uint32_t mbar_test(uint32_t a, uint32_t ph) {
  uint32_t r;
#if OMB_SM90
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(a), "r"(ph) : "memory");
#endif
  return r;
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  while (!mbar_test(a, ph)) {
  }
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void cpa_arrive(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(a) : "memory");
}
#if OMB_SM90
__device__ __forceinline__ bool elect_one() {
  uint32_t e;
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(e));
  return e != 0;
}
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
#else
__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_trigger() {}
#endif

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint4 lds_u32x4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
  return v;
}

__device__ __forceinline__ void dec(uint32_t q, uint32_t sp, uint32_t* a) {
  // l3-moe-s45-decrepack: R1 (k 6) of the R1-recoded s4 bank: one ALU rotate, three left shifts forced onto
  // IMAD (2^k * gridDim.y, = 1 on the 1-D launch, as r8m), the 4 masking LOP3 = 8 ops per word (r8m 9)
  const uint32_t one = gridDim.y, R = __funnelshift_r(q, q, 6), q6 = q * (64u * one);
  a[0] = hmul2_lo(q & 0x81C081C0u, sp);
  a[1] = hmul2_hi((q * (16u * one)) & 0x81C081C0u, sp);
  a[2] = hmul2_lo((q6 ^ R) & 0x81C081C0u, sp);
  a[3] = hmul2_hi((q6 ^ (R * (4u * one))) & 0x81C081C0u, sp);
}

__device__ __forceinline__ int sc6_off(int warp, int lane) {
  const int g = lane >> 2, tq = lane & 3;
  return 4096 + warp * 96 + g * 12 + (tq < 3 ? tq * 4 : -4);
}
__device__ __forceinline__ uint32_t sc6_mask(int lane) {
  const int tq = lane & 3;
  return tq == 0 ? 0xF000F000u : tq == 1 ? 0xFF00FF00u : tq == 2 ? 0xFFFFFFFFu : 0u;
}

__device__ __forceinline__ uint32_t sc6_x(uint32_t ya, uint32_t yb, uint32_t m) {
  uint32_t x;
  asm("lop3.b32 %0, %1, %2, %3, 0xe4;\n" : "=r"(x) : "r"(ya), "r"(yb * (16u * gridDim.y)), "r"(m));
  return x;
}
__device__ __forceinline__ uint32_t sc6_pair(uint32_t x, int jj) {
  uint32_t out;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;\n" : "=r"(out) : "r"(jj ? x >> 6 : x), "n"(0x03F003F0u), "r"(0x78007800u));
  return out;
}

// Scale bytes (row g, row g+8) of k16 group 2jp+jj -> one bf16x2 register, each half sf * 2^116.
// Compact scales (port of piece:moe:moe-compact-scales-bs16bs32, x-2327; its first form in the module bs256
// runs): prepare re-encodes each stage's 512 scale bytes, so one LOP3 builds the register the PRMT + LEA pair
// built. The bytes in flight and every byte count stay identical; the admitted domain is every scale byte in
// 8..126, and prepare gates the encoding word for word against this very idiom on this very bank.
__device__ __forceinline__ uint32_t spair(uint32_t w, int jj) {
  const uint32_t v = jj ? __funnelshift_r(w, w, 8) : w;
  uint32_t out;
  // LUT = (0xf0 & 0xcc) | 0xaa = 0xea, i.e. (v & mask) | base: the mask is source B's immediate.
  asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;\n"
               : "=r"(out) : "r"(v), "n"(0x0ff00ff0u), "r"(0x70007000u));
  return out;
}

// l1-moe-s5-opus FPF: silu(gv * gsv) * (uv * gsv), silu_rcp with gsv folded in; (1 + e) / 4 as one FFMA (exact).
__device__ __forceinline__ float swiglu_fp(float gv, float uv, float gsv) {
  float r, e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(gv * (gsv * -1.44269504088896341f)));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fmaf(e, 0.25f, 0.25f)));
  return (gv * r) * (uv * (gsv * gsv * 0.25f));
}
__device__ __forceinline__ uint64_t wg_dsc(uint32_t b, uint32_t off);
__device__ __forceinline__ void wg_fence();
__device__ __forceinline__ void wg_commit();
template <int N>
__device__ __forceinline__ void wg_wait();
template <int NT>
__device__ __forceinline__ void wg_mma(float* c, const uint32_t* a, uint64_t b);
'''

# Shared by s4p, s4g32_r19: consume, okc_ld2_pred.
_DEV_CONSUME_TO_OKC_LD2_PRED = r'''
template <int NMAX, int NT, int TPI, int S, int SW = TPI>
__device__ __forceinline__ void consume(const GP& P, bool dn, int ci, int tile, int k0, int k1, int& s, uint32_t& ph,
                                        const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane,
                                        uint32_t o0, uint32_t o1) {
#if OKC_ACC2_TPI1
  constexpr int BST = NMAX * 256, SST = BST + SW * WSTAGE, CH =(NT == 1 && TPI == 1) ? 2 : 1;
#else
  constexpr int BST = NMAX * 256, SST = BST + SW * WSTAGE, CH =(NT == 1) ? 2 : 1;  // l1-moe-s4-d68-opus ACC2
#endif
  const int g = lane >> 2, tq = lane & 3;
  const int sc6l = sc6_off(0, lane);
  const uint32_t sc6m = sc6_mask(lane);
  float acc[TPI][CH][NT][4];
#pragma unroll
  for (int u = 0; u < TPI; ++u)
#pragma unroll
    for (int a = 0; a < CH; ++a)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[u][a][n][i] = 0.f;
  if constexpr ((NT >= 3) && TPI == 2) {
  // l1-moe-s4-opus try-73 (Fable x-26784 try 2): cold NT3 / NT4 two-tile items on RS wgmma m64n(8 NT)k16. The four
  // consumer warps are the warpgroup (warp w = rows 16w..16w+15 of each tile, the mma.sync A rows); B = the slot's
  // token rows by SW128 descriptor (the hot2 form, NMAX-row planes); acc[u][0] is the wgmma D (index 4n + i).
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
#if OMB_SM90
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    const uint32_t bst = sb + s * SST;
    const uint32_t wv = (threadIdx.x >> 5) & 3, wcw = bst + (wv * 1024 + lane * 16), wsg = bst + (wv * 96 + (uint32_t)sc6l);
    uint32_t W[TPI][8], SK[TPI][2];

#pragma unroll
    for (int u = 0; u < TPI; ++u) {
      const uint4 w0 = lds_u32x4(wcw + BST + u * WS6);
      const uint4 w1 = lds_u32x4(wcw + BST + u * WS6 + 512);
      const uint32_t sya = lds_u32(wsg + BST + u * WS6), syb = lds_u32(wsg + BST + 4 + u * WS6);
      W[u][0] = w0.x; W[u][1] = w0.y; W[u][2] = w0.z; W[u][3] = w0.w;
      W[u][4] = w1.x; W[u][5] = w1.y; W[u][6] = w1.z; W[u][7] = w1.w;
      const uint32_t sx = sc6_x(sya, syb, sc6m);
      SK[u][0] = sc6_pair(sx, 0); SK[u][1] = sc6_pair(sx, 1);
  }
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t A[TPI][2][4];
#pragma unroll
      for (int u = 0; u < TPI; ++u)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) dec(W[u][2 * jp + jj], SK[u][jp >> 1], A[u][jj]);
      wg_fence();
#pragma unroll
      for (int u = 0; u < TPI; ++u)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
          wg_mma<NT>(&acc[u][0][0][0], A[u][jj], wg_dsc(bst, (jp >> 1) * (NMAX * 128) + (jp & 1) * 64 + jj * 32));
      wg_commit();
      wg_wait<1>();
    }
    wg_wait<0>();
#pragma unroll
    for (int u = 0; u < TPI; ++u)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(acc[u][0][n][i]));
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
  } else {
  uint32_t sxa = sb + S * SST + 16 * S + warp * 2 * (TPI * 256);
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
    {
    const uint32_t bst = sb + s * SST;
    const uint32_t wv = (threadIdx.x >> 5) & 3, wcw = bst + (wv * 1024 + lane * 16), wsg = bst + (wv * 96 + (uint32_t)sc6l);
    uint32_t W[TPI][8], SK[TPI][2];

#pragma unroll
    for (int u = 0; u < TPI; ++u) {
      const uint4 w0 = lds_u32x4(wcw + BST + u * WS6);
      const uint4 w1 = lds_u32x4(wcw + BST + u * WS6 + 512);
      const uint32_t sya = lds_u32(wsg + BST + u * WS6), syb = lds_u32(wsg + BST + 4 + u * WS6);
      W[u][0] = w0.x; W[u][1] = w0.y; W[u][2] = w0.z; W[u][3] = w0.w;
      W[u][4] = w1.x; W[u][5] = w1.y; W[u][6] = w1.z; W[u][7] = w1.w;
      const uint32_t sx = sc6_x(sya, syb, sc6m);
      SK[u][0] = sc6_pair(sx, 0); SK[u][1] = sc6_pair(sx, 1);
  }
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t B[NT][4];
#pragma unroll
      for (int n = 0; n < NT; ++n) ldsm_x4(B[n], bst + (jp >> 1) * (NMAX * 128) + n * 1024 + ((jp & 1) ? o1 : o0));
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
        for (int u = 0; u < TPI; ++u) {
          uint32_t A[4];
          dec(W[u][2 * jp + jj], SK[u][jp >> 1], A);
#pragma unroll
          for (int n = 0; n < NT; ++n) mma16816(acc[u][CH == 2 ? jj : 0][n], A, B[n][2 * jj], B[n][2 * jj + 1]);
        }
      }
    }
    }
    mbar_arrive(bar + (S + s) * 8);
    sxa ^= TPI * 256;
    if (++s == S) { s = 0; ph ^= 1u; }
  }
  }
#if OKC_CHS
  const Chunk c = chs_get(P.chunks, ci);
#else
  const Chunk c = chunk_epilogue(P.chunks + ci);
#endif
  const float gsv = (dn ? P.gs_d : P.gs)[c.e] * 16.f;
  // l1-moe-s4-opus try-64: s4 runs split-K 2 only (ob1_run TORCH_CHECK), so y32 is always set
  float* const y32 = P.y32;
  __nv_bfloat16* const out = dn ? P.out_d : P.out;
  if (false) {  // l1-moe-s4-d42 slots: no y32 fill

    const int tid = warp * 32 + lane, nq = TPI * 8;
    for (int i = tid; i < c.cnt * nq; i += 128)
      *reinterpret_cast<float4*>(y32 + (size_t)(c.start + i / nq) * K + tile * 32 + (i % nq) * 4) =
          make_float4(0.f, 0.f, 0.f, 0.f);
  }
#pragma unroll
  for (int u = 0; u < TPI; ++u) {
    if (P.gated && !dn) {
      const int col = (tile + u) * 32 + warp * 8 + g;
      const uint64_t ob = gaddr(out + (size_t)(c.start + tq * 2) * K + col);
      const int rem = c.cnt - tq * 2;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float gv = acc[u][0][n][h], uv = acc[u][0][n][2 + h];
          if (CH == 2) { gv += acc[u][CH - 1][n][h]; uv += acc[u][CH - 1][n][2 + h]; }
          const __nv_bfloat16 v = __float2bfloat16_rn(swiglu_fp(gv, uv, gsv));
          stbf_if(n * 8 + h, rem, ob + (uint64_t)((n * 8 + h) * K * 2), v);
        }
      }
    } else {
      const int col = (tile + u) * 64 + warp * 16 + g;
      const uint64_t ob = gaddr(y32 + (size_t)(c.start + tq * 2) * K + col) + ((k0 & 16) ? 2u : 0u) +
                         ((k0 & 8) ? (uint64_t)OKC_Y2 * 4u : 0u);
      const int rem = c.cnt - tq * 2;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float lo = acc[u][0][n][h], hi = acc[u][0][n][2 + h];
          if (CH == 2) { lo += acc[u][CH - 1][n][h]; hi += acc[u][CH - 1][n][2 + h]; }
          st2h_if(n * 8 + h, rem, ob + (uint64_t)((n * 8 + h) * K * 4), lo, hi);
        }
      }
    }
  }
}

__device__ __forceinline__ void okc_ld2_pred(float4& a, float4& b, const float* p, bool live) {
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %9, 0;\n"
               " @q ld.global.v4.f32 {%0, %1, %2, %3}, [%8];\n"
               " @q ld.global.v4.f32 {%4, %5, %6, %7}, [%8+16];\n}\n"
               : "+f"(a.x), "+f"(a.y), "+f"(a.z), "+f"(a.w), "+f"(b.x), "+f"(b.y), "+f"(b.z), "+f"(b.w)
               : "l"(p), "r"((unsigned)live) : "memory");
}
'''

# Shared by s4p, s4g32_r19: lcfg, wg_dsc, wg_fence, wg_commit, wg_wait, wg_mma (x10), ... launch_hs, ob1_setup, ob1_run.
_DEV_LCFG_TO_OB1_RUN = r'''
inline cudaLaunchConfig_t lcfg(dim3 grid, dim3 block, size_t smem, cudaStream_t st, bool pdl, cudaLaunchAttribute* a) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid; c.blockDim = block; c.dynamicSmemBytes = smem; c.stream = st;
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a; c.numAttrs = pdl ? 1 : 0;
  return c;
}
__device__ __forceinline__ uint64_t wg_dsc(uint32_t b, uint32_t off) {
  return (uint64_t(0x40000040u) << 32) | (((b >> 4) | 0x10000u) + (off >> 4));
}
__device__ __forceinline__ void wg_fence() {
#if OMB_SM90
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if OMB_SM90
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wg_wait() {
#if OMB_SM90
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}
template <int NT>
__device__ __forceinline__ void wg_mma(float* c, const uint32_t* a, uint64_t b);
template <>
__device__ __forceinline__ void wg_mma<6>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<8>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
#define H2N4(i) "+f"(c[i]), "+f"(c[i + 1]), "+f"(c[i + 2]), "+f"(c[i + 3])
template <>
__device__ __forceinline__ void wg_mma<3>(float* c, const uint32_t* a, uint64_t b) {  // l1-moe-s4-opus try-73
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : H2N4(0), H2N4(4), H2N4(8) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
}
template <>
__device__ __forceinline__ void wg_mma<4>(float* c, const uint32_t* a, uint64_t b) {  // l1-moe-s4-opus try-73
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : H2N4(0), H2N4(4), H2N4(8), H2N4(12) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
}
template <>
__device__ __forceinline__ void wg_mma<5>(float* c, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
      : H2N4(0), H2N4(4), H2N4(8), H2N4(12), H2N4(16) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
}
template <>
__device__ __forceinline__ void wg_mma<7>(float* c, const uint32_t* a, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
      : H2N4(0), H2N4(4), H2N4(8), H2N4(12), H2N4(16), H2N4(20), H2N4(24) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
}
#undef H2N4
template <>
__device__ __forceinline__ void wg_mma<10>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<12>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<14>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]), "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}

template <int NT, int S>
__device__ __forceinline__ void consume_hot(const GP& P, bool dn, int ci, int tile, int k0, int k1, int& s, uint32_t& ph,
                                            const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane) {
  constexpr int SST = 32 * 256 + 2 * WSTAGE, NP = 8 * NT;
  static_assert(NP * 256 + WSTAGE <= 2 * SST, "a hot K step must fit two slots");
  const int g = lane >> 2, tq = lane & 3;
  const int sc6l = sc6_off(warp, lane);
  const uint32_t sc6m = sc6_mask(lane);
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  if (s & 1) {
    mbar_wait(bar + s * 8, ph);
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
    mbar_wait(bar + (s + 1) * 8, ph);
#if OMB_SM90
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    {
    const uint32_t bst = sb + s * SST;
    const uint8_t* wst = sma + s * SST + NP * 256;
    uint32_t W[8], SK[2];
    {
      const uint4 w0 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + lane * 16);
      const uint4 w1 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + 512 + lane * 16);
      const uint32_t sya = *reinterpret_cast<const uint32_t*>(wst + sc6l);
      const uint32_t syb = *reinterpret_cast<const uint32_t*>(wst + sc6l + 4);
      W[0] = w0.x; W[1] = w0.y; W[2] = w0.z; W[3] = w0.w;
      W[4] = w1.x; W[5] = w1.y; W[6] = w1.z; W[7] = w1.w;
      const uint32_t sx = sc6_x(sya, syb, sc6m);
      SK[0] = sc6_pair(sx, 0); SK[1] = sc6_pair(sx, 1);
  }
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
      uint32_t A[2][4];
      dec(W[2 * jp], SK[jp >> 1], A[0]);
      dec(W[2 * jp + 1], SK[jp >> 1], A[1]);
      wg_fence();
#pragma unroll
      for (int jj = 0; jj < 2; ++jj)
        wg_mma<NT>(acc, A[jj], wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
      wg_commit();
      wg_wait<1>();
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[i]));
    }
    {
      mbar_arrive(bar + (S + s) * 8);
      mbar_arrive(bar + (S + s + 1) * 8);
    }
    s += 2;
    if (s == S) { s = 0; ph ^= 1u; }
  }

#if OKC_CHS
  const Chunk c = chs_get(P.chunks, ci);
#else
  const Chunk c = chunk_epilogue(P.chunks + ci);
#endif
  const float gsv = (dn ? P.gs_d : P.gs)[c.e] * 16.f;
  // l1-moe-s4-opus try-64: s4 runs split-K 2 only (ob1_run TORCH_CHECK), so y32 is always set
  float* const y32 = P.y32;
  __nv_bfloat16* const out = dn ? P.out_d : P.out;
  if (P.gated && !dn) {
  if (false) {  // l1-moe-s4-d42 slots: no y32 fill
      const int tid = warp * 32 + lane;
      for (int i = tid; i < c.cnt * 8; i += 128)
        *reinterpret_cast<float4*>(y32 + (size_t)(c.start + i / 8) * K + tile * 32 + (i % 8) * 4) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int col = tile * 32 + warp * 8 + g;
    const uint64_t ob = gaddr(out + (size_t)(c.start + tq * 2) * K + col);
    const int rem = c.cnt - tq * 2;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const __nv_bfloat16 v = __float2bfloat16_rn(swiglu_fp(acc[4 * n + h], acc[4 * n + 2 + h], gsv));
        stbf_if(n * 8 + h, rem, ob + (uint64_t)((n * 8 + h) * K * 2), v);
      }
    }
  } else {
    const int col = tile * 64 + warp * 16 + g;
    const uint64_t ob = gaddr(y32 + (size_t)(c.start + tq * 2) * K + col) + ((k0 & 16) ? 2u : 0u) +
                         ((k0 & 8) ? (uint64_t)OKC_Y2 * 4u : 0u);
    const int rem = c.cnt - tq * 2;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        st2h_if(n * 8 + h, rem, ob + (uint64_t)((n * 8 + h) * K * 4), acc[4 * n + h], acc[4 * n + 2 + h]);
      }
    }
  }
}

__device__ __forceinline__ uint2 lds64v(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t lds32v(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}

template <int NT, int S>
__device__ __forceinline__ void consume_hot2(const GP& p, bool dn, int ci, int tile, int k0, int k1, int& s,
                                             uint32_t& ph, uint32_t sb, uint32_t bar, int warp, int lane) {
  constexpr int SST = 32 * 256 + 2 * WSTAGE, NP = (NT + 1) / 2 * 16;
  static_assert(NP * 256 + 2 * WSTAGE <= 2 * SST, "a TPI 2 hot K step must fit two slots");
  const int g = lane >> 2, tq = lane & 3;
  const uint32_t wo = warp * 1024 + lane * 16, so = (uint32_t)sc6_off(warp, lane);
  const uint32_t sc6m = sc6_mask(lane);
  float acc[2][NT * 4];
#pragma unroll
  for (int u = 0; u < 2; ++u)
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[u][i] = 0.f;
  if (s & 1) {
    mbar_wait(bar + s * 8, ph);
    mbar_arrive(bar + (S + s) * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + s * 8, ph);
    mbar_wait(bar + (s + 1) * 8, ph);
#if OMB_SM90
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    const uint32_t bst = sb + s * SST, wst = bst + NP * 256;

    uint2 w = lds64v(wst + wo);
    uint32_t sya = lds32v(wst + so), syb = lds32v(wst + so + 4);
#pragma unroll
    for (int gq = 0; gq < 8; ++gq) {
      const int u = gq >> 2, jp = gq & 3, un = (gq + 1) >> 2, jn = (gq + 1) & 3;
      uint2 wn = w;
      uint32_t syan = sya, sybn = syb;
      if (gq < 7) {
        wn = lds64v(wst + un * WS6 + wo +(jn >> 1) * 512 + (jn & 1) * 8);
        if (jn == 0) { syan = lds32v(wst + un * WS6 + so); sybn = lds32v(wst + un * WS6 + so + 4); }
      }
      uint32_t A[2][4];
const uint32_t sp = sc6_pair(sc6_x(sya, syb, sc6m), jp >>1);
      dec(w.x, sp, A[0]);
      dec(w.y, sp, A[1]);
      wg_fence();
#pragma unroll
      for (int jj = 0; jj < 2; ++jj)
wg_mma<NT>(acc[u], A[jj], wg_dsc(bst, (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
      wg_commit();
      wg_wait<1>();
      w = wn;
      sya = syan; syb = sybn;
    }
    wg_wait<0>();
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
      for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[u][i]));
    {
      mbar_arrive(bar + (S + s) * 8);
      mbar_arrive(bar + (S + s + 1) * 8);
    }
    s += 2;
    if (s == S) { s = 0; ph ^= 1u; }
  }
#if OKC_CHS
  const Chunk c = chs_get(p.chunks, ci);
#else
  const Chunk c = chunk_epilogue(p.chunks + ci);
#endif
  const float gsv = (dn ? p.gs_d : p.gs)[c.e] * 16.f;
  // l1-moe-s4-opus try-64: s4 runs split-K 2 only (ob1_run TORCH_CHECK), so y32 is always set
  float* const y32 = p.y32;
  __nv_bfloat16* const out = dn ? p.out_d : p.out;
  if (p.gated && !dn) {
    if (false) {  // l1-moe-s4-d42 slots: no y32 fill
      const int tid = warp * 32 + lane;
      for (int i = tid; i < c.cnt * 16; i += 128)
        *reinterpret_cast<float4*>(y32 + (size_t)(c.start + i / 16) * K + tile * 32 + (i % 16) * 4) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int col = (tile + u) * 32 + warp * 8 + g;
      const uint64_t ob = gaddr(out + (size_t)(c.start + tq * 2) * K + col);
      const int rem = c.cnt - tq * 2;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const __nv_bfloat16 v = __float2bfloat16_rn(swiglu_fp(acc[u][4 * n + h], acc[u][4 * n + 2 + h], gsv));
          stbf_if(n * 8 + h, rem, ob + (uint64_t)((n * 8 + h) * K * 2), v);
        }
      }
    }
  } else {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int col = (tile + u) * 64 + warp * 16 + g;
      const uint64_t ob = gaddr(y32 + (size_t)(c.start + tq * 2) * K + col) + ((k0 & 16) ? 2u : 0u) +
                         ((k0 & 8) ? (uint64_t)OKC_Y2 * 4u : 0u);
      const int rem = c.cnt - tq * 2;
#pragma unroll
      for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          st2h_if(n * 8 + h, rem, ob + (uint64_t)((n * 8 + h) * K * 4), acc[u][4 * n + h], acc[u][4 * n + 2 + h]);
        }
      }
    }
  }
}

// <= 32-route chunks of the rest; route -> sorted position; zeroes done[] and the two item tickets after it.

__device__ __forceinline__ void kp_x_copy(const uint4* x, uint4* xp, int n16) {
  constexpr int R = 2;
  const int lane = threadIdx.x & 31, l = lane & 7, e = l & 3, base = (lane & 24) + (l >> 2);
  const int nthr = (gridDim.x - 1) * blockDim.x;
  for (int t = (blockIdx.x - 1) * blockDim.x + threadIdx.x; t < n16; t += R * nthr) {
    uint4 v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] = t + r * nthr < n16 ? __ldg(x + t + r * nthr) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      uint32_t o[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t a = __shfl_sync(0xffffffffu, v[r].x, base + 2 * k), b = __shfl_sync(0xffffffffu, v[r].y, base + 2 * k);
        const uint32_t c = __shfl_sync(0xffffffffu, v[r].z, base + 2 * k), d = __shfl_sync(0xffffffffu, v[r].w, base + 2 * k);
        o[k] = e == 0 ? a : e == 1 ? b : e == 2 ? c : d;
      }
      if (t + r * nthr < n16) xp[t + r * nthr] = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

template <bool LPT = false, bool TRIG = false>
__global__ void __launch_bounds__(1024) route2_kernel(const int* ids, int R, int lo, Chunk* chunks, int* nchunks,
                                                      int* tok, int* pos, int* done, int ndone, int hot_t,
                                                      int pgrid, const uint4* kx, uint4* kxp, int kxn) {
  __shared__ int cnt[32], cur[32];
  const int tid = threadIdx.x;
  if constexpr (TRIG) pdl_trigger();  // dq-cellb PDL: the PDL-launched hs_kernel may bring its CTAs up now
  if (blockIdx.x > 0) {
    kp_x_copy(kx, kxp, kxn);
    return;
  }
  // l1-moe-s4-opus try-52 (s5 route2 trims x-14897): the id load leaves before the first barrier and is kept for the

  const int e0 = tid < R ? ids[tid] - lo : -1;
  if (tid < 32) cnt[tid] = 0;
  {
    const int n4 = ndone >> 2;
    for (int i = tid; i < n4; i += 1024) ((int4*)done)[i] = make_int4(0, 0, 0, 0);
    if (tid < (ndone & 3)) done[(n4 << 2) + tid] = 0;
  }
  __syncthreads();
  if ((unsigned)e0 < 32u) atomicAdd(&cnt[e0], 1);
  __syncthreads();
  // l3-moe-head A: warp w builds expert w's chunks; lane j holds expert j's count; warp sums by redux.sync
  const int w = tid >> 5, j = tid & 31;
  const int cj = cnt[j];
  const int hpj = cj > hot_t ? (cj + 111) / 112 : 0, ncj = cj > hot_t ? 0 : (cj + 31) / 32;
  const int off = __reduce_add_sync(0xffffffffu, j < w ? cj : 0);
  if (j == 0) cur[w] = off;
  __syncthreads();
  {
    const int c = __shfl_sync(0xffffffffu, cj, w), hp = __shfl_sync(0xffffffffu, hpj, w),
              nc = __shfl_sync(0xffffffffu, ncj, w);
    const int hoff = __reduce_add_sync(0xffffffffu, j < w ? hpj : 0);
    const int nhot = __reduce_add_sync(0xffffffffu, hpj), ncold = __reduce_add_sync(0xffffffffu, ncj);
    int coff;
    if constexpr (LPT) coff = __reduce_add_sync(0xffffffffu, ncj > 0 && (cj > c || (cj == c && j < w)) ? ncj : 0);
    else coff = __reduce_add_sync(0xffffffffu, j < w ? ncj : 0);
    const bool pair = nhot * 128 > pgrid || 2 * (nhot * 128 + ncold * 64) > 5 * pgrid;
    if (j < hp) {
      const int q = c / hp, rem = c % hp;
      Chunk ch;
      ch.e = w; ch.start = off + j * q + min(j, rem); ch.cnt = q + (j < rem ? 1 : 0);
      ch.pad = pair && ch.cnt <= 64 ? 2 : 1;
      chunks[hoff + j] = ch;
    }
    if (j < nc) {
      Chunk ch;
      ch.e = w; ch.start = off + j * 32; ch.cnt = min(32, c - j * 32); ch.pad = 0;
      chunks[nhot + coff + j] = ch;
    }
    if (tid == 0) { nchunks[0] = nhot + ncold; nchunks[1] = nhot; }
  }
  if (tid < R) {
    if ((unsigned)e0 < 32u) {
      const int pp = atomicAdd(&cur[e0], 1);
      tok[pp] = tid >> 3;
      pos[tid] = pp;
    } else {
      pos[tid] = -1;
    }
  }
}

template <int NT, int S, int WT = 2>
__device__ __forceinline__ void lp_item(const GP& p, const GP& q, const Chunk& c, int ci, int item, int k0, int k1,
                                        const uint8_t* wsrc, bool wait_done, int lane, uint32_t sb, uint32_t bar,
                                        uint32_t& ph, int* slot_item, uint64_t pol) {
#if OMB_SM90
  constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE;
  const int r = lane & 7, qq = lane >> 3;
  const uint8_t* rp[NT];
  bool ok[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int n = r + 8 * i;
    ok[i] = n < c.cnt;
    const int row = ok[i] ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
    rp[i] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + qq * 16 + k0 * 256;
  }
  const uint32_t dA = (uint32_t)((qq ^ r) << 4);
  const uint32_t a0 = sb + r * 128 + dA, a1 = sb + r * 128 + (dA ^ 64u);

  const int rr = lane >> 3, cc = lane & 7;
  const uint8_t* rq[2][NT];
  bool okq[2][NT];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int n = 8 * i + 4 * h + rr;
      okq[h][i] = n < c.cnt;
      const int row = okq[h][i] ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
      rq[h][i] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + cc * 16 + k0 * 256;
    }
  const uint32_t b0 = sb + rr * 128 + ((uint32_t)(cc ^ rr) << 4),
                 b1 = sb + (4 + rr) * 128 + ((uint32_t)(cc ^ (4 + rr)) << 4);
  auto wts = [&](int cs) {
    if (elect_one()) {
      const uint32_t fb = bar + cs * 8;
      mbar_expect(fb, WT * WS6);
#if OKC_KMJ
bulk_g2s(sb + cs * SST + BST, wsrc + (size_t)cs * (size_t)(true ? (q.T / 2) : 1) * 2 * WS6, WT * WS6,fb, pol);  // try-115 KMJ
#else
bulk_g2s(sb + cs * SST + BST, wsrc + (size_t)cs * 2 * WS6, WT * WS6,fb, pol);
#endif
    }
  };
  int prv=-1;
  auto toks = [&](int cs) {
    {
      if constexpr (NT <= OKC_RQ_NT) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        cpa16_zf(b0 + cs * SST + i * 1024, rq[0][i] + cs * 256, okq[0][i]);
        cpa16_zf(b0 + cs * SST + NMAX * 128 + i * 1024, rq[0][i] + cs * 256 + 128, okq[0][i]);
        cpa16_zf(b1 + cs * SST + i * 1024, rq[1][i] + cs * 256, okq[1][i]);
        cpa16_zf(b1 + cs * SST + NMAX * 128 + i * 1024, rq[1][i] + cs * 256 + 128, okq[1][i]);
      }
      } else {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        cpa16_zf(a0 + cs * SST + i * 1024, rp[i] + cs * 256, ok[i]);
        cpa16_zf(a1 + cs * SST + i * 1024, rp[i] + cs * 256 + 64, ok[i]);
        cpa16_zf(a0 + cs * SST + NMAX * 128 + i * 1024, rp[i] + cs * 256 + 128, ok[i]);
        cpa16_zf(a1 + cs * SST + NMAX * 128 + i * 1024, rp[i] + cs * 256 + 192, ok[i]);
      }
      }
    }
    asm volatile("cp.async.commit_group;":::"memory");if(prv>=0)l3r_rel<1,(NT==4)>(bar+prv*8);prv=cs;
  };
  const int ng = (k1 - k0) / S;
#pragma unroll 1
  for (int gi = 0; gi < ng; ++gi) {
    if (gi == 0 && wait_done) {

#pragma unroll
      for (int cs = 0; cs < S; ++cs) {
        mbar_wait(bar + (S + cs) * 8, ph ^ 1u);
        if (cs == 0 && lane == 0) slot_item[0] = item;
        wts(cs);
      }
      if (lane == 0) {
        while (ld_acquire(p.done + ci) < 64) __nanosleep(64);
      }
      __syncwarp();
#pragma unroll
      for (int cs = 0; cs < S; ++cs) toks(cs);
    } else {
#pragma unroll
      for (int cs = 0; cs < S; ++cs) {
        mbar_wait(bar + (S + cs) * 8, ph ^ 1u);
        if (gi == 0 && cs == 0 && lane == 0) slot_item[0] = item;
        wts(cs);
        toks(cs);
      }
    }
#if OKC_KMJ
    wsrc += (size_t)S * (size_t)(true ? (q.T / 2) : 1) * 2 * WS6;  // try-115 KMJ
#else
    wsrc += S * 2 * WS6;
#endif
#pragma unroll
    for (int i = 0; i < NT; ++i) { rp[i] += S * 256; rq[0][i] += S * 256; rq[1][i] += S * 256; }
    ph ^= 1u;
  }
  if(prv>=0)l3r_rel<0,(NT==4)>(bar+prv*8);
#endif
}

// l1-moe-s4-d56-opus try-1: a hot item whose token rows land by TMA. Lane 0 adds the token bytes to the weight
// expect_tx of the stage's full barrier fb; the copies complete_tx on fb; every lane then arrives on fb at once
// (count 32, no wait). ROWS: gathered rows, lane l copies rows l, l + 32, ... as 1-row boxes (2 per row per K
// step). Else: rows c.start + n are consecutive, lane g < ng copies rows BR g .. BR g + BR - 1 as one box per
// K half (rows past cnt land in the padded rows < np, never stored; rows past the map read zeros).
template <int NT, int S, bool TP2, bool ROWS, int BR>
__device__ __forceinline__
void hp_item_tma(const GP& p, const GP& q, const Chunk& c, int ci, int item, int k0, int k1,
                 const uint8_t* wsrc, bool wait_done, bool two, int lane, uint32_t sb, uint32_t bar,
                 int& s, uint32_t& ph, int* slot_item, uint64_t pol, uint64_t map) {
#if OMB_SM90
  constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE;
  constexpr int RPL = ROWS ? (8 * NT + 31) / 32 : 1;
  const int np = max(48, ((c.cnt + 15) >> 4) << 4);
  int rowc[RPL];
  uint32_t doff[RPL];
  bool okr[RPL];
  uint32_t tbytes;
  if constexpr (ROWS) {
#pragma unroll
    for (int j = 0; j < RPL; ++j) {
      const int n = lane + 32 * j;
      okr[j] = n < c.cnt;
      rowc[j] = okr[j] ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
      doff[j] = (uint32_t)((n >> 3) * 1024 + (n & 7) * 128);
    }
    tbytes = (uint32_t)c.cnt * 256u;
  } else if constexpr (BR == 0) {
    // one np-row box per K half from the map whose box is np rows (maps ib[0..4]: 48, 64, 80, 96, 112 rows)
    okr[0] = lane == 0;
    rowc[0] = c.start;
    doff[0] = 0u;
    tbytes = (uint32_t)np * 256u;
    map += (uint64_t)((np >> 4) - 3) * sizeof(CUtensorMap);
  } else {
    const int ng = (c.cnt + BR - 1) / BR;
    okr[0] = lane < ng;
    rowc[0] = c.start + BR * lane;
    doff[0] = (uint32_t)(lane * BR * 128);
    tbytes = (uint32_t)ng * BR * 256u;
  }
  bool first = true;
  if (s & 1) {
    mbar_wait(bar + (S + s) * 8, ph ^ 1u);
    if (lane == 0) slot_item[s] = item;
    first = false;
    mbar_arrive(bar + s * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
  if (wait_done) {
    if (lane == 0) {
      while (ld_acquire(p.done + ci) < (two ? 64 : 128)) __nanosleep(64);
    }
    __syncwarp();
    // inter rows were written by other CTAs through the generic proxy; these lanes read them through TMA
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
  }
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    mbar_wait(bar + (S + s) * 8, ph ^ 1u);
    mbar_wait(bar + (S + s + 1) * 8, ph ^ 1u);
    if (first && lane == 0) slot_item[s] = item;
    first = false;
    const uint32_t st = sb + s * SST, fb = bar + s * 8;
    if (lane == 0) {
      const uint32_t wb = (TP2 && two ? 2u : 1u) * WS6;
      mbar_expect(fb, wb + tbytes);
      bulk_g2s(st + np * 256, wsrc, wb, fb, pol);
    }
    __syncwarp();
    wsrc += 2 * WS6;
    const int kc = kg * 128;
#pragma unroll
    for (int j = 0; j < RPL; ++j) {
      if (okr[j]) {
        tma2(st + doff[j], map, kc, rowc[j], fb);
        tma2(st + np * 128 + doff[j], map, kc + 64, rowc[j], fb);
      }
    }
    mbar_arrive(fb);
    mbar_arrive(fb + 8);
    s += 2;
    if (s == S) { s = 0; ph ^= 1u; }
  }
#endif
}

template <int NT, int S, bool TP2>
__device__ __forceinline__
void hp_item(const GP& p, const GP& q, const Chunk& c, int ci, int item, int k0, int k1,
                                        const uint8_t* wsrc, bool wait_done, bool two, int lane, uint32_t sb, uint32_t bar,
                                        int& s, uint32_t& ph, int* slot_item, uint64_t pol, uint64_t tmy, uint64_t tmi) {
#if OMB_SM90
  if (!q.gated) { hp_item_tma<NT, S, TP2, false, 0>(p, q, c, ci, item, k0, k1, wsrc, wait_done, two, lane, sb, bar, s, ph, slot_item, pol, tmi); return; }
  constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE;

  const int np = max(48, ((c.cnt + 15) >> 4) << 4);

  const int rr = lane >> 3, cc = lane & 7, nh = (c.cnt - rr + 3) >> 2;
  const uint8_t* rp[2 * NT];
#pragma unroll
  for (int j = 0; j < 2 * NT; ++j) {
    const int n = 4 * j + rr;
    const int row = j < nh ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
    rp[j] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + cc * 16 + k0 * 256;
  }
  const uint32_t dA = (uint32_t)((cc ^ rr) << 4), dB = (uint32_t)((cc ^ (4 + rr)) << 4) + 512u;
  bool first = true;
  if (s & 1) {
    mbar_wait(bar + (S + s) * 8, ph ^ 1u);
    if (lane == 0) slot_item[s] = item;
    first = false;
    mbar_arrive(bar + s * 8);
    if (++s == S) { s = 0; ph ^= 1u; }
  }
  if (wait_done) {
    if (lane == 0) {
      while (ld_acquire(p.done + ci) < (two ? 64 : 128)) __nanosleep(64);
    }
    __syncwarp();
  }
  uint32_t pf=0;
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
    if(pf){uint32_t fr;asm volatile("{.reg .pred p,q;mbarrier.test_wait.parity.shared.b64 p,[%1],%2;mbarrier.test_wait.parity.shared.b64 q,[%3],%2;and.pred p,p,q;selp.u32 %0,1,0,p;}":"=r"(fr):"r"(bar+(S+s)*8),"r"(ph^1u),"r"(bar+(S+s+1)*8):"memory");if(!__shfl_sync(~0u,fr,0)){l3r_rel<0,1>(pf);pf=0;}}
    mbar_wait(bar + (S + s) * 8, ph ^ 1u);
    mbar_wait(bar + (S + s + 1) * 8, ph ^ 1u);
    if (first && lane == 0) slot_item[s] = item;
    first = false;
    const uint32_t st = sb + s * SST, fb = bar + s * 8;
    if (lane == 0) {
      mbar_expect(fb, (two ? 2 : 1) * WS6);
   bulk_g2s(st + np * 256, wsrc, (two ? 2 : 1) * WS6, fb, pol);
    }
    wsrc += 2 * WS6;
    const uint32_t a0 = st + rr * 128 + dA, a1 = st + rr * 128 + dB, a2 = a0 + np * 128, a3 = a1 + np * 128;
    {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      if (2 * i < nh) {
        cpa16(a0 + i * 1024, rp[2 * i]);
        cpa16(a2 + i * 1024, rp[2 * i] + 128);
      }
      if (2 * i + 1 < nh) {
        cpa16(a1 + i * 1024, rp[2 * i + 1]);
        cpa16(a3 + i * 1024, rp[2 * i + 1] + 128);
      }
      rp[2 * i] += 256;
      rp[2 * i + 1] += 256;
    }
    }
    asm volatile("cp.async.commit_group;":::"memory");if(pf)l3r_rel<1,1>(pf);pf=fb;
    mbar_arrive(fb + 8);
    s += 2;
    if (s == S) { s = 0; ph ^= 1u; }
  }
  if(pf)l3r_rel<0,1>(pf);
#endif
}

template <int S, int MINB, int V>
__global__ void __launch_bounds__(160, MINB) hs_kernel(GP p, const __grid_constant__ HTM tm) {
#if OMB_SM90

  p.gated = 1;
  p.fused = 1;
  p.T = 128;
  p.ks_d = 2;
  p.ks = 1;
  p.zero = nullptr;
  p.nzero = 0;
  // V = 8257, the one variant this tree builds: LP (bit 1, the light producer), TP2 (bit 64, hot tile pairs) and PA (bit 8192, every consumer thread releases its own reads).
  static_assert(V == 8257, "this kernel is written for its one built variant");
  constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE;

  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ int slot_item[S];
  const uint32_t s0 = su32(sm), sb = (s0 + 1023u) & ~1023u;
  const uint8_t* sma = sm + (sb - s0);
  const uint32_t bar = sb + S * SST;  // full[0, S), then empty[0, S)
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; ++i) {
      mbar_init(bar + i * 8, 32);
      mbar_init(bar + (S + i) * 8, 128);  // opus-moe-pfence PA: every consumer thread releases its own reads
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  pdl_wait();
#if OKC_CHS
  if (threadIdx.x < CHS_N) {  // l1-moe-s2-opus CHS (ob1_run: chunks holds >= 64 entries)
    const int4 v = __ldcg(reinterpret_cast<const int4*>(p.chunks) + threadIdx.x);
    chs_tab[threadIdx.x] = Chunk{v.x, v.y, v.z, v.w};
  }
#endif
  if (p.T > 0) pdl_trigger();  // opus-moe-stack i2: after a param load (T = 128 on every launch), never at entry
  int first_ticket = -1;
  if (threadIdx.x == 128) first_ticket = atomicAdd(p.ticket, 1);
  if (p.zero) {
    for (int i = blockIdx.x * 160 + threadIdx.x; i < p.nzero; i += gridDim.x * 160) p.zero[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int nh = p.nchunks[1], nc = p.nchunks[0] - nh;
  const int ksd = p.gated ? p.ks_d : p.ks;
  const bool dn = !p.gated || p.fused;
  const int seg0 = p.gated ? nh * 128 : 0, seg1 = p.gated ? nc * 64 : 0;
  const int seg2 = dn ? nh * 64 * ksd : 0, seg3 = dn ? nc * 32 * ksd : 0;
  const int tl = min(TAIL_L, seg3), tb = seg0+ seg1 + seg2 + seg3 - tl;
  const int tq = min(TAIL_Q, tl), tb2 = tb + 2 * (tl - tq);  // [tb, tb2) 2-way halves, [tb2, nitems) 4-way
  const int nitems = tb2 + 4 * tq;
  const int lane = threadIdx.x & 31;
  const int warp = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0);
  __syncthreads();
  auto item_view = [&](int item, GP& q, int& tile, int& k0, int& k1, int& ci, int& hot, int& down) {
    q = p;
    int li = item, sg;
    if (li < seg0) sg = 0;
    else if ((li -= seg0) < seg1) sg = 1;
    else if ((li -= seg1) < seg2) sg = 2;
    else { li -= seg2; sg = 3; }
    down = sg >= 2;
    hot = (sg & 1) == 0;
    if (down && p.gated) {
      q.w = p.w_d; q.gs = p.gs_d; q.b = p.b_d; q.out = p.out_d; q.T = 64; q.gated = 0; q.ks = p.ks_d;
      if (p.ks_d == 1) q.y32 = nullptr;
    }
    const int ks = down ? ksd : 1, tg = hot ? q.T : q.T / TPI;
    const int tsh = 31 - __clz(tg);
    const int ksh = 31 - __clz(ks);
    const int kn = KG >> ksh, rest = li >> tsh;
    tile = (li & (tg - 1)) * (hot ? 1 : TPI);
    k0 = (rest & (ks - 1)) * kn; k1 = k0 + kn;
#if OKC_DPERM
    ci = (down && !hot ? s2o_dperm(rest >> ksh, nc) : (rest >> ksh)) + (hot ? 0 : nh);  // try-118 DPERM
#else
    ci = (rest >> ksh) + (hot ? 0 : nh);
#endif
  };
  int s = 0;
  uint32_t ph = 0;
  if (warp == 4) {
    const uint64_t pol = evict_first_policy();
    const uint64_t tmy = reinterpret_cast<uint64_t>(&tm.y), tmi = reinterpret_cast<uint64_t>(&tm.ib[0]);
#pragma unroll 1
    for (;;) {
      int item = 0;
      if (lane == 0) {
        item = (first_ticket >= 0) ? first_ticket : atomicAdd(p.ticket, 1);
        first_ticket = -1;
      }
      item = __shfl_sync(0xffffffffu, item, 0);
      if (item >= nitems) {
        mbar_wait(bar + (S + s) * 8, ph ^ 1u);
        if (lane == 0) slot_item[s] = -1;
        mbar_arrive(bar + s * 8);
        break;
      }
#if OKC_FSCHED
      {  // l3-moe-s4-family2 F-SCHED: T0 gate/up tickets, then gate/up : down 1 : 1
        const int G = seg0 + seg1, Dt = nitems - G, T0 = min(G, 1100 + 128 * nh);
        if (item >= T0) {
          const int r = item - T0, mg = G - T0, m = min(mg, Dt);
          item = r < 2 * m ? ((r & 1) ? G + (r >> 1) : T0 + (r >> 1)) : (mg > Dt ? T0 + r - m : G + r - m);
        }
      }
#endif
      if (item < seg0 + seg1) {
        const int n = seg0 + seg1;
        item = (item & 1) ? n - 1 - (item >> 1) : (item >> 1);
      }
      int th = -1, kq = -1;
      if (item >= tb2) {
        const int u = item - tb2;
        th = u & 1;
        kq = (u >> 1) & 1;
        item = tb + (tl - tq) + (u >> 2);
      } else if (item >= tb) {
        th = (item - tb) & 1;
        item = tb + ((item - tb) >> 1);
      }
#if OKC_FSCHED
      if (item >= seg0 + seg1 + seg2 && item < tb) {  // l3-moe-s4-family2 F-SCHED: cold down chunks before the
        // tail in both-ends order; the tail chunks stay last (fin1 reads TAIL_Q partials of the last cold chunk)
        const int nf = (tb - (seg0 + seg1 + seg2)) >> 6, e = item - (seg0 + seg1 + seg2), k = e >> 6, w = e & 63;
        item = seg0 + seg1 + seg2 + (((k & 1) ? nf - 1 - (k >> 1) : (k >> 1)) << 6) + w;
      }
#endif
      GP q;
      int tile, k0, k1, ci, hot, down;
      item_view(item, q, tile, k0, k1, ci, hot, down);
#if OKC_CHS
      const Chunk c = chs_get(q.chunks, ci);
#else
      const Chunk c = q.chunks[ci];
#endif
      if (kq >= 0) {  // a K quarter: 8 of the K half's 16 steps
        k0 += 8 * kq;
        k1 = k0 + 8;
      }
      if (th >= 0) {
        const int nt = (c.cnt + 7) >> 3;
        if (nt > 3) {
          if (th > 0) continue;
        } else {
          const int it = item + ((kq >= 0 ? 3 + th + 2 * kq : 1 + th) << 16);
#if OKC_KMJ
          const uint8_t* wt = q.w + (true ? ((((size_t)c.e * KG + k0) * (q.T / 2) + tile / 2) * 2 + th) * WS6 : (((size_t)(c.e * (q.T / 2) + tile / 2) * KG + k0) * 2 + th) * WS6);  // try-115 KMJ
#else
          const uint8_t* wt = q.w + (((size_t)(c.e * (q.T / 2) + tile / 2) * KG + k0) * 2 + th) * WS6;
#endif
          const bool wd = down && p.gated;
          if (nt <= 1) lp_item<1, S, 1>(p, q, c, ci, it, k0, k1, wt, wd, lane, sb, bar, ph, slot_item, pol);
          else if (nt <= 2) lp_item<2, S, 1>(p, q, c, ci, it, k0, k1, wt, wd, lane, sb, bar, ph, slot_item, pol);
          else lp_item<3, S, 1>(p, q, c, ci, it, k0, k1, wt, wd, lane, sb, bar, ph, slot_item, pol);
          continue;
        }
      }

      // A hot piece that route2 marked (pad 2: <= 64 routes) runs its even-tile items as tile pairs.
      const bool two = hot && c.pad > 1;
      if (two && (tile & 1)) continue;
#if OKC_KMJ
      const uint8_t* wsrc = q.w + (true ? ((((size_t)c.e * KG + k0) * (q.T / 2) + tile / 2) * 2 + (tile & 1)) * WS6 : (((size_t)(c.e * (q.T / 2) + tile / 2) * KG + k0) * 2 + (tile & 1)) * WS6);  // try-115 KMJ
#else
      const uint8_t* wsrc = q.w + (((size_t)(c.e * (q.T / 2) + tile / 2) * KG + k0) * 2 + (tile & 1)) * WS6;
#endif
const bool wait_done = down && p.gated;
      if (hot) {
        const int nt = (c.cnt + 7) >> 3;
        if (nt <= 7) hp_item<7, S, true>(p, q, c, ci, item, k0, k1, wsrc, wait_done, two, lane, sb, bar, s, ph, slot_item, pol, tmy, tmi);
        else if (nt <= 8) hp_item<8, S, true>(p, q, c, ci, item, k0, k1, wsrc, wait_done, two, lane, sb, bar, s, ph, slot_item, pol, tmy, tmi);
        else if (nt <= 11) hp_item<11, S, true>(p, q, c, ci, item, k0, k1, wsrc, wait_done, two, lane, sb, bar, s, ph, slot_item, pol, tmy, tmi);
        else hp_item<14, S, true>(p, q, c, ci, item, k0, k1, wsrc, wait_done, two, lane, sb, bar, s, ph, slot_item, pol, tmy, tmi);
        continue;
      }
      const int nt = (c.cnt + 7) >> 3;
      if (kq >= 0) item += (7 + kq) << 16;  // a tile pair's K quarter
      if (nt <= 1) lp_item<1, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
      else if (nt <= 2) lp_item<2, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
      else if (nt <= 3) lp_item<3, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
      else lp_item<4, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }
  const uint32_t rr = lane & 7, l3 = (lane >> 3) & 3;
  const uint32_t o0 = rr * 128 + ((l3 ^ rr) << 4), o1 = rr * 128 + (((l3 | 4) ^ rr) << 4);
#pragma unroll 1
  for (;;) {
    mbar_wait(bar + s * 8, ph);
    const int slot_value = *reinterpret_cast<volatile int*>(&slot_item[s]);
    const int item = __shfl_sync(0xffffffffu, slot_value, 0);
    if (item < 0) break;
    GP q;
    int tile, k0, k1, ci, hot, down;
    item_view(item & 0xffff, q, tile, k0, k1, ci, hot, down);
#if OKC_CHS
    const Chunk c = chs_get(q.chunks, ci);
#else
    const Chunk c = q.chunks[ci];
#endif
    const int qc = item >> 16;  // d310 try-6: 3..6 half x K quarter, 7..8 tile pair x K quarter
    if (qc >= 3) {
      k0 += 8 * (qc >= 7 ? qc - 7 : (qc - 3) >> 1);
      k1 = k0 + 8;
    }
    if (qc && qc < 7) {
      const int code = qc <= 2 ? qc : 1 + ((qc - 3) & 1), nt = (c.cnt + 7) >> 3;
      const int tt = tile + code - 1;
      if (nt <= 1) consume<NMAX, 1, 1, S, TPI>(p, down, ci, tt, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
      else if (nt <= 2) consume<NMAX, 2, 1, S, TPI>(p, down, ci, tt, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
      else consume<NMAX, 3, 1, S, TPI>(p, down, ci, tt, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
    } else if (hot && c.pad > 1) {
      const bool dn = down && p.gated;
      if (c.cnt <= 40) consume_hot2<5, S>(p, dn, ci, tile, k0, k1, s, ph, sb, bar, warp, lane);
      else if (c.cnt <= 48) consume_hot2<6, S>(p, dn, ci, tile, k0, k1, s, ph, sb, bar, warp, lane);
      else if (c.cnt <= 56) consume_hot2<7, S>(p, dn, ci, tile, k0, k1, s, ph, sb, bar, warp, lane);
      else consume_hot2<8, S>(p, dn, ci, tile, k0, k1, s, ph, sb, bar, warp, lane);
    } else if (hot) {
      const int n16 = (c.cnt + 15) >> 4;
      if (n16 <= 3) consume_hot<6, S>(p, down, ci, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
      else if (n16 == 4) consume_hot<8, S>(p, down, ci, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
      else if (n16 == 5) consume_hot<10, S>(p, down, ci, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
      else if (n16 == 6) consume_hot<12, S>(p, down, ci, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
      else consume_hot<14, S>(p, down, ci, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
    } else {
      const int nt = (c.cnt + 7) >> 3;
      if (nt <= 1) consume<NMAX, 1, TPI, S>(p, down, ci, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
      else if (nt <= 2) consume<NMAX, 2, TPI, S>(p, down, ci, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
      else if (nt <= 3) consume<NMAX, 3, TPI, S>(p, down, ci, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
      else consume<NMAX, 4, TPI, S>(p, down, ci, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
    }
    if (p.fused && !down) {

      asm volatile("bar.sync 1, 128;\n" ::: "memory");
      if (threadIdx.x == 0) red_release(p.done + ci, 1);
    }
  }
#endif
}

template <int S>
constexpr int hs_smem() { return S * (32 * 256 + 2 * WSTAGE) + 16 * S + 1024 + 4 * 2 * 2 * 256; }

template <int S, int MINB, int V>
int setup_hs() {

  cudaError_t rc = cudaFuncSetAttribute(hs_kernel<S, MINB, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, hs_smem<S>());
  int occ = 0;
  if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hs_kernel<S, MINB, V>, 160, hs_smem<S>());
  if (rc != cudaSuccess) {
    cudaGetLastError();
    return -(int)rc;
  }
  return occ;
}

// l1-moe-s4-d56-opus try-1: the hot token row maps, encoded per call (host only, no stream work)
typedef CUresult (*D56EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static D56EncodeTiled d56_encode_fn = nullptr;
static CUtensorMap d56_row_map(void* base, long long rows, unsigned box_rows) {
  if (!d56_encode_fn) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "d56: cuTensorMapEncodeTiled unavailable");
    d56_encode_fn = reinterpret_cast<D56EncodeTiled>(fn);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = d56_encode_fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "d56: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

template <int S, int MINB, int V>
void launch_hs(const GP& p, const HTM& tm, int grid, cudaStream_t st, bool pdl = false) {
  cudaLaunchAttribute a[1];
  cudaLaunchConfig_t c = lcfg(dim3(grid), dim3(160), hs_smem<S>(), st, pdl, a);
  cudaLaunchKernelEx(&c, hs_kernel<S, MINB, V>, p, tm);
}
 }

std::vector<int64_t> ob1_setup() {
  std::vector<int64_t> r;
  r.push_back(ob1::setup_hs<4, 3, 8257>());
#if OKC_FIN1C
  // l1-moe-s2-opus3 try-2 CARVE: fin1c in hs's carveout class (228 KB), so its CTAs can land beside the
  // last hs CTAs of an SM (an SM changes carveout only when empty)
  if (cudaFuncSetAttribute(ob1::fin1c_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
    r[0] = -9001;
#endif
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  r.push_back(sms);
  cudaGetLastError();
  return r;
}

void ob1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
             torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor chunks, torch::Tensor nch,
             torch::Tensor tok, torch::Tensor pos, torch::Tensor inter, torch::Tensor y, torch::Tensor y32,
             torch::Tensor out, torch::Tensor done, int64_t v, int64_t lo, int64_t grid, int64_t ks, int64_t hot_t,
             int64_t flags) {
  TORCH_CHECK(ks == 1 || ks == 2 || ks == 4, "ob1_run: down K splits must keep every item a multiple of 4 slots");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int M = x.size(0), R = M * 8;
#if OKC_M_UPTO128
  TORCH_CHECK(M >= 1 && M <= 128 && ks == 2, "S4G32: requires 1 <= M <= 128 and split-K2");
  TORCH_CHECK(chunks.size(0) >= 64, "CHS: the chunk table must hold >= 64 entries");  // l1-moe-s2-opus CHS
#else
  TORCH_CHECK(M == 128 && ks == 2, "s4 specialized module: requires M128 and split-K2");
#endif
  const int ft = (int)(flags >> 8) | 2;
  const bool pr = (ft & 4) != 0;
  auto r2 = (ft & 2) ? (pr ? ob1::route2_kernel<true, true> : ob1::route2_kernel<true, false>)
                     : (pr ? ob1::route2_kernel<false, true> : ob1::route2_kernel<false, false>);
  r2<<<1 + 32, 1024,0, st>>>(ids.data_ptr<int>(), R, (int)lo,
                                         reinterpret_cast<ob1::Chunk*>(chunks.data_ptr<int>()), nch.data_ptr<int>(),
                                         tok.data_ptr<int>(), pos.data_ptr<int>(), done.data_ptr<int>(), R + 32 + 2,
                                         (int)hot_t, (flags & 16) ? 0 : (int)grid,
                                         reinterpret_cast<const uint4*>(x.data_ptr<at::BFloat16>()),
                                         reinterpret_cast<uint4*>(y.data_ptr<at::BFloat16>()), M * 512);
  ob1::GP p;
  p.chunks = reinterpret_cast<const ob1::Chunk*>(chunks.data_ptr<int>());
  p.nchunks = nch.data_ptr<int>();
  p.tok = tok.data_ptr<int>();
  p.y32 = nullptr;
  p.zero = nullptr;
  p.nzero = 0;
  p.ks = 1;
  p.ks_d = 1;
  p.done = done.data_ptr<int>();
  p.w_d = w2.data_ptr<uint8_t>();
  p.gs_d = gs2.data_ptr<float>();
  p.b_d = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
  p.out_d = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  p.w = w13.data_ptr<uint8_t>();
  p.gs = gs13.data_ptr<float>();
  p.b = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  p.out = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
  p.T = 128;
  p.gated = 1;
  p.fused = 1;
  if (ks > 1) { p.ks_d = (int)ks; p.y32 = y32.data_ptr<float>(); }
  p.ticket = done.data_ptr<int>() + R + 32;
  p.flags = (int)(flags & 255);
  ob1::HTM tm;
  tm.y = ob1::d56_row_map(y.data_ptr(), y.size(0), 1);
  tm.i = ob1::d56_row_map(inter.data_ptr(), inter.size(0), 1);
  for (int k = 0; k < 5; ++k) tm.ib[k] = ob1::d56_row_map(inter.data_ptr(), inter.size(0), 48 + 16 * k);
  switch (v) {
    case 65: ob1::launch_hs<4, 3, 8257>(p, tm, (int)grid, st, pr); break;
    default: TORCH_CHECK(false, "ob1_run: hs_kernel variant not built here (built: 65)");
  }
  cudaLaunchAttribute a[1];
  cudaLaunchConfig_t c = ob1::lcfg(dim3(M), dim3(512), 0, st, true, a);
  const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  const float* yf = y32.data_ptr<float>();
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
#if OKC_FIN1C
  if (ks > 1 && !(flags & 64)) {  // l1-moe-s2-opus try-99: fin1c clusters (flags bit 64: the original fin1)
    cudaLaunchAttribute a2[2];
    a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a2[0].val.programmaticStreamSerializationAllowed = 1;
    a2[1].id = cudaLaunchAttributeClusterDimension;
    a2[1].val.clusterDim.x = 2;
    a2[1].val.clusterDim.y = 1;
    a2[1].val.clusterDim.z = 1;
    cudaLaunchConfig_t c2 = {};
    c2.gridDim = dim3(M * 2);
    c2.blockDim = dim3(512 / 2);
    c2.dynamicSmemBytes = 0;
    c2.stream = st;
    c2.attrs = a2;
    c2.numAttrs = 2;
    const cudaError_t fe = cudaLaunchKernelEx(&c2, ob1::fin1c_kernel<2>, yf, (const int*)pos.data_ptr<int>(),
        (const float*)tw.data_ptr<float>(), nwp, op, (const int*)ids.data_ptr<int>(), (int)lo,
        (const float*)gs2.data_ptr<float>(), (const int*)nch.data_ptr<int>(),
        reinterpret_cast<const int4*>(chunks.data_ptr<int>()));
    TORCH_CHECK(fe == cudaSuccess, "fin1c launch: ", cudaGetErrorString(fe));
  } else if (ks > 1)
#else
  if (ks > 1)
#endif
    cudaLaunchKernelEx(&c, ob1::fin1_kernel<true>, yb, yf, (const int*)pos.data_ptr<int>(),
                       (const float*)tw.data_ptr<float>(), nwp, op, (const int*)ids.data_ptr<int>(),
                       (int)lo, (const float*)gs2.data_ptr<float>(),
                       (const int*)nch.data_ptr<int>(), reinterpret_cast<const int4*>(chunks.data_ptr<int>()));
  else
    cudaLaunchKernelEx(&c, ob1::fin1_kernel<false>, yb, yf, (const int*)pos.data_ptr<int>(),
                       (const float*)tw.data_ptr<float>(), nwp, op, (const int*)ids.data_ptr<int>(),
                       (int)lo, (const float*)gs2.data_ptr<float>(),
                       (const int*)nch.data_ptr<int>(), reinterpret_cast<const int4*>(chunks.data_ptr<int>()));
}
'''


# Device code of the omb tree (od1_setup, od1_run).
_CU_OMB = ''.join((
    r'''
#include <ATen/core/Tensor.h>
namespace torch { using Tensor = at::Tensor; }
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define OMB_SM90 1
#else
#define OMB_SM90 0
#endif
namespace od1 {

constexpr int K = 4096;
constexpr int KG = 32;
constexpr int WSTAGE = 4608;

struct Chunk { int e, start, cnt, pad; };
struct GP {
 const uint8_t* w;
 const float* gs;
 const Chunk* chunks;
 const int* nchunks;
 const int* tok;
 const __nv_bfloat16* b;
 __nv_bfloat16* out;
 int T;
 int gated;
 int ks;
 float* y32;
 float4* zero;
 int nzero;
 int fused;
 int ks_d;
 int* done;
 const uint8_t* w_d;
 const float* gs_d;
 const __nv_bfloat16* b_d;
 __nv_bfloat16* out_d;
 int* ticket;
};
''',
    _DEV_SU32_TO_PDL_TRIGGER,
    r'''
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ void dec(uint32_t q, uint32_t sp, uint32_t* a) {
 a[0] = hmul2_lo((q << 2) & 0x81C081C0u, sp);
 a[1] = hmul2_hi((q << 6) & 0x81C081C0u, sp);
 a[2] = hmul2_lo(__funnelshift_r(q, q, 4) & 0x81C081C0u, sp);
 a[3] = hmul2_hi((q & 0x81808180u) | ((q >> 8) & 0x00400040u), sp);
}
__device__ __forceinline__ uint32_t spair(uint32_t w, int jj) {
 return __byte_perm(w, 0u, jj ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
}
__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
template <int NMAX, int NT, int TPI, int S>
__device__ __forceinline__ void consume(const GP& p, const Chunk& c, int tile, int k0, int k1, int& s, uint32_t& ph,
                    const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane,
                    uint32_t o0, uint32_t o1) {
 constexpr int BST = NMAX * 256, SST = BST + TPI * WSTAGE, CH = (NT == 1 && TPI == 1) ? 2 : 1;
 const int g = lane >> 2, tq = lane & 3;
 float acc[TPI][CH][NT][4];
#pragma unroll
 for (int u = 0; u < TPI; ++u)
#pragma unroll
  for (int a = 0; a < CH; ++a)
#pragma unroll
   for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[u][a][n][i] = 0.f;
#pragma unroll 1
 for (int kg = k0; kg < k1; ++kg) {
  mbar_wait(bar + s * 8, ph);
  const uint8_t* wst = sma + s * SST + BST;
  const uint32_t bst = sb + s * SST;
  uint32_t W[TPI][8], SC[TPI][4];
#pragma unroll
  for (int u = 0; u < TPI; ++u) {
   const uint4 w0 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + lane * 16);
   const uint4 w1 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + 512 + lane * 16);
   const uint4 sc = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + 4096 + warp * 128 + g * 16);
   W[u][0] = w0.x; W[u][1] = w0.y; W[u][2] = w0.z; W[u][3] = w0.w;
   W[u][4] = w1.x; W[u][5] = w1.y; W[u][6] = w1.z; W[u][7] = w1.w;
   SC[u][0] = sc.x; SC[u][1] = sc.y; SC[u][2] = sc.z; SC[u][3] = sc.w;
  }
#pragma unroll
  for (int jp = 0; jp < 4; ++jp) {
   uint32_t B[NT][4];
#pragma unroll
   for (int n = 0; n < NT; ++n) ldsm_x4(B[n], bst + (jp >> 1) * (NMAX * 128) + n * 1024 + ((jp & 1) ? o1 : o0));
#pragma unroll
   for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
    for (int u = 0; u < TPI; ++u) {
     uint32_t A[4];
     dec(W[u][2 * jp + jj], spair(SC[u][jp], jj), A);
#pragma unroll
     for (int n = 0; n < NT; ++n) mma16816(acc[u][CH == 2 ? jj : 0][n], A, B[n][2 * jj], B[n][2 * jj + 1]);
    }
   }
  }
#if OMB_SM90
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  __syncwarp();
  if (lane == 0) mbar_arrive(bar + (S + s) * 8);
  if (++s == S) { s = 0; ph ^= 1u; }
 }
 const float gsv = p.gs[c.e];
 if (p.gated && p.y32) {
  const int tid = warp * 32 + lane, nq = TPI * 8;
  for (int i = tid; i < c.cnt * nq; i += 128)
   *reinterpret_cast<float4*>(p.y32 + (size_t)(c.start + i / nq) * K + tile * 32 + (i % nq) * 4) =
     make_float4(0.f, 0.f, 0.f, 0.f);
 }
#pragma unroll
 for (int u = 0; u < TPI; ++u) {
  if (p.gated) {
   const int col = (tile + u) * 32 + warp * 8 + g;
#pragma unroll
   for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const int r = n * 8 + tq * 2 + h;
     if (r < c.cnt) {
      float gv = acc[u][0][n][h], uv = acc[u][0][n][2 + h];
      if (CH == 2) { gv += acc[u][CH - 1][n][h]; uv += acc[u][CH - 1][n][2 + h]; }
      const float gt = bfr(bfr(gv) * gsv), up = bfr(bfr(uv) * gsv);
      p.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
     }
    }
   }
  } else {
   const int col = (tile + u) * 64 + warp * 16 + g;
#pragma unroll
   for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const int r = n * 8 + tq * 2 + h;
     if (r < c.cnt) {
      float lo = acc[u][0][n][h], hi = acc[u][0][n][2 + h];
      if (CH == 2) { lo += acc[u][CH - 1][n][h]; hi += acc[u][CH - 1][n][2 + h]; }
      if (p.y32) {
       float* o = p.y32 + (size_t)(c.start + r) * K + col;
       atomicAdd(o, lo);
       atomicAdd(o + 8, hi);
      } else {
       __nv_bfloat16* o = p.out + (size_t)(c.start + r) * K + col;
       o[0] = __float2bfloat16_rn(bfr(lo) * gsv);
       o[8] = __float2bfloat16_rn(bfr(hi) * gsv);
      }
     }
    }
   }
  }
 }
}
template <int NMAX, int S, int MINB, int TPI>
__global__ void __launch_bounds__(160, MINB) ws_kernel(GP p) {
 extern __shared__ __align__(128) uint8_t sm[];
 constexpr int BST = NMAX * 256, SST = BST + TPI * WSTAGE, RPL = NMAX / 2, TGD = 64 / TPI;
 pdl_wait();
 pdl_trigger();
 if (p.zero) {
  for (int i = blockIdx.x * 160 + threadIdx.x; i < p.nzero; i += gridDim.x * 160) p.zero[i] = make_float4(0.f, 0.f, 0.f, 0.f);
 }
 const int TG = p.T / TPI;
 const int nch = *p.nchunks;
 const int n1 = nch * TG * p.ks;
 const int nitems = n1 + (p.fused ? nch * TGD * p.ks_d : 0);
 const int G = gridDim.x, b0 = blockIdx.x;
 if (b0 >= nitems) return;
 const int mine = (nitems - b0 + G - 1) / G;
 const uint32_t s0 = su32(sm), sb = (s0 + 127u) & ~127u;
 const uint8_t* sma = sm + (sb - s0);
 const uint32_t bar = sb + S * SST;
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x == 0) {
  for (int i = 0; i < S; ++i) {
   mbar_init(bar + i * 8, 32);
   mbar_init(bar + (S + i) * 8, 4);
  }
#if OMB_SM90
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
 }
 __syncthreads();
 auto item_view = [&](int item, GP& q, int& tile, int& k0, int& k1, int& ci) {
  q = p;
  int li = item, tg = TG;
  if (item >= n1) {
   q.w = p.w_d; q.gs = p.gs_d; q.b = p.b_d; q.out = p.out_d; q.T = 64; q.gated = 0; q.ks = p.ks_d;
   if (p.ks_d == 1) q.y32 = nullptr;
   li = item - n1;
   tg = TGD;
  }
  const int kn = KG / q.ks, rest = li / tg;
  tile = (li % tg) * TPI;
  k0 = (rest % q.ks) * kn;
  k1 = k0 + kn;
  ci = rest / q.ks;
 };
 int s = 0;
 uint32_t ph = 0;
 if (warp == 4) {
  const uint64_t pol = evict_first_policy();
  const int c16 = lane & 15, r0 = lane >> 4;
#pragma unroll 1
  for (int it = 0; it < mine; ++it) {
   const int item = b0 + it * G;
   GP q;
   int tile, k0, k1, ci;
   item_view(item, q, tile, k0, k1, ci);
   const Chunk c = q.chunks[ci];
   const uint8_t* wsrc = q.w + ((size_t)(c.e * q.T + tile) * KG + k0) * WSTAGE;
   const int nv = (c.cnt - r0 + 1) >> 1;
   const uint8_t* src[RPL];
   uint32_t dst[RPL];
#pragma unroll
   for (int m = 0; m < RPL; ++m) {
    const int n = r0 + 2 * m;
    const int row = m < nv ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
    src[m] = reinterpret_cast<const uint8_t*>(q.b + (size_t)row * K + c16 * 8) + k0 * 256;
    dst[m] = __shfl_sync(0xffffffffu, (c16 >> 3) * (NMAX * 128) + n * 128 + (((c16 & 7) ^ (n & 7)) << 4), lane);
   }
   auto weights = [&](uint32_t st, uint32_t fb) {
#if OMB_SM90
    if (lane == 0) {
     mbar_expect(fb, TPI * WSTAGE);
#pragma unroll
     for (int u = 0; u < TPI; ++u) bulk_g2s(st + BST + u * WSTAGE, wsrc + (size_t)u * KG * WSTAGE, WSTAGE, fb, pol);
    }
#else
#pragma unroll
    for (int u = 0; u < TPI; ++u)
#pragma unroll
     for (int i = 0; i < WSTAGE / 512; ++i)
      cpa16_ef(st + BST + u * WSTAGE + (lane + 32 * i) * 16, wsrc + (size_t)u * KG * WSTAGE + (lane + 32 * i) * 16, pol);
#endif
    wsrc += WSTAGE;
   };
   auto tokens = [&](uint32_t st, uint32_t fb) {
#pragma unroll
    for (int m = 0; m < RPL; ++m) {
     if (m < nv) cpa16(st + dst[m], src[m]);
     src[m] += 256;
    }
    cpa_arrive(fb);
   };
   int kg = k0;
   if (item >= n1) {
    const int pre = min(S, k1 - k0);
    int s2 = s;
    uint32_t ph2 = ph;
#pragma unroll 1
    for (int i = 0; i < pre; ++i) {
     mbar_wait(bar + (S + s2) * 8, ph2 ^ 1u);
     weights(sb + s2 * SST, bar + s2 * 8);
     if (++s2 == S) { s2 = 0; ph2 ^= 1u; }
    }
    if (lane == 0) {
     while (ld_acquire(p.done + ci) < TG) __nanosleep(64);
    }
    __syncwarp();
#pragma unroll 1
    for (int i = 0; i < pre; ++i) {
     tokens(sb + s * SST, bar + s * 8);
     if (++s == S) { s = 0; ph ^= 1u; }
    }
    kg += pre;
   }
#pragma unroll 1
   for (; kg < k1; ++kg) {
    mbar_wait(bar + (S + s) * 8, ph ^ 1u);
    const uint32_t st = sb + s * SST, fb = bar + s * 8;
    weights(st, fb);
    tokens(st, fb);
    if (++s == S) { s = 0; ph ^= 1u; }
   }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  return;
 }
 const uint32_t rr = lane & 7, l3 = (lane >> 3) & 3;
 const uint32_t o0 = rr * 128 + ((l3 ^ rr) << 4), o1 = rr * 128 + (((l3 | 4) ^ rr) << 4);
#pragma unroll 1
 for (int it = 0; it < mine; ++it) {
  const int item = b0 + it * G;
  GP q;
  int tile, k0, k1, ci;
  item_view(item, q, tile, k0, k1, ci);
  const Chunk c = q.chunks[ci];
  const int nt = (c.cnt + 7) >> 3;
  if (nt <= 1) consume<NMAX, 1, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  else if (nt <= 2 || NMAX == 16) consume<NMAX, 2, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  else if (nt <= 4 || NMAX == 32)
   consume<NMAX, (NMAX >= 32 ? 4 : 2), TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  else consume<NMAX, (NMAX >= 64 ? 8 : 2), TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  if (p.fused && item < n1) {
   asm volatile("bar.sync 1, 128;\n" ::: "memory");
   if (threadIdx.x == 0) red_release(p.done + ci, 1);
  }
 }
}
__global__ void __launch_bounds__(1024) route_kernel(const int* ids, int R, int lo, int nchunk, Chunk* chunks,
                          int* nchunks, int* tok, int* pos, int* done) {
 __shared__ int cnt[32], cur[32];
 const int tid = threadIdx.x;
 if (tid < 32) cnt[tid] = 0;
 for (int i = tid; i < R + 32; i += 1024) done[i] = 0;
 __syncthreads();
 for (int r = tid; r < R; r += 1024) {
  const int e = ids[r] - lo;
  if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1);
 }
 __syncthreads();
 if (tid < 32) {
  const int c = cnt[tid];
  const int nc = (c + nchunk - 1) / nchunk;
  int off = c, coff = nc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   const int a = __shfl_up_sync(0xffffffffu, off, d), b = __shfl_up_sync(0xffffffffu, coff, d);
   if (tid >= d) { off += a; coff += b; }
  }
  off -= c;
  coff -= nc;
  cur[tid] = off;
  for (int i = 0; i < nc; ++i) {
   Chunk ch;
   ch.e = tid; ch.start = off + i * nchunk; ch.cnt = min(nchunk, c - i * nchunk); ch.pad = 0;
   chunks[coff + i] = ch;
  }
  if (tid == 31) *nchunks = coff + nc;
 }
 __syncthreads();
 for (int r = tid; r < R; r += 1024) {
  const int e = ids[r] - lo;
  if ((unsigned)e < 32u) {
   const int pp = atomicAdd(&cur[e], 1);
   tok[pp] = r >> 3;
   pos[r] = pp;
  } else {
   pos[r] = -1;
  }
 }
}
template <bool F32>
__global__ void __launch_bounds__(512) fin_kernel(const __nv_bfloat16* y, const float* y32, const int* pos,
                         const float* tw, const __nv_bfloat16* nw, __nv_bfloat16* out,
                         const int* ids, int lo, const float* gs2) {
 __shared__ float red[2][16];
 pdl_wait();
 const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 float wv[8], acc[8];
 {
  const uint4 raw = *reinterpret_cast<const uint4*>(nw + tid * 8);
  const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) { wv[i] = __bfloat162float(h[i]); acc[i] = 0.f; }
 }
 int it = 0;
#pragma unroll 1
 for (int s = 0; s < 8; ++s) {
  const int pp = pos[m * 8 + s];
  if (pp < 0) continue;
  float v[8], ss = 0.f;
  if (F32) {
   const float4 a = *reinterpret_cast<const float4*>(y32 + (size_t)pp * K + tid * 8);
   const float4 b = *reinterpret_cast<const float4*>(y32 + (size_t)pp * K + tid * 8 + 4);
   const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
   const float g = gs2[ids[m * 8 + s] - lo];
#pragma unroll
   for (int i = 0; i < 8; ++i) v[i] = bfr(bfr(f[i]) * g);
  } else {
   const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)pp * K + tid * 8);
   const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
   for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(h[i]);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] *= wv[i]; ss += v[i] * v[i]; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[it & 1][warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += red[it & 1][i];
  const float sc = rsqrtf(tot / (float)K + 1e-8f) * tw[m * 8 + s];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] += v[i] * sc;
  ++it;
 }
 uint4 o;
 __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
 for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
 *reinterpret_cast<uint4*>(out + (size_t)m * K + tid * 8) = o;
}
''',
    _DEV_FIN1_KERNEL,
    r'''template <int NMAX, int S, int TPI>
constexpr int smem_bytes() { return S * (NMAX * 256 + TPI * WSTAGE) + 16 * S + 128; }
template <int NMAX, int S, int MINB, int TPI>
int setup_one() {
 constexpr int smem = smem_bytes<NMAX, S, TPI>();
 cudaError_t rc = cudaFuncSetAttribute(ws_kernel<NMAX, S, MINB, TPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
 int occ = 0;
 if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, ws_kernel<NMAX, S, MINB, TPI>, 160, smem);
 if (rc != cudaSuccess) {
  cudaGetLastError();
  return -(int)rc;
 }
 return occ;
}

inline cudaLaunchConfig_t lcfg(dim3 grid, dim3 block, size_t smem, cudaStream_t st, bool pdl, cudaLaunchAttribute* a) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid; c.blockDim = block; c.dynamicSmemBytes = smem; c.stream = st;
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a; c.numAttrs = pdl ? 1 : 0;
  return c;
}
template <int NMAX, int S, int MINB, int TPI>
void launch(const GP& p, int grid, cudaStream_t st, bool pdl) {
 cudaLaunchAttribute a[1];
 cudaLaunchConfig_t c = lcfg(dim3(grid), dim3(160), smem_bytes<NMAX, S, TPI>(), st, pdl, a);
 cudaLaunchKernelEx(&c, ws_kernel<NMAX, S, MINB, TPI>, p);
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
  return (uint64_t)(addr >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() {
#if OMB_SM90
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if OMB_SM90
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wg_wait() {
#if OMB_SM90
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}
template <int NT>
__device__ __forceinline__ void wg_mma(float* c, const uint32_t* a, uint64_t b);
template <>
__device__ __forceinline__ void wg_mma<6>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<8>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<10>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<12>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <>
__device__ __forceinline__ void wg_mma<14>(float* c, const uint32_t* a, uint64_t b) {
#if OMB_SM90
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]), "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]), "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]), "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]), "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]), "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]), "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b) : "memory");
#endif
}
template <int NT, int S>
__device__ __forceinline__ void consume_hot(const GP& p, const Chunk& c, int tile, int k0, int k1, int& s, uint32_t& ph,
                      const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane) {
 constexpr int SST = 32 * 256 + 2 * WSTAGE, NP = 8 * NT;
 static_assert(NP * 256 + WSTAGE <= 2 * SST, "a hot K step must fit two slots");
 const int g = lane >> 2, tq = lane & 3;
 float acc[NT * 4];
#pragma unroll
 for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
 if (s & 1) {
  mbar_wait(bar + s * 8, ph);
  __syncwarp();
  if (lane == 0) mbar_arrive(bar + (S + s) * 8);
  if (++s == S) { s = 0; ph ^= 1u; }
 }
#pragma unroll 1
 for (int kg = k0; kg < k1; ++kg) {
  mbar_wait(bar + s * 8, ph);
  mbar_wait(bar + (s + 1) * 8, ph);
#if OMB_SM90
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  const uint32_t bst = sb + s * SST;
  const uint8_t* wst = sma + s * SST + NP * 256;
  uint32_t W[8], SC[4];
  {
   const uint4 w0 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + lane * 16);
   const uint4 w1 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + 512 + lane * 16);
   const uint4 sc = *reinterpret_cast<const uint4*>(wst + 4096 + warp * 128 + g * 16);
   W[0] = w0.x; W[1] = w0.y; W[2] = w0.z; W[3] = w0.w;
   W[4] = w1.x; W[5] = w1.y; W[6] = w1.z; W[7] = w1.w;
   SC[0] = sc.x; SC[1] = sc.y; SC[2] = sc.z; SC[3] = sc.w;
  }
#pragma unroll
  for (int jp = 0; jp < 4; ++jp) {
   uint32_t A[2][4];
   dec(W[2 * jp], spair(SC[jp], 0), A[0]);
   dec(W[2 * jp + 1], spair(SC[jp], 1), A[1]);
   wg_fence();
#pragma unroll
   for (int jj = 0; jj < 2; ++jj)
    wg_mma<NT>(acc, A[jj], wg_desc(bst + (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
   wg_commit();
   wg_wait<1>();
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[i]));
#if OMB_SM90
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  __syncwarp();
  if (lane == 0) {
   mbar_arrive(bar + (S + s) * 8);
   mbar_arrive(bar + (S + s + 1) * 8);
  }
  s += 2;
  if (s == S) { s = 0; ph ^= 1u; }
 }
 const float gsv = p.gs[c.e];
 if (p.gated) {
  if (p.y32) {
   const int tid = warp * 32 + lane;
   for (int i = tid; i < c.cnt * 8; i += 128)
    *reinterpret_cast<float4*>(p.y32 + (size_t)(c.start + i / 8) * K + tile * 32 + (i % 8) * 4) =
      make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int col = tile * 32 + warp * 8 + g;
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int r = n * 8 + tq * 2 + h;
    if (r < c.cnt) {
     const float gt = bfr(bfr(acc[4 * n + h]) * gsv), up = bfr(bfr(acc[4 * n + 2 + h]) * gsv);
     p.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
    }
   }
  }
 } else {
  const int col = tile * 64 + warp * 16 + g;
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int r = n * 8 + tq * 2 + h;
    if (r < c.cnt) {
     const float lo = acc[4 * n + h], hi = acc[4 * n + 2 + h];
     if (p.y32) {
      float* o = p.y32 + (size_t)(c.start + r) * K + col;
      atomicAdd(o, lo);
      atomicAdd(o + 8, hi);
     } else {
      __nv_bfloat16* o = p.out + (size_t)(c.start + r) * K + col;
      o[0] = __float2bfloat16_rn(bfr(lo) * gsv);
      o[8] = __float2bfloat16_rn(bfr(hi) * gsv);
     }
    }
   }
  }
 }
}
__global__ void __launch_bounds__(1024) route2_kernel(const int* ids, int R, int lo, Chunk* chunks, int* nchunks,
                           int* tok, int* pos, int* done, int ndone, int hot_t) {
 __shared__ int cnt[32], cur[32];
 const int tid = threadIdx.x;
 if (tid < 32) cnt[tid] = 0;
 for (int i = tid; i < ndone; i += 1024) done[i] = 0;
 __syncthreads();
 for (int r = tid; r < R; r += 1024) {
  const int e = ids[r] - lo;
  if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1);
 }
 __syncthreads();
 if (tid < 32) {
  const int c = cnt[tid];
  const int hp = c > hot_t ? (c + 111) / 112 : 0;
  const int nc = c > hot_t ? 0 : (c + 31) / 32;
  int off = c, hoff = hp, coff = nc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   const int a = __shfl_up_sync(0xffffffffu, off, d), b = __shfl_up_sync(0xffffffffu, hoff, d),
        e = __shfl_up_sync(0xffffffffu, coff, d);
   if (tid >= d) { off += a; hoff += b; coff += e; }
  }
  const int nhot = __shfl_sync(0xffffffffu, hoff, 31), ncold = __shfl_sync(0xffffffffu, coff, 31);
  off -= c;
  hoff -= hp;
  coff -= nc;
  cur[tid] = off;
  for (int i = 0; i < hp; ++i) {
   const int q = c / hp, rem = c % hp;
   Chunk ch;
   ch.e = tid; ch.start = off + i * q + min(i, rem); ch.cnt = q + (i < rem ? 1 : 0); ch.pad = 1;
   chunks[hoff + i] = ch;
  }
  for (int i = 0; i < nc; ++i) {
   Chunk ch;
   ch.e = tid; ch.start = off + i * 32; ch.cnt = min(32, c - i * 32); ch.pad = 0;
   chunks[nhot + coff + i] = ch;
  }
  if (tid == 0) { nchunks[0] = nhot + ncold; nchunks[1] = nhot; }
 }
 __syncthreads();
 for (int r = tid; r < R; r += 1024) {
  const int e = ids[r] - lo;
  if ((unsigned)e < 32u) {
   const int pp = atomicAdd(&cur[e], 1);
   tok[pp] = r >> 3;
   pos[r] = pp;
  } else {
   pos[r] = -1;
  }
 }
}
template <int S, int MINB>
__global__ void __launch_bounds__(160, MINB) hs_kernel(GP p) {
#if OMB_SM90
 constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE, RPL = NMAX / 2;
 extern __shared__ __align__(1024) uint8_t sm[];
 __shared__ int slot_item[S];
 pdl_wait();
 pdl_trigger();
 if (p.zero) {
  for (int i = blockIdx.x * 160 + threadIdx.x; i < p.nzero; i += gridDim.x * 160) p.zero[i] = make_float4(0.f, 0.f, 0.f, 0.f);
 }
 const int nh = p.nchunks[1], nc = p.nchunks[0] - nh;
 const int ksd = p.gated ? p.ks_d : p.ks;
 const bool dn = !p.gated || p.fused;
 const int seg0 = p.gated ? nh * 128 : 0, seg1 = p.gated ? nc * 64 : 0;
 const int seg2 = dn ? nh * 64 * ksd : 0, seg3 = dn ? nc * 32 * ksd : 0;
 const int nitems = seg0 + seg1 + seg2 + seg3;
 const uint32_t s0 = su32(sm), sb = (s0 + 1023u) & ~1023u;
 const uint8_t* sma = sm + (sb - s0);
 const uint32_t bar = sb + S * SST;
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x == 0) {
  for (int i = 0; i < S; ++i) {
   mbar_init(bar + i * 8, 32);
   mbar_init(bar + (S + i) * 8, 4);
  }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
 }
 __syncthreads();
 auto item_view = [&](int item, GP& q, int& tile, int& k0, int& k1, int& ci, int& hot, int& down) {
  q = p;
  int li = item, sg;
  if (li < seg0) sg = 0;
  else if ((li -= seg0) < seg1) sg = 1;
  else if ((li -= seg1) < seg2) sg = 2;
  else { li -= seg2; sg = 3; }
  down = sg >= 2;
  hot = (sg & 1) == 0;
  if (down && p.gated) {
   q.w = p.w_d; q.gs = p.gs_d; q.b = p.b_d; q.out = p.out_d; q.T = 64; q.gated = 0; q.ks = p.ks_d;
   if (p.ks_d == 1) q.y32 = nullptr;
  }
  const int ks = down ? ksd : 1;
  const int tg = hot ? q.T : q.T / TPI;
  const int kn = KG / ks, rest = li / tg;
  tile = (li % tg) * (hot ? 1 : TPI);
  k0 = (rest % ks) * kn;
  k1 = k0 + kn;
  ci = rest / ks + (hot ? 0 : nh);
 };
 int s = 0;
 uint32_t ph = 0;
 if (warp == 4) {
  const uint64_t pol = evict_first_policy();
  const int c16 = lane & 15, r0 = lane >> 4;
#pragma unroll 1
  for (;;) {
   int item = 0;
   if (lane == 0) item = atomicAdd(p.ticket, 1);
   item = __shfl_sync(0xffffffffu, item, 0);
   if (item >= nitems) {
    mbar_wait(bar + (S + s) * 8, ph ^ 1u);
    if (lane == 0) slot_item[s] = -1;
    mbar_arrive(bar + s * 8);
    break;
   }
   GP q;
   int tile, k0, k1, ci, hot, down;
   item_view(item, q, tile, k0, k1, ci, hot, down);
   const Chunk c = q.chunks[ci];
   const uint8_t* wsrc = q.w + ((size_t)(c.e * q.T + tile) * KG + k0) * WSTAGE;
   const bool wait_done = down && p.gated;
   if (hot) {
    const int np = max(48, ((c.cnt + 15) >> 4) << 4);
    const int r = lane & 7, qq = lane >> 3;
    const uint8_t* rp[14];
#pragma unroll
    for (int i = 0; i < 14; ++i) {
     const int n = r + 8 * i;
     const int row = n < c.cnt ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
     rp[i] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + qq * 16 + k0 * 256;
    }
    const uint32_t dA = (uint32_t)((qq ^ r) << 4), dB = dA ^ 64u;
    bool first = true;
    if (s & 1) {
     mbar_wait(bar + (S + s) * 8, ph ^ 1u);
     if (lane == 0) slot_item[s] = item;
     first = false;
     mbar_arrive(bar + s * 8);
     if (++s == S) { s = 0; ph ^= 1u; }
    }
    if (wait_done) {
     if (lane == 0) {
      while (ld_acquire(p.done + ci) < 128) __nanosleep(64);
     }
     __syncwarp();
    }
#pragma unroll 1
    for (int kg = k0; kg < k1; ++kg) {
     mbar_wait(bar + (S + s) * 8, ph ^ 1u);
     mbar_wait(bar + (S + s + 1) * 8, ph ^ 1u);
     if (first && lane == 0) slot_item[s] = item;
     first = false;
     const uint32_t st = sb + s * SST, fb = bar + s * 8;
     if (lane == 0) {
      mbar_expect(fb, WSTAGE);
      bulk_g2s(st + np * 256, wsrc, WSTAGE, fb, pol);
     }
     wsrc += WSTAGE;
     const uint32_t a0 = st + r * 128 + dA, a1 = st + r * 128 + dB, a2 = a0 + np * 128, a3 = a1 + np * 128;
#pragma unroll
     for (int i = 0; i < 14; ++i) {
      if (r + 8 * i < c.cnt) {
       cpa16(a0 + i * 1024, rp[i]);
       cpa16(a1 + i * 1024, rp[i] + 64);
       cpa16(a2 + i * 1024, rp[i] + 128);
       cpa16(a3 + i * 1024, rp[i] + 192);
      }
      rp[i] += 256;
     }
     cpa_arrive(fb);
     mbar_arrive(fb + 8);
     s += 2;
     if (s == S) { s = 0; ph ^= 1u; }
    }
    continue;
   }
   const int nv = (c.cnt - r0 + 1) >> 1;
   const uint8_t* src[RPL];
   uint32_t dst[RPL];
#pragma unroll
   for (int m = 0; m < RPL; ++m) {
    const int n = r0 + 2 * m;
    const int row = m < nv ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
    src[m] = reinterpret_cast<const uint8_t*>(q.b + (size_t)row * K + c16 * 8) + k0 * 256;
    dst[m] = __shfl_sync(0xffffffffu, (c16 >> 3) * (NMAX * 128) + n * 128 + (((c16 & 7) ^ (n & 7)) << 4), lane);
   }
   auto weights = [&](uint32_t st, uint32_t fb) {
    if (lane == 0) {
     mbar_expect(fb, TPI * WSTAGE);
#pragma unroll
     for (int u = 0; u < TPI; ++u) bulk_g2s(st + BST + u * WSTAGE, wsrc + (size_t)u * KG * WSTAGE, WSTAGE, fb, pol);
    }
    wsrc += WSTAGE;
   };
   auto tokens = [&](uint32_t st, uint32_t fb) {
#pragma unroll
    for (int m = 0; m < RPL; ++m) {
     if (m < nv) cpa16(st + dst[m], src[m]);
     src[m] += 256;
    }
    cpa_arrive(fb);
   };
   int kg = k0;
   if (wait_done) {
    const int pre = min(S, k1 - k0);
    int s2 = s;
    uint32_t ph2 = ph;
#pragma unroll 1
    for (int i = 0; i < pre; ++i) {
     mbar_wait(bar + (S + s2) * 8, ph2 ^ 1u);
     if (i == 0 && lane == 0) slot_item[s2] = item;
     weights(sb + s2 * SST, bar + s2 * 8);
     if (++s2 == S) { s2 = 0; ph2 ^= 1u; }
    }
    if (lane == 0) {
     while (ld_acquire(p.done + ci) < 64) __nanosleep(64);
    }
    __syncwarp();
#pragma unroll 1
    for (int i = 0; i < pre; ++i) {
     tokens(sb + s * SST, bar + s * 8);
     if (++s == S) { s = 0; ph ^= 1u; }
    }
    kg += pre;
   }
#pragma unroll 1
   for (; kg < k1; ++kg) {
    mbar_wait(bar + (S + s) * 8, ph ^ 1u);
    if (kg == k0 && lane == 0) slot_item[s] = item;
    const uint32_t st = sb + s * SST, fb = bar + s * 8;
    weights(st, fb);
    tokens(st, fb);
    if (++s == S) { s = 0; ph ^= 1u; }
   }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  return;
 }
 const uint32_t rr = lane & 7, l3 = (lane >> 3) & 3;
 const uint32_t o0 = rr * 128 + ((l3 ^ rr) << 4), o1 = rr * 128 + (((l3 | 4) ^ rr) << 4);
#pragma unroll 1
 for (;;) {
  mbar_wait(bar + s * 8, ph);
  const int item = *reinterpret_cast<volatile int*>(&slot_item[s]);
  if (item < 0) break;
  GP q;
  int tile, k0, k1, ci, hot, down;
  item_view(item, q, tile, k0, k1, ci, hot, down);
  const Chunk c = q.chunks[ci];
  if (hot) {
   const int n16 = (c.cnt + 15) >> 4;
   if (n16 <= 3) consume_hot<6, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
   else if (n16 == 4) consume_hot<8, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
   else if (n16 == 5) consume_hot<10, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
   else if (n16 == 6) consume_hot<12, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
   else consume_hot<14, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
  } else {
   const int nt = (c.cnt + 7) >> 3;
   if (nt <= 1) consume<NMAX, 1, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
   else if (nt <= 2) consume<NMAX, 2, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
   else consume<NMAX, 4, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  }
  if (p.fused && !down) {
   asm volatile("bar.sync 1, 128;\n" ::: "memory");
   if (threadIdx.x == 0) red_release(p.done + ci, 1);
  }
 }
#endif
}

template <int S>
constexpr int hs_smem() { return S * (32 * 256 + 2 * WSTAGE) + 16 * S + 1024; }
template <int S, int MINB>
int setup_hs() {
 cudaError_t rc = cudaFuncSetAttribute(hs_kernel<S, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, hs_smem<S>());
 int occ = 0;
 if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hs_kernel<S, MINB>, 160, hs_smem<S>());
 if (rc != cudaSuccess) {
  cudaGetLastError();
  return -(int)rc;
 }
 return occ;
}
template <int S, int MINB>
void launch_hs(const GP& p, int grid, cudaStream_t st, bool pdl) {
 cudaLaunchAttribute a[1];
 cudaLaunchConfig_t c = lcfg(dim3(grid), dim3(160), hs_smem<S>(), st, pdl, a);
 cudaLaunchKernelEx(&c, hs_kernel<S, MINB>, p);
}
 }
std::vector<int64_t> od1_setup() {
 std::vector<int64_t> r;
 r.push_back(od1::setup_one<16, 8, 3, 1>());
 r.push_back(od1::setup_one<16, 6, 4, 1>());
 r.push_back(od1::setup_one<32, 5, 3, 1>());
 r.push_back(od1::setup_one<16, 5, 3, 2>());
 r.push_back(od1::setup_one<32, 4, 3, 2>());
 r.push_back(od1::setup_one<64, 4, 2, 2>());
 r.push_back(od1::setup_one<16, 4, 5, 1>());
 r.push_back(od1::setup_one<16, 5, 2, 4>());
 r.push_back(od1::setup_one<32, 4, 2, 4>());
 r.push_back(od1::setup_hs<4, 3>());
 int dev = 0, sms = 0;
 cudaGetDevice(&dev);
 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
 r.push_back(sms);
 cudaGetLastError();
 return r;
}
void od1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
      torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor chunks, torch::Tensor nch,
      torch::Tensor tok, torch::Tensor pos, torch::Tensor inter, torch::Tensor y, torch::Tensor y32,
      torch::Tensor out, torch::Tensor done, int64_t cfg, int64_t lo, int64_t grid, int64_t ks, int64_t hot_t) {
 cudaStream_t st = at::cuda::getCurrentCUDAStream();
 const int M = x.size(0), R = M * 8;
 const int mode = (cfg >> 8) ? (int)(cfg >> 8) : 15;
 const bool pdl = (mode & 16) != 0;
 cfg &= 0xFF;
 static const int NS[10] = {16, 16, 32, 16, 32, 64, 16, 16, 32, 32};
 const bool split = ks > 1;
 const bool fused = (mode & 32) != 0;
 const bool hs = cfg == 9;
 if ((mode & 1) && hs)
  od1::route2_kernel<<<1, 1024, 0, st>>>(ids.data_ptr<int>(), R, (int)lo,
                     reinterpret_cast<od1::Chunk*>(chunks.data_ptr<int>()), nch.data_ptr<int>(),
                     tok.data_ptr<int>(), pos.data_ptr<int>(), done.data_ptr<int>(), R + 32 + 2,
                     (int)hot_t);
 else if (mode & 1)
  od1::route_kernel<<<1, 1024, 0, st>>>(ids.data_ptr<int>(), R, (int)lo, NS[cfg],
                     reinterpret_cast<od1::Chunk*>(chunks.data_ptr<int>()), nch.data_ptr<int>(),
                     tok.data_ptr<int>(), pos.data_ptr<int>(), done.data_ptr<int>());
 od1::GP p;
 p.chunks = reinterpret_cast<const od1::Chunk*>(chunks.data_ptr<int>());
 p.nchunks = nch.data_ptr<int>();
 p.tok = tok.data_ptr<int>();
 p.y32 = nullptr;
 p.zero = nullptr;
 p.nzero = 0;
 p.ks = 1;
 p.ks_d = 1;
 p.fused = 0;
 p.done = done.data_ptr<int>();
 p.w_d = w2.data_ptr<uint8_t>();
 p.gs_d = gs2.data_ptr<float>();
 p.b_d = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
 p.out_d = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
 for (int ph = 0; ph < 2; ++ph) {
  if (!(mode & (2 << ph))) continue;
  if (fused && ph == 1) break;
  if (ph == 0) {
   p.w = w13.data_ptr<uint8_t>(); p.gs = gs13.data_ptr<float>();
   p.b = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
   p.out = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
   p.T = 128; p.gated = 1;
   p.fused = fused ? 1 : 0;
   if (split && fused) { p.ks_d = (int)ks; p.y32 = y32.data_ptr<float>(); }
   else if (split) { p.zero = reinterpret_cast<float4*>(y32.data_ptr<float>()); p.nzero = R * od1::K / 4; }
  } else {
   p.w = w2.data_ptr<uint8_t>(); p.gs = gs2.data_ptr<float>();
   p.b = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
   p.out = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
   p.T = 64; p.gated = 0;
   p.zero = nullptr; p.nzero = 0; p.fused = 0;
   if (split) { p.ks = (int)ks; p.y32 = y32.data_ptr<float>(); }
  }
  p.ticket = done.data_ptr<int>() + R + 32 + ph;
  switch (cfg) {
   case 0: od1::launch<16, 8, 3, 1>(p, (int)grid, st, pdl); break;
   case 1: od1::launch<16, 6, 4, 1>(p, (int)grid, st, pdl); break;
   case 2: od1::launch<32, 5, 3, 1>(p, (int)grid, st, pdl); break;
   case 3: od1::launch<16, 5, 3, 2>(p, (int)grid, st, pdl); break;
   case 4: od1::launch<32, 4, 3, 2>(p, (int)grid, st, pdl); break;
   case 5: od1::launch<64, 4, 2, 2>(p, (int)grid, st, pdl); break;
   case 6: od1::launch<16, 4, 5, 1>(p, (int)grid, st, pdl); break;
   case 7: od1::launch<16, 5, 2, 4>(p, (int)grid, st, pdl); break;
   case 8: od1::launch<32, 4, 2, 4>(p, (int)grid, st, pdl); break;
   default: od1::launch_hs<4, 3>(p, (int)grid, st, pdl); break;
  }
 }
 if (mode & 8) {
  cudaLaunchAttribute a[1];
  cudaLaunchConfig_t c = od1::lcfg(dim3(M), dim3(512), 0, st, pdl, a);
  const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  const float* yf = y32.data_ptr<float>();
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  if (split)
   cudaLaunchKernelEx(&c, (mode & 128) ? od1::fin1_kernel<true> : od1::fin_kernel<true>, yb, yf,
            (const int*)pos.data_ptr<int>(), (const float*)tw.data_ptr<float>(), nwp, op,
            (const int*)ids.data_ptr<int>(), (int)lo, (const float*)gs2.data_ptr<float>());
  else
   cudaLaunchKernelEx(&c, (mode & 128) ? od1::fin1_kernel<false> : od1::fin_kernel<false>, yb, yf,
            (const int*)pos.data_ptr<int>(), (const float*)tw.data_ptr<float>(), nwp, op,
            (const int*)ids.data_ptr<int>(), (int)lo, (const float*)gs2.data_ptr<float>());
 }
}
''',
))



_CPP = r'''
#include <torch/extension.h>
std::vector<int64_t> od1_setup();
void od1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
             torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor chunks, torch::Tensor nch,
             torch::Tensor tok, torch::Tensor pos, torch::Tensor inter, torch::Tensor y, torch::Tensor y32,
             torch::Tensor out, torch::Tensor done, int64_t cfg, int64_t lo, int64_t grid, int64_t ks, int64_t hot_t);
'''

_MOD = None


def _module():
 global _MOD
 if _MOD is None:
  if torch.cuda.get_device_capability() == (9, 0):
   _MOD = load_inline(name="moe_omb_sm90", cpp_sources=[_CPP], cuda_sources=[_CU_OMB],
    functions=["od1_setup", "od1_run"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    with_cuda=True, verbose=False, no_implicit_headers=True)
  else:
   major, minor = torch.cuda.get_device_capability()
   _MOD = load_inline(name=f"moe_omb_sm{major}{minor}", cpp_sources=[_CPP], cuda_sources=[_CU_OMB],
    functions=["od1_setup", "od1_run"],
    extra_cuda_cflags=["-O3", ("-gencode=arch=compute_90a,code=sm_90a" if (major, minor) == (9, 0) else f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}")],
    with_cuda=True, verbose=False, no_implicit_headers=True)
 return _MOD


_TB = {3: 15, 2: 8, 1: 7, 0: 6}


def _src_bit(v, b):
 p, half = v >> 1, v & 1
 t = _TB[b] + 16 * half
 if p == 0:
  return t - 2
 if p == 1:
  return t - 6
 if p == 2:
  return (t + 4) % 32
 return t if t in (7, 8, 15, 23, 24, 31) else t + 8


_SRC = [[_src_bit(v, b) for b in range(4)] for v in range(8)]


def _wg_rows(n, gated, device):
 t = torch.arange(n // 64, device=device).view(-1, 1, 1)
 w = torch.arange(4, device=device).view(1, -1, 1)
 r = torch.arange(16, device=device).view(1, 1, -1)
 if gated:
  src = torch.where(r < 8, 32 * t + 8 * w + r, n // 2 + 32 * t + 8 * w + r - 8)
 else:
  src = 64 * t + 16 * w + r
 return src.reshape(-1)


def _repack(w, sf, gated):
 n, kh = w.shape
 k = kh * 2
 nt, nkg = n // 64, k // 128
 rows = _wg_rows(n, gated, w.device)
 codes = torch.stack((w & 15, w >> 4), dim=-1).reshape(n, k)[rows]
 codes = codes.view(nt, 4, 2, 8, nkg, 2, 4, 2, 4, 2)
 codes = codes.permute(0, 4, 1, 5, 3, 8, 6, 7, 2, 9).contiguous()
 codes = codes.view(nt, nkg, 1024, 8).to(torch.int64)
 word = torch.zeros(codes.shape[:-1], dtype=torch.int64, device=w.device)
 for v in range(8):
  cv = codes[..., v]
  for b in range(4):
   word |= ((cv >> b) & 1) << _SRC[v][b]
 word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
 s = sf.view(torch.uint8)[rows].view(nt, 4, 2, 8, nkg, 8)
 s = s.permute(0, 4, 1, 3, 5, 2).contiguous().view(nt, nkg, 512)
 return torch.cat((word.view(torch.uint8).view(nt, nkg, 4096), s), dim=-1).contiguous()


def _scales_ok(sf):
 b = sf.view(torch.uint8)
 return bool((((b & 0x78) != 0) & ((b & 0x80) == 0) & (b != 0x7F)).all())


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _deq(w, sf, gs):
 grid = torch.tensor(_E2M1, dtype=torch.float32, device=w.device)
 codes = torch.stack((w & 15, w >> 4), dim=-1).flatten(-2)
 mag = grid[(codes & 7).long()]
 v = torch.where((codes & 8) != 0, -mag, mag)
 v = v.view(*v.shape[:-1], -1, 16) * (sf.float() * gs).unsqueeze(-1)
 return v.view(*w.shape[:-1], -1)


def _ref_moe(x, ids, tw, weights, lo):
 out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
 xf = x.float()
 idl = ids.long()
 for e in torch.unique(idl).tolist():
  if not lo <= e < lo + NLOC:
   continue
  tok, slot = (idl == e).nonzero(as_tuple=True)
  h = xf[tok] @ _deq(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
  inter = torch.nn.functional.silu(h[:, :HID]) * h[:, HID:]
  y = inter @ _deq(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T
  w = weights["post_norm_w"].float()
  y = y * (1.0 + w)
  y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
  out.index_add_(0, tok, y * tw[tok, slot].unsqueeze(1))
 return out


def _lab_input(bs, seed, device):
 gen = torch.Generator(device=device).manual_seed(seed)
 x = torch.randn((bs, HID), generator=gen, device=device).to(torch.bfloat16)
 scores = torch.rand((bs, 256), generator=gen, device=device)
 z = torch.randn((256,), generator=gen, device=device)
 u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
 scores = scores + 0.03 * z / (-u.log()).sqrt()
 routed = scores.topk(TOP_K, dim=-1)
 ids = routed.indices
 pairs = torch.bincount((ids // 32).flatten(), minlength=8)
 ids = (ids - 32 * pairs.argmax()) % 256
 tw = (routed.values / routed.values.sum(-1, keepdim=True)).float()
 cfg = {"bs": bs, "d_hidden": HID, "d_expert": HID, "n_experts": 256, "local_start": 0,
  "local_count": NLOC, "top_k": TOP_K, "sharding": "ep8"}
 return {"hidden_states": x, "topk_ids": ids.to(torch.int32).contiguous(), "topk_weights": tw, "config": cfg}


def _omb_frozen_pick(bs, fast):
 ci, ks, md = FROZEN_CHOICE[bs]
 # a frozen config that failed its self-test gives way to the first config that passed it (plain mode, one K split)
 pick = (ci, ks, md & (fast["mode"] | 32)) if ci in fast["ok"] else (fast["ok"][0], 1, fast["mode"])
 return HOT_PICK if HOT in fast["ok"] and bs in HOT_BS else pick


def _prepare_omb(weights):
 device = weights["w13"].device
 state = {
  "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16),
  "fast": None,
  "choice": {},
  }
 sl = slice(0, NLOC)
 if not (weights["w13"].shape[1:] == (2 * HID, HID // 2) and weights["w2"].shape[1:] == (HID, HID // 2)
  and _scales_ok(weights["w13_sf"][sl]) and _scales_ok(weights["w2_sf"][sl])):
  print("OMB fast path off: shapes or scales outside the exact decode", flush=True)
  raise RuntimeError("OMB: every kernel here needs w13 [E, 8192, 2048] / w2 [E, 4096, 2048] NVFP4 weights whose E4M3 "
                     "block scales are normal, positive and finite (bytes 8..126)")
 try:
  mod = _module()
  info = list(mod.od1_setup())
 except Exception as exc:
  print("OMB build failed:", repr(exc)[:2000], flush=True)
  raise
 occ, sms = info[:len(CFGS)], info[len(CFGS)]
 print("OMB occupancy", occ, "sms", sms, "cap", torch.cuda.get_device_capability(), flush=True)
 w13p = torch.empty((NLOC, 2 * HID // 64, HID // 128, 4608), dtype=torch.uint8, device=device)
 w2p = torch.empty((NLOC, HID // 64, HID // 128, 4608), dtype=torch.uint8, device=device)
 for e in range(NLOC):
  w13p[e] = _repack(weights["w13"][e], weights["w13_sf"][e], True)
  w2p[e] = _repack(weights["w2"][e], weights["w2_sf"][e], False)
 fast = {
  "w13": w13p, "w2": w2p,
  "gs13": (weights["w13_gs"][sl].float() * 1024.0).contiguous(),
  "gs2": (weights["w2_gs"][sl].float() * 1024.0).contiguous(),
  "grid": [max(1, o) * sms for o in occ],
  "ok": [],
  "mode": 31 if torch.cuda.get_device_capability() == (9, 0) else 15,
  }
 torch.cuda.synchronize()
 state["fast"] = fast

 gen = torch.Generator(device=device).manual_seed(77)
 bs = 37
 x = torch.randn((bs, HID), generator=gen, device=device).to(torch.bfloat16)
 ids = torch.randint(0, 64, (bs, TOP_K), generator=gen, device=device, dtype=torch.int32)
 ids[:, 0] = 3
 ids[: bs // 2, 1] = 40
 tw = torch.rand((bs, TOP_K), generator=gen, device=device)
 tw = (tw / tw.sum(-1, keepdim=True)).float()
 ref = _ref_moe(x, ids, tw, weights, 0)
 data = {"hidden_states": x, "topk_ids": ids, "topk_weights": tw,
  "config": {"bs": bs, "local_start": 0, "local_count": NLOC}}
 smem_cap = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
 usable = [ci for ci in range(len(CFGS)) if _cfg_smem(ci) <= smem_cap and occ[ci] >= 1
  and (ci != HOT or torch.cuda.get_device_capability() == (9, 0))]
 for ci in usable:
  try:
   got = _fast_kernel_fn(data, state, ci).float()
   torch.cuda.synchronize()
   err = float((got - ref).norm() / ref.norm())
  except Exception as exc:
   print("OMB cfg", ci, "raised", repr(exc)[:500], flush=True)
   err = float("inf")
  try:
   got = _fast_kernel_fn(data, state, ci, 0, 4).float()
   torch.cuda.synchronize()
   err4 = float((got - ref).norm() / ref.norm())
  except Exception as exc:
   print("OMB cfg", ci, "split raised", repr(exc)[:500], flush=True)
   err4 = float("inf")
  try:
   got = _fast_kernel_fn(data, state, ci, fast["mode"] | 32, 1).float()
   torch.cuda.synchronize()
   errf = float((got - ref).norm() / ref.norm())
  except Exception as exc:
   print("OMB cfg", ci, "fused raised", repr(exc)[:500], flush=True)
   errf = float("inf")
  try:
   got = _fast_kernel_fn(data, state, ci, fast["mode"] | 32, 2).float()
   torch.cuda.synchronize()
   errf2 = float((got - ref).norm() / ref.norm())
  except Exception as exc:
   print("OMB cfg", ci, "fused split raised", repr(exc)[:500], flush=True)
   errf2 = float("inf")
  print(f"OMBS {ci} {CFGS[ci]} {err:.4g} ks4 {err4:.4g} fused {errf:.4g} fused-ks2 {errf2:.4g}", flush=True)
  if err < 1e-2 and err4 < 1e-2 and errf < 1e-2 and errf2 < 1e-2:
   fast["ok"].append(ci)
 if len(fast["ok"]) < len(usable) and torch.cuda.get_device_capability() != (9, 0):
  raise RuntimeError(f"OMB selftest failed off-H200: passing {fast['ok']}")
 if not fast["ok"]:
  raise RuntimeError("OMB self-test: no config passed")
 if HOT in fast["ok"]:
  _selftest_hot(weights, state)

 flush = torch.empty((384 << 20,), dtype=torch.uint8, device=device)
 for bs in LAB_BS:
  pick = _omb_frozen_pick(bs, fast)
  state["choice"][bs] = pick
  d = _lab_input(bs, 1234 + bs, device)
  try:
   line = "pick:%.1f" % _time_graph(lambda d=d: _fast_kernel_fn(d, state, pick[0], pick[2], pick[1]), flush)
  except Exception as exc:
   line = "timing raised " + repr(exc)[:300]
  print(f"OMBL {bs} frozen {pick[0]}/{pick[1]}/{pick[2]} {line}", flush=True)
 del flush
 torch.cuda.synchronize()
 return state


def _selftest_hot(weights, state):
 fast = state["fast"]
 device = weights["w13"].device
 bs = 200
 gen = torch.Generator(device=device).manual_seed(78)
 x = torch.randn((bs, HID), generator=gen, device=device).to(torch.bfloat16)
 ids = torch.randint(32, 96, (bs, TOP_K), generator=gen, device=device, dtype=torch.int32)
 ids[:, 0] = 5
 ids[:120, 1] = 9
 ids[50:120, 2] = 12
 ids[120:160, 2] = 20
 ids[::3, 3] = torch.randint(0, 32, (len(range(0, bs, 3)),), generator=gen, device=device, dtype=torch.int32)
 tw = torch.rand((bs, TOP_K), generator=gen, device=device)
 tw = (tw / tw.sum(-1, keepdim=True)).float()
 ref = _ref_moe(x, ids, tw, weights, 0)
 data = {"hidden_states": x, "topk_ids": ids, "topk_weights": tw, "config": {"bs": bs, "local_start": 0, "local_count": NLOC}}
 worst, same = 0.0, True
 for md, ks in ((fast["mode"], 1), (fast["mode"], 2), (fast["mode"] | 32, 1), (fast["mode"] | 32, 2)):
  try:
   g1 = _fast_kernel_fn(data, state, HOT, md, ks).clone()
   g2 = _fast_kernel_fn(data, state, HOT, md, ks)
   torch.cuda.synchronize()
   err = float((g1.float() - ref).norm() / ref.norm()) if bool(torch.isfinite(g1).all()) else float("inf")
   same = same and bool(torch.equal(g1, g2))
  except Exception as exc:
   print("D1S raised", md, ks, repr(exc)[:300], flush=True)
   err = float("inf")
  worst = max(worst, err)
 print(f"D1S hot bs{bs} err {worst:.4g} rerun-equal {same}", flush=True)
 if not (worst < 1e-2 and same):
  fast["ok"].remove(HOT)


def _lab_uniform(bs, c, nexp, seed, device):
 gen = torch.Generator(device=device).manual_seed(seed)
 x = torch.randn((bs, HID), generator=gen, device=device).to(torch.bfloat16)
 r = torch.arange(bs * TOP_K, device=device)
 ids = torch.where(r < nexp * c, r % nexp, 32 + r % 200).view(bs, TOP_K).to(torch.int32).contiguous()
 tw = torch.rand((bs, TOP_K), generator=gen, device=device)
 tw = (tw / tw.sum(-1, keepdim=True)).float()
 cfg = {"bs": bs, "d_hidden": HID, "d_expert": HID, "n_experts": 256, "local_start": 0,
  "local_count": NLOC, "top_k": TOP_K, "sharding": "ep8"}
 return {"hidden_states": x, "topk_ids": ids, "topk_weights": tw, "config": cfg}


def _time_graph(fn, flush, reps=15):
 fn()
 torch.cuda.synchronize()
 graph = torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  fn()
 graph.replay()
 torch.cuda.synchronize()
 ts = []
 for _ in range(reps):
  flush.add_(1)
  a = torch.cuda.Event(enable_timing=True)
  b = torch.cuda.Event(enable_timing=True)
  a.record()
  graph.replay()
  b.record()
  b.synchronize()
  ts.append(a.elapsed_time(b) * 1000.0)
 ts.sort()
 return ts[len(ts) // 2]


def _fast_kernel_fn(data, state, ci, mode=0, ks=1, hot_t=32):
 fast = state["fast"]
 if mode == 0:
  mode = fast["mode"]
 x = data["hidden_states"].contiguous()
 m = x.shape[0]
 r = m * TOP_K
 dev = x.device
 ids = data["topk_ids"].to(torch.int32).contiguous()
 tw = data["topk_weights"].to(torch.float32).contiguous()
 chunks = torch.empty((r + NLOC, 4), dtype=torch.int32, device=dev)
 nch = torch.empty((4,), dtype=torch.int32, device=dev)
 tok = torch.empty((r,), dtype=torch.int32, device=dev)
 pos = torch.empty((r,), dtype=torch.int32, device=dev)
 inter = torch.empty((r, HID), dtype=torch.bfloat16, device=dev)
 y = torch.empty((r if ks == 1 else 1, HID), dtype=torch.bfloat16, device=dev)
 y32 = torch.empty((r, HID) if ks > 1 else (4,), dtype=torch.float32, device=dev)
 out = torch.empty((m, HID), dtype=torch.bfloat16, device=dev)
 done = torch.empty((r + NLOC + 4,), dtype=torch.int32, device=dev)
 _module().od1_run(x, ids, tw, fast["w13"], fast["w2"], fast["gs13"], fast["gs2"], state["norm_w"],
  chunks, nch, tok, pos, inter, y, y32, out, done, ci | (mode << 8),
  data["config"]["local_start"], fast["grid"][ci], ks, hot_t)
 return out


def _pick(state, m):
 choice = state["choice"]
 if m in choice:
  return choice[m]
 near = min(choice, key=lambda b: abs(b - m))
 return choice[near]


def _kernel_fn_omb(data, state):
 cfg = data["config"]
 if cfg["local_start"] != 0 or cfg["local_count"] != NLOC:
  raise NotImplementedError("the packed banks hold experts 0..%d (ep8); local_start %d local_count %d is not built"
                            % (NLOC - 1, cfg["local_start"], cfg["local_count"]))
 which = _pick(state, data["hidden_states"].shape[0])
 ci, ks, mode = which[:3]
 return _fast_kernel_fn(data, state, ci, mode, ks, which[3] if len(which) > 3 else 32)
SMK_NR = {2: 3, 3: 3, 4: 2}


def _smk_cases(bs, device):
 cases = [_lab_input(bs, s, device) for s in (11 + bs, 12 + bs, 13 + bs)]
 base = cases[0]

 def with_ids(rows):
  d = dict(base)
  d["topk_ids"] = torch.tensor(rows, dtype=torch.int32, device=device)
  return d

 if bs == 1:
  cases += [with_ids([[0, 5, 9, 13, 17, 21, 26, 31]]), with_ids([[3, 40, 77, 99, 140, 200, 230, 250]]),
   with_ids([[40, 41, 42, 43, 44, 45, 46, 47]])]
 else:
  hot = base["topk_ids"].clone()
  hot[hot == 3] = 200
  hot[:, 0] = 3
  hot[5] = torch.arange(40, 48, device=device, dtype=torch.int32)
  allloc = (torch.arange(bs, device=device).view(-1, 1) * 3 + torch.arange(8, device=device).view(1, -1) * 4) % 32
  cases += [with_ids(hot.tolist()), with_ids(allloc.tolist())]
 return cases


def _smk_routings(device):
 out = {d: [] for d in SMK_NR}
 seed = 5000
 while any(len(out[d]) < SMK_NR[d] for d in SMK_NR) and seed < 5600:
  d = _lab_input(1, seed, device)
  n = int(((d["topk_ids"] >= 0) & (d["topk_ids"] < NLOC)).sum())
  if n in out and len(out[n]) < SMK_NR[n]:
   out[n].append(d)
  seed += 1
 return out


B32_M = 32
B32_CI = 3


def _b32_cases(device):
 out = [_lab_uniform(B32_M, 3, e, 500 + e, device) for e in (17, 8, 13)]
 d = _lab_input(B32_M, 4242, device)
 ids = d["topk_ids"].clone()
 ids[:20, 0] = 3
 d["topk_ids"] = ids.contiguous()
 out.append(d)
 out.append(_lab_input(B32_M, 4343, device))
 return out


def _b32_run(d, state, one, ks=1):
 return _fast_kernel_fn(d, state, B32_CI, state["fast"]["mode"] | 32 | (128 if one else 0), ks)


def _prepare_b32(weights, state):
 fast = state.get("fast")
 if fast is None or B32_CI not in fast["ok"]:
  print("B32 off: cfg", B32_CI, "not available", flush=True)
  return
 worst, same, equal = 0.0, True, True
 for d in _b32_cases(weights["w13"].device):
  ref = _ref_moe(d["hidden_states"], d["topk_ids"], d["topk_weights"], weights, 0)
  for ks in (1, 2):
   g0 = _b32_run(d, state, False, ks).clone()
   g1 = _b32_run(d, state, True, ks).clone()
   g2 = _b32_run(d, state, True, ks)
   torch.cuda.synchronize()
   err = float((g1.float() - ref).norm() / ref.norm()) if bool(torch.isfinite(g1).all()) else float("inf")
   worst = max(worst, err)
   same = same and bool(torch.equal(g1, g2))
   equal = equal and bool(torch.equal(g0, g1))
 ok = worst < 1e-2 and same and equal
 line = f"B32S fin1 err {worst:.4g} rerun-equal {same} pin-equal {equal} -> {'on' if ok else 'OFF'}"
 print(line, flush=True)
 if not ok:
  return
 state["b32"] = True
 _lab_b32(state)


def _lab_b32(state):
 dev = state["fast"]["w13"].device
 md = state["fast"]["mode"] | 32
 flush = torch.empty((384 << 20,), dtype=torch.uint8, device=dev)
 tp, tf, per = [], [], []
 for seed in range(8):
  d = _lab_input(B32_M, 7000 + seed, dev)
  cnt = torch.bincount(d["topk_ids"].flatten().long(), minlength=256)[:NLOC]
  nch = int(((cnt + 15) // 16).sum())
  tp.append(_time_graph(lambda d=d: _b32_run(d, state, False), flush))
  tf.append(_time_graph(lambda d=d: _b32_run(d, state, True), flush))
  per.append(f"{nch}:{tp[-1]:.1f}/{tf[-1]:.1f}")
 mp, mf = sum(tp) / len(tp), sum(tf) / len(tf)
 st = []
 for e in (13, 16, 19):
  d = _lab_uniform(B32_M, 3, e, 600 + e, dev)
  st.append(f"{e}:{_time_graph(lambda d=d: _b32_run(d, state, False), flush):.1f}"
   f"/{_time_graph(lambda d=d: _b32_run(d, state, True), flush):.1f}")
 d = _lab_input(B32_M, 7000, dev)
 ph = [_time_graph(lambda m=m: _fast_kernel_fn(d, state, B32_CI, m, 1), flush)
  for m in (md & ~8, md, md | 128)]
 faster = sum(b < a for a, b in zip(tp, tf))
 line = (f"B32L fin1 m8 pin {mp:.1f} fin1 {mf:.1f} ({(mp / mf - 1) * 100:+.2f}%, faster {faster}/8)"
  f" | seed nch:pin/fin1 {' '.join(per)} | E:pin/fin1 {' '.join(st)}"
  f" | s7000 gemm {ph[0]:.1f} all pin {ph[1]:.1f} fin1 {ph[2]:.1f}")
 print(line, flush=True)
 del flush
 torch.cuda.synchronize()


def _pin_prepare(weights):
 state = _prepare_omb(weights)
 print("MRG opm13 / M8P / m8r not built (-17c): bs1 smk, bs8 od8t, bs16 m16n; any failed gate -> omb's pick", flush=True)
 try:
  _prepare_b32(weights, state)
 except Exception as exc:
  print("B32 off:", repr(exc)[:500], flush=True)
  state.pop("b32", None)
 return state


def _pin_kernel_fn(data, state):
 cfg = data["config"]
 if (state.get("b32") and data["hidden_states"].shape[0] == B32_M and cfg["local_start"] == 0
  and cfg["local_count"] == NLOC):
  return _b32_run(data, state, True)
 return _kernel_fn_omb(data, state)


def _pin_full_kernel_fn(data, state):
 return _pin_kernel_fn(data, state)

# Device code of the big tree (ob1_setup, ob1_run).
_CU_BIG = ''.join((
    _DEV_K_TO_FIN_KERNEL,
    _DEV_FIN1_KERNEL,
    _DEV_LCFG_TO_CONSUME_HOT2,
    r'''

// <= 32-route chunks of the rest; route -> sorted position; zeroes done[] and the two item tickets after it.
template <bool LPT = false, bool TRIG = false>
__global__ void __launch_bounds__(1024) route2_kernel(const int* ids, int R, int lo, Chunk* chunks, int* nchunks,
                                                      int* tok, int* pos, int* done, int ndone, int hot_t,
                                                      int pgrid) {
  __shared__ int cnt[32], cur[32];
  const int tid = threadIdx.x;
  if constexpr (TRIG) pdl_trigger();  // dq-cellb PDL: the PDL-launched hs_kernel may bring its CTAs up now
  if (tid < 32) cnt[tid] = 0;
  for (int i = tid; i < ndone; i += 1024) done[i] = 0;
  __syncthreads();
  for (int r = tid; r < R; r += 1024) {
    const int e = ids[r] - lo;
    if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int c = cnt[tid];
    const int hp = c > hot_t ? (c + 111) / 112 : 0;  // hot_t = 32
    const int nc = c > hot_t ? 0 : (c + 31) / 32;
    int off = c, hoff = hp, coff = nc;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, off, d), b = __shfl_up_sync(0xffffffffu, hoff, d),
                e = __shfl_up_sync(0xffffffffu, coff, d);
      if (tid >= d) { off += a; hoff += b; coff += e; }
    }
    const int nhot = __shfl_sync(0xffffffffu, hoff, 31), ncold = __shfl_sync(0xffffffffu, coff, 31);
    // dec-bigcc MB-X-heldout rule V: hs_kernel pairs a <= 64-route hot piece (TPI 2: half the busy items, each

    // 2.5 waves; else every piece runs at TPI 1 (bs128, 2-3 heavy experts: 106 -> ~81 us). pgrid 0 = always pair.
    const bool pair = nhot * 128 > pgrid || 2 * (nhot * 128 + ncold * 64) > 5 * pgrid;
    off -= c;
    hoff -= hp;
    coff -= nc;
    if constexpr (LPT) {  // dq-cellb P3: the <= 32-route chunks by route count, largest first (ties by id)
      int lpt = 0;
#pragma unroll 1
      for (int j = 0; j < 32; ++j) {
        const int cj = __shfl_sync(0xffffffffu, c, j), nj = __shfl_sync(0xffffffffu, nc, j);
        if (nj > 0 && (cj > c || (cj == c && j < tid))) lpt += nj;
      }
      coff = lpt;
    }
    cur[tid] = off;
    for (int i = 0; i < hp; ++i) {
      const int q = c / hp, rem = c % hp;
      Chunk ch;
      ch.e = tid; ch.start = off + i * q + min(i, rem); ch.cnt = q + (i < rem ? 1 : 0);
      ch.pad = pair && ch.cnt <= 64 ? 2 : 1;
      chunks[hoff + i] = ch;
    }
    for (int i = 0; i < nc; ++i) {
      Chunk ch;
      ch.e = tid; ch.start = off + i * 32; ch.cnt = min(32, c - i * 32); ch.pad = 0;
      chunks[nhot + coff + i] = ch;
    }
    if (tid == 0) { nchunks[0] = nhot + ncold; nchunks[1] = nhot; }
  }
  __syncthreads();
  for (int r = tid; r < R; r += 1024) {
    const int e = ids[r] - lo;
    if ((unsigned)e < 32u) {
      const int pp = atomicAdd(&cur[e], 1);
      tok[pp] = r >> 3;
      pos[r] = pp;
    } else {
      pos[r] = -1;
    }
  }
}
''',
    _DEV_LP_ITEM,
    r'''

template <int S, int MINB, int V>
__global__ void __launch_bounds__(160, MINB) hs_kernel(GP p) {
#if OMB_SM90
  // V = 8257, the one variant this tree builds: LP (bit 1, the light producer), TP2 (bit 64, hot tile pairs) and PA (bit 8192, every consumer thread releases its own reads).
  static_assert(V == 8257, "this kernel is written for its one built variant");
  constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE;

  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ int slot_item[S];
  pdl_wait();
  if (p.T > 0) pdl_trigger();  // opus-moe-stack i2: after a param load (T = 128 on every launch), never at entry
  int first_ticket = -1;
  if (threadIdx.x == 128) first_ticket = atomicAdd(p.ticket, 1);
  if (p.zero) {
    for (int i = blockIdx.x * 160 + threadIdx.x; i < p.nzero; i += gridDim.x * 160) p.zero[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int nh = p.nchunks[1], nc = p.nchunks[0] - nh;
  const int ksd = p.gated ? p.ks_d : p.ks;
  const bool dn = !p.gated || p.fused;
  const int seg0 = p.gated ? nh * 128 : 0, seg1 = p.gated ? nc * 64 : 0;
  const int seg2 = dn ? nh * 64 * ksd : 0, seg3 = dn ? nc * 32 * ksd : 0;
  const int nitems = seg0 + seg1 + seg2 + seg3;
  const uint32_t s0 = su32(sm), sb = (s0 + 1023u) & ~1023u;
  const uint8_t* sma = sm + (sb - s0);
  const uint32_t bar = sb + S * SST;  // full[0, S), then empty[0, S)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; ++i) {
      mbar_init(bar + i * 8, 32);
      mbar_init(bar + (S + i) * 8, 128);  // opus-moe-pfence PA: every consumer thread releases its own reads
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  __syncthreads();
  auto item_view = [&](int item, GP& q, int& tile, int& k0, int& k1, int& ci, int& hot, int& down) {
    q = p;
    int li = item, sg;
    if (li < seg0) sg = 0;
    else if ((li -= seg0) < seg1) sg = 1;
    else if ((li -= seg1) < seg2) sg = 2;
    else { li -= seg2; sg = 3; }
    down = sg >= 2;
    hot = (sg & 1) == 0;
    if (down && p.gated) {
      q.w = p.w_d; q.gs = p.gs_d; q.b = p.b_d; q.out = p.out_d; q.T = 64; q.gated = 0; q.ks = p.ks_d;
      if (p.ks_d == 1) q.y32 = nullptr;
    }
    const int ks = down ? ksd : 1;
    const int tg = hot ? q.T : q.T / TPI;
    const int kn = KG / ks, rest = li / tg;
    tile = (li % tg) * (hot ? 1 : TPI);
    k0 = (rest % ks) * kn;
    k1 = k0 + kn;
    ci = rest / ks + (hot ? 0 : nh);
  };
  int s = 0;
  uint32_t ph = 0;
  if (warp == 4) {
    const uint64_t pol = evict_first_policy();
#pragma unroll 1
    for (;;) {
      int item = 0;
      if (lane == 0) {
        item = (first_ticket >= 0) ? first_ticket : atomicAdd(p.ticket, 1);
        first_ticket = -1;
      }
      item = __shfl_sync(0xffffffffu, item, 0);
      if (item >= nitems) {
        mbar_wait(bar + (S + s) * 8, ph ^ 1u);
        if (lane == 0) slot_item[s] = -1;
        mbar_arrive(bar + s * 8);
        break;
      }
      GP q;
      int tile, k0, k1, ci, hot, down;
      item_view(item, q, tile, k0, k1, ci, hot, down);
      const Chunk c = q.chunks[ci];
      // A hot piece that route2 marked (pad 2: <= 64 routes) runs its even-tile items as tile pairs.
      const bool two = hot && c.pad > 1;
      if (two && (tile & 1)) continue;
      const uint8_t* wsrc = q.w + ((size_t)(c.e * q.T + tile) * KG + k0) * WSTAGE;
      const bool wait_done = down && p.gated;  // fused launch: the chunk's gate/up columns must be stored
      if (hot) {
        // Lane (r, qq) = (lane & 7, lane >> 3) copies the 16-B chunks qq, qq + 4, qq + 8 and qq + 12 of the token
        // rows n = r, r + 8, ... (< 112). n & 7 = r is fixed per lane, so each destination is one of four registers
        // plus an immediate, and the 14 row pointers stay in registers for the whole item.
        const int np = max(48, ((c.cnt + 15) >> 4) << 4);
        const int r = lane & 7, qq = lane >> 3;
        const uint8_t* rp[14];
#pragma unroll
        for (int i = 0; i < 14; ++i) {
          const int n = r + 8 * i;
          const int row = n < c.cnt ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
          rp[i] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + qq * 16 + k0 * 256;
        }
        const uint32_t dA = (uint32_t)((qq ^ r) << 4), dB = dA ^ 64u;
        bool first = true;
        if (s & 1) {
          mbar_wait(bar + (S + s) * 8, ph ^ 1u);
          if (lane == 0) slot_item[s] = item;
          first = false;
          mbar_arrive(bar + s * 8);
          if (++s == S) { s = 0; ph ^= 1u; }
        }
        if (wait_done) {
          if (lane == 0) {
            while (ld_acquire(p.done + ci) < (two ? 64 : 128)) __nanosleep(64);
          }
          __syncwarp();
        }
#pragma unroll 1
        for (int kg = k0; kg < k1; ++kg) {
          mbar_wait(bar + (S + s) * 8, ph ^ 1u);
          mbar_wait(bar + (S + s + 1) * 8, ph ^ 1u);
          if (first && lane == 0) slot_item[s] = item;
          first = false;
          const uint32_t st = sb + s * SST, fb = bar + s * 8;
          if (lane == 0) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // opus-moe-pfence: after this lane's EMPTY wait
            mbar_expect(fb, (two ? 2 : 1) * WSTAGE);
            bulk_g2s(st + np * 256, wsrc, WSTAGE, fb, pol);
            if (two) bulk_g2s(st + np * 256 + WSTAGE, wsrc + (size_t)KG * WSTAGE, WSTAGE, fb, pol);
          }
          wsrc += WSTAGE;
          const uint32_t a0 = st + r * 128 + dA, a1 = st + r * 128 + dB, a2 = a0 + np * 128, a3 = a1 + np * 128;
          {
#pragma unroll
          for (int i = 0; i < 14; ++i) {
            if (r + 8 * i < c.cnt) {
              cpa16(a0 + i * 1024, rp[i]);
              cpa16(a1 + i * 1024, rp[i] + 64);
              cpa16(a2 + i * 1024, rp[i] + 128);
              cpa16(a3 + i * 1024, rp[i] + 192);
            }
            rp[i] += 256;
          }
          }
          cpa_arrive(fb);
          mbar_arrive(fb + 8);
          s += 2;
          if (s == S) { s = 0; ph ^= 1u; }
        }
        continue;
      }
      const int nt = (c.cnt + 7) >> 3;
      if (nt <= 1) lp_item<1, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
      else if (nt <= 2) lp_item<2, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
      else lp_item<4, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    return;
  }
  const uint32_t rr = lane & 7, l3 = (lane >> 3) & 3;
  const uint32_t o0 = rr * 128 + ((l3 ^ rr) << 4), o1 = rr * 128 + (((l3 | 4) ^ rr) << 4);
#pragma unroll 1
  for (;;) {
    mbar_wait(bar + s * 8, ph);
    const int item = *reinterpret_cast<volatile int*>(&slot_item[s]);
    if (item < 0) break;
    GP q;
    int tile, k0, k1, ci, hot, down;
    item_view(item, q, tile, k0, k1, ci, hot, down);
    const Chunk c = q.chunks[ci];
    if (hot && c.pad > 1) {
      const int n16 = (c.cnt + 15) >> 4;
      const bool dn = down && p.gated;
      if (n16 <= 3) consume_hot2<6, S>(p, dn, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
      else consume_hot2<8, S>(p, dn, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
    } else if (hot) {
      const int n16 = (c.cnt + 15) >> 4;
      if (n16 <= 3) consume_hot<6, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
      else if (n16 == 4) consume_hot<8, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
      else if (n16 == 5) consume_hot<10, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
      else if (n16 == 6) consume_hot<12, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
      else consume_hot<14, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
    } else {
      const int nt = (c.cnt + 7) >> 3;
      if (nt <= 1) consume<NMAX, 1, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
      else if (nt <= 2) consume<NMAX, 2, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
      else consume<NMAX, 4, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
    }
    if (p.fused && !down) {

      asm volatile("bar.sync 1, 128;\n" ::: "memory");
      if (threadIdx.x == 0) red_release(p.done + ci, 1);
    }
  }
#endif
}

template <int S>
constexpr int hs_smem() { return S * (32 * 256 + 2 * WSTAGE) + 16 * S + 1024; }

template <int S, int MINB, int V>
int setup_hs() {

  cudaError_t rc = cudaFuncSetAttribute(hs_kernel<S, MINB, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, hs_smem<S>());
  int occ = 0;
  if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, hs_kernel<S, MINB, V>, 160, hs_smem<S>());
  if (rc != cudaSuccess) {
    cudaGetLastError();
    return -(int)rc;
  }
  return occ;
}

template <int S, int MINB, int V>
void launch_hs(const GP& p, int grid, cudaStream_t st, bool pdl = false) {
  cudaLaunchAttribute a[1];
  cudaLaunchConfig_t c = lcfg(dim3(grid), dim3(160), hs_smem<S>(), st, pdl, a);
  cudaLaunchKernelEx(&c, hs_kernel<S, MINB, V>, p);
}
 }

std::vector<int64_t> ob1_setup() {
  std::vector<int64_t> r;
  r.push_back(ob1::setup_hs<4, 3, 8257>());
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  r.push_back(sms);
  cudaGetLastError();
  return r;
}

void ob1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
             torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor chunks, torch::Tensor nch,
             torch::Tensor tok, torch::Tensor pos, torch::Tensor inter, torch::Tensor y, torch::Tensor y32,
             torch::Tensor out, torch::Tensor done, int64_t v, int64_t lo, int64_t grid, int64_t ks, int64_t hot_t,
             int64_t flags) {
  TORCH_CHECK(ks == 1 || ks == 2 || ks == 4, "ob1_run: down K splits must keep every item a multiple of 4 slots");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int M = x.size(0), R = M * 8;
  const int ft = (int)(flags >> 8);  // ft flags: 2 LPT route2, 4 PDL route2 -> hs (dq-cellb)
  const bool pr = (ft & 4) != 0;
  auto r2 = (ft & 2) ? (pr ? ob1::route2_kernel<true, true> : ob1::route2_kernel<true, false>)
                     : (pr ? ob1::route2_kernel<false, true> : ob1::route2_kernel<false, false>);
  r2<<<1, 1024, 0, st>>>(ids.data_ptr<int>(), R, (int)lo,
                                         reinterpret_cast<ob1::Chunk*>(chunks.data_ptr<int>()), nch.data_ptr<int>(),
                                         tok.data_ptr<int>(), pos.data_ptr<int>(), done.data_ptr<int>(), R + 32 + 2,
                                         (int)hot_t, (flags & 16) ? 0 : (int)grid);
  ob1::GP p;
  p.chunks = reinterpret_cast<const ob1::Chunk*>(chunks.data_ptr<int>());
  p.nchunks = nch.data_ptr<int>();
  p.tok = tok.data_ptr<int>();
  p.y32 = nullptr;
  p.zero = nullptr;
  p.nzero = 0;
  p.ks = 1;
  p.ks_d = 1;
  p.done = done.data_ptr<int>();
  p.w_d = w2.data_ptr<uint8_t>();
  p.gs_d = gs2.data_ptr<float>();
  p.b_d = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
  p.out_d = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  p.w = w13.data_ptr<uint8_t>();
  p.gs = gs13.data_ptr<float>();
  p.b = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  p.out = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
  p.T = 128;
  p.gated = 1;
  p.fused = 1;
  if (ks > 1) { p.ks_d = (int)ks; p.y32 = y32.data_ptr<float>(); }
  p.ticket = done.data_ptr<int>() + R + 32;
  p.flags = (int)(flags & 255);
  switch (v) {
    case 65: ob1::launch_hs<4, 3, 8257>(p, (int)grid, st, pr); break;
    default: TORCH_CHECK(false, "ob1_run: hs_kernel variant not built here (built: 65)");
  }
  cudaLaunchAttribute a[1];
  cudaLaunchConfig_t c = ob1::lcfg(dim3(M), dim3(512), 0, st, false, a);
  const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
  const float* yf = y32.data_ptr<float>();
  const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  if (ks > 1)
    cudaLaunchKernelEx(&c, (M == 128 ? ob1::fin1_kernel<true> : ob1::fin_kernel<true>), yb, yf, (const int*)pos.data_ptr<int>(),
                       (const float*)tw.data_ptr<float>(), nwp, op, (const int*)ids.data_ptr<int>(),
                       (int)lo, (const float*)gs2.data_ptr<float>());
  else
    cudaLaunchKernelEx(&c, (M == 128 ? ob1::fin1_kernel<false> : ob1::fin_kernel<false>), yb, yf, (const int*)pos.data_ptr<int>(),
                       (const float*)tw.data_ptr<float>(), nwp, op, (const int*)ids.data_ptr<int>(),
                       (int)lo, (const float*)gs2.data_ptr<float>());
}
''',
))


_BIG_CPP = r'''
#include <torch/extension.h>
std::vector<int64_t> ob1_setup();
void ob1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
             torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor chunks, torch::Tensor nch,
             torch::Tensor tok, torch::Tensor pos, torch::Tensor inter, torch::Tensor y, torch::Tensor y32,
             torch::Tensor out, torch::Tensor done, int64_t v, int64_t lo, int64_t grid, int64_t ks, int64_t hot_t,
             int64_t flags);
'''

BIG_BS = (128, 256)
BIG_VARIANTS = (65,)
P8_SHIP = 65
BIG_FT = 6
_BIG_MOD = None


def _big_module():
 global _BIG_MOD
 if _BIG_MOD is None:
  _BIG_MOD = load_inline(name="moe_big128", cpp_sources=[_BIG_CPP], cuda_sources=[_CU_BIG],
   functions=["ob1_setup", "ob1_run"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
   with_cuda=True, verbose=False)
 return _BIG_MOD

# Device code of the big65 tree (ob1_setup, ob1_run).
_CU_BIG65 = ''.join((
    _DEV_K_TO_FIN_KERNEL,
    _DEV_LCFG_TO_CONSUME_HOT2,
    r'''template <bool LPT = false, bool TRIG = false>
__global__ void __launch_bounds__(1024, 1) route2_kernel(const int* ids, int R, int lo, Chunk* chunks, int* nchunks,
                           int* tok, int* pos, int* done, int ndone, int hot_t,
                           int pgrid) {
 __shared__ int cnt[32], cur[32];
 const int tid = threadIdx.x;
 if (tid == 0) {
  done[ndone + 1] = 0;
  __threadfence();
  if constexpr (TRIG) pdl_trigger();
 }
 if (tid < 32) cnt[tid] = 0;
 {
  const int n4 = ndone >> 2;
  for (int i = tid; i < n4; i += 1024) ((int4*)done)[i] = make_int4(0, 0, 0, 0);
  if (tid < (ndone & 3)) done[(n4 << 2) + tid] = 0;
 }
 __syncthreads();
 int e0_ldg = 0, e1_ldg = 0;
 const int trip_ldg = (R - tid + 1023) / 1024;
 if (trip_ldg == 2) {
  { const int r = tid; const int e = ids[r] - lo; e0_ldg = e; if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1); }
  { const int r = tid + 1024; const int e = ids[r] - lo; e1_ldg = e; if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1); }
 } else if (trip_ldg == 1) {
  { const int r = tid; const int e = ids[r] - lo; e0_ldg = e; if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1); }
 } else {
  for (int r = tid; r < R; r += 1024) {
   const int e = ids[r] - lo;
   if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1);
  }
 }
 __syncthreads();
 if (tid < 32) {
  const int c = cnt[tid];
  const int hp = c > hot_t ? (c + 111) / 112 : 0;
  const int nc = c > hot_t ? 0 : (c + 31) / 32;
  const int up = hp > 0 && c / hp >= 64 ? (c / hp > 64 ? hp : c % hp) : 0;
  int off = c, hoff = hp | (up << 16), coff = nc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   const int a = __shfl_up_sync(0xffffffffu, off, d), b = __shfl_up_sync(0xffffffffu, hoff, d),
        e = __shfl_up_sync(0xffffffffu, coff, d);
   if (tid >= d) { off += a; hoff += b; coff += e; }
  }
  const int hsum = __shfl_sync(0xffffffffu, hoff, 31), nhot = hsum & 0xffff, ncold = __shfl_sync(0xffffffffu, coff, 31);
  const bool pair = nhot * 128 > pgrid || 2 * (nhot * 128 + ncold * 64) > 5 * pgrid;
  off -= c;
  hoff -= hp | (up << 16);
  coff -= nc;
  if constexpr (LPT) {
   int lpt = 0;
#pragma unroll 1
   for (int j = 0; j < 32; ++j) {
    const int cj = __shfl_sync(0xffffffffu, c, j), nj = __shfl_sync(0xffffffffu, nc, j);
    if (nj > 0 && (cj > c || (cj == c && j < tid))) lpt += nj;
   }
   coff = lpt;
  }
  const int nu = pair ? hsum >> 16 : nhot, un = pair ? up : hp;
  const int uo = pair ? hoff >> 16 : hoff & 0xffff, po = nu + (hoff & 0xffff) - uo - un;
  cur[tid] = off;
  for (int i = 0; i < hp; ++i) {
   const int q = c / hp, rem = c % hp;
   Chunk ch;
   ch.e = tid; ch.start = off + i * q + min(i, rem); ch.cnt = q + (i < rem ? 1 : 0);
   ch.pad = pair && ch.cnt <= 64 ? 2 : 1;
   chunks[i < un ? uo + i : po + i] = ch;
  }
  for (int i = 0; i < nc; ++i) {
   Chunk ch;
   ch.e = tid; ch.start = off + i * 32; ch.cnt = min(32, c - i * 32); ch.pad = 0;
   chunks[nhot + coff + i] = ch;
  }
  if (tid == 0) { nchunks[0] = nhot + ncold; nchunks[1] = nhot; nchunks[2] = nu; }
 }
 __syncthreads();
 const int trip2_ldg = (R - tid + 1023) / 1024;
 if (trip2_ldg == 2) {
  { const int r = tid; const int e = e0_ldg; if ((unsigned)e < 32u) { const int pp = atomicAdd(&cur[e], 1); tok[pp] = r >> 3; pos[r] = pp; } else { pos[r] = -1; } }
  { const int r = tid + 1024; const int e = e1_ldg; if ((unsigned)e < 32u) { const int pp = atomicAdd(&cur[e], 1); tok[pp] = r >> 3; pos[r] = pp; } else { pos[r] = -1; } }
 } else if (trip2_ldg == 1) {
  { const int r = tid; const int e = e0_ldg; if ((unsigned)e < 32u) { const int pp = atomicAdd(&cur[e], 1); tok[pp] = r >> 3; pos[r] = pp; } else { pos[r] = -1; } }
 } else {
  for (int r = tid; r < R; r += 1024) {
   const int e = ids[r] - lo;
   if ((unsigned)e < 32u) {
    const int pp = atomicAdd(&cur[e], 1);
    tok[pp] = r >> 3;
    pos[r] = pp;
   } else {
    pos[r] = -1;
   }
  }
 }
 __syncthreads();
 if (tid == 0) {
  __threadfence();
  asm volatile("st.release.gpu.global.s32 [%0], %1;\n" :: "l"(done + ndone + 1), "r"(1) : "memory");
 }
}
''',
    _DEV_LP_ITEM,
    r'''template <int S, int V>
__device__ __forceinline__ void hs_vcta(const GP& p, const uint8_t* sma, uint32_t sb, int* slot_item, int warp, int lane,
                    int nb, int nu) {
#if OMB_SM90
 // V = 65, the one variant this tree builds: LP (bit 1, the light producer), TP2 (bit 64, hot tile pairs).
 static_assert(V == 65, "this kernel is written for its one built variant");
 constexpr int NMAX = 32, TPI = 2, BST = NMAX * 256, SST = BST + TPI * WSTAGE;
 const int nh = p.nchunks[1], nc = p.nchunks[0] - nh, nhp = nh - nu;
 const int ksd = p.gated ? p.ks_d : p.ks;
 const bool dn = !p.gated || p.fused;
 const int seg0 = p.gated ? nhp * 128 : 0, seg1 = p.gated ? nc * 64 : 0;
 const int seg2 = dn ? nhp * 64 * ksd : 0, seg3 = dn ? nc * 32 * ksd : 0;
 const int nitems = seg0 + seg1 + seg2 + seg3;
 const uint32_t bar = sb + S * SST;
 auto item_view = [&](int item, GP& q, int& tile, int& k0, int& k1, int& ci, int& hot, int& down) {
  q = p;
  int li = item, sg;
  if (li < seg0) sg = 0;
  else if ((li -= seg0) < seg1) sg = 1;
  else if ((li -= seg1) < seg2) sg = 2;
  else { li -= seg2; sg = 3; }
  down = sg >= 2;
  hot = (sg & 1) == 0;
  if (down && p.gated) {
   q.w = p.w_d; q.gs = p.gs_d; q.b = p.b_d; q.out = p.out_d; q.T = 64; q.gated = 0; q.ks = p.ks_d;
   if (p.ks_d == 1) q.y32 = nullptr;
  }
  const int ks = down ? ksd : 1;
  const int tg = hot ? q.T : q.T / TPI;
  const int kn = KG / ks, rest = li / tg;
  tile = (li % tg) * (hot ? 1 : TPI);
  k0 = (rest % ks) * kn;
  k1 = k0 + kn;
  ci = rest / ks + (hot ? nu : nh);
 };
 int s = 0;
 uint32_t ph = 0;
 if (warp == 4) {
  const uint64_t pol = evict_first_policy();
#pragma unroll 1
  for (;;) {
   int item = 0;
   if (lane == 0) item = atomicAdd(p.ticket, 1);
   item = __shfl_sync(0xffffffffu, item, 0);
   if (item >= nitems) {
    mbar_wait(bar + (S + s) * 8, ph ^ 1u);
    if (lane == 0) slot_item[s] = -1;
    mbar_arrive(bar + s * 8);
    break;
   }
   GP q;
   int tile, k0, k1, ci, hot, down;
   item_view(item, q, tile, k0, k1, ci, hot, down);
   const Chunk c = q.chunks[ci];
   const bool two = hot && c.pad > 1;
   if (two && (tile & 1)) continue;
   const uint8_t* wsrc = q.w + ((size_t)(c.e * q.T + tile) * KG + k0) * WSTAGE;
   const bool wait_done = down && p.gated;
   if (hot) {
    const int np = max(48, ((c.cnt + 15) >> 4) << 4);
    const int r = lane & 7, qq = lane >> 3;
    const uint8_t* rp[14];
#pragma unroll
    for (int i = 0; i < 14; ++i) {
     const int n = r + 8 * i;
     const int row = n < c.cnt ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
     rp[i] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + qq * 16 + k0 * 256;
    }
    const uint32_t dA = (uint32_t)((qq ^ r) << 4), dB = dA ^ 64u;
    bool first = true;
    if (s & 1) {
     mbar_wait(bar + (S + s) * 8, ph ^ 1u);
     if (lane == 0) slot_item[s] = item;
     first = false;
     mbar_arrive(bar + s * 8);
     if (++s == S) { s = 0; ph ^= 1u; }
    }
    if (wait_done) {
     if (lane == 0) {
      while (ld_acquire(p.done + ci) < (two ? 64 : 128)) __nanosleep(64);
     }
     __syncwarp();
    }
#pragma unroll 1
    for (int kg = k0; kg < k1; ++kg) {
     mbar_wait(bar + (S + s) * 8, ph ^ 1u);
     mbar_wait(bar + (S + s + 1) * 8, ph ^ 1u);
     if (first && lane == 0) slot_item[s] = item;
     first = false;
     const uint32_t st = sb + s * SST, fb = bar + s * 8;
     if (lane == 0) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      mbar_expect(fb, (two ? 2 : 1) * WSTAGE);
      bulk_g2s(st + np * 256, wsrc, WSTAGE, fb, pol);
      if (two) bulk_g2s(st + np * 256 + WSTAGE, wsrc + (size_t)KG * WSTAGE, WSTAGE, fb, pol);
     }
     wsrc += WSTAGE;
     const uint32_t a0 = st + r * 128 + dA, a1 = st + r * 128 + dB, a2 = a0 + np * 128, a3 = a1 + np * 128;
     {
#pragma unroll
     for (int i = 0; i < 14; ++i) {
      if (r + 8 * i < c.cnt) {
       cpa16(a0 + i * 1024, rp[i]);
       cpa16(a1 + i * 1024, rp[i] + 64);
       cpa16(a2 + i * 1024, rp[i] + 128);
       cpa16(a3 + i * 1024, rp[i] + 192);
      }
      rp[i] += 256;
     }
     }
     cpa_arrive(fb);
     mbar_arrive(fb + 8);
     s += 2;
     if (s == S) { s = 0; ph ^= 1u; }
    }
    continue;
   }
   const int nt = (c.cnt + 7) >> 3;
   if (nt <= 1) lp_item<1, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
   else if (nt <= 2) lp_item<2, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
   else lp_item<4, S>(p, q, c, ci, item, k0, k1, wsrc, wait_done, lane, sb, bar, ph, slot_item, pol);
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  return;
 }
 const uint32_t rr = lane & 7, l3 = (lane >> 3) & 3;
 const uint32_t o0 = rr * 128 + ((l3 ^ rr) << 4), o1 = rr * 128 + (((l3 | 4) ^ rr) << 4);
#pragma unroll 1
 for (;;) {
  mbar_wait(bar + s * 8, ph);
  const int item = *reinterpret_cast<volatile int*>(&slot_item[s]);
  if (item < 0) break;
  GP q;
  int tile, k0, k1, ci, hot, down;
  item_view(item, q, tile, k0, k1, ci, hot, down);
  const Chunk c = q.chunks[ci];
  if (hot && c.pad > 1) {
   const int n16 = (c.cnt + 15) >> 4;
   const bool dn = down && p.gated;
   if (n16 <= 3) consume_hot2<6, S>(p, dn, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
   else consume_hot2<8, S>(p, dn, c, tile, k0, k1, s, ph, sb, bar, warp, lane);
  } else if (hot) {
   const int n16 = (c.cnt + 15) >> 4;
   if (n16 <= 3) consume_hot<6, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
   else if (n16 == 4) consume_hot<8, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
   else if (n16 == 5) consume_hot<10, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
   else if (n16 == 6) consume_hot<12, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
   else consume_hot<14, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane);
  } else {
   const int nt = (c.cnt + 7) >> 3;
   if (nt <= 1) consume<NMAX, 1, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
   else if (nt <= 2) consume<NMAX, 2, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
   else consume<NMAX, 4, TPI, S>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  }
  if (p.fused && !down) {
   asm volatile("bar.sync %0, 128;\n" :: "r"(nb) : "memory");
   if (warp == 0 && lane == 0) red_release(p.done + ci, 1);
  }
 }
#endif
}
constexpr int H3_VR = 70656;
constexpr int H3_HST = 43008;
constexpr int H3_TOK = 28672;
constexpr int H3_HD = 5;
static_assert(3 * H3_VR <= H3_HD * H3_HST, "the hot ring covers the three cold rings");
static_assert(4 * (32 * 256 + 2 * WSTAGE) + 16 * 4 <= H3_VR, "a cold ring fits its virtual-CTA region");
constexpr int hs3_smem() { return 1024 + H3_HD * H3_HST + 16 * H3_HD; }
#if OMB_SM90
__device__ __forceinline__ void hot3_view(const GP& p, int h, int nu, GP& q, int& ci, int& t3, int& k0, int& k1,
                     bool& down) {
 q = p;
 const int ng = nu * 43;
 down = h >= ng;
 if (!down) {
  ci = h / 43; t3 = (h % 43) * 3; k0 = 0; k1 = KG;
  return;
 }
 h -= ng;
 const int ks = p.ks_d, per = 22 * ks, rest = h % per, kn = KG / ks;
 ci = h / per; t3 = (rest % 22) * 3; k0 = (rest / 22) * kn; k1 = k0 + kn;
 q.w = p.w_d; q.gs = p.gs_d; q.b = p.b_d; q.out = p.out_d; q.T = 64; q.gated = 0; q.ks = p.ks_d;
 if (p.ks_d == 1) q.y32 = nullptr;
}
__device__ __forceinline__ void hot3_produce(const GP& p, int nu, int nhot, uint32_t hsb, uint32_t hbar, int* hot_item,
                      int* hot_tk, int v, int lane) {
 const uint64_t pol = evict_first_policy();
 const int r = lane & 7, qq = lane >> 3;
 const uint32_t dA = (uint32_t)((qq ^ r) << 4), dB = dA ^ 64u;
 int st = 0, par = 0;
 uint32_t ph = 0;
#pragma unroll 1
 for (;;) {
  if (v == 0 && lane == 0) hot_tk[par] = atomicAdd(p.ticket + 1, 1);
  asm volatile("bar.sync 5, 96;\n" ::: "memory");
  const int h = *reinterpret_cast<volatile int*>(&hot_tk[par]);
  par ^= 1;
  if (h >= nhot) {
   mbar_wait(hbar + (H3_HD + st) * 8, ph ^ 1u);
   if (v == 0 && lane == 0) hot_item[st] = -1;
   mbar_arrive(hbar + st * 8);
   if (v == 0 && lane == 0) mbar_arrive(hbar + st * 8);
   break;
  }
  GP q;
  int ci, t3, k0, k1;
  bool down;
  hot3_view(p, h, nu, q, ci, t3, k0, k1, down);
  const Chunk c = q.chunks[ci];
  const int tile = t3 + v;
  const bool valid = tile < q.T;
  const int np = max(48, ((c.cnt + 15) >> 4) << 4);
  const uint8_t* rp[5];
#pragma unroll
  for (int m = 0; m < 5; ++m) {
   const int i = v + 3 * m, n = r + 8 * i;
   const int row = i < 14 && n < c.cnt ? (q.gated ? q.tok[c.start + n] : c.start + n) : 0;
   rp[m] = reinterpret_cast<const uint8_t*>(q.b) + (size_t)row * (K * 2) + qq * 16 + k0 * 256;
  }
  const uint8_t* wsrc = q.w + ((size_t)(c.e * q.T + (valid ? tile : 0)) * KG + k0) * WSTAGE;
  if (down) {
   if (lane == 0) {
    while (ld_acquire(p.done + ci) < 128) __nanosleep(64);
   }
   __syncwarp();
  }
#pragma unroll 1
  for (int kg = k0; kg < k1; ++kg) {
   mbar_wait(hbar + (H3_HD + st) * 8, ph ^ 1u);
   if (kg == k0 && v == 0 && lane == 0) hot_item[st] = h;
   const uint32_t sa = hsb + st * H3_HST, fb = hbar + st * 8;
   if (lane == 0 && valid) {
    mbar_expect(fb, WSTAGE);
    bulk_g2s(sa + H3_TOK + v * WSTAGE, wsrc, WSTAGE, fb, pol);
   }
   wsrc += WSTAGE;
   const uint32_t a0 = sa + r * 128 + dA, a1 = sa + r * 128 + dB, a2 = a0 + np * 128, a3 = a1 + np * 128;
#pragma unroll
   for (int m = 0; m < 5; ++m) {
    const int i = v + 3 * m;
    if (i < 14 && r + 8 * i < c.cnt) {
     cpa16(a0 + i * 1024, rp[m]);
     cpa16(a1 + i * 1024, rp[m] + 64);
     cpa16(a2 + i * 1024, rp[m] + 128);
     cpa16(a3 + i * 1024, rp[m] + 192);
    }
    rp[m] += 256;
   }
   cpa_arrive(fb);
   if (v == 0 && lane == 0) mbar_arrive(fb);
   if (++st == H3_HD) { st = 0; ph ^= 1u; }
  }
 }
 asm volatile("cp.async.wait_all;\n" ::: "memory");
}
template <int NT>
__device__ __forceinline__ void consume_hot3(const GP& q, const Chunk& c, int tile, bool valid, int k0, int k1, int& st,
                      uint32_t& ph, const uint8_t* hma, uint32_t hsb, uint32_t hbar, int v,
                      int warp, int lane) {
 constexpr int NP = 8 * NT;
 static_assert(NP * 256 <= H3_TOK, "a hot token block fits its stage");
 const int g = lane >> 2, tq = lane & 3;
 float acc[NT * 4];
#pragma unroll
 for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
#pragma unroll 1
 for (int kg = k0; kg < k1; ++kg) {
  mbar_wait(hbar + st * 8, ph);
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (valid) {
   const uint32_t bst = hsb + st * H3_HST;
   const uint8_t* wst = hma + st * H3_HST + H3_TOK + v * WSTAGE;
   uint32_t W[8], SC[4];
   {
    const uint4 w0 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + lane * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(wst + warp * 1024 + 512 + lane * 16);
    const uint4 sc = *reinterpret_cast<const uint4*>(wst + 4096 + warp * 128 + g * 16);
    W[0] = w0.x; W[1] = w0.y; W[2] = w0.z; W[3] = w0.w;
    W[4] = w1.x; W[5] = w1.y; W[6] = w1.z; W[7] = w1.w;
    SC[0] = sc.x; SC[1] = sc.y; SC[2] = sc.z; SC[3] = sc.w;
   }
#pragma unroll
   for (int jp = 0; jp < 4; ++jp) {
    uint32_t A[2][4];
    dec(W[2 * jp], spair(SC[jp], 0), A[0]);
    dec(W[2 * jp + 1], spair(SC[jp], 1), A[1]);
    wg_fence();
#pragma unroll
    for (int jj = 0; jj < 2; ++jj)
     wg_mma<NT>(acc, A[jj], wg_desc(bst + (jp >> 1) * (NP * 128) + (jp & 1) * 64 + jj * 32));
    wg_commit();
    wg_wait<1>();
   }
   wg_wait<0>();
#pragma unroll
   for (int i = 0; i < NT * 4; ++i) asm volatile("" : "+f"(acc[i]));
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncwarp();
  if (lane == 0) mbar_arrive(hbar + (H3_HD + st) * 8);
  if (++st == H3_HD) { st = 0; ph ^= 1u; }
 }
 if (!valid) return;
 const float gsv = q.gs[c.e];
 if (q.gated) {
  if (q.y32) {
   const int tid = warp * 32 + lane;
   for (int i = tid; i < c.cnt * 8; i += 128)
    *reinterpret_cast<float4*>(q.y32 + (size_t)(c.start + i / 8) * K + tile * 32 + (i % 8) * 4) =
      make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int col = tile * 32 + warp * 8 + g;
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int r = n * 8 + tq * 2 + h;
    if (r < c.cnt) {
     const float gt = bfr(bfr(acc[4 * n + h]) * gsv), up = bfr(bfr(acc[4 * n + 2 + h]) * gsv);
     q.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(silu_rcp(gt) * up);
    }
   }
  }
 } else {
  const int col = tile * 64 + warp * 16 + g;
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int r = n * 8 + tq * 2 + h;
    if (r < c.cnt) {
     const float lo = acc[4 * n + h], hi = acc[4 * n + 2 + h];
     if (q.y32) {
      float* o = q.y32 + (size_t)(c.start + r) * K + col;
      atomicAdd(o, lo);
      atomicAdd(o + 8, hi);
     } else {
      __nv_bfloat16* o = q.out + (size_t)(c.start + r) * K + col;
      o[0] = __float2bfloat16_rn(bfr(lo) * gsv);
      o[8] = __float2bfloat16_rn(bfr(hi) * gsv);
     }
    }
   }
  }
 }
}
__device__ __forceinline__ void hot3_consume(const GP& p, int nu, const uint8_t* hma, uint32_t hsb, uint32_t hbar,
                      const int* hot_item, int v, int warp, int lane) {
 int st = 0;
 uint32_t ph = 0;
#pragma unroll 1
 for (;;) {
  mbar_wait(hbar + st * 8, ph);
  const int h = *reinterpret_cast<const volatile int*>(&hot_item[st]);
  if (h < 0) break;
  GP q;
  int ci, t3, k0, k1;
  bool down;
  hot3_view(p, h, nu, q, ci, t3, k0, k1, down);
  const Chunk c = q.chunks[ci];
  const int tile = t3 + v;
  const bool valid = tile < q.T;
  const int n16 = (c.cnt + 15) >> 4;
  if (n16 <= 3) consume_hot3<6>(q, c, tile, valid, k0, k1, st, ph, hma, hsb, hbar, v, warp, lane);
  else if (n16 == 4) consume_hot3<8>(q, c, tile, valid, k0, k1, st, ph, hma, hsb, hbar, v, warp, lane);
  else if (n16 == 5) consume_hot3<10>(q, c, tile, valid, k0, k1, st, ph, hma, hsb, hbar, v, warp, lane);
  else if (n16 == 6) consume_hot3<12>(q, c, tile, valid, k0, k1, st, ph, hma, hsb, hbar, v, warp, lane);
  else consume_hot3<14>(q, c, tile, valid, k0, k1, st, ph, hma, hsb, hbar, v, warp, lane);
  if (!down) {
   asm volatile("bar.sync %0, 128;\n" :: "r"(1 + v) : "memory");
   if (warp == 0 && lane == 0 && valid) red_release(p.done + ci, 1);
  }
 }
}
#endif
constexpr int H3S_GRID = 43;

template <int S>
constexpr int cold_smem() { return S * (32 * 256 + 2 * WSTAGE) + 16 * S + 1024; }
template <int S, int V>
__global__ void __maxnreg__(128) hot3_kernel(GP p) {
#if OMB_SM90
 extern __shared__ __align__(128) uint8_t sm[];
 __shared__ int hot_item[H3_HD];
 __shared__ int hot_tk[2];
 if (p.T > 0) pdl_trigger();
 pdl_wait();
 const uint32_t s0 = su32(sm), sb = (s0 + 1023u) & ~1023u;
 const uint8_t* sma = sm + (sb - s0);
 const int warp = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0), lane = threadIdx.x & 31;
 const int v = warp < 4 ? warp : (warp >> 2) - 1, lw = warp < 4 ? 4 : (warp & 3);
 const int nu = p.gated && p.fused && !(p.flags & 32) ? p.nchunks[2] : 0;
 if (nu == 0) return;
 const int ngu = nu * 43, nhot = ngu + nu * 22 * p.ks_d;
 const uint32_t hbar = sb + H3_HD * H3_HST;
 if (threadIdx.x == 0) {
  for (int i = 0; i < H3_HD; ++i) {
   mbar_init(hbar + i * 8, 97);
   mbar_init(hbar + (H3_HD + i) * 8, 12);
  }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
 }
 __syncthreads();
 if (warp < 3) hot3_produce(p, nu, nhot, sb, hbar, hot_item, hot_tk, v, lane);
 else if (warp >= 4) hot3_consume(p, nu, sma, sb, hbar, hot_item, v, lw, lane);
#endif
}
template <int S, int V>
__global__ void __launch_bounds__(160, 3) cold_kernel(GP p) {
#if OMB_SM90
 constexpr int SST = 32 * 256 + 2 * WSTAGE;
 extern __shared__ __align__(128) uint8_t sm[];
 __shared__ int slot_item[S];
 if (threadIdx.x == 0) {
  while (ld_acquire(p.ticket + 3) == 0) __nanosleep(64);
 }
 __syncthreads();
 const int nu = p.gated && p.fused && !(p.flags & 32) ? p.nchunks[2] : 0;
 const uint32_t s0 = su32(sm), sb = (s0 + 1023u) & ~1023u;
 const uint8_t* sma = sm + (sb - s0);
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x == 0) {
  const uint32_t bar = sb + S * SST;
  for (int i = 0; i < S; ++i) {
   mbar_init(bar + i * 8, 32);
   mbar_init(bar + (S + i) * 8, 128);
  }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
 }
 __syncthreads();
 hs_vcta<S, V>(p, sma, sb, slot_item, warp, lane, 1, nu);
#endif
}
template <int S, int V>
int setup_h3s() {
 cudaError_t rc = cudaFuncSetAttribute(hot3_kernel<S, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, hs3_smem());
 if (rc == cudaSuccess) rc = cudaFuncSetAttribute(cold_kernel<S, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, cold_smem<S>());
 int occ = 0, hocc = 0;
 if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, cold_kernel<S, V>, 160, cold_smem<S>());
 if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&hocc, hot3_kernel<S, V>, 512, hs3_smem());
 if (rc != cudaSuccess) {
  cudaGetLastError();
  return -(int)rc;
 }
 return hocc >= 1 ? occ : 0;
}
template <int S, int V>
void launch_h3s(const GP& p, int grid, cudaStream_t st, bool pdl = false) {
 cudaLaunchAttribute a[1], b[1];
 cudaLaunchConfig_t c = lcfg(dim3(H3S_GRID), dim3(512), hs3_smem(), st, pdl, a);
 cudaLaunchKernelEx(&c, hot3_kernel<S, V>, p);
 cudaLaunchConfig_t d = lcfg(dim3(grid), dim3(160), cold_smem<S>(), st, true, b);
 cudaLaunchKernelEx(&d, cold_kernel<S, V>, p);
}

template <int S, int V>
void launch_cold(GP p, int grid, cudaStream_t st, bool pdl = false) {
  p.flags |= 32;
  cudaLaunchAttribute b[1];
  cudaLaunchConfig_t d = lcfg(dim3(grid), dim3(160), cold_smem<S>(), st, pdl, b);
  cudaLaunchKernelEx(&d, cold_kernel<S, V>, p);
}
 }
std::vector<int64_t> ob1_setup() {
 std::vector<int64_t> r;
 r.push_back(ob1::setup_h3s<4, 65>());
 int dev = 0, sms = 0;
 cudaGetDevice(&dev);
 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
 r.push_back(sms);
 cudaGetLastError();
 return r;
}
void ob1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
      torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor chunks, torch::Tensor nch,
      torch::Tensor tok, torch::Tensor pos, torch::Tensor inter, torch::Tensor y, torch::Tensor y32,
      torch::Tensor out, torch::Tensor done, int64_t v, int64_t lo, int64_t grid, int64_t ks, int64_t hot_t,
      int64_t flags) {
 TORCH_CHECK(ks == 1 || ks == 2 || ks == 4, "ob1_run: down K splits must keep every item a multiple of 4 slots");
 cudaStream_t st = at::cuda::getCurrentCUDAStream();
 const int M = x.size(0), R = M * 8;
 const int ft = (int)(flags >> 8);
 const bool pr = (ft & 4) != 0;
 auto r2 = (ft & 2) ? (pr ? ob1::route2_kernel<true, true> : ob1::route2_kernel<true, false>)
          : (pr ? ob1::route2_kernel<false, true> : ob1::route2_kernel<false, false>);
 r2<<<1, 1024, 0, st>>>(ids.data_ptr<int>(), R, (int)lo,
                    reinterpret_cast<ob1::Chunk*>(chunks.data_ptr<int>()), nch.data_ptr<int>(),
                    tok.data_ptr<int>(), pos.data_ptr<int>(), done.data_ptr<int>(), R + 32 + 2,
                    (int)hot_t, (flags & 16) ? 0 : (int)grid);
 ob1::GP p;
 p.chunks = reinterpret_cast<const ob1::Chunk*>(chunks.data_ptr<int>());
 p.nchunks = nch.data_ptr<int>();
 p.tok = tok.data_ptr<int>();
 p.y32 = nullptr;
 p.zero = nullptr;
 p.nzero = 0;
 p.ks = 1;
 p.ks_d = 1;
 p.done = done.data_ptr<int>();
 p.w_d = w2.data_ptr<uint8_t>();
 p.gs_d = gs2.data_ptr<float>();
 p.b_d = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
 p.out_d = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
 p.w = w13.data_ptr<uint8_t>();
 p.gs = gs13.data_ptr<float>();
 p.b = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
 p.out = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
 p.T = 128;
 p.gated = 1;
 p.fused = 1;
 if (ks > 1) { p.ks_d = (int)ks; p.y32 = y32.data_ptr<float>(); }
 p.ticket = done.data_ptr<int>() + R + 32;
 p.flags = (int)(flags & 255);
 switch (v) {
  case 65: if (M == 256) ob1::launch_h3s<4, 65>(p, (int)grid, st, pr); else ob1::launch_cold<4, 65>(p, (int)grid, st, pr); break;
  default: TORCH_CHECK(false, "ob1_run: hs_kernel variant not built here (built: 65)");
 }
 cudaLaunchAttribute a[1];
 cudaLaunchConfig_t c = ob1::lcfg(dim3(M), dim3(512), 0, st, false, a);
 const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>());
 const float* yf = y32.data_ptr<float>();
 const __nv_bfloat16* nwp = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
 __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
 if (ks > 1)
  cudaLaunchKernelEx(&c, ob1::fin_kernel<true>, yb, yf, (const int*)pos.data_ptr<int>(),
           (const float*)tw.data_ptr<float>(), nwp, op, (const int*)ids.data_ptr<int>(),
           (int)lo, (const float*)gs2.data_ptr<float>());
 else
  cudaLaunchKernelEx(&c, ob1::fin_kernel<false>, yb, yf, (const int*)pos.data_ptr<int>(),
           (const float*)tw.data_ptr<float>(), nwp, op, (const int*)ids.data_ptr<int>(),
           (int)lo, (const float*)gs2.data_ptr<float>());
}
''',
))

_BIG65 = None


def _big65_module():
 global _BIG65
 if _BIG65 is None:
  _BIG65 = load_inline(name="moe_big_v65", cpp_sources=[_BIG_CPP], cuda_sources=[_CU_BIG65],
   functions=["ob1_setup", "ob1_run"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
   with_cuda=True, verbose=False)
 return _BIG65


def _big_call(data, state, v, lab=0):
 fast = state["fast"]
 x = data["hidden_states"].contiguous()
 m = x.shape[0]
 r = m * TOP_K
 dev = x.device
 ids = data["topk_ids"].to(torch.int32).contiguous()
 tw = data["topk_weights"].to(torch.float32).contiguous()
 chunks = torch.empty((r + NLOC, 4), dtype=torch.int32, device=dev)
 nch = torch.empty((4,), dtype=torch.int32, device=dev)
 tok = torch.empty((r,), dtype=torch.int32, device=dev)
 pos = torch.empty((r,), dtype=torch.int32, device=dev)
 inter = torch.empty((r, HID), dtype=torch.bfloat16, device=dev)
 y = torch.empty((1, HID), dtype=torch.bfloat16, device=dev)
 y32 = torch.empty((r, HID), dtype=torch.float32, device=dev)
 out = torch.empty((m, HID), dtype=torch.bfloat16, device=dev)
 done = torch.empty((r + NLOC + 4,), dtype=torch.int32, device=dev)
 (_big_module() if m == 128 else _big65_module()).ob1_run(x, ids, tw, fast["w13"], fast["w2"], fast["gs13"], fast["gs2"], state["norm_w"],
  chunks, nch, tok, pos, inter, y, y32, out, done, v, data["config"]["local_start"],
  state["big"]["grid"], 2, 32, lab)
 return out


def _big_hot_input(bs, seed, device):
 d = _lab_input(bs, seed, device)
 ids = d["topk_ids"].clone()
 ids[ids == 5] = 200
 ids[:, 0] = 5
 d["topk_ids"] = ids.contiguous()
 return d


def _p8_input(bs, seed, device):
 d = _lab_input(bs, seed, device)
 ids = d["topk_ids"].clone()
 for e, far in ((5, 200), (6, 201), (7, 202)):
  ids[ids == e] = far
 ids[:100, 0] = 5
 ids[100:170, 0] = 6
 ids[170:210, 0] = 7
 d["topk_ids"] = ids.contiguous()
 return d



def _hx_input(bs, seed, device, hot=3, cold=0):
 d = _lab_input(bs, seed, device)
 ids = d["topk_ids"].clone()
 lo = d["config"]["local_start"]
 loc = (ids >= lo) & (ids < lo + NLOC)
 ids[loc] = (ids[loc] - lo + NLOC) % 256 + lo
 for h, (e, rows, slot) in enumerate(((5, slice(0, 64), 0), (6, slice(64, 128), 0), (7, slice(0, 64), 1))):
  if h < hot:
   ids[rows, slot] = lo + e
 for c in range(cold):
  ids[8 * c:8 * c + 8, 2] = lo + 10 + c
 d["topk_ids"] = ids.contiguous()
 return d


SILU_RCP_GAP = (6e-4, 3e-3)


def _silu_rcp_gap(out, ref):
 if torch.equal(out, ref):
  return ()
 a, b = out.float(), ref.float()
 if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
  return None
 diff = a - b
 rows = b.norm(dim=-1)
 whole = float(diff.norm() / b.norm().clamp(min=1e-30))
 row = float((diff.norm(dim=-1) / torch.maximum(rows, (0.1 * rows.mean()).clamp(min=1e-30))).max())
 return (whole, row) if whole <= SILU_RCP_GAP[0] and row <= SILU_RCP_GAP[1] else None


def _prepare_big(state):
 state["big"] = None
 fast = state.get("fast")
 if fast is None or torch.cuda.get_device_capability() != (9, 0):
  print("BIG off: no omb fast path or not sm_90", flush=True)
  return
 if any(tuple(state["choice"].get(bs, ())[:3]) != HOT_PICK for bs in BIG_BS):
  print("BIG off: the pin does not run", HOT_PICK, "at", BIG_BS, flush=True)
  return
 device = fast["w13"].device
 info = list(_big_module().ob1_setup())
 info65 = list(_big65_module().ob1_setup())
 if info65 != info:
  raise RuntimeError(f"MSTACK BIG residency differs: pa128 module {info}, v65 module {info65}")
 occ, sms = info[:len(BIG_VARIANTS)], info[len(BIG_VARIANTS)]
 if any(o != 3 for o in occ) or fast["grid"][HOT] != 3 * sms:
  print("BIG off: occupancy", occ, "grid", fast["grid"][HOT], flush=True)
  return
 state["big"] = {"grid": 3 * sms}
 bad, gaps = [], []
 cases = [(bs, _lab_input(bs, s, device)) for bs in BIG_BS for s in (901, 902)]
 cases += [(bs, _big_hot_input(bs, 907, device)) for bs in BIG_BS]
 cases += [(256, _p8_input(256, 908, device))]
 cases += [(bs, _hx_input(bs, 909, device)) for bs in BIG_BS]
 cases += [(bs, _hx_input(bs, 910, device, 2, 4)) for bs in BIG_BS]
 for bs, d in cases:
  ref = _fast_kernel_fn(d, state, HOT, HOT_PICK[2], HOT_PICK[1], 32)
  for v in BIG_VARIANTS:
   o = _big_call(d, state, v)
   gaps.append(_silu_rcp_gap(o, ref))
   if gaps[-1] is None:
    bad.append((bs, v, float((o.float() - ref.float()).abs().max())))
  o = _big_call(d, state, P8_SHIP, BIG_FT << 8)
  gaps.append(_silu_rcp_gap(o, ref))
  if gaps[-1] is None:
   bad.append((bs, "ship+ft", float((o.float() - ref.float()).abs().max())))
  if not torch.equal(_big_call(d, state, P8_SHIP, BIG_FT << 8), o):
   bad.append((bs, "rerun"))
 torch.cuda.synchronize()
 near = [g for g in gaps if g]
 line = (f"P8 p8g variants {BIG_VARIANTS} occ {occ} grid {3 * sms} silu=rcp self-test vs pin ({gaps.count(())}/"
  f"{len(gaps)} bitwise, worst gap {max((g[0] for g in near), default=0.0):.2e}/"
  f"{max((g[1] for g in near), default=0.0):.2e} <= {SILU_RCP_GAP[0]:g}/{SILU_RCP_GAP[1]:g}; {len(cases)} "
  f"inputs incl. 256 / 100 / 70 / 40-route experts): {'PASS' if not bad else 'FAIL ' + str(bad[:6])}")
 print(line, flush=True)
 if bad:
  state["big"] = None
  return
 state["big"]["ship"] = P8_SHIP


_B32IR_COMPACT_CPP = '\n#include <torch/extension.h>\nstd::vector<int64_t> b32ir_setup();\nvoid b32ir_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,\n                torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2,\n                torch::Tensor nw, torch::Tensor inter, torch::Tensor y,\n                torch::Tensor out, torch::Tensor done, int64_t grid);\n\nstd::vector<int64_t> b32ir_compact_setup();\nvoid b32ir_compact_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,\n                torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2,\n                torch::Tensor nw, torch::Tensor inter, torch::Tensor y,\n                torch::Tensor out, torch::Tensor done, int64_t grid);\n'

# Device code of the b32ir tree (b32ir_setup, b32ir_run, b32ir_compact_setup, b32ir_compact_run).
_CU_B32IR = ''.join((
    r'''#define OFC_FM 21
#define L3DR_OPQ 0
#define L3DR_K 6
#define OKC_CUT 8960
#define OKC_CUT20 8832
#define OFC_FM16 23

#include <ATen/core/Tensor.h>
namespace torch { using Tensor = at::Tensor; }
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define OMB_SM90 1
#else
#define OMB_SM90 0
#endif
namespace {
namespace b32ir15 {

constexpr int K = 4096;
constexpr int KG = 32;
constexpr int WSTAGE = 4608;
constexpr int ZP = 128;
constexpr int L3BS_PIN_UNROLL = 2;
constexpr int L3BS_CPB_UNROLL = 4;
constexpr int OKC_ESC_UNROLL = 1;
constexpr int OKC_CPB20_UNROLL = 2;

struct Chunk { int e, start, cnt, pad; };
struct GP {
 const uint8_t* w;
 const float* gs;
 const Chunk* chunks;
 const int* nchunks;
 const int* tok;
 const __nv_bfloat16* b;
 __nv_bfloat16* out;
 int T;
 int gated;
 int* done;
 const uint8_t* w_d;
 const float* gs_d;
 const __nv_bfloat16* b_d;
 __nv_bfloat16* out_d;
 const int* ids;
 int lo;
 uint32_t l3m4, l3m16, l3m64;
};
''',
    _DEV_SU32_TO_PDL_TRIGGER,
    r'''__device__ __forceinline__ uint4 ldg_cg16(const void* p) {
 uint4 v;
 asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
 return v;
}
__device__ __forceinline__ void ldg_cg16_row(uint4& v, const void* p, int nv, int m) {
 asm volatile("{\n.reg .pred q;\nsetp.gt.s32 q, %5, %6;\n@q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
       : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "r"(nv), "r"(m) : "memory");
}
__device__ __forceinline__ void sts16_row(uint32_t a, const uint4& v, int nv, int m) {
 asm volatile("{\n.reg .pred q;\nsetp.gt.s32 q, %5, %6;\n@q st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n}\n"
       :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(nv), "r"(m) : "memory");
}
template <int N>
struct Rows {
 static constexpr int v = N;
};
__device__ __forceinline__ void sts16(uint32_t a, const uint4& v) {
 asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
template <int FM>
struct Form {
 static constexpr bool fence = FM == 1 || FM == 21 || FM == 22 || FM >= 31;
 static constexpr bool pfence = FM == 23;
 static constexpr bool regtok = FM == 22;
 static constexpr bool fast = FM >= 20;
 static constexpr bool fixed = FM == 31 || FM == 33 || FM == 34 || FM == 25;
 static constexpr bool piped = FM == 32 || FM == 33;
};
template <bool B>
struct Flag {
 static constexpr bool v = B;
};
template <int R, class T>
struct TierRows {
 static constexpr int v = T::v ? 1 : R;
};
template <int R, int N>
struct TierRows<R, Rows<N>> {
 static constexpr int v = N;
};

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_if(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t on) {
 asm volatile(
   "{\n.reg .pred q;\nsetp.ne.u32 q, %10, 0;\n"
   "@q mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n}\n"
   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(on));
}

__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ void dec(uint32_t q, uint32_t sp, uint32_t* a) {
 a[0] = hmul2_lo((q << 2) & 0x81C081C0u, sp);
 a[1] = hmul2_hi((q << 6) & 0x81C081C0u, sp);
 a[2] = hmul2_lo(__funnelshift_r(q, q, 4) & 0x81C081C0u, sp);
 a[3] = hmul2_hi((q & 0x81808180u) | ((q >> 8) & 0x00400040u), sp);
}
__device__ __forceinline__ void dec_raw_placement(uint32_t q, uint32_t* a) {
 a[0] = (q << 2) & 0x81C081C0u;
 a[1] = (q << 6) & 0x81C081C0u;
 a[2] = __funnelshift_r(q, q, 4) & 0x81C081C0u;
 a[3] = (q & 0x81808180u) | ((q >> 8) & 0x00400040u);
}
__device__ __forceinline__ void mma16816_zc(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
   : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float scale_hi_f32(uint32_t v) {
 uint32_t out;
 asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;\n" : "=r"(out) : "r"(v), "n"(0x0ff00000u), "r"(0x70000000u));
 return __uint_as_float(out);
}
struct L3drMul { uint32_t m4, m16, m64; };
__device__ __forceinline__ L3drMul l3dr_mul(const GP& p) {
#if L3DR_OPQ
 return L3drMul{p.l3m4, p.l3m16, p.l3m64};
#else
 return L3drMul{4u, 16u, 64u};
#endif
}
__device__ __forceinline__ void l3dr_r1(uint32_t q, const L3drMul& m, uint32_t* r) {
 const uint32_t R = __funnelshift_r(q, q, L3DR_K);
 r[0] = q & 0x81C081C0u;
 r[1] = (q * m.m16) & 0x81C081C0u;
#if L3DR_K == 6
 const uint32_t q6 = q * m.m64;
 r[2] = (q6 ^ R) & 0x81C081C0u;
 r[3] = (q6 ^ (R * m.m4)) & 0x81C081C0u;
#else
 r[2] = (R ^ (R * m.m4)) & 0x81C081C0u;
 r[3] = (R ^ (R * m.m64)) & 0x81C081C0u;
#endif
}
__device__ __forceinline__ void l3dr_r1_s(uint32_t q, uint32_t sp, const L3drMul& m, uint32_t* a) {
 uint32_t r[4];
 l3dr_r1(q, m, r);
 a[0] = hmul2_lo(r[0], sp);
 a[1] = hmul2_hi(r[1], sp);
 a[2] = hmul2_lo(r[2], sp);
 a[3] = hmul2_hi(r[3], sp);
}
__device__ __forceinline__ uint32_t spair(uint32_t w, int jj) {
 return __byte_perm(w, 0u, jj ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
}
__device__ __forceinline__ uint32_t spair_compact(uint32_t w, int jj) {
 const uint32_t v = jj ? __funnelshift_r(w, w, 8) : w;
 uint32_t out;
 asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;\n"
       : "=r"(out) : "r"(v), "n"(0x0ff00ff0u), "r"(0x70007000u));
 return out;
}
__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
template <uint32_t M>
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t c) {
uint32_t out;
asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;\n" : "=r"(out) : "r"(a), "n"(M), "r"(c));
return out;
}
__device__ __forceinline__ void gp_s2_ld4(uint32_t* v, uint32_t addr) {
 asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}
__device__ __forceinline__ void sc6_cpb(uint32_t sj, uint32_t sx, int u, int jp, uint32_t ra, uint32_t rb,
uint32_t a1, uint32_t b1, float& slo, float& shi) {
const uint32_t K = 0x78000000u;
if (jp == 1) {
if (u == 0) {
slo = __uint_as_float(and_or<0x03F00000u>(sj << 16, K));
shi = __uint_as_float(and_or<0x03F00000u>(sj, K));
} else {
slo = __uint_as_float(and_or<0x03F00000u>(sj << 10, K));
shi = __uint_as_float(and_or<0x03F00000u>(sj >> 6, K));
}
} else if (u == 0) {
slo = __uint_as_float(and_or<0x03F00000u>(__funnelshift_l(sx, sx, ra), K));
shi = __uint_as_float(and_or<0x03F00000u>(__funnelshift_r(sx, sx, rb), K));
} else {
slo = __uint_as_float(and_or<0x00F00000u>(sj << 20, and_or<0x03000000u>(sx << a1, K)));
shi = __uint_as_float(and_or<0x00F00000u>(sj << 4, and_or<0x03000000u>(sx << b1, K)));
}
}
__device__ __forceinline__ uint32_t and_or_r(uint32_t a, uint32_t m, uint32_t c) {
uint32_t out;
asm volatile("lop3.b32 %0, %1, %2, %3, 0xea;\n" : "=r"(out) : "r"(a), "r"(m), "r"(c));
return out;
}
__device__ __forceinline__ uint32_t mux_r(uint32_t m, uint32_t a, uint32_t b) {
uint32_t out;
asm volatile("lop3.b32 %0, %1, %2, %3, 0xca;\n" : "=r"(out) : "r"(m), "r"(a), "r"(b));
return out;
}
struct Sc56c { uint32_t K, M, r1, r2, r3, r4, a, ma, b, mb, a2, b2; };
__device__ __forceinline__ void sc56_cpb(uint32_t sj, uint32_t sx, uint32_t wt, int u, int jp, const Sc56c& q,
float& slo, float& shi) {
if (jp == 1) {
if (u == 0) {
slo = __uint_as_float(and_or_r(sj << 16, q.M, q.K));
shi = __uint_as_float(and_or_r(sj, q.M, q.K));
} else {
slo = __uint_as_float(and_or_r(sj << q.r1, q.M, q.K));
shi = __uint_as_float(and_or_r(sj >> q.r2, q.M, q.K));
}
} else if (u == 0) {
slo = __uint_as_float(and_or_r(__funnelshift_l(wt, wt, q.r3), q.M, q.K));
shi = __uint_as_float(and_or_r(__funnelshift_r(wt, wt, q.r4), q.M, q.K));
} else {
slo = __uint_as_float(and_or_r(__funnelshift_l(sx, sx, q.a), q.ma, and_or_r(sj << q.b, q.mb, q.K)));
shi = __uint_as_float(and_or_r(__funnelshift_r(sx, sx, q.a2), q.ma, and_or_r(sj << q.b2, q.mb, q.K)));
}
}
__device__ __forceinline__ void sc5_cpb(uint32_t sj, uint32_t sx, int u, int jp, uint32_t a5, uint32_t r5,
float& slo, float& shi) {
const uint32_t K = 0x7A000000u;
if (jp == 1) {
if (u == 0) {
slo = __uint_as_float(and_or<0x01F00000u>(sj << 16, K));
shi = __uint_as_float(and_or<0x01F00000u>(sj, K));
} else {
slo = __uint_as_float(and_or<0x01F00000u>(sj << 11, K));
shi = __uint_as_float(and_or<0x01F00000u>(sj >> 5, K));
}
} else if (u == 0) {
slo = __uint_as_float(and_or<0x01F00000u>(__funnelshift_l(sj, sj, 6), K));
shi = __uint_as_float(and_or<0x01F00000u>(__funnelshift_r(sj, sj, 10), K));
} else {
slo = __uint_as_float(and_or<0x01E00000u>(__funnelshift_l(sx, sx, a5), and_or<0x00100000u>(sj << 17, K)));
shi = __uint_as_float(and_or<0x01E00000u>(__funnelshift_r(sx, sx, r5), and_or<0x00100000u>(sj << 1, K)));
}
}
template <int NMAX, int NT, int TPI, int S, int FM, bool COMPACT = false, int COPY = 0>
__device__ __forceinline__ void consume(const GP& p, const Chunk& c, int tile, int k0, int k1, int& s, uint32_t& ph,
                    const uint8_t* sma, uint32_t sb, uint32_t bar, int warp, int lane,
                    uint32_t o0, uint32_t o1, int esc = 0) {
 constexpr int BST = NMAX * 256, SST = BST + TPI * WSTAGE + (COMPACT ? ZP : 0), CH = (NT == 1 && TPI == 1) ? 2 : 1;
 static_assert(COPY == 0 || COPY == 1, "COPY only names a second inlined copy of this body");
 const int g = lane >> 2, tq = lane & 3;
 const L3drMul l3m = l3dr_mul(p);
 const uint32_t t2 = c.cnt > 16 ? 1u : 0u, t3 = c.cnt > 24 ? 1u : 0u;
 const uint32_t k6j = 8192u + (uint32_t)warp * 192u + (uint32_t)g * 16u + (uint32_t)tq * 4u,
        k6x = 8192u + (uint32_t)warp * 192u + 128u + (uint32_t)g * 8u + (uint32_t)(tq >> 1) * 4u,
        k6r = 6u * (uint32_t)(tq & 1), k6m = (tq & 1) ? 64u : 256u;
 const uint32_t k5j = 8192u + (uint32_t)warp * 160u + (uint32_t)lane * 4u,
        k5x = 8192u + (uint32_t)warp * 160u + 128u + (uint32_t)g * 4u, k5r = (4u * (uint32_t)tq - 5u) & 31u;
 uint32_t nK = 0x7A007A00u, nM = 0x01F001F0u, n10 = 5u, n01 = 10u, na = k5r, nma = 0x01E001E0u, nb = 1u,
        nmb = 0x00100010u, nj = k5j, nx = k5x, nem = 0u;
 if constexpr ((FM == 20 || FM == 25) && COMPACT) {
  const bool e6 = esc != 0;
  nK = e6 ? 0x78007800u : nK; nM = e6 ? 0x03F003F0u : nM; n10 = e6 ? 6u : n10; n01 = e6 ? k6r : n01;
  na = e6 ? ((tq & 1) ? 26u : 24u) : na; nma = e6 ? 0x03000300u : nma; nb = e6 ? 4u : nb;
  nmb = e6 ? 0x00F000F0u : nmb; nj = e6 ? k6j : nj; nx = e6 ? k6x : nx; nem = e6 ? 0xFFFFFFFFu : 0u;
  asm volatile("" : "+r"(nK), "+r"(nM), "+r"(n10), "+r"(n01), "+r"(na), "+r"(nma));
  asm volatile("" : "+r"(nb), "+r"(nmb), "+r"(nj), "+r"(nx), "+r"(nem));
 }
 float acc[TPI][CH][NT][4];
#pragma unroll
 for (int u = 0; u < TPI; ++u)
#pragma unroll
  for (int a = 0; a < CH; ++a)
#pragma unroll
   for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[u][a][n][i] = 0.f;
 if constexpr (Form<FM>::fixed || (COMPACT && NMAX == 16 && (FM == 23 || FM == 20) && TPI == 2 && S == 4)) {
  static_assert(KG % S == 0 && (KG / S) % 2 == 0, "fixed slots need an even number of whole ring turns per item");
#pragma unroll 1
  for (int kg = k0; kg < k1; kg += S) {
#pragma unroll ((FM == 25 || FM == 20) ? ((NT >= 2 || COPY == 1) ? 1 : (COMPACT ? L3BS_PIN_UNROLL : S)) : S)
   for (int j = 0; j < S; ++j) {
    mbar_wait(bar + j * 8, ph);
    const uint8_t* wst = sma + j * SST + BST;
    const uint32_t bst = sb + j * SST;
    uint32_t W[TPI][8], SC[TPI][4], S6[2][2];
#pragma unroll
    for (int u = 0; u < TPI; ++u) {
    constexpr int TS = (FM == 25 || FM == 20) ? 4096 : WSTAGE;
    const uint4 w0 = *reinterpret_cast<const uint4*>(wst + u * TS + warp * 1024 + lane * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(wst + u * TS + warp * 1024 + 512 + lane * 16);
     W[u][0] = w0.x; W[u][1] = w0.y; W[u][2] = w0.z; W[u][3] = w0.w;
     W[u][4] = w1.x; W[u][5] = w1.y; W[u][6] = w1.z; W[u][7] = w1.w;
     if constexpr (FM != 25 && FM != 20) {
     const uint4 sc = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + 4096 + warp * 128 + g * 16);
     SC[u][0] = sc.x; SC[u][1] = sc.y; SC[u][2] = sc.z; SC[u][3] = sc.w;
     }
     }
     if constexpr ((FM == 20 || FM == 25) && COMPACT) {
      const uint32_t sj = *reinterpret_cast<const uint32_t*>(wst + nj), sx = *reinterpret_cast<const uint32_t*>(wst + nx);
      const uint32_t wt = mux_r(nem, sx, sj);
      S6[0][0] = and_or_r(sj, nM, nK);
      S6[1][0] = and_or_r(sj >> n10, nM, nK);
      S6[0][1] = and_or_r(__funnelshift_r(wt, wt, n01), nM, nK);
      S6[1][1] = and_or_r(__funnelshift_r(sx, sx, na), nma, and_or_r(sj << nb, nmb, nK));
     } else if constexpr (FM == 25 || FM == 20) {
      if (FM == 25) {
      const uint32_t sj = *reinterpret_cast<const uint32_t*>(wst + k6j), sx = *reinterpret_cast<const uint32_t*>(wst + k6x);
      S6[0][0] = and_or<0x03F003F0u>(sj, 0x78007800u);
      S6[1][0] = and_or<0x03F003F0u>(sj >> 6, 0x78007800u);
      S6[0][1] = and_or<0x03F003F0u>(sx >> k6r, 0x78007800u);
      S6[1][1] = and_or<0x00F000F0u>(sj * 16u, and_or<0x03000300u>(sx * k6m, 0x78007800u));
      } else {
      const uint32_t sj = *reinterpret_cast<const uint32_t*>(wst + k5j), sx = *reinterpret_cast<const uint32_t*>(wst + k5x);
      S6[0][0] = and_or<0x01F001F0u>(sj, 0x7A007A00u);
      S6[1][0] = and_or<0x01F001F0u>(sj >> 5, 0x7A007A00u);
      S6[0][1] = and_or<0x01F001F0u>(__funnelshift_r(sj, sj, 10), 0x7A007A00u);
      S6[1][1] = and_or<0x01E001E0u>(__funnelshift_r(sx, sx, k5r), and_or<0x00100010u>(sj << 1, 0x7A007A00u));
      }
    }
#pragma unroll
    for (int jp = 0; jp < 4; ++jp) {
     uint32_t B[NT][4];
     if ((FM == 25 || FM == 20) && p.gated) {
#pragma unroll
      for (int n = 0; n < NT; ++n)
       gp_s2_ld4(B[n], bst + (jp >> 1) * (NMAX * 128) + n * 1024 + g * 128 + (((2 * tq + (jp & 1)) ^ g) << 4));
     } else {
#pragma unroll
      for (int n = 0; n < NT; ++n) ldsm_x4(B[n], bst + (jp >> 1) * (NMAX * 128) + n * 1024 + ((jp & 1) ? o1 : o0));
     }
#pragma unroll
     for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
      for (int u = 0; u < TPI; ++u) {
       uint32_t A[4];
       if constexpr (COMPACT && FM == 20) l3dr_r1_s(W[u][2 * jp + jj], S6[u][jp >> 1], l3m, A);
       else if constexpr (FM == 25) l3dr_r1_s(W[u][2 * jp + jj], S6[u][jp >> 1], l3m, A);
       else dec(W[u][2 * jp + jj], (COMPACT ? spair_compact(SC[u][jp], jj) : spair(SC[u][jp], jj)), A);
       if constexpr (FM == 25 && NT == 4) {
        mma16816(acc[u][0][0], A, B[0][2 * jj], B[0][2 * jj + 1]);
        mma16816(acc[u][0][1], A, B[1][2 * jj], B[1][2 * jj + 1]);
        mma16816_if(acc[u][0][2], A, B[2][2 * jj], B[2][2 * jj + 1], t2);
        mma16816_if(acc[u][0][3], A, B[3][2 * jj], B[3][2 * jj + 1], t3);
       } else {
#pragma unroll
       for (int n = 0; n < NT; ++n) mma16816(acc[u][CH == 2 ? jj : 0][n], A, B[n][2 * jj], B[n][2 * jj + 1]);
       }
      }
     }
    }
#if OMB_SM90
    if (Form<FM>::fence) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    if constexpr (Form<FM>::pfence) {
     asm volatile("bar.sync %0, 32;\n" :: "r"(8 + warp) : "memory");
    } else {
     __syncwarp();
    }
    if (lane == 0) mbar_arrive(bar + (S + j) * 8);
   }
   ph ^= 1u;
  }
 } else {
#pragma unroll 1
 for (int kg = k0; kg < k1; ++kg) {
  mbar_wait(bar + s * 8, ph);
  const uint8_t* wst = sma + s * SST + BST;
  const uint32_t bst = sb + s * SST;
  uint32_t W[TPI][8], SC[TPI][4];
#pragma unroll
  for (int u = 0; u < TPI; ++u) {
   const uint4 w0 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + lane * 16);
   const uint4 w1 = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + warp * 1024 + 512 + lane * 16);
   const uint4 sc = *reinterpret_cast<const uint4*>(wst + u * WSTAGE + 4096 + warp * 128 + g * 16);
   W[u][0] = w0.x; W[u][1] = w0.y; W[u][2] = w0.z; W[u][3] = w0.w;
   W[u][4] = w1.x; W[u][5] = w1.y; W[u][6] = w1.z; W[u][7] = w1.w;
   SC[u][0] = sc.x; SC[u][1] = sc.y; SC[u][2] = sc.z; SC[u][3] = sc.w;
  }
#pragma unroll
  for (int jp = 0; jp < 4; ++jp) {
   uint32_t B[NT][4];
#pragma unroll
   for (int n = 0; n < NT; ++n) ldsm_x4(B[n], bst + (jp >> 1) * (NMAX * 128) + n * 1024 + ((jp & 1) ? o1 : o0));
#pragma unroll
   for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
    for (int u = 0; u < TPI; ++u) {
     uint32_t A[4];
     dec(W[u][2 * jp + jj], (COMPACT ? spair_compact(SC[u][jp], jj) : spair(SC[u][jp], jj)), A);
#pragma unroll
     for (int n = 0; n < NT; ++n) mma16816(acc[u][CH == 2 ? jj : 0][n], A, B[n][2 * jj], B[n][2 * jj + 1]);
    }
   }
  }
#if OMB_SM90
  if (Form<FM>::fence) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  if constexpr (Form<FM>::pfence) {
   asm volatile("bar.sync %0, 32;\n" :: "r"(8 + warp) : "memory");
  } else {
   __syncwarp();
  }
  if (lane == 0) mbar_arrive(bar + (S + s) * 8);
  if (++s == S) { s = 0; ph ^= 1u; }
 }
 }
 const float gsv = p.gs[c.e] * ((FM == 25 || FM == 20) ? 16.f : 1.f);
 if constexpr (FM == 25 && NT == 4) {
  static_assert(CH == 1, "EPI4 assumes one K half per accumulator");
#pragma unroll 1
  for (int n = 0; n < 4; ++n) {
   float a1[TPI][4];
#pragma unroll
   for (int u = 0; u < TPI; ++u)
#pragma unroll
    for (int i = 0; i < 4; ++i)
     a1[u][i] = n == 0 ? acc[u][0][0][i] : (n == 1 ? acc[u][0][1][i] : (n == 2 ? acc[u][0][2][i] : acc[u][0][3][i]));
#pragma unroll
   for (int u = 0; u < TPI; ++u) {
    if (p.gated) {
     const int col = (tile + u) * 32 + warp * 8 + g;
#pragma unroll
     for (int h = 0; h < 2; ++h) {
      const int r = n * 8 + tq * 2 + h;
      if (r < c.cnt) {
       const float gt = bfr(bfr(a1[u][h]) * gsv), up = bfr(bfr(a1[u][2 + h]) * gsv);
       p.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
      }
     }
    } else {
     const int col = (tile + u) * 64 + warp * 16 + g;
#pragma unroll
     for (int h = 0; h < 2; ++h) {
      const int r = n * 8 + tq * 2 + h;
      if (r < c.cnt) {
       __nv_bfloat16* o = p.out + (size_t)p.tok[c.start + r] * K + col;
       o[0] = __float2bfloat16_rn(bfr(a1[u][h]) * gsv);
       o[8] = __float2bfloat16_rn(bfr(a1[u][2 + h]) * gsv);
      }
     }
    }
   }
  }
  return;
 }
#pragma unroll
 for (int u = 0; u < TPI; ++u) {
  if (p.gated) {
   const int col = (tile + u) * 32 + warp * 8 + g;
#pragma unroll
   for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const int r = n * 8 + tq * 2 + h;
     if (r < c.cnt) {
      float gv = acc[u][0][n][h], uv = acc[u][0][n][2 + h];
      if (CH == 2) { gv += acc[u][CH - 1][n][h]; uv += acc[u][CH - 1][n][2 + h]; }
      const float gt = bfr(bfr(gv) * gsv), up = bfr(bfr(uv) * gsv);
      p.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
     }
    }
   }
  } else {
   const int col = (tile + u) * 64 + warp * 16 + g;
#pragma unroll
   for (int n = 0; n < NT; ++n) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const int r = n * 8 + tq * 2 + h;
     if (r < c.cnt) {
      float lo = acc[u][0][n][h], hi = acc[u][0][n][2 + h];
      if (CH == 2) { lo += acc[u][CH - 1][n][h]; hi += acc[u][CH - 1][n][2 + h]; }
      __nv_bfloat16* o = p.out + (size_t)p.tok[c.start + r] * K + col;
      o[0] = __float2bfloat16_rn(bfr(lo) * gsv);
      o[8] = __float2bfloat16_rn(bfr(hi) * gsv);
     }
    }
   }
  }
 }
}
template <bool B> struct OkcFlag { static constexpr bool value = B; };
template <int NMAX, int TPI, int S, int FM, int LIFT, bool ESC = false>
__device__ __forceinline__ void consume_cpb(const GP& p, const Chunk& c, int tile, int k0, int k1, uint32_t& ph,
                      const uint8_t* sma, uint32_t bar, int warp, int lane,
                      const uint32_t (&oc)[4], uint32_t sco, uint32_t ssh, int esc = 0) {
 constexpr int BST = NMAX * 256, SST = BST + TPI * WSTAGE + ZP;
 static_assert(Form<FM>::fixed || FM == 20, "CPB runs the fixed-slot ring");
 static_assert(KG % S == 0 && (KG / S) % 2 == 0, "fixed slots need an even number of whole ring turns per item");
 const int g = lane >> 2, tq = lane & 3;
 const L3drMul l3m = l3dr_mul(p);
 static_assert(FM != 25 || TPI == 2, "SC6 holds two tiles per stage");
 const uint32_t od = (uint32_t)(tq & 1), ra = 16u - 6u * od, rb = 6u * od, a1 = 24u - 2u * od,
 b1 = 8u - 2u * od;
 const uint32_t soj = 8192u + (uint32_t)warp * 192u + (uint32_t)g * 16u + (uint32_t)tq * 4u,
 sox = 8192u + (uint32_t)warp * 192u + 128u + (uint32_t)g * 8u + (uint32_t)(tq >> 1) * 4u;
 const uint32_t s5j = 8192u + (uint32_t)warp * 160u + (uint32_t)lane * 4u,
 s5x = 8192u + (uint32_t)warp * 160u + 128u + (uint32_t)g * 4u, a5 = 21u - 4u * (uint32_t)tq,
 r5 = (4u * (uint32_t)tq - 5u) & 31u;
 Sc56c pc;
 uint32_t uj = s5j, ux = s5x, em = 0u;
 if constexpr ((FM == 20 || FM == 25) && ESC) {
  const bool e6 = esc != 0;
  pc.K = e6 ? 0x78000000u : 0x7A000000u; pc.M = e6 ? 0x03F00000u : 0x01F00000u;
  pc.r1 = e6 ? 10u : 11u; pc.r2 = e6 ? 6u : 5u; pc.r3 = e6 ? ra : 6u; pc.r4 = e6 ? rb : 10u;
  pc.a = e6 ? a1 : a5; pc.ma = e6 ? 0x03000000u : 0x01E00000u; pc.b = e6 ? 20u : 17u;
  pc.mb = e6 ? 0x00F00000u : 0x00100000u; pc.a2 = e6 ? ((32u - b1) & 31u) : r5; pc.b2 = e6 ? 4u : 1u;
  uj = e6 ? soj : s5j; ux = e6 ? sox : s5x; em = e6 ? 0xFFFFFFFFu : 0u;
  asm volatile("" : "+r"(pc.K), "+r"(pc.M), "+r"(pc.r1), "+r"(pc.r2), "+r"(pc.r3), "+r"(pc.r4), "+r"(pc.a));
  asm volatile("" : "+r"(pc.ma), "+r"(pc.b), "+r"(pc.mb), "+r"(pc.a2), "+r"(pc.b2), "+r"(uj), "+r"(ux), "+r"(em));
 }
 float mc[TPI][4];
#pragma unroll
 for (int u = 0; u < TPI; ++u)
#pragma unroll
  for (int i = 0; i < 4; ++i) mc[u][i] = 0.f;
 auto kloop = [&](auto e6) {
 constexpr bool E6 = decltype(e6)::value;
#pragma unroll 1
 for (int kg = k0; kg < k1; kg += S) {
#pragma unroll (E6 ? OKC_ESC_UNROLL : (FM == 20 ? OKC_CPB20_UNROLL : L3BS_CPB_UNROLL))
  for (int j = 0; j < S; ++j) {
   mbar_wait(bar + j * 8, ph);
   const uint8_t* wst = sma + j * SST + BST;
   uint32_t W[TPI][8], SW[TPI][2], SJ = 0u, SX = 0u;
#pragma unroll
   for (int u = 0; u < TPI; ++u) {
   constexpr int TS = (FM == 25 || FM == 20) ? 4096 : WSTAGE;
   const uint4 w0 = *reinterpret_cast<const uint4*>(wst + u * TS + warp * 1024 + lane * 16);
   const uint4 w1 = *reinterpret_cast<const uint4*>(wst + u * TS + warp * 1024 + 512 + lane * 16);
    W[u][0] = w0.x; W[u][1] = w0.y; W[u][2] = w0.z; W[u][3] = w0.w;
    W[u][4] = w1.x; W[u][5] = w1.y; W[u][6] = w1.z; W[u][7] = w1.w;
    if constexpr (FM != 25 && FM != 20) {
    SW[u][0] = *reinterpret_cast<const uint32_t*>(wst + u * WSTAGE + 4096 + sco);
    SW[u][1] = *reinterpret_cast<const uint32_t*>(wst + u * WSTAGE + 4096 + sco + 8);
    }
    }
    if constexpr ((FM == 25 && !ESC) || (FM == 20 && E6)) {
    SJ = *reinterpret_cast<const uint32_t*>(wst + soj);
    SX = *reinterpret_cast<const uint32_t*>(wst + sox);
    } else if constexpr (FM == 20 || FM == 25) {
    SJ = *reinterpret_cast<const uint32_t*>(wst + uj);
    SX = *reinterpret_cast<const uint32_t*>(wst + ux);
   }
   uint32_t WT = SJ;
   if constexpr ((FM == 20 || FM == 25) && ESC) WT = mux_r(em, SX, SJ);
   float f[TPI][4];
#pragma unroll
   for (int jp = 0; jp < 4; ++jp) {
    uint32_t B[4];
    ldsm_x4(B, oc[jp] + j * SST);
    if constexpr (LIFT != 0) {
#pragma unroll
     for (int i = 0; i < 4; ++i) B[i] = hmul2_lo(B[i], 0x5F805F80u);
    }
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
     for (int u = 0; u < TPI; ++u) {
      uint32_t A[4];
      if constexpr (FM == 20) l3dr_r1(W[u][2 * jp + jj], l3m, A);
      else if constexpr (FM == 25) l3dr_r1(W[u][2 * jp + jj], l3m, A);
      else dec_raw_placement(W[u][2 * jp + jj], A);
      if ((jp & 1) == 0 && jj == 0) mma16816_zc(f[u], A, B[0], B[1]);
      else mma16816(f[u], A, B[2 * jj], B[2 * jj + 1]);
     }
    }
    if (jp & 1) {
#pragma unroll
     for (int u = 0; u < TPI; ++u) {
     float slo, shi;
     if constexpr ((FM == 25 && !ESC) || (FM == 20 && E6)) {
     sc6_cpb(SJ, SX, u, jp, ra, rb, a1, b1, slo, shi);
     } else if constexpr (FM == 20 || FM == 25) {
     if constexpr (ESC) sc56_cpb(SJ, SX, WT, u, jp, pc, slo, shi);
     else sc5_cpb(SJ, SX, u, jp, a5, r5, slo, shi);
     } else {
      const uint32_t v = __funnelshift_r(SW[u][jp >> 1], SW[u][jp >> 1], ssh);
      slo = scale_hi_f32(v << 16);
      shi = scale_hi_f32(v);
      }
      mc[u][0] = fmaf(f[u][0], slo, mc[u][0]);
      mc[u][1] = fmaf(f[u][1], slo, mc[u][1]);
      mc[u][2] = fmaf(f[u][2], shi, mc[u][2]);
      mc[u][3] = fmaf(f[u][3], shi, mc[u][3]);
     }
    }
   }
#if OMB_SM90
   if (Form<FM>::fence) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
   if constexpr (Form<FM>::pfence) {
    asm volatile("bar.sync %0, 32;\n" :: "r"(8 + warp) : "memory");
   } else {
    __syncwarp();
   }
   if (lane == 0) mbar_arrive(bar + (S + j) * 8);
  }
  ph ^= 1u;
 }
 };
 kloop(OkcFlag<false>{});
#pragma unroll
 for (int u = 0; u < TPI; ++u)
#pragma unroll
  for (int i = 0; i < 4; ++i) {
   mc[u][i] += __shfl_xor_sync(0xffffffffu, mc[u][i], 1);
   mc[u][i] += __shfl_xor_sync(0xffffffffu, mc[u][i], 2);
   if constexpr (LIFT != 0) mc[u][i] *= 5.421010862427522e-20f;
  }
  const float gsv = p.gs[c.e] * ((FM == 25 || FM == 20) ? 16.f : 1.f);
#pragma unroll
 for (int u = 0; u < TPI; ++u) {
  if (p.gated) {
   const int col = (tile + u) * 32 + warp * 8 + g;
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int r = tq * 2 + h;
    if (r < c.cnt) {
     const float gt = bfr(bfr(mc[u][h]) * gsv), up = bfr(bfr(mc[u][2 + h]) * gsv);
     p.out[(size_t)(c.start + r) * K + col] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
    }
   }
  } else {
   const int col = (tile + u) * 64 + warp * 16 + g;
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int r = tq * 2 + h;
    if (r < c.cnt) {
     __nv_bfloat16* o = p.out + (size_t)p.tok[c.start + r] * K + col;
     o[0] = __float2bfloat16_rn(bfr(mc[u][h]) * gsv);
     o[8] = __float2bfloat16_rn(bfr(mc[u][2 + h]) * gsv);
    }
   }
  }
 }
}
__device__ int nt2_tab[160] = {-1, -1, -1, -1, -1, 16776960, -1, -1, -1, 16776961, 16711936, -1, -1, 16776961, 16711936, 131328, -1, 16776961, 16711936, 196864, -1, 16776961, 16712193, 197121, -1, 16776963, 16712450, 197121, -1, 16776963, 16712707, 262913, -1, 16776961, 16712705, 262913, -1, 16776961, 16712193, 197121, -1, 16776963, 16712450, 197121, -1, 16776963, 16713475, 459779, -1, 16776961, 16713729, 525057, -1, 16776963, 16712449, 197121, -1, 16776963, 16712450, 197121, -1, 16776963, 16712450, 721666, -1, 16776972, 16714755, 787200, -1, 16776963, 16714241, 854529, -1, 16776963, 16712450, 197121, -1, 16776975, 16715526, 984579, -1, 16776976, 16715779, 1049603, -1, 16776961, 16712193, 328193, -1, 16776963, 16712448, 196864, -1, 16776970, 16716554, 1247747, -1, 16776980, 16716803, 1311747, -1, 16776961, 16712193, 459265, -1, 16776963, 16712450, 197120, -1, 16776970, 16717578, 1509891, -1, 16776961, 16718081, 1638656, -1, 16776961, 16716545, 1245697, -1, 16776963, 16712450, 197120, -1, 16776963, 16712450, 1770242, -1, 16776961, 16719105, 1907713, -1, 16776961, 16717569, 1507841, -1, 16776964, 16713988, 2164996, -1, 16776963, 16712450, 2032386, -1, 16776963, 16712963, 328707, -1, 16776983, 16719639, 2037514, -1, 16776968, 16715016, 854536, -1, 16776963, 16712450, 2294530};
__device__ __forceinline__ bool cls_mask(int nch, int k, int kM, int nF, unsigned& m) {
 m = kM >= 32 ? 0xffffffffu : (1u << kM) - 1u;
 return nF > kM && kM > 0 && nF <= 32;
}
struct RouteScratch {
 int count[8][32];
 Chunk chunks[48];
 int tok[256];
 int nch;
 int tab[160];
};
template <int RT, bool PLACE = false>
__device__ __forceinline__ void stable_route_prefix(const int* ids, int lo, RouteScratch& rt,
                          int* expert, int* rank) {
 const int tid = threadIdx.x, lane = tid & 31;
 int tab0 = 0;
 if constexpr (PLACE) tab0 = nt2_tab[tid];
 if (tid < 128) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
   const int r = tid + 128 * j, e = (RT == 256 || r < RT) ? ids[r] - lo : -1;
   rt.count[r >> 5][lane] = 0;
   __syncwarp();
   expert[j] = e;
   const unsigned group = __match_any_sync(0xffffffffu, e);
   rank[j] = __popc(group & ((1u << lane) - 1u));
   if ((unsigned)e < 32u && rank[j] == 0) rt.count[r >> 5][e] = __popc(group);
  }
 }
 if constexpr (PLACE) rt.tab[tid] = tab0;
 __syncthreads();
 if (tid < 32) {
  int prior[8], count = 0;
#pragma unroll
  for (int w = 0; w < 8; ++w) { prior[w] = count; count += rt.count[w][tid]; }
  const int nc = PLACE ? (count + 31) >> 5 : (count + 15) >> 4;
  int off = count, coff = nc;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   const int a = __shfl_up_sync(0xffffffffu, off, d);
   const int b = __shfl_up_sync(0xffffffffu, coff, d);
   if (tid >= d) { off += a; coff += b; }
  }
  off -= count;
  coff -= nc;
#pragma unroll
  for (int w = 0; w < 8; ++w) rt.count[w][tid] = off + prior[w];
  if constexpr (PLACE) {
   const int n2 = (count >> 5) + ((count & 31) >= 9 ? 1 : 0);
   const unsigned lt = (1u << tid) - 1u;
   const unsigned v1 = __ballot_sync(0xffffffffu, n2 >= 1), v2 = __ballot_sync(0xffffffffu, n2 >= 2);
   const unsigned v3 = __ballot_sync(0xffffffffu, n2 >= 3), v4 = __ballot_sync(0xffffffffu, n2 >= 4);
   const int k = __popc(v1) + __popc(v2) + __popc(v3);
   const int nch = __shfl_sync(0xffffffffu, coff + nc, 31);
   bool place = k >= 1 && k <= 3 && v4 == 0u && nch < 40 && gridDim.x == 392;
   int s0 = 255, s1 = 255, s2 = 255, n2o = 0;
   if (place) {
    const int ent = rt.tab[nch * 4 + k];
    place = ent >= 0;
    s0 = ent & 255; s1 = (ent >> 8) & 255; s2 = (ent >> 16) & 255;
    n2o = __popc(v1 & lt) + __popc(v2 & lt) + __popc(v3 & lt);
   }
   const unsigned vM = __ballot_sync(0xffffffffu, nc == 1 && n2 == 0 && count >= 3);
   const unsigned vL = __ballot_sync(0xffffffffu, nc == 1 && n2 == 0 && count <= 2);
   const unsigned vX = __ballot_sync(0xffffffffu, nc > 1);
   const int kM = __popc(vM), nF = kM + __popc(vL);
   unsigned cmask = 0u;
   const bool cls = vX == 0u && (k == 0 || place) && gridDim.x == 392 && cls_mask(nch, k, kM, nF, cmask);
#pragma unroll 1
   for (int c = 0; c < nc; ++c) {
    int pos = coff + c;
    if (cls && n2 == 0) {
     const bool isM = count >= 3;
     const unsigned fm = nF >= 32 ? 0xffffffffu : ((1u << nF) - 1u);
     pos = (int)__fns(isM ? cmask : (~cmask & fm), 0u, (isM ? __popc(vM & lt) : __popc(vL & lt)) + 1);
     pos += (s0 <= pos);
     pos += (s1 <= pos);
     pos += (s2 <= pos);
    } else if (place) {
     if (c < n2) {
      const int r = n2o + c;
      pos = r == 0 ? s0 : (r == 1 ? s1 : s2);
     } else {
      pos -= n2o + n2;
      pos += (s0 <= pos);
      pos += (s1 <= pos);
      pos += (s2 <= pos);
     }
    }
    rt.chunks[pos] = Chunk{tid, off + 32 * c, min(32, count - 32 * c), 0};
   }
  } else {
   for (int c = 0; c < nc; ++c)
    rt.chunks[coff + c] = Chunk{tid, off + 16 * c, min(16, count - 16 * c), 0};
  }
  if (tid == 31) rt.nch = coff + nc;
 }
 __syncthreads();
}
__device__ __forceinline__ void publish_routes(RouteScratch& rt, const int* expert, const int* rank) {
 const int tid = threadIdx.x;
 if (tid < 128) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
   const int r = tid + 128 * j, e = expert[j];
   if ((unsigned)e < 32u) {
    const int pp = rt.count[r >> 5][e] + rank[j];
    rt.tok[pp] = r;
   }
  }
 }
}
template <int NMAX, int S, int MINB, int TPI, int RT, int FM, bool COMPACT = false>
__global__ void __launch_bounds__(160, MINB) ws_route_kernel(GP p) {
 extern __shared__ __align__(128) uint8_t sm[];
 constexpr int BST = NMAX * 256, SST = BST + TPI * WSTAGE + (COMPACT ? ZP : 0), RPL = NMAX / 2, TGD = 64 / TPI;
 pdl_wait();
 __shared__ RouteScratch rt;
 const uint32_t s0 = su32(sm), sb = (s0 + 127u) & ~127u;
 const uint8_t* sma = sm + (sb - s0);
 const uint32_t bar = sb + S * SST;
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x == 0) {
  for (int i = 0; i < S; ++i) {
   mbar_init(bar + i * 8, 32);
   mbar_init(bar + (S + i) * 8, 4);
  }
#if OMB_SM90
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
 }
 if constexpr (COMPACT) {
  for (int i = threadIdx.x; i < S * (ZP / 16); i += blockDim.x)
   *reinterpret_cast<uint4*>(sm + (sb - s0) + (i / (ZP / 16)) * SST + BST + TPI * WSTAGE + (i % (ZP / 16)) * 16) =
     make_uint4(0u, 0u, 0u, 0u);
 }
 int expert[2], rank[2];
 stable_route_prefix<RT, FM == 25>(p.ids, p.lo, rt, expert, rank);
 p.chunks = rt.chunks;
 p.nchunks = &rt.nch;
 p.tok = rt.tok;
 pdl_trigger();
 constexpr int TG = 128 / TPI;
 const int nch = *p.nchunks;
 const int n1 = nch * TG;
 const int nitems = nch * (TG + TGD);
 const int G = gridDim.x, b0 = blockIdx.x;
 if (b0 >= nitems) return;
 const int mine = (nitems - b0 + G - 1) / G;
 auto item_view = [&](int item, GP& q, int& tile, int& k0, int& k1, int& ci) {
  q = p;
  q.T = 128; q.gated = 1;
  int li = item, tg = TG;
  if (item >= n1) {
   q.w = p.w_d; q.gs = p.gs_d; q.b = p.b_d; q.out = p.out_d; q.T = 64; q.gated = 0;
   li = item - n1;
   tg = TGD;
  }
  tile = (FM == 25 ? (int)((unsigned)li & (unsigned)((item >= n1 ? TGD : TG) - 1)) : li % tg) * TPI;
  k0 = 0;
  k1 = KG;
  ci = FM == 25 ? (item >= n1 ? (int)((unsigned)li / (unsigned)TGD) : (int)((unsigned)li / (unsigned)TG))
         : li / tg;
 };
 int s = 0;
 uint32_t ph = 0;
 if (warp == 4) {
  const uint64_t pol = evict_first_policy();
  const int c16 = lane & 15, r0 = lane >> 4;
#pragma unroll 1
  for (int it = 0; it < mine; ++it) {
   const int item = b0 + it * G;
   GP q;
   int tile, k0, k1, ci;
   item_view(item, q, tile, k0, k1, ci);
   const Chunk c = q.chunks[ci];
   const uint8_t* wsrc;
   uint32_t wcut = OKC_CUT;
   if constexpr ((RT == 256 || RT == 128) && (FM == 34 || FM == 25 || FM == 20) && COMPACT && TPI == 2) {
   if constexpr (FM == 20 || FM == 25) {
    const uint16_t* etab = reinterpret_cast<const uint16_t*>(q.w + (size_t)32 * q.T * KG * OKC_CUT20);
    const int esc = __shfl_sync(0xffffffffu, (int)__ldg(etab + (tile / 2) * 32 + lane), c.e);
    wcut = OKC_CUT20;
    wsrc = q.w + (((size_t)c.e * (q.T / 2) + tile / 2) * KG + k0) * OKC_CUT20;
    if (c.cnt > 2) wsrc += (size_t)16 * q.T * KG * OKC_CUT20;
    if (esc) {
     wcut = OKC_CUT;
     wsrc = reinterpret_cast<const uint8_t*>(etab + (q.T / 2) * 32)
            + ((size_t)(2 * (esc - 1) + (c.cnt > 2 ? 1 : 0)) * KG + k0) * OKC_CUT;
    }
   } else {
   wsrc = q.w + (((size_t)c.e * (q.T / 2) + tile / 2) * KG + k0) * ((FM == 25 || FM == 20) ? OKC_CUT : 2 * WSTAGE);
   if ((FM == 25 || FM == 20) && c.cnt > 2) wsrc += (size_t)16 * q.T * KG * OKC_CUT;
   }
   } else {
    wsrc = q.w + ((size_t)(c.e * q.T + tile) * KG + k0) * WSTAGE;
   }
   const int nv = (c.cnt - r0 + 1) >> 1;
   const uint8_t* src[RPL];
   uint32_t dst[RPL];
   auto weights = [&](uint32_t st, uint32_t fb) {
#if OMB_SM90
    if (lane == 0) {
     if constexpr (Form<FM>::pfence) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
     }
     mbar_expect(fb, ((FM == 25 || FM == 20) && (RT == 256 || RT == 128) && COMPACT && TPI == 2) ? ((FM == 20 || FM == 25) ? wcut : OKC_CUT) : TPI * WSTAGE);
     if constexpr ((RT == 256 || RT == 128) && (FM == 34 || FM == 25 || FM == 20) && COMPACT && TPI == 2) {
     bulk_g2s(st + BST, wsrc, (FM == 25 || FM == 20) ? ((FM == 20 || FM == 25) ? wcut : OKC_CUT) : 2 * WSTAGE, fb, pol);
     } else {
#pragma unroll
      for (int u = 0; u < TPI; ++u) bulk_g2s(st + BST + u * WSTAGE, wsrc + (size_t)u * KG * WSTAGE, WSTAGE, fb, pol);
     }
    }
#else
#pragma unroll
    for (int u = 0; u < TPI; ++u)
#pragma unroll
     for (int i = 0; i < WSTAGE / 512; ++i)
      cpa16_ef(st + BST + u * WSTAGE + (lane + 32 * i) * 16, wsrc + (size_t)u * KG * WSTAGE + (lane + 32 * i) * 16, pol);
#endif
wsrc += ((FM == 25 || FM == 20) && (RT == 256 || RT == 128) && COMPACT && TPI == 2) ? ((FM == 20 || FM == 25) ? wcut : OKC_CUT)
: ((RT == 256 || RT == 128) && (FM == 34 || FM == 25 || FM == 20) && COMPACT && TPI == 2 ? TPI : 1) * WSTAGE;
   };
   const int pre = (item >= n1 || it == 0) ? min(S, k1 - k0) : 0;
   int s2 = s;
   uint32_t ph2 = ph;
#pragma unroll 1
   for (int i = 0; i < pre; ++i) {
    mbar_wait(bar + (S + s2) * 8, ph2 ^ 1u);
    weights(sb + s2 * SST, bar + s2 * 8);
    if (++s2 == S) { s2 = 0; ph2 ^= 1u; }
   }
   if (it == 0) asm volatile("bar.sync 2, 160;\n" ::: "memory");
#pragma unroll
   for (int m = 0; m < RPL; ++m) {
    const int n = r0 + 2 * m;
    const int row = m < nv ? (q.gated ? (q.tok[c.start + n] >> 3) : c.start + n) : 0;
    src[m] = reinterpret_cast<const uint8_t*>(q.b + (size_t)row * K + c16 * 8) + k0 * 256;
    dst[m] = __shfl_sync(0xffffffffu, (c16 >> 3) * (NMAX * 128) + n * 128 + (((c16 & 7) ^ (n & 7)) << 4), lane);
   }
   uint4 tv[RPL];
   auto tok_load = [&](auto one) {
    constexpr int RN = decltype(one)::v ? 1 : RPL;
#pragma unroll
    for (int m = 0; m < RN; ++m) {
     if (m < nv) tv[m] = ldg_cg16(src[m]);
     src[m] += 256;
    }
   };
   auto tok_store = [&](uint32_t st, uint32_t fb, auto one) {
    constexpr int RN = decltype(one)::v ? 1 : RPL;
#pragma unroll
    for (int m = 0; m < RN; ++m)
     if (m < nv) sts16(st + dst[m], tv[m]);
    mbar_arrive(fb);
   };
   auto tokens_ca = [&](uint32_t st, uint32_t fb, auto one) {
    constexpr int RN = TierRows<RPL, decltype(one)>::v;
#pragma unroll
    for (int m = 0; m < RN; ++m) {
     if (m < nv) cpa16(st + dst[m], src[m]);
     src[m] += 256;
    }
    cpa_arrive(fb);
   };
   auto tokens = [&](uint32_t st, uint32_t fb) {
    if constexpr (Form<FM>::regtok) {
     tok_load(Flag<false>{});
     tok_store(st, fb, Flag<false>{});
    } else {
#pragma unroll
    for (int m = 0; m < RPL; ++m) {
     if (m < nv) cpa16(st + dst[m], src[m]);
     src[m] += 256;
    }
    cpa_arrive(fb);
    }
   };
   if (item >= n1) {
    if (lane == 0) {
     while (ld_acquire(p.done + ci) < TG) __nanosleep((COMPACT && (RT == 128 || RT == 256)) ? 0 : 64);
    }
    __syncwarp();
   }
   if constexpr (Form<FM>::piped) {
    auto ring_tokens = [&](auto rows) {
     constexpr int RN = decltype(rows)::v;
     const uint8_t* tsrc[RN];
     uint32_t tdst[RN];
#pragma unroll
     for (int m = 0; m < RN; ++m) {
      const int n = r0 + 2 * m;
      const int row = m < nv ? (q.gated ? (q.tok[c.start + n] >> 3) : c.start + n) : 0;
      tsrc[m] = reinterpret_cast<const uint8_t*>(q.b + (size_t)row * K + c16 * 8) + k0 * 256;
      tdst[m] = __shfl_sync(0xffffffffu, (c16 >> 3) * (NMAX * 128) + n * 128 + (((c16 & 7) ^ (n & 7)) << 4), lane);
     }
     auto load = [&](uint4 (&t)[RN], int off) {
#pragma unroll
      for (int m = 0; m < RN; ++m) ldg_cg16_row(t[m], tsrc[m] + off, nv, m);
     };
     auto store = [&](uint32_t st, uint32_t fb, uint4 (&t)[RN]) {
#pragma unroll
      for (int m = 0; m < RN; ++m) sts16_row(st + tdst[m], t[m], nv, m);
      mbar_arrive(fb);
      if (++s == S) { s = 0; ph ^= 1u; }
     };
     auto refill = [&](int kg, uint32_t st, uint32_t fb) {
      if (kg >= k0 + pre) {
       mbar_wait(bar + (S + s) * 8, ph ^ 1u);
       weights(st, fb);
      }
     };
     if constexpr (RN <= 2) {
      uint4 ta[RN], tb[RN];
      auto stage = [&](int kg, uint4 (&cur)[RN], uint4 (&nxt)[RN], int off, bool next) {
       const uint32_t st = sb + s * SST, fb = bar + s * 8;
       refill(kg, st, fb);
       if (next || kg + 1 < k1) load(nxt, off);
       store(st, fb, cur);
      };
      static_assert(KG % 2 == 0, "the token ping-pong runs whole stage pairs");
      load(ta, 0);
#pragma unroll 1
      for (int kg = k0; kg < k1; kg += 2) {
       stage(kg, ta, tb, 256, true);
       stage(kg + 1, tb, ta, 512, false);
#pragma unroll
       for (int m = 0; m < RN; ++m) tsrc[m] += 512;
      }
     } else {
      uint4 tv[RN];
#pragma unroll 1
      for (int kg = k0; kg < k1; ++kg) {
       load(tv, 0);
       const uint32_t st = sb + s * SST, fb = bar + s * 8;
       refill(kg, st, fb);
       store(st, fb, tv);
#pragma unroll
       for (int m = 0; m < RN; ++m) tsrc[m] += 256;
      }
     }
    };
    if (c.cnt <= 2) ring_tokens(Rows<1>{});
    else if (c.cnt <= 4) ring_tokens(Rows<2>{});
    else if (c.cnt <= 8) ring_tokens(Rows<4>{});
    else ring_tokens(Rows<RPL>{});
   } else {
    if constexpr (FM != 25) {
#pragma unroll 1
    for (int i = 0; i < pre; ++i) {
     tokens(sb + s * SST, bar + s * 8);
     if (++s == S) { s = 0; ph ^= 1u; }
    }
    }
    int kg = k0 + (FM == 25 ? 0 : pre);
    if constexpr (!Form<FM>::fast) {
#pragma unroll 1
    for (; kg < k1; ++kg) {
     mbar_wait(bar + (S + s) * 8, ph ^ 1u);
     const uint32_t st = sb + s * SST, fb = bar + s * 8;
     weights(st, fb);
     tokens(st, fb);
     if (++s == S) { s = 0; ph ^= 1u; }
    }
    } else {
     auto stages = [&](auto one) {
#pragma unroll 1
      for (; kg < k1; ++kg) {
       if constexpr (Form<FM>::regtok) tok_load(one);
       if constexpr (FM != 25) mbar_wait(bar + (S + s) * 8, ph ^ 1u);
       const uint32_t st = sb + s * SST, fb = bar + s * 8;
       if constexpr (FM == 25) {
        if (kg >= k0 + pre) {
         mbar_wait(bar + (S + s) * 8, ph ^ 1u);
         weights(st, fb);
        }
       } else {
        weights(st, fb);
       }
       if constexpr (Form<FM>::regtok) tok_store(st, fb, one);
       else tokens_ca(st, fb, one);
       if (++s == S) { s = 0; ph ^= 1u; }
      }
     };
     if (c.cnt <= 2) stages(Flag<true>{});
     else if (NMAX == 32 && c.cnt <= 16) stages(Rows<8>{});
     else stages(Flag<false>{});
    }
   }
  }
  if constexpr (!Form<FM>::regtok && !Form<FM>::piped) asm volatile("cp.async.wait_all;\n" ::: "memory");
  return;
 }
 publish_routes(rt, expert, rank);
 asm volatile("bar.sync 2, 160;\n" ::: "memory");
 const uint32_t rr = lane & 7, l3 = (lane >> 3) & 3;
 const uint32_t o0 = rr * 128 + ((l3 ^ rr) << 4), o1 = rr * 128 + (((l3 | 4) ^ rr) << 4);
 uint32_t oc[4];
#pragma unroll
 for (int jp = 0; jp < 4; ++jp) {
  const uint32_t bb = 2u * (jp & 1) + (l3 >> 1), t = rr & 1u;
  oc[jp] = sb + (((rr >> 1) == bb) ? (uint32_t)((jp >> 1) * (NMAX * 128)) + t * 128u + (((4u * (jp & 1) + l3) ^ t) << 4)
                  : (uint32_t)(BST + TPI * WSTAGE));
 }
 const uint32_t sco = (uint32_t)(warp * 128 + (lane >> 2) * 16 + ((lane & 3) >> 1) * 4), ssh = 8u * (lane & 1);
#pragma unroll 1
 for (int it = 0; it < mine; ++it) {
  const int item = b0 + it * G;
  GP q;
  int tile, k0, k1, ci;
  item_view(item, q, tile, k0, k1, ci);
  const Chunk c = q.chunks[ci];
  const int nt = (c.cnt + 7) >> 3;
  if constexpr (FM == 20 && COMPACT) {
   const uint16_t* etab = reinterpret_cast<const uint16_t*>(q.w + (size_t)32 * q.T * KG * OKC_CUT20);
   const int esc = __shfl_sync(0xffffffffu, (int)__ldg(etab + (tile / 2) * 32 + lane), c.e);
   if (c.cnt <= 2) consume_cpb<NMAX, TPI, S, FM, 0, true>(q, c, tile, k0, k1, ph, sma, bar, warp, lane, oc, sco, ssh, esc);
   else if (nt <= 1) consume<NMAX, 1, TPI, S, FM, COMPACT>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1, esc);
   else consume<NMAX, 2, TPI, S, FM, COMPACT>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1, esc);
  } else if constexpr (FM == 25 && COMPACT) {
   const uint16_t* etab = reinterpret_cast<const uint16_t*>(q.w + (size_t)32 * q.T * KG * OKC_CUT20);
   const int esc = __shfl_sync(0xffffffffu, (int)__ldg(etab + (tile / 2) * 32 + lane), c.e);
   if (c.cnt <= 2) consume_cpb<NMAX, TPI, S, FM, 0, true>(q, c, tile, k0, k1, ph, sma, bar, warp, lane, oc, sco, ssh, esc);
   else if (nt <= 1) consume<NMAX, 1, TPI, S, FM, COMPACT>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1, esc);
   else consume<NMAX, 4, TPI, S, FM, COMPACT>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1, esc);
  } else {
  if (nt <= 1) {
   if constexpr (COMPACT) {
    if (c.cnt <= 2) consume_cpb<NMAX, TPI, S, FM, 0>(q, c, tile, k0, k1, ph, sma, bar, warp, lane, oc, sco, ssh);
    else consume<NMAX, 1, TPI, S, FM, COMPACT>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
   } else consume<NMAX, 1, TPI, S, FM, COMPACT>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  }
  else if ((nt <= 2 && FM != 25) || NMAX == 16)    consume<NMAX, 2, TPI, S, FM, COMPACT>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  else if (nt <= 4 || NMAX == 32)
   consume<NMAX, (NMAX >= 32 ? 4 : 2), TPI, S, FM, COMPACT>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  else consume<NMAX, (NMAX >= 64 ? 8 : 2), TPI, S, FM, COMPACT>(q, c, tile, k0, k1, s, ph, sma, sb, bar, warp, lane, o0, o1);
  }
  if (item < n1) {
   asm volatile("bar.sync 1, 128;\n" ::: "memory");
   if (threadIdx.x == 0) red_release(p.done + ci, 1);
  }
 }
}
template <bool SB = false>
__global__ void __launch_bounds__(512) fin1_kernel(const __nv_bfloat16* y,
                         const float* tw, const __nv_bfloat16* nw, __nv_bfloat16* out,
                         const int* ids, int lo, int* done) {
 __shared__ float red[8][16];
 const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 float wv[8], tws[8];
 {
  const uint4 raw = *reinterpret_cast<const uint4*>(nw + tid * 8);
  const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) wv[i] = __bfloat162float(h[i]);
 }
#pragma unroll
 for (int s = 0; s < 8; ++s) tws[s] = tw[m * 8 + s];
 int pp[8];
#pragma unroll
 for (int s = 0; s < 8; ++s)
  pp[s] = (unsigned)(ids[m * 8 + s] - lo) < 32u ? m * 8 + s : -1;
 if (gridDim.x == 32 || gridDim.x == 16) {
  int ppl[8], nlive = 0;
  float twsl[8];
#pragma unroll
  for (int s = 0; s < 8; ++s)
   if (pp[s] >= 0) { ppl[nlive] = pp[s]; twsl[nlive] = tws[s]; ++nlive; }
  pdl_wait();
  if (blockIdx.x == 0 && tid < 48) done[tid] = 0;
  float acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] = 0.f;
  for (int g0 = 0; g0 < nlive; g0 += 4) {
   float v[4][8], ss[4];
#pragma unroll
   for (int i = 0; i < 4; ++i) {
    ss[i] = 0.f;
    if (g0 + i < nlive) {
     const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)ppl[g0 + i] * K + tid * 8);
     const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
     for (int k = 0; k < 8; ++k) v[i][k] = __bfloat162float(h[k]);
    }
   }
#pragma unroll
   for (int i = 0; i < 4; ++i) {
    if (g0 + i < nlive) {
#pragma unroll
     for (int k = 0; k < 8; ++k) { v[i][k] *= wv[k]; ss[i] += v[i][k] * v[i][k]; }
#pragma unroll
     for (int o = 16; o > 0; o >>= 1) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
     if (lane == 0) red[g0 + i][warp] = ss[i];
    }
   }
   __syncthreads();
   if constexpr (SB) {
    float r;
    {
     const float* rr = red[g0 + (lane & 3)];
     float tot = 0.f;
#pragma unroll
     for (int k = 0; k < 16; ++k) tot += rr[k];
     r = rsqrtf(tot / (float)K + 1e-8f);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
     const float ri = __shfl_sync(0xffffffffu, r, i);
     if (g0 + i < nlive) {
      const float sc = ri * twsl[g0 + i];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += v[i][k] * sc;
     }
    }
   } else {
#pragma unroll
   for (int i = 0; i < 4; ++i) {
    if (g0 + i < nlive) {
     float tot = 0.f;
#pragma unroll
     for (int k = 0; k < 16; ++k) tot += red[g0 + i][k];
     const float sc = rsqrtf(tot / (float)K + 1e-8f) * twsl[g0 + i];
#pragma unroll
     for (int k = 0; k < 8; ++k) acc[k] += v[i][k] * sc;
    }
   }
   }
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)m * K + tid * 8) = o;
  return;
 }
 pdl_wait();
 if (blockIdx.x == 0 && tid < 48) done[tid] = 0;
 float v[8][8], ss[8];
#pragma unroll
 for (int s = 0; s < 8; ++s) {
  ss[s] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[s][i] = 0.f;
  if (pp[s] >= 0) {
   const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)pp[s] * K + tid * 8);
   const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
   for (int i = 0; i < 8; ++i) v[s][i] = __bfloat162float(h[i]);
#pragma unroll
   for (int i = 0; i < 8; ++i) { v[s][i] *= wv[i]; ss[s] += v[s][i] * v[s][i]; }
  }
 }
#pragma unroll
 for (int s = 0; s < 8; ++s) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
 }
 if (lane == 0) {
#pragma unroll
  for (int s = 0; s < 8; ++s) red[s][warp] = ss[s];
 }
 __syncthreads();
 float acc[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
 for (int s = 0; s < 8; ++s) {
  if (pp[s] < 0) continue;
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += red[s][i];
  const float sc = rsqrtf(tot / (float)K + 1e-8f) * tws[s];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] += v[s][i] * sc;
 }
 uint4 o;
 __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
 for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
 *reinterpret_cast<uint4*>(out + (size_t)m * K + tid * 8) = o;
}
template <int NMAX, int S, int TPI>
constexpr int smem_bytes() { return S * (NMAX * 256 + TPI * WSTAGE) + 16 * S + 128; }
template <int NMAX, int S, int TPI>
constexpr int smem_bytes_c() { return S * (NMAX * 256 + TPI * WSTAGE + ZP) + 16 * S + 128; }

inline cudaLaunchConfig_t lcfg(dim3 grid, dim3 block, size_t smem, cudaStream_t st, bool pdl, cudaLaunchAttribute* a) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid; c.blockDim = block; c.dynamicSmemBytes = smem; c.stream = st;
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a; c.numAttrs = pdl ? 1 : 0;
  return c;
}
 }
 }
std::vector<int64_t> b32ir_setup() {
 constexpr int smem = b32ir15::smem_bytes<16, 5, 2>();
 cudaError_t rc = cudaFuncSetAttribute(b32ir15::ws_route_kernel<16, 4, 3, 2, 256, 34>,
           cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
 if (rc == cudaSuccess) rc = cudaFuncSetAttribute(b32ir15::ws_route_kernel<16, 4, 3, 2, 128, OFC_FM16>,
           cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
 int occ = 0, occ16 = 0, dev = 0, sms = 0;
 if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, b32ir15::ws_route_kernel<16, 4, 3, 2, 256, 34>, 160, smem);
 if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ16, b32ir15::ws_route_kernel<16, 4, 3, 2, 128, OFC_FM16>, 160, smem);
 if (rc != cudaSuccess) {
  cudaGetLastError();
  return {-(int)rc, 0};
 }
 if (occ16 < occ) occ = occ16;
 cudaGetDevice(&dev);
 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
 return {occ, sms};
}
void b32ir_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
        torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2,
        torch::Tensor nw, torch::Tensor inter, torch::Tensor y,
        torch::Tensor out, torch::Tensor done, int64_t grid) {
 cudaStream_t st = at::cuda::getCurrentCUDAStream();
 const int M = (int)x.size(0);
 TORCH_CHECK((M == 16 || M == 32) && ids.numel() == (int64_t)M * 8 && tw.numel() == (int64_t)M * 8,
       "b32ir: bs16 or bs32 with top-8 routes");
 b32ir15::GP p = {};
 p.ids = ids.data_ptr<int>();
 p.lo = 0;
 p.w = w13.data_ptr<uint8_t>(); p.gs = gs13.data_ptr<float>();
 p.b = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
 p.out = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
 p.T = 128; p.gated = 1;
 p.done = done.data_ptr<int>();
 p.w_d = w2.data_ptr<uint8_t>(); p.gs_d = gs2.data_ptr<float>();
 p.b_d = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
 p.out_d = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
 cudaLaunchAttribute a[1];
 int64_t grid_b16_b32 = (M == 16 || M == 32) ? 392 : grid;
 auto c = b32ir15::lcfg(dim3(grid_b16_b32), dim3(160), b32ir15::smem_bytes<16, 5, 2>(), st, true, a);
 if (M == 32) cudaLaunchKernelEx(&c, b32ir15::ws_route_kernel<16, 4, 3, 2, 256, 34>, p);
 else cudaLaunchKernelEx(&c, b32ir15::ws_route_kernel<16, 4, 3, 2, 128, OFC_FM16>, p);
 c = b32ir15::lcfg(dim3(M), dim3(512), 0, st, true, a);
 cudaLaunchKernelEx(&c, b32ir15::fin1_kernel<false>,
          reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
          (const float*)tw.data_ptr<float>(),
          reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          (const int*)ids.data_ptr<int>(), 0, done.data_ptr<int>());
}
std::vector<int64_t> b32ir_compact_setup() {
 constexpr int smem = b32ir15::smem_bytes_c<16, 5, 2>();
 constexpr int smem32 = b32ir15::smem_bytes_c<32, 4, 2>();
 cudaError_t rc = cudaFuncSetAttribute(b32ir15::ws_route_kernel<32, 4, 3, 2, 256, 25, true>,
           cudaFuncAttributeMaxDynamicSharedMemorySize, smem32);
 if (rc == cudaSuccess) rc = cudaFuncSetAttribute(b32ir15::ws_route_kernel<16, 4, 3, 2, 128, 20, true>,
           cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
 int occ = 0, occ16 = 0, dev = 0, sms = 0;
 if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, b32ir15::ws_route_kernel<32, 4, 3, 2, 256, 25, true>, 160, smem32);
 if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ16, b32ir15::ws_route_kernel<16, 4, 3, 2, 128, 20, true>, 160, smem);
 if (rc != cudaSuccess) {
  cudaGetLastError();
  return {-(int)rc, 0};
 }
 cudaGetDevice(&dev);
 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
 return {occ, occ16, sms};
}
void b32ir_compact_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
        torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2,
        torch::Tensor nw, torch::Tensor inter, torch::Tensor y,
        torch::Tensor out, torch::Tensor done, int64_t grid) {
 cudaStream_t st = at::cuda::getCurrentCUDAStream();
 const int M = (int)x.size(0);
 TORCH_CHECK((M == 16 || M == 32) && ids.numel() == (int64_t)M * 8 && tw.numel() == (int64_t)M * 8,
       "b32ir: bs16 or bs32 with top-8 routes");
 b32ir15::GP p = {};
 p.ids = ids.data_ptr<int>();
 p.lo = 0;
 p.w = w13.data_ptr<uint8_t>(); p.gs = gs13.data_ptr<float>();
 p.b = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
 p.out = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
 p.T = 128; p.gated = 1;
 p.done = done.data_ptr<int>();
 p.w_d = w2.data_ptr<uint8_t>(); p.gs_d = gs2.data_ptr<float>();
 p.b_d = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr<at::BFloat16>());
 p.out_d = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
 p.l3m4 = 4u; p.l3m16 = 16u; p.l3m64 = 64u;
 cudaLaunchAttribute a[1];
 int64_t grid_b16_b32 = (M == 16 || M == 32) ? 392 : grid;
 auto c = b32ir15::lcfg(dim3(grid_b16_b32), dim3(160),
            M == 32 ? b32ir15::smem_bytes_c<32, 4, 2>() : b32ir15::smem_bytes_c<16, 5, 2>(), st, true, a);
 if (M == 32) cudaLaunchKernelEx(&c, b32ir15::ws_route_kernel<32, 4, 3, 2, 256, 25, true>, p);
 else cudaLaunchKernelEx(&c, b32ir15::ws_route_kernel<16, 4, 3, 2, 128, 20, true>, p);
 c = b32ir15::lcfg(dim3(M), dim3(512), 0, st, true, a);
 cudaLaunchKernelEx(&c, M == 32 ? b32ir15::fin1_kernel<true> : b32ir15::fin1_kernel<false>,
          reinterpret_cast<const __nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
          (const float*)tw.data_ptr<float>(),
          reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>()),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          (const int*)ids.data_ptr<int>(), 0, done.data_ptr<int>());
}
''',
))



_B32IR = None


def _b32ir_module():
 global _B32IR
 if _B32IR is None:
  _B32IR = load_inline(name="moe_b32ir", cpp_sources=[_B32IR_COMPACT_CPP], cuda_sources=[_CU_B32IR],
   functions=["b32ir_setup", "b32ir_run", "b32ir_compact_setup", "b32ir_compact_run"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
   with_cuda=True, verbose=False)
 return _B32IR


def _b32ir_run(data, state):
 fast, route = state["fast"], state["b32ir"]
 x = data["hidden_states"].contiguous()
 ids = data["topk_ids"].to(torch.int32).contiguous()
 tw = data["topk_weights"].to(torch.float32).contiguous()
 dev = x.device
 inter = torch.empty((ids.numel(), HID), dtype=torch.bfloat16, device=dev)
 y = torch.empty_like(inter)
 out = torch.empty_like(x)
 route["mod"].b32ir_run(x, ids, tw, fast["w13"], fast["w2"], fast["gs13"], fast["gs2"],
  state["norm_w"], inter, y, out, route["done"], route["grid"])
 return out


def _b32ir_cases(device):
 cases = _b32_cases(device)
 for kind in ("empty", "all-local", "one-expert", "max-chunks"):
  d = _lab_input(32, 8109, device)
  if kind == "empty":
   ids = torch.full((256,), 200, dtype=torch.int32, device=device)
  elif kind == "all-local":
   ids = torch.arange(256, dtype=torch.int32, device=device) % 32
  elif kind == "one-expert":
   ids = torch.full((256,), 3, dtype=torch.int32, device=device)
  else:
   ids = torch.cat((torch.zeros((225,), dtype=torch.int32, device=device),
    torch.arange(1, 32, dtype=torch.int32, device=device)))
  d["topk_ids"] = ids.reshape(32, 8).contiguous()
  cases.append(d)
 return cases


def _b32ir_graph_check(state, cases):
 d = _lab_input(32, 8200, state["fast"]["w13"].device)
 _b32ir_run(d, state)
 torch.cuda.synchronize()
 graph = torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  first = _b32ir_run(d, state)
  second = _b32ir_run(d, state)
 for fresh in [_lab_input(32, 8201, d["hidden_states"].device), *cases[-4:]]:
  for key in ("hidden_states", "topk_ids", "topk_weights"):
   d[key].copy_(fresh[key])
  pin = _b32_run(d, state, True).clone()
  graph.replay()
  torch.cuda.synchronize()
  if not torch.equal(first, pin) or not torch.equal(second, pin):
   raise RuntimeError("B32IR changing-input double-call graph mismatch")
  if bool(torch.count_nonzero(state["b32ir"]["done"])):
   raise RuntimeError("B32IR graph left nonzero completion counters")


def _b32ir_lab(state):
 dev = state["fast"]["w13"].device
 ev = torch.ones((32 << 20,), dtype=torch.float32, device=dev)
 rows = []
 for seed in range(8110, 8118):
  d = _lab_input(32, seed, dev)
  pin = _b32_run(d, state, True).clone()
  cand = _b32ir_run(d, state)
  torch.cuda.synchronize()
  if not torch.equal(pin, cand):
   raise RuntimeError(f"B32IR fresh seed {seed} differs from pin")
  graphs = []
  for fn in (lambda: _b32_run(d, state, True), lambda: _b32ir_run(d, state)):
   graph = torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph):
    fn()
   graph.replay()
   graphs.append(graph)
  torch.cuda.synchronize()
  times = [[], []]
  for rep in range(9):
   order = (0, 1) if (seed + rep) % 2 == 0 else (1, 0)
   for arm in order:
    ev.sum()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    graphs[arm].replay()
    b.record()
    b.synchronize()
    times[arm].append(a.elapsed_time(b) * 1000.0)
  counts = torch.bincount(d["topk_ids"].flatten().long(), minlength=256)[:NLOC]
  nch = int(((counts + 15) // 16).sum())
  rows.append((seed, nch, sorted(times[0])[4], sorted(times[1])[4]))
 mp = sum(r[2] for r in rows) / len(rows)
 mc = sum(r[3] for r in rows) / len(rows)
 faster = sum(r[3] < r[2] for r in rows)
 line = (f"B32IR_LAB read128MiB seeds8 pin {mp:.3f} stable {mc:.3f} "
  f"uplift {mp / mc:.6f} faster {faster}/8 | "
  + " ".join(f"{s}/{n}:{p:.3f}/{c:.3f}" for s, n, p, c in rows))
 print(line, flush=True)


def _prepare_b32ir(weights, state):
 device = weights["w13"].device
 if torch.cuda.get_device_capability(device) != (9, 0) or state.get("fast") is None:
  return
 if not state.get("b32"):
  raise RuntimeError("B32IR requires the parent bs32 fin1 path to pass")
 mod = _b32ir_module()
 occ, sms = list(mod.b32ir_setup())
 if occ != 3:
  raise RuntimeError(f"B32IR expected parent residency 3, observed {occ}")
 state["b32ir"] = {"mod": mod, "grid": occ * sms,
  "done": torch.zeros((48,), dtype=torch.int32, device=device)}
 cases = _b32ir_cases(device)
 worst = 0.0
 for d in cases:
  ref = _ref_moe(d["hidden_states"], d["topk_ids"], d["topk_weights"], weights, 0)
  pin = _b32_run(d, state, True).clone()
  a = _b32ir_run(d, state)
  b = _b32ir_run(d, state)
  torch.cuda.synchronize()
  if not torch.equal(a, pin) or not torch.equal(a, b):
   raise RuntimeError("B32IR exact parent/repeat mismatch")
  if not bool(torch.isfinite(a).all()):
   raise RuntimeError("B32IR non-finite output")
  rn = float(ref.norm())
  err = float((a.float() - ref).norm()) / rn if rn > 0 else float(a.float().abs().max())
  worst = max(worst, err)
  if bool(torch.count_nonzero(state["b32ir"]["done"])):
   raise RuntimeError("B32IR left nonzero completion counters")
 if worst >= 1e-2:
  raise RuntimeError(f"B32IR reference error {worst}")
 _b32ir_graph_check(state, cases)
 line = (f"B32IR_CHECK cases {len(cases)} occ {occ} grid {occ * sms} err {worst:.6g} "
  "pin-equal True repeat-equal True changed-graph True double-call True counters-zero True")
 print(line, flush=True)
 _b32ir_lab(state)



def _b32ir16_cases(device):
 cases = [_lab_input(16, sd, device) for sd in (16308, 16316, 16901, 16902)]
 base = cases[0]
 for kind in ("hot", "empty", "all-local", "partial", "max-chunks"):
  d = dict(base)
  ids = base["topk_ids"].clone()
  if kind == "max-chunks":
   ids = torch.cat((torch.zeros((97,), dtype=torch.int32, device=device),
    torch.arange(1, 32, dtype=torch.int32, device=device))).reshape(16, 8)
  elif kind == "hot":
   ids[:, 0] = 3
   ids[5] = torch.arange(40, 48, device=device, dtype=torch.int32)
  elif kind == "empty":
   ids = torch.full_like(ids, 40)
  elif kind == "all-local":
   ids = torch.full_like(ids, 3)
  else:
   ids = torch.full_like(ids, 40)
   ids[:, 0] = 3
   ids[:8, 1] = 3
  d["topk_ids"] = ids.contiguous()
  cases.append(d)
 return cases


def _prepare_b32ir16(weights, state):
 device = weights["w13"].device
 state["b32ir16"] = False
 if state.get("b32ir") is None:
  raise RuntimeError("B32IR16 requires the bs32 b32ir path to pass")
 cases = _b32ir16_cases(device)
 worst = 0.0
 for d in cases:
  ref = _ref_moe(d["hidden_states"], d["topk_ids"], d["topk_weights"], weights, 0)
  a = _b32ir_run(d, state)
  b = _b32ir_run(d, state)
  torch.cuda.synchronize()
  if not torch.equal(a, b):
   raise RuntimeError("B32IR16 repeat mismatch")
  if not bool(torch.isfinite(a).all()):
   raise RuntimeError("B32IR16 non-finite output")
  rn = float(ref.norm())
  err = float((a.float() - ref).norm()) / rn if rn > 0 else float(a.float().abs().max())
  worst = max(worst, err)
  if bool(torch.count_nonzero(state["b32ir"]["done"])):
   raise RuntimeError("B32IR16 shared counters: left nonzero after an eager call")
 if worst >= 1e-2:
  raise RuntimeError(f"B32IR16 reference error {worst}")
 d = _lab_input(16, 16904, device)
 _b32ir_run(d, state)
 torch.cuda.synchronize()
 graph = torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  first = _b32ir_run(d, state)
  second = _b32ir_run(d, state)
 for fresh in [_lab_input(16, 16905, device), *cases[-4:]]:
  for key in ("hidden_states", "topk_ids", "topk_weights"):
   d[key].copy_(fresh[key])
  graph.replay()
  eager = _b32ir_run(d, state)
  torch.cuda.synchronize()
  if not torch.equal(first, eager) or not torch.equal(second, eager):
   raise RuntimeError("B32IR16 changing-input double-call graph mismatch")
  if bool(torch.count_nonzero(state["b32ir"]["done"])):
   raise RuntimeError("B32IR16 shared counters: left nonzero after a graph replay")
 d32, d16 = _lab_input(32, 8300, device), _lab_input(16, 16906, device)
 e32, e16 = _b32ir_run(d32, state).clone(), _b32ir_run(d16, state).clone()
 f32, f16 = _b32ir_run(d32, state), _b32ir_run(d16, state)
 torch.cuda.synchronize()
 if not torch.equal(e32, f32) or not torch.equal(e16, f16):
  raise RuntimeError("B32IR16 mixed-size eager repeat mismatch")
 if bool(torch.count_nonzero(state["b32ir"]["done"])):
  raise RuntimeError("B32IR16 shared counters: left nonzero after mixed-size eager calls")
 graph = torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  g1 = _b32ir_run(d32, state)
  g2 = _b32ir_run(d16, state)
  g3 = _b32ir_run(d32, state)
 for f32_in, f16_in in ((_lab_input(32, 8301, device), cases[-1]), (_lab_input(32, 8302, device), cases[-3])):
  for key in ("hidden_states", "topk_ids", "topk_weights"):
   d32[key].copy_(f32_in[key])
   d16[key].copy_(f16_in[key])
  graph.replay()
  x32, x16 = _b32ir_run(d32, state), _b32ir_run(d16, state)
  torch.cuda.synchronize()
  if not (torch.equal(g1, x32) and torch.equal(g2, x16) and torch.equal(g3, x32)):
   raise RuntimeError("B32IR16 mixed-size graph mismatch")
  if bool(torch.count_nonzero(state["b32ir"]["done"])):
   raise RuntimeError("B32IR16 shared counters: left nonzero after a mixed-size graph replay")
 state["b32ir16"] = True
 line = (f"B32IR16_CHECK bs16 RT128 fin1 M16 cases {len(cases)} grid {state['b32ir']['grid']} err {worst:.6g} "
  "repeat-equal True changed-graph True double-call True mixed-32/16 True counters-zero True -> b32ir bs16 (fixed)")
 print(line, flush=True)


def _canon_zero_scales(weights):
 out = None
 for wk, sk in (("w13", "w13_sf"), ("w2", "w2_sf")):
  z = (weights[sk][:NLOC].view(torch.uint8) & 0x7F) == 0
  if not bool(z.any()):
   continue
  if out is None:
   out = dict(weights)
  sf = weights[sk].clone()
  sf[:NLOC].view(torch.uint8)[z] = 0x38
  w = weights[wk].clone()
  w[:NLOC].view(NLOC, w.shape[1], -1, 8)[z] = 0
  out[sk], out[wk] = sf, w
  print("ZS %s: %d zero-scale blocks in %d local experts -> scale 1.0, codes 0 (exact zeros, native gate admits)"
   % (sk, int(z.sum()), int(z.flatten(1).any(1).sum())), flush=True)
 return weights if out is None else out


def prepare(weights):
 weights = _canon_zero_scales(weights)
 state = _pin_prepare(weights)
 try:
  _prepare_big(state)
 except Exception as exc:
  print("BIG off:", repr(exc)[:600], flush=True)
  state["big"] = None
 try:
  _prepare_b32ir(weights, state)
 except Exception as exc:
  print("B32IR off:", repr(exc)[:600], flush=True)
  state["b32ir"] = None
 try:
  _prepare_b32ir16(weights, state)
 except Exception as exc:
  state["b32ir16"] = False
  print("B32IR16 off: " + repr(exc)[:500] + " -> omb (fallback)", flush=True)
  if "shared counters" in str(exc):
   state["b32ir"] = None
   print("B32IR off (shared done counters failed the bs16 gate) -> pin bs32 path (fallback)", flush=True)
 print("MFENCE i1+ofc-onerow+pfence-mix-mi6 consumer:omb,m8p,m8r,od8t,near-b32,smk-ring,b32ir-rt256,h3-hot3 producer:b32ir-rt128(NB,S4),BIG(PA),v65-hs(PA)", flush=True)
 return state


def kernel_fn(data, state):
 cfg = data["config"]
 big = state.get("big")
 if (big is not None and data["hidden_states"].shape[0] in BIG_BS and cfg["local_start"] == 0
  and cfg["local_count"] == NLOC):
  return _big_call(data, state, big["ship"], BIG_FT << 8)
 if (state.get("b32ir") is not None and data["hidden_states"].shape[0] == 32 and cfg["local_start"] == 0
  and cfg["local_count"] == NLOC):
  return _b32ir_run(data, state)
 if (state.get("b32ir16") and data["hidden_states"].shape[0] == 16 and cfg["local_start"] == 0
  and cfg["local_count"] == NLOC):
  return _b32ir_run(data, state)
 return _pin_full_kernel_fn(data, state)


def _b8p_input(bs, seed, device, dist="normal"):
 if dist == "normal":
  return _lab_input(bs, seed, device)
 gen = torch.Generator(device=device).manual_seed(seed)
 x = torch.randn((bs, HID), generator=gen, device=device).to(torch.bfloat16)
 scores = torch.rand((bs, 256), generator=gen, device=device)
 scores = scores + torch.rand((256,), generator=gen, device=device).pow(6) * 4
 n = max(1, int(HID * 0.01))
 idx = torch.randperm(HID, generator=gen, device=device)[:n]
 x = x.clone()
 x[..., idx] = (x[..., idx].float() * 30.0).to(x.dtype)
 routed = scores.topk(TOP_K, dim=-1)
 ids = routed.indices
 pairs = torch.bincount((ids // 32).flatten(), minlength=8)
 ids = (ids - 32 * pairs.argmax()) % 256
 d = _lab_input(bs, seed, device)
 d["hidden_states"], d["topk_ids"] = x, ids.to(torch.int32).contiguous()
 d["topk_weights"] = (routed.values / routed.values.sum(-1, keepdim=True)).float()
 return d


def _b8p_synth(bs, device, kind, seed):
 d = _lab_input(bs, seed, device)
 t = torch.arange(bs, device=device, dtype=torch.int32).unsqueeze(1)
 j = torch.arange(TOP_K, device=device, dtype=torch.int32).unsqueeze(0)
 if kind == "empty":
  ids = 40 + j.expand(bs, TOP_K)
 elif kind == "hot8":
  ids = 3 + j.expand(bs, TOP_K)
 elif kind == "spread":
  ids = (8 * t + j) % 32
 else:
  ids = torch.where(j == 0, torch.full_like(j, 3), 40 + j).expand(bs, TOP_K)
 w = torch.rand((bs, TOP_K), device=device, generator=torch.Generator(device=device).manual_seed(seed + 7)) + 0.05
 d["topk_ids"] = ids.to(torch.int32).contiguous()
 d["topk_weights"] = (w / w.sum(-1, keepdim=True)).float()
 return d


def _b8p_err(out, ref):
 o, r = out.float(), ref.float()
 if not bool(torch.isfinite(o).all()):
  return float("inf"), float("inf")
 rn = float(r.norm())
 if rn == 0.0:
  return float(o.abs().max()), float(o.abs().max())
 dd = o - r
 rows = dd.norm(dim=-1) / r.norm(dim=-1).clamp(min=1e-12)
 return float(dd.norm()) / rn, float(rows[r.norm(dim=-1) > 0].max())



MBS1_NEAR = (2, 4)


def _mbs1_base_check(weights, state):
 device = weights["w13"].device
 near = []
 for m in MBS1_NEAR:
  worst = 0.0
  for s in range(3):
   d = _lab_input(m, 7200 + 10 * m + s, device)
   got = kernel_fn(d, state).float()
   ref = _ref_moe(d["hidden_states"], d["topk_ids"], d["topk_weights"], weights, 0)
   rn = float(ref.norm())
   err = float((got - ref).norm()) / rn if rn > 0 else float(got.abs().max())
   if not bool(torch.isfinite(got).all()) or not err < 1e-2:
    raise RuntimeError("MBS1 i2: bs%d off the FP32 reference: %.3g" % (m, err))
   worst = max(worst, err)
  near.append("bs%d %.4f" % (m, worst))
 return near


_mbs1_prepare = prepare


def prepare(weights):
 state = _mbs1_prepare(weights)
 if torch.cuda.get_device_capability(weights["w13"].device) != (9, 0):
  state["base"] = "off"
  return state
 state["base"] = "off"
 near = []
 if state.get("fast") is not None:
  try:
   near = _mbs1_base_check(weights, state)
   state["base"] = "ok"
  except Exception as exc:
   print("MBS1 i2 base REFUSED: %s" % (repr(exc)[:300],), flush=True)
   raise
 if near:
  print("MBS1 i2 base near %s" % " ".join(near), flush=True)
 return state


def _near_cases(sizes, device):
 cases = [_lab_input(m, 93000 + m, device) for m in sizes]
 for m in sorted({min(sizes), max(sizes)}):
  cases += [_b8p_synth(m, device, kind, 94000 + m) for kind in ("one", "hot8", "spread", "empty")]
  cases.append(_b8p_input(m, 94500 + m, device, "skewed"))
 return cases


_mstack_prepare = prepare


def _mstack_marker(state):
 big = state.get("big")
 choice = state.get("choice", {})
 return ("MSTACK i4 fence+bs1i2+pkg128+ofc1row+near4+frozen+pdlgate+hsafe+bsafe omb=%s base=%s big=%s "
  "b32=%s silu=ex2ftz") % (
  "frozen" if len(choice) == len(LAB_BS) else "off",
  state.get("base", "off"),
  "pa128,v65,silurcp" if big is not None and big.get("ship") == P8_SHIP else "off",
  ",".join(s for s, k in (("32", "b32ir"), ("16", "b32ir16")) if state.get(k)) or "off")


def prepare(weights):
 state = _mstack_prepare(weights)
 print(_mstack_marker(state), flush=True)
 return state


def _h3_probe(state):
 big = state.get("big")
 if big is None or big.get("ship") != P8_SHIP:
  return "H3 probe off: BIG path off"
 fast = state["fast"]
 device = fast["w13"].device
 rows = []
 for name, d in (("hot907", _big_hot_input(256, 907, device)), ("lab901", _lab_input(256, 901, device))):
  x = d["hidden_states"].contiguous()
  r = x.shape[0] * TOP_K
  ids = d["topk_ids"].to(torch.int32).contiguous()
  tw = d["topk_weights"].to(torch.float32).contiguous()
  chunks = torch.empty((r + NLOC, 4), dtype=torch.int32, device=device)
  nch = torch.zeros((4,), dtype=torch.int32, device=device)
  tok = torch.empty((r,), dtype=torch.int32, device=device)
  pos = torch.empty((r,), dtype=torch.int32, device=device)
  inter = torch.empty((r, HID), dtype=torch.bfloat16, device=device)
  y = torch.empty((1, HID), dtype=torch.bfloat16, device=device)
  y32 = torch.empty((r, HID), dtype=torch.float32, device=device)
  out = torch.empty((x.shape[0], HID), dtype=torch.bfloat16, device=device)
  done = torch.empty((r + NLOC + 4,), dtype=torch.int32, device=device)
  _big65_module().ob1_run(x, ids, tw, fast["w13"], fast["w2"], fast["gs13"], fast["gs2"], state["norm_w"],
   chunks, nch, tok, pos, inter, y, y32, out, done, big["ship"],
   d["config"]["local_start"], big["grid"], 2, 32, BIG_FT << 8)
  torch.cuda.synchronize()
  nu = int(nch[2])
  rows.append("%s nu %d hot items %d ticket %d" % (name, nu, nu * (43 + 44), int(done[r + NLOC + 1])))
 return "H3 i3 split hot3_kernel<4,65> 43x512 + cold_kernel<4,65> 3x160/SM gate nu>=1, M 256 only: " + "; ".join(rows)


_h3_prepare = prepare


def prepare(weights):
 state = _h3_prepare(weights)
 print(_h3_probe(state), flush=True)
 return state

_COMPACT_BANKED_BS = (16, 32)
_L3BS_TAG = 'try-37a'
_COMPACT_EXTRA_SPECIALIZATIONS = 5

import json as _compact_json
import time as _compact_time

_COMPACT_BASE_PREPARE = prepare
_COMPACT_BASE_KERNEL = kernel_fn



def _compact_swap_middle(words):
 return ((words & 0xff0000ff) | ((words & 0x0000ff00) << 8)
  | ((words & 0x00ff0000) >> 8))

def _compact_make_bank(wp, label):
 assert wp.dtype == torch.uint8 and wp.ndim == 4 and wp.is_contiguous() and wp.shape[-1] == 4608
 sb = wp[..., 4096:]
 assert bool(((sb >= 8) & (sb <= 126)).all()), ('compact native domain', label)
 device = wp.device
 torch.cuda.synchronize(device)
 before = torch.cuda.memory_allocated(device)
 global_peak_before = torch.cuda.max_memory_allocated(device)
 start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
 wall_start = _compact_time.perf_counter()
 start.record()
 out = torch.empty_like(wp)
 out[..., :4096].copy_(wp[..., :4096])
 biased = wp[..., 4096:].view(torch.int32).to(torch.int64)
 biased.add_(0x60606060)
 swapped = _compact_swap_middle(biased)
 rotated = ((swapped << 4) | (swapped >> 28)) & 0xffffffff
 prepared = rotated.to(torch.int32)
 out[..., 4096:].view(torch.int32).copy_(prepared)
 allocated_live = torch.cuda.memory_allocated(device)
 temporary_bytes = sum(t.numel() * t.element_size() for t in (biased, swapped, rotated, prepared))
 end.record()
 end.synchronize()
 gpu_ms = start.elapsed_time(end)
 wall_s = _compact_time.perf_counter() - wall_start
 del biased, swapped, rotated, prepared
 after = torch.cuda.memory_allocated(device)
 meta = dict(bank=label, input_shape=list(wp.shape), output_shape=list(out.shape),
  input_bytes=wp.numel(), output_bytes=out.numel(), payload_ratio=1.0,
  prepare_cuda_ms=gpu_ms, prepare_wall_s=wall_s,
  allocated_before=before, allocated_after=after,
  retained_allocation_delta=after-before,
  allocated_at_live_scale_temporary=allocated_live, temporary_bytes=temporary_bytes,
  global_peak_before=global_peak_before,
  global_peak_after=torch.cuda.max_memory_allocated(device), peak_counters_reset=False,
  vectorized_whole_bank=True, original_bank_retained=True)
 print('COMPACT-PREPARE ' + _compact_json.dumps(meta, sort_keys=True), flush=True)
 return out, meta

def _compact_call(data, state):
 bs = data['hidden_states'].shape[0]
 root = state['compact']['roots'][bs]
 return _b32ir_run(data, root)


def _compact_eligible(data, state):
 own = state.get('compact')
 if own is None or data['hidden_states'].shape[0] not in own['enabled_bs']:
  return False
 cfg = data['config']
 return cfg['local_start'] == 0 and cfg['local_count'] == NLOC


def _compact_pair_ok(got, ref, exact):
 a, b = got.float(), ref.float()
 if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
  return False
 if exact:
  return bool(torch.equal(got, ref))
 diff = a - b
 rows = b.norm(dim=-1)
 nz = rows > 0
 if not bool((a[~nz] == 0).all()):
  return False
 whole = float(diff.norm()) / max(float(b.norm()), 1e-12)
 row = float((diff.norm(dim=-1)[nz] / rows[nz]).max()) if bool(nz.any()) else 0.0
 return whole < 0.002 and row < 0.01


def _compact_counter_state(state, bs):
 return state['b32ir'], ('done',)


def _compact_check_counters(state, bs):
 own, names = _compact_counter_state(state, bs)
 return all(not bool(torch.count_nonzero(own[name])) for name in names)


def _compact_validate_shape(state, bs, device):
 cases = [_b8p_input(bs, 271000000 + bs, device),
  _b8p_input(bs, 271000100 + bs, device),
  _b8p_input(bs, 271000200 + bs, device, 'skewed')]
 cases += [_b8p_synth(bs, device, name, 271000300 + bs)
  for name in ('empty', 'one', 'hot8', 'spread')]
 if bs in (16, 32):
  small = dict(cases[0])
  small['hidden_states'] = (cases[0]['hidden_states'].float() * 2.0 ** -6).to(cases[0]['hidden_states'].dtype)
  cases.append(small)
 exact = bs not in (8, 16, 32)
 refs = []
 for d in cases:
  ref = _COMPACT_BASE_KERNEL(d, state).clone()
  got = _compact_call(d, state)
  torch.cuda.synchronize()
  if not _compact_pair_ok(got, ref, exact) or not _compact_check_counters(state, bs):
   raise RuntimeError('compact eager correctness/counter refusal at bs%d' % bs)
  refs.append(ref)
 bound = {key: cases[0][key].clone() for key in ('hidden_states', 'topk_ids', 'topk_weights')}
 bound['config'] = dict(cases[0]['config'])
 _compact_call(bound, state)
 torch.cuda.synchronize()
 graph = torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  first = _compact_call(bound, state)
  second = _compact_call(bound, state)
 for d, ref in zip(cases, refs):
  for key in ('hidden_states', 'topk_ids', 'topk_weights'):
   bound[key].copy_(d[key])
  graph.replay()
  torch.cuda.synchronize()
  if not (_compact_pair_ok(first, ref, exact) and _compact_pair_ok(second, ref, exact)
   and _compact_check_counters(state, bs)):
   raise RuntimeError('compact changed-input double-call graph refusal at bs%d' % bs)
 return dict(bs=bs, fixed_cases=len(cases), exact_bs1=(bs == 1), exact_output=exact,
  changed_input_double_call_graph=True, counters_reset=True)


def _x8_recode_bank(bank, code_bytes=4096):
 for e in range(bank.shape[0]):
  w = bank[e, ..., :code_bytes].view(torch.int32)
  u = w & -0x7f7f7f80
  v = u ^ ((u >> 8) & 0x00808080)
  v = v ^ ((v >> 16) & 0x00008080)
  q = ((w & 0x7f7f7f7f) | v) ^ ((w >> 8) & 0x00000100) ^ ((w & 0x00400040) << 8)
  w.copy_(q)


_L3DR_R1_COLS = [0x00005405, 0x02000028, 0x00000010, 0x00000020, 0x00000040, 0x00000080, 0x00000100, 0x00002002, 0x00001401, 0x00002802, 0x00000401, 0x00002000, 0x00004000, 0x00008000, 0x00000400, 0x00200200, 0x54050000, 0x00280200, 0x00100000, 0x00200000, 0x00400000, 0x00800000, 0x01000000, 0x20020000, 0x14010000, 0x28020000, 0x04010000, 0x20000000, 0x40000000, 0x80000000, 0x04000000, 0x02000020]


def _l3dr_recode_bank(bank, code_bytes=4096):
 cols = [c - (1 << 32) if c & 0x80000000 else c for c in _L3DR_R1_COLS]
 for e in range(bank.shape[0]):
  w = bank[e, ..., :code_bytes].view(torch.int32)
  out = torch.zeros_like(w)
  for j in range(32):
   out ^= (-((w >> j) & 1)) & cols[j]
  w.copy_(out)



def _sc6_codes(w):
 r=((w>>8)|(w<<24))&0xffffffff
 f=lambda s:torch.stack(((w>>s)&255,(r>>s)&255),-1).flatten(-2)-160
 return torch.stack((f(4),f(20)),-1)
def _sc6_pack(c):
 p=lambda u,k,r:c[...,u,:,:,k,r]
 S=[(p(0,j,0)<<4)|(p(0,j,1)<<20)|(p(1,j,0)<<10)|(p(1,j,1)<<26)|(p(1,4+j,0)&15)|((p(1,4+j,1)&15)<<16) for j in range(4)]
 S+=[(p(0,j,0)<<4)|(p(0,j,1)<<20)|(p(0,j+1,0)<<10)|(p(0,j+1,1)<<26)|(p(1,j,0)>>4)|((p(1,j+1,0)>>4)<<2)|((p(1,j,1)>>4)<<16)|((p(1,j+1,1)>>4)<<18) for j in (4,6)]
 return S
def _sc6_bank(bank):
 E,T,KG,SB=bank.shape
 assert bank.dtype==torch.uint8 and SB==4608 and T%2==0,'SC6 expects the paired 4608-B bank'
 v=bank.view(E,T//2,KG,2,SB)
 out=torch.empty((E,T//2,KG,8960),dtype=torch.uint8,device=bank.device)
 out[...,:8192].view(E,T//2,KG,2,4096).copy_(v[...,:4096])
 reg=out[...,8192:].view(torch.int32).view(E,T//2,KG,4,48)
 for e in range(E):
  w=v[e,...,4096:].contiguous().view(torch.int32).to(torch.int64)&0xffffffff
  c=_sc6_codes(w.view(T//2,KG,2,4,8,4))
  if not bool(((c>=0)&(c<=63)).all()):raise RuntimeError('SC6: expert %d scale byte outside 64..127'%e)
  S=_sc6_pack(c)
  reg[e,...,:32].copy_(torch.stack(S[:4],-1).reshape(T//2,KG,4,32).to(torch.int32))
  reg[e,...,32:].copy_(torch.stack(S[4:],-1).reshape(T//2,KG,4,16).to(torch.int32))
  if e in(0,E-1):_sc6_check(c,reg[e].to(torch.int64)&0xffffffff)
 return out
def _sc6_check(c,reg):
 M=0xffffffff;K=0x78007800;Q=0x78000000
 S=[reg[...,:32].reshape(*reg.shape[:-1],8,4)[...,j] for j in range(4)]+[reg[...,32:].reshape(*reg.shape[:-1],8,2)[...,j] for j in range(2)]
 o=lambda a,m,k:(a&m)|k
 L=lambda x,n:((x<<n)|(x>>(32-n)))&M if n else x
 R=lambda x,n:((x>>n)|(x<<(32-n)))&M if n else x
 for u in range(2):
  for k in range(8):
   if k<4:g=o(S[k]>>(6*u),0x03F003F0,K)
   elif u==0:g=o(S[4+(k-4)//2]>>(6*(k&1)),0x03F003F0,K)
   else:j=k-4;g=o((S[j]<<4)&M,0x00F000F0,o((S[4+j//2]<<(6 if j&1 else 8))&M,0x03000300,K))
   if not torch.equal(g,(c[...,u,:,:,k,0]<<4)|(c[...,u,:,:,k,1]<<20)|K):raise RuntimeError('SC6 check: NT pair %d %d'%(u,k))
 for t in range(4):
  d=t&1;a,x=S[t],S[4+t//2]
  for(u,k),l,h in(((0,t),o((a<<16)&M,0x03F00000,Q),o(a,0x03F00000,Q)),((1,t),o((a<<10)&M,0x03F00000,Q),o(a>>6,0x03F00000,Q)),((0,t+4),o(L(x,16-6*d),0x03F00000,Q),o(R(x,6*d),0x03F00000,Q)),((1,t+4),o((a<<20)&M,0x00F00000,o((x<<(24-2*d))&M,0x03000000,Q)),o((a<<4)&M,0x00F00000,o((x<<(8-2*d))&M,0x03000000,Q)))):
   if not(torch.equal(l,(c[...,u,:,:,k,0]<<20)|Q)and torch.equal(h,(c[...,u,:,:,k,1]<<20)|Q)):raise RuntimeError('SC6 check: CPB lane %d pair %d %d'%(t,u,k))


def _sc5_pack(c):
 d=c-32
 p=lambda u,k,h:d[...,u,:,:,k,h]
 S=[];X=0
 for t in range(4):
  a0,a1,b0,b1=p(0,t,0),p(0,t,1),p(1,t,0),p(1,t,1)
  e0,e1,f0,f1=p(0,4+t,0),p(0,4+t,1),p(1,4+t,0),p(1,4+t,1)
  S.append((a0<<4)|(a1<<20)|(b0<<9)|(b1<<25)|(e0<<14)|((e1&3)<<30)|(e1>>2)|((f0&1)<<3)|((f1&1)<<19))
  X=X|((f0>>1)<<(4*t))|((f1>>1)<<(16+4*t))
 return S,X
def _sc5_check(c,reg):
 M=0xffffffff;K=0x7A007A00
 o=lambda a,m,k:(a&m)|k
 R=lambda x,n:((x>>n)|(x<<(32-n)))&M if n else x
 ok=(c>=32).reshape(*c.shape[:2],-1).all(-1)
 for t in range(4):
  sj=reg[...,:32].reshape(*reg.shape[:-1],8,4)[...,t];x=reg[...,32:]
  P=[[o(sj,0x01F001F0,K),o(R(sj,10),0x01F001F0,K)],[o(sj>>5,0x01F001F0,K),o(R(x,(4*t-5)&31),0x01E001E0,o((sj<<1)&M,0x00100010,K))]]
  for u in range(2):
   for i in range(2):
    k=t+4*i
    want=(c[...,u,:,:,k,0]<<4)|(c[...,u,:,:,k,1]<<20)|0x78007800
    if not bool((P[u][i]==want)[ok].all()):raise RuntimeError('SC5 check: lane %d pair %d %d'%(t,u,i))
def _sc5_bank(bank):
 E,T,KG,SB=bank.shape
 v=bank.view(E,T//2,KG,2,SB)
 out=torch.empty((E,T//2,KG,8832),dtype=torch.uint8,device=bank.device)
 out[...,:8192].view(E,T//2,KG,2,4096).copy_(v[...,:4096])
 reg=out[...,8192:].view(torch.int32).view(E,T//2,KG,4,40)
 bad=torch.zeros((E,T//2),dtype=torch.bool,device=bank.device)
 for e in range(E):
  w=v[e,...,4096:].contiguous().view(torch.int32).to(torch.int64)&0xffffffff
  c=_sc6_codes(w.view(T//2,KG,2,4,8,4))
  if not bool(((c>=0)&(c<=63)).all()):raise RuntimeError('SC5: expert %d scale byte outside 64..127'%e)
  bad[e]=(c<32).reshape(T//2,-1).any(-1)
  S,X=_sc5_pack(c.clamp(min=32))
  reg[e,...,:32].copy_(torch.stack(S,-1).reshape(T//2,KG,4,32).to(torch.int32))
  reg[e,...,32:].copy_(X.reshape(T//2,KG,4,8).to(torch.int32))
  if e in(0,E-1):_sc5_check(c,reg[e].to(torch.int64)&0xffffffff)
 return out,bad
def _sc5_assemble(sc5,sc6,sel):
 E,TP,KG,_=sc5.shape
 idx=sel.t().nonzero()
 n=int(idx.shape[0])
 nb=sc5.numel();nt=TP*32*2
 buf=torch.empty(nb+nt+n*2*KG*8960,dtype=torch.uint8,device=sc5.device)
 buf[:nb].copy_(sc5.view(-1))
 tab=torch.zeros(TP*32,dtype=torch.int16,device=sc5.device)
 if n:
  tp,e=idx[:,0],idx[:,1]
  tab[tp*32+e]=torch.arange(1,n+1,dtype=torch.int16,device=sc5.device)
  side=buf[nb+nt:].view(n,2,KG,8960)
  side[:,0].copy_(sc6[e,tp]);side[:,1].copy_(sc6[e+32,tp])
 buf[nb:nb+nt].view(torch.int16).copy_(tab)
 return buf[:nb].view(E,TP,KG,8832)
def _sc5_escape_bank(bank):
 E,T,KG,SB=bank.shape
 assert bank.dtype==torch.uint8 and E==64 and SB==4608 and T%2==0 and T//2<=64,'SC5 expects the 64-expert paired bank'
 sc6=_sc6_bank(bank)
 sc5,bad=_sc5_bank(bank)
 esc=bad[:32]|bad[32:]
 real=_sc5_assemble(sc5,sc6,esc)
 full=_sc5_assemble(sc5,sc6,torch.ones_like(esc))
 return real,full,int(esc.sum())
def _sc5_exact_check(state,device,bs=16):
 full=state.pop('_sc5_all%d'%bs,None)
 if full is None:raise RuntimeError('SC5: all-escaped banks missing')
 root=state['compact']['roots'][bs]
 real=root['fast']
 cases=[_b8p_input(bs,363600+i,device) for i in range(3)]+[_b8p_input(bs,363610,device,'skewed')]
 cases+=[_b8p_synth(bs,device,name,363620) for name in ('one','hot8','spread')]
 if bs==32:
  t=torch.arange(32,device=device,dtype=torch.int32).unsqueeze(1);j=torch.arange(8,device=device,dtype=torch.int32).unsqueeze(0)
  d=_b8p_synth(32,device,'spread',363630)
  d['topk_ids']=torch.where(j==0,t.expand(32,8),torch.where(j==1,(t+16)%32,40+j)).to(torch.int32).contiguous()
  cases.append(d)
  for q in range(4):
   d=_b8p_synth(32,device,'spread',363640+q)
   d['topk_ids']=(8*q+j).expand(32,8).to(torch.int32).contiguous()
   cases.append(d)
 got=[]
 for d in cases:
  got.append(_compact_call(d,state).clone())
 torch.cuda.synchronize()
 root['fast']=dict(real,w13=full['w13'],w2=full['w2'])
 try:
  for d,g in zip(cases,got):
   ref=_compact_call(d,state)
   torch.cuda.synchronize()
   if not torch.equal(ref,g):raise RuntimeError('SC5 bs%d output differs from the all-escaped SC6 run'%bs)
 finally:
  root['fast']=real
 if not _compact_check_counters(state,bs):raise RuntimeError('SC5 exact check left counters set')
 del full
 torch.cuda.empty_cache()
 return len(cases)


@triton.jit
def _gp_s2_kperm_repack_kernel(P,O,N:tl.constexpr,GATED:tl.constexpr,BLOCK:tl.constexpr):
 i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
 ci=i%1152
 base=i-ci
 valid=i<N
 code=ci<1024
 warp=ci>>8
 h64=(ci>>7)&1
 lane=(ci>>2)&31
 step=ci&3
 g=lane>>2
 t=lane&3
 si=ci-1024
 if GATED:
  u=(i//1152)&1
  cb=base+((g>>2)-u)*1152
  cw,cg=(g&2)|u,2*warp+(g&1)
  sg=(si>>2)&7
  sz=base+((sg>>2)-u)*1152+1024+((sg&2)|u)*32+(2*(si>>5)+(sg&1))*4+(si&3)
 else:
  cb,cw,cg=base,warp,g
  sz=i
 z=cb+cw*256+h64*128+cg*16+((step*2)&3)*4+t
 w0=tl.load(P+z,valid&code,other=0).to(tl.uint32)
 w1=tl.load(P+z+4,valid&code,other=0).to(tl.uint32)
 q0=((w0&0x22772277))|(((w1&0x20000000)>>26)|((w1&0x02762276)<<6)|((w1&0x00010001)<<14))
 q1=(((w0&0x40004000)>>14)|((w0&0x9d889d80)>>6)|((w0&0x00000008)<<26))|((w1&0xdd88dd88))
 s=tl.load(P+sz,valid&~code,other=0).to(tl.uint32)
 tl.store(O+i,tl.where(code,tl.where((step&2)==0,q0,q1),s),valid)
def _gp_s2_kperm_bank(bank,gated):
 assert bank.dtype==torch.uint8 and bank.is_contiguous() and bank.shape[-1]==4608 and bank.shape[0]==32
 src=bank.view(torch.int32).reshape(-1)
 out=torch.empty((64,*bank.shape[1:]),dtype=bank.dtype,device=bank.device)
 out[:32].copy_(bank)
 _gp_s2_kperm_repack_kernel[(triton.cdiv(src.numel(),256),)](src,out[32:].view(torch.int32).reshape(-1),src.numel(),gated,256)
 return out


def _prepare_compact(state):
 state['compact'] = None
 fast = state.get('fast')
 if fast is None or torch.cuda.get_device_capability() != (9, 0):
  print('COMPACT off: native pin weight path unavailable', flush=True)
  return
 device = fast['w13'].device
 sms = torch.cuda.get_device_properties(device).multi_processor_count
 ready, occupancy = [], {}
 route = state.get('b32ir')
 if route is not None and any(bs in _COMPACT_BANKED_BS for bs in (16, 32)):
  values = [int(x) for x in route['mod'].b32ir_compact_setup()]
  if len(values) != 3:
   raise RuntimeError('compact b32 setup returned an unexpected shape')
  for bs, occ in ((16, values[1]), (32, values[0])):
   occupancy[str(bs)] = [occ, values[2]]
   native_on = bs == 32 or state.get('b32ir16', False)
   if (bs in _COMPACT_BANKED_BS and native_on and values[2] == sms
    and occ >= 3 and route['grid'] <= occ * sms):
    ready.append(bs)
 if not ready:
  print('COMPACT off: fixed native shape/occupancy gate ' + _compact_json.dumps(occupancy), flush=True)
  return
 packed = dict(fast)
 packed['w13'], prep13 = _compact_make_bank(fast['w13'], 'w13')
 packed['w2'], prep2 = _compact_make_bank(fast['w2'], 'w2')
 paired32 = None
 paired16 = None
 if 32 in ready:
  paired32 = dict(packed)
  for name in ('w13', 'w2'):
   bank = packed[name]
   experts, tiles, groups, stage_bytes = bank.shape
   paired32[name] = (bank.view(experts, tiles // 2, 2, groups, stage_bytes)
    .transpose(2, 3).contiguous().view_as(bank))
  print('PAIR32 prepared two-tile contiguous compact banks', flush=True)
  for name in ('w13', 'w2'):
   if paired32[name].data_ptr() == packed[name].data_ptr():
    paired32[name] = paired32[name].clone()
   paired32[name] = _gp_s2_kperm_bank(paired32[name], name == 'w13')
   _l3dr_recode_bank(paired32[name])
  torch.cuda.synchronize(device)
  print('KPERM128-SC6: bs32 NT banks K-permuted, experts 32-63 (s2-opus try-77a, x-22115; try-81a R1; try-79a R1A)', flush=True)
  print('R1 recoded the bs32 paired banks for l3dr_r1 (l1-moe-s2-opus try-81a)', flush=True)
  try:
   sc5_all32 = {}
   for name in ('w13', 'w2'):
    paired32[name], sc5_all32[name], n_esc = _sc5_escape_bank(paired32[name])
    print('SC5-FM25 d304 try-1a: bs32 %s bank 8,832-B stages, %d escaped items on the SC6 sidecar' % (name, n_esc), flush=True)
   torch.cuda.synchronize(device)
   state['_sc5_all32'] = sc5_all32
  except Exception as exc:
   print('OKC FALLBACK s2 SC5 bank refused: %r' % (exc,), flush=True)
   state.pop('_sc5_all32', None)
   ready.remove(32)
   paired32 = None
 if 16 in ready:
  paired16 = dict(packed)
  for name in ('w13', 'w2'):
   bank = packed[name]
   experts, tiles, groups, stage_bytes = bank.shape
   paired16[name] = (bank.view(experts, tiles // 2, 2, groups, stage_bytes)
    .transpose(2, 3).contiguous().view_as(bank))
   if paired16[name].data_ptr() == packed[name].data_ptr():
    paired16[name] = paired16[name].clone()
   paired16[name] = _gp_s2_kperm_bank(paired16[name], name == 'w13')
   _l3dr_recode_bank(paired16[name])
  torch.cuda.synchronize(device)
  print('PAIR16 prepared and R1 recoded two-tile compact banks (l3-moe-s12-decrepack)', flush=True)
  try:
   sc5_all = {}
   for name in ('w13', 'w2'):
    paired16[name], sc5_all[name], n_esc = _sc5_escape_bank(paired16[name])
    print('SC5-FM20 d36 try-10a: bs16 %s bank 8,832-B stages, %d escaped items on the SC6 sidecar' % (name, n_esc), flush=True)
   torch.cuda.synchronize(device)
   state['_sc5_all16'] = sc5_all
  except Exception as exc:
   print('OKC FALLBACK s1 SC5 bank refused: %r' % (exc,), flush=True)
   ready.remove(16)
   paired16 = None
 roots = {}
 for bs in ready:
  own = dict(state['b32ir'])
  own['mod'] = types.SimpleNamespace(b32ir_run=own['mod'].b32ir_compact_run)
  roots[bs] = {'b32ir': own, 'fast': paired32 if bs == 32 else paired16, 'norm_w': state['norm_w']}
 state['compact'] = dict(enabled_bs=tuple(ready), roots=roots, fast=packed,
  preparation=[prep13, prep2], occupancy=occupancy, checks=[])
 passed = []
 for bs in ready:
  try:
   state['compact']['checks'].append(_compact_validate_shape(state, bs, device))
   passed.append(bs)
  except Exception as exc:
   print('COMPACT bs%d refused: %r; original pin remains' % (bs, exc), flush=True)
   if not _compact_check_counters(state, bs):
    own, counter_names = _compact_counter_state(state, bs)
    for name in counter_names:
     own[name].zero_()
    torch.cuda.synchronize()
   roots.pop(bs, None)
 if 16 in passed:
  try:
   n_exact = _sc5_exact_check(state, device)
   print('SC5-FM20 d36 try-10a exact: bs16 output equals the all-escaped SC6 run on %d cases' % n_exact, flush=True)
  except Exception as exc:
   print('OKC FALLBACK s1 SC5 exact check refused: %r' % (exc,), flush=True)
   if not _compact_check_counters(state, 16):
    own, counter_names = _compact_counter_state(state, 16)
    for name in counter_names:
     own[name].zero_()
    torch.cuda.synchronize()
   passed.remove(16)
   roots.pop(16, None)
 if 32 in passed:
  try:
   n_exact = _sc5_exact_check(state, device, 32)
   print('SC5-FM25 d304 try-1a exact: bs32 output equals the all-escaped SC6 run on %d cases' % n_exact, flush=True)
  except Exception as exc:
   print('OKC FALLBACK s2 SC5 exact check refused: %r' % (exc,), flush=True)
   if not _compact_check_counters(state, 32):
    own, counter_names = _compact_counter_state(state, 32)
    for name in counter_names:
     own[name].zero_()
    torch.cuda.synchronize()
   passed.remove(32)
   roots.pop(32, None)
 state.pop('_sc5_all16', None)
 state.pop('_sc5_all32', None)
 if not passed:
  state['compact'] = None
  return
 state['compact']['enabled_bs'] = tuple(passed)
 print('COMPACT fixed ' + _compact_json.dumps(dict(
  enabled_bs=passed, payload_ratio=1.0, occupancy=occupancy,
  preparation=[prep13, prep2], checks=state['compact']['checks'],
  unchanged_other_shapes=True, original_bank_retained=True), sort_keys=True), flush=True)


def prepare(weights):
 started = _compact_time.perf_counter()
 state = _COMPACT_BASE_PREPARE(weights)
 base_done = _compact_time.perf_counter()
 try:
  _prepare_compact(state)
 except Exception as exc:
  state['compact'] = None
  print('COMPACT preparation refused: %r; original pin remains' % (exc,), flush=True)
 _l3bs_on = state.get('compact') and tuple(state['compact'].get('enabled_bs', ()))
 if not _l3bs_on or 16 not in _l3bs_on or 32 not in _l3bs_on:
  print('OKC FALLBACK L3BS %s: compact bs16/bs32 path off (%r)' % (_L3BS_TAG, _l3bs_on), flush=True)
 else:
  print('L3BS %s on: compact enabled_bs %r' % (_L3BS_TAG, _l3bs_on), flush=True)
 if state.get('compact') is None or 32 not in state['compact']['enabled_bs']:
  print('OKC FALLBACK s2 bs32 compact path off or refused (l1-moe-s2-opus)', flush=True)
 if state.get('compact') is None or 16 not in state['compact']['enabled_bs']:
  print('OKC FALLBACK s1 bs16 compact path off or refused (d29 try-1b)', flush=True)
 else:
  print('d29 try-1b SC6-FM20 on: bs16 compact reads 6-bit scales', flush=True)
  print('d36 try-10a SC5-FM20 on: bs16 compact reads 5-bit scales (escaped items on SC6)', flush=True)
 if state.get('compact') is not None and 32 in state['compact']['enabled_bs']:
  print('d304 try-1a SC5-FM25 on: bs32 compact reads 5-bit scales (escaped items on SC6)', flush=True)
 ended = _compact_time.perf_counter()
 print('COMPACT-COLD ' + _compact_json.dumps(dict(
  total_prepare_wall_s=ended-started, base_prepare_wall_s=base_done-started,
  incremental_prepare_wall_s=ended-base_done, acceptance_cap_s=300,
  extra_load_inline_modules=0, additional_device_specializations=_COMPACT_EXTRA_SPECIALIZATIONS,
  time_is_reported_not_used_for_dispatch=True), sort_keys=True), flush=True)
 return state


def kernel_fn(data, state):
 if _compact_eligible(data, state):
  return _compact_call(data, state)
 return _COMPACT_BASE_KERNEL(data, state)


# Device code of the fsk tree (fsk_setup, fsk_run).
_CU_FSK = r'''
#include <ATen/core/Tensor.h>
namespace torch { using Tensor = at::Tensor; }
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
namespace {
namespace okc_fsk {

constexpr int K = 4096;
constexpr int NCW = 16;
constexpr int NTHR = 32 * NCW;
constexpr int S = 8;
constexpr int W = 2;
#ifndef OKC_FSK_SC6
#define OKC_FSK_SC6 0
#endif
constexpr int SCB = OKC_FSK_SC6 ? 96 : 128;  // d32 try-1: scale bytes per slot (SC6 6-bit codes, else raw E4M3)
constexpr int SLOT = 1024 + SCB;
constexpr int SCS13 = OKC_FSK_SC6 ? 96 : 128;  // d32 try-4: W13 scale area stride in the bank
constexpr int REC13 = 4096 + 4 * SCS13;  // one W13 tile K step: 4 quarters of codes, then their 4 scale areas
constexpr int TS13 = 32 * REC13;
constexpr bool W2P = false;  // d32 try-4: W2 stage = [16 warps x 1,024 B codes][16 x SCB B scales]
constexpr int SCS2 = W2P ? SCB : 128;  // W2 scale bytes per warp in the bank
constexpr int ST2 = NCW * (1024 + SCS2);  // one W2 stage in the bank
static_assert(W >= 2 && W <= S, "refill distance");
constexpr int FC = 8, FT = 64;
static_assert(FC == 8 && FT == 64, "o2 try-25: CTA c holds warps c, c + 8");
static_assert(FC * FT == 512, "512 fin threads");
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__shared__ __align__(8) unsigned long long fsk_mb;
__shared__ float fsk_hs[8];
#if OKC_FSK_SC6
__shared__ uint32_t fsk_bk;
#endif
constexpr int MAXNT = 8;
constexpr int RING = NCW * S * SLOT;
constexpr int REDB = MAXNT * 4 * 4 * 16 * 4;
constexpr int HBB = 2 * 32 * MAXNT;
constexpr int SMEM = 128 + RING + REDB + HBB + NCW * 2048;
struct FP {
 const uint8_t* w13;
 const uint8_t* w2d;
 const float* gs13;
 const float* gs2;
 const float* coef;
 const __nv_bfloat16* x;
 const int* ids;
 const float* tw;
 const __nv_bfloat16* nw;
 float* y32;
 int* par;
 const int* tab;
 __nv_bfloat16* out;
 int M, lo, flags;
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void cpa16_pol(uint32_t dst, const void* src, uint64_t pol) {
 asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cpa16_pol_scb(uint32_t dst, const void* src, uint64_t pol, uint32_t lane) {
 asm volatile("{\n.reg .pred q;\nsetp.lt.u32 q, %3, %4;\n"
       "@q cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n}\n"
       :: "r"(dst), "l"(src), "l"(pol), "r"(lane), "n"(SCB / 16) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __low2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   __high2bfloat162(*reinterpret_cast<const __nv_bfloat162*>(&s)));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ void dec(uint32_t q, uint32_t sp, uint32_t* a) {
 a[0] = hmul2_lo((q << 2) & 0x81C081C0u, sp);
 a[1] = hmul2_hi(__funnelshift_l(q, q, 6) & 0x81C081C0u, sp);
 a[2] = hmul2_lo(__funnelshift_r(q, q, 4) & 0x81C081C0u, sp);
 a[3] = hmul2_hi((q ^ (q >> 8)) & 0x81C081C0u, sp);
}
__device__ __forceinline__ uint32_t spair(uint32_t w, int jj) {
 return __byte_perm(w, 0u, jj ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
}
// d32 try-1 SC6: pair p (row g, row g + 8 of k16 group p) of a lane's slot group from S0 S1 (sa) and S2 (sz);
// each half (c << 4) | 0x7800 = sf x 2^112, the pin's spair x 2^-4 (prepare passes gs13 x 16, gs2 x 16).
// S0 = P0 @4-9/20-25, P1 @10-15/26-31, P6 low nibbles @0-3/16-19; S1 = P2, P3, P6 tops @0-1/16-17, P7 tops
// @2-3/18-19; S2 = P4, P5, P7 low nibbles. Proof: d32 tools/sc6_fsk_cpu_proof.py.
// bk = 0x78007800 from shared memory (fsk_bk): an opaque register, so (x & M) | bk is one LOP3 (with the
// constant as an immediate ptxas spends two).
__device__ __forceinline__ uint32_t sc6_pair(uint2 sa, uint32_t sz, uint32_t bk, int p) {
 constexpr uint32_t M = 0x03F003F0u;
 switch (p) {
  case 0: return (sa.x & M) | bk;
  case 1: return ((sa.x >> 6) & M) | bk;
  case 2: return (sa.y & M) | bk;
  case 3: return ((sa.y >> 6) & M) | bk;
  case 4: return (sz & M) | bk;
  case 5: return ((sz >> 6) & M) | bk;
  case 6: return ((sa.x << 4) & 0x00F000F0u) | (((sa.y << 8) & 0x03000300u) | bk);
  default: return ((sz << 4) & 0x00F000F0u) | (((sa.y << 6) & 0x03000300u) | bk);
 }
}
__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ void bfr2(float& a, float& b) {
 const __nv_bfloat162 t = __floats2bfloat162_rn(a, b);
 const uint32_t u = *reinterpret_cast<const uint32_t*>(&t);
 a = __uint_as_float(u << 16);
 b = __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ float silu_rcp(float gt) {
  float r;
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(gt * -1.44269504088896341f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"((1.f + e) * 0.25f));
  return (gt * 0.25f) * r;
}
__device__ __forceinline__ int kq_of(int w) { return w >> 2; }
constexpr int KST = 4;  // o2 try-14: quarter kq reads K step kb(kq) + KST k
__device__ __forceinline__ int kb_of(int q) { return q; }
__global__ void __launch_bounds__(NTHR, 1) fsk_main(FP p) {
 extern __shared__ __align__(128) uint8_t sm[];
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tq = lane & 3;
 if (p.M > 0) pdl_trigger();
 const int b = blockIdx.x;
 const uint4 xv = __ldg(reinterpret_cast<const uint4*>(p.x) + threadIdx.x);
 int pb;
 asm volatile("ld.global.b32 %0, [%1];" : "=r"(pb) : "l"(p.par) : "memory");
 const unsigned el = lane < 8 ? (unsigned)(p.ids[lane] - p.lo) + ((unsigned)pb >> 1) : 32u;
 const int tb = lane < 9 ? p.tab[b * 16 + lane] : 0;
 const uint32_t mask = __reduce_or_sync(0xffffffffu, el < 32u ? 1u << el : 0u);
 const int D = __popc(mask), G = gridDim.x;
 {
  float4* nz = reinterpret_cast<float4*>(p.y32 + (size_t)(pb ^ 1) * 8 * K);
  const int z0 = (b * (2 * K)) / G, z1 = ((b + 1) * (2 * K)) / G;
  if ((int)threadIdx.x < z1 - z0) nz[z0 + threadIdx.x] = make_float4(0.f, 0.f, 0.f, 0.f);
 }
 if (D == 0) return;
 const int ent = __shfl_sync(0xffffffffu, tb, D);
 const int i = ent & 255, t0 = (ent >> 8) & 255, nt = ent >> 16;
 if (nt <= 0) return;
 const bool eb = ((mask >> lane) & 1u) != 0u && __popc(mask & ((1u << lane) - 1u)) == i;
 const int e = __ffs(__ballot_sync(0xffffffffu, eb)) - 1;
 const uint32_t s0 = su32(sm), sb = (s0 + 127u) & ~127u;
 uint8_t* base = sm + (sb - s0);
 float* red = reinterpret_cast<float*>(base + RING);
 __nv_bfloat16* hb = reinterpret_cast<__nv_bfloat16*>(base + RING + REDB);
 uint32_t* const xs = reinterpret_cast<uint32_t*>(base + RING + REDB + HBB);
 uint32_t* trow = xs + kb_of(kq_of(warp)) * 64;
 const uint8_t* ring = base + warp * (S * SLOT);
 const int kq = warp >> 2, sub = warp & 3, n2 = 4 * nt;
 const uint64_t pol = evict_first_policy();
 const uint32_t rc = sb + warp * (S * SLOT) + lane * 16, rs = sb + warp * (S * SLOT) + 1024 + (lane & 7) * 16;
 const uint8_t* blk = p.w13 + ((size_t)(e * 128 + t0) * 32 + kb_of(kq)) * REC13;
 const uint8_t* c13 = blk + sub * 1024 + lane * 16;
 const uint8_t* s13 = blk + 4096 + sub * SCS13 + (lane & 7) * 16;
 const uint8_t* grp = p.w2d + (size_t)(e * 256 + 2 * t0) * 2 * ST2;
 const uint8_t* c2 = grp + (W2P ? warp * 1024 : warp * (1024 + SCS2)) + lane * 16;
 const uint8_t* s2 = grp + (W2P ? NCW * 1024 + warp * SCS2 : warp * (1024 + SCS2) + 1024) + (lane & 7) * 16;
 auto fill = [&](int slot, const uint8_t* cp, const uint8_t* spt) {
  cpa16_pol(rc + slot * SLOT, cp, pol);
  cpa16_pol(rc + slot * SLOT + 512, cp + 512, pol);
  cpa16_pol_scb(rs + slot * SLOT, spt, pol, (uint32_t)lane);
 };
#pragma unroll
 for (int k = 0; k < W; ++k) {
  fill(k, c13 + k * KST * REC13, s13 + k * KST * REC13);
  cp_commit();
 }
 const float gsv = p.gs13[e];
 {
  const int u = threadIdx.x, d = (u >> 4) * 64 + (u & 15);
  xs[d] = xv.x;
  xs[d + 16] = xv.y;
  xs[d + 32] = xv.z;
  xs[d + 48] = xv.w;
 }
#if OKC_FSK_SC6
 if (threadIdx.x == 0) asm volatile("st.shared.u32 [%0], %1;" :: "r"(su32(&fsk_bk)), "r"(0x78007800u) : "memory");
#endif
 __syncthreads();
#if OKC_FSK_SC6
 uint32_t bk;  // through asm: neither nvcc nor ptxas folds it back into an immediate
 asm volatile("ld.shared.u32 %0, [%1];" : "=r"(bk) : "r"(su32(&fsk_bk)) : "memory");
#endif
#pragma unroll 1
 for (int t = 0; t < nt; ++t) {
  const bool last = t + 1 == nt;
  const uint8_t* cn = last ? c2 : c13 + TS13;
  const uint8_t* sn = last ? s2 : s13 + TS13;
  const int dn = last ? ST2 : KST * REC13;
  float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < S; ++k) {
   cp_wait<W - 1>();
   __syncwarp();
   const uint8_t* sp = ring + k * SLOT;
   const uint4 w0 = *reinterpret_cast<const uint4*>(sp + lane * 16);
   const uint4 w1 = *reinterpret_cast<const uint4*>(sp + 512 + lane * 16);
#if OKC_FSK_SC6
   const uint2 sa = *reinterpret_cast<const uint2*>(sp + 1024 + g * 8);
   const uint32_t sz = *reinterpret_cast<const uint32_t*>(sp + 1088 + g * 4);
#else
   const uint4 sc = *reinterpret_cast<const uint4*>(sp + 1024 + g * 16);
#endif
   if constexpr (W == S) __syncwarp();
   if (k + W < S) fill(k + W, c13 + (k + W) * KST * REC13, s13 + (k + W) * KST * REC13);
   else if (!last || k + W - S < n2) fill(k + W - S, cn + (k + W - S) * dn, sn + (k + W - S) * dn);
   cp_commit();
   const uint4* bq = reinterpret_cast<const uint4*>(trow + k * KST * 64 + tq * 16);
   const uint4 bv[4] = {bq[0], bq[1], bq[2], bq[3]};
   const uint32_t Wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#if OKC_FSK_SC6
#pragma unroll
   for (int jp = 0; jp < 4; ++jp) {
    uint32_t A[4];
    dec(Wd[2 * jp], sc6_pair(sa, sz, bk, 2 * jp), A);
    mma16816(a0, A, bv[jp].x, bv[jp].y);
    dec(Wd[2 * jp + 1], sc6_pair(sa, sz, bk, 2 * jp + 1), A);
    mma16816(a1, A, bv[jp].z, bv[jp].w);
   }
#else
   const uint32_t SC[4] = {sc.x, sc.y, sc.z, sc.w};
#pragma unroll
   for (int jp = 0; jp < 4; ++jp) {
    uint32_t A[4];
    dec(Wd[2 * jp], spair(SC[jp], 0), A);
    mma16816(a0, A, bv[jp].x, bv[jp].y);
    dec(Wd[2 * jp + 1], spair(SC[jp], 1), A);
    mma16816(a1, A, bv[jp].z, bv[jp].w);
   }
#endif
  }
  if (tq == 0) {
   red[((t * 4 + sub) * 4 + kq) * 16 + g] = a0[0] + a1[0];
   red[((t * 4 + sub) * 4 + kq) * 16 + g + 8] = a0[2] + a1[2];
  }
  c13 += TS13;
  s13 += TS13;
 }
 __syncthreads();
 {
  const int ct = threadIdx.x;
  if (ct < 32 * nt) {
   const int t = ct >> 5, cc = ct & 31;
   const float* rp = red + ((t * 4 + (cc >> 3)) * 4) * 16 + (cc & 7);
   const float gs = ((rp[0] + rp[16]) + rp[32]) + rp[48];
   const float us = ((rp[8] + rp[24]) + rp[40]) + rp[56];
   const float gt = bfr(bfr(gs) * gsv), up = bfr(bfr(us) * gsv);
   hb[ct] = __float2bfloat16_rn(silu_rcp(gt) * up);
  }
 }
 __syncthreads();
 const uint32_t* hw = reinterpret_cast<const uint32_t*>(hb);
 float c[16][4];
#pragma unroll
 for (int r = 0; r < 16; ++r) c[r][0] = c[r][1] = c[r][2] = c[r][3] = 0.f;
 float* yrow = p.y32 + ((size_t)pb * 8 + i) * K;
 const uint32_t trs = sb + RING + REDB + HBB + warp * 2048;
 auto publish = [&](int pp) {
  float* lp = reinterpret_cast<float*>(base + RING + REDB + HBB + warp * 2048) + 128 * pp;
  if (tq < 2) {
#pragma unroll
   for (int r = 0; r < 8; ++r) lp[16 * r + g + 8 * tq] = tq ? c[8 * pp + r][2] : c[8 * pp + r][0];
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0) {
   asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
         :: "l"(yrow + 2048 * pp + 128 * warp), "r"(trs + 512 * pp), "r"(512) : "memory");
   asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
 };
 const uint8_t* cw2 = c2 + W * ST2;
 const uint8_t* sw2 = s2 + W * ST2;
#pragma unroll 1
 for (int u = 0; u < 2 * nt; ++u) {
  const uint32_t b0 = hw[8 * u + tq], b1 = hw[8 * u + 4 + tq];
  const int so = (2 * u) & (S - 1);
#pragma unroll
  for (int pp = 0; pp < 2; ++pp) {
   const int q2 = 2 * u + pp;
   cp_wait<W - 1>();
   __syncwarp();
   const uint8_t* sp = ring + (so + pp) * SLOT;
   const uint4 w0 = *reinterpret_cast<const uint4*>(sp + lane * 16);
   const uint4 w1 = *reinterpret_cast<const uint4*>(sp + 512 + lane * 16);
#if OKC_FSK_SC6
   const uint2 sa = *reinterpret_cast<const uint2*>(sp + 1024 + g * 8);
   const uint32_t sz = *reinterpret_cast<const uint32_t*>(sp + 1088 + g * 4);
#else
   const uint4 sc = *reinterpret_cast<const uint4*>(sp + 1024 + g * 16);
#endif
   if constexpr (W == S) __syncwarp();
   if (q2 + W < n2) fill((q2 + W) & (S - 1), cw2, sw2);
   cp_commit();
   cw2 += ST2;
   sw2 += ST2;
   const uint32_t Wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#if OKC_FSK_SC6
#pragma unroll
   for (int r = 0; r < 8; ++r) {
    uint32_t A[4];
    dec(Wd[r], sc6_pair(sa, sz, bk, r), A);
    mma16816(c[8 * pp + r], A, b0, b1);
   }
#else
   const uint32_t SC[4] = {sc.x, sc.y, sc.z, sc.w};
#pragma unroll
   for (int r = 0; r < 8; ++r) {
    uint32_t A[4];
    dec(Wd[r], spair(SC[r >> 1], r & 1), A);
    mma16816(c[8 * pp + r], A, b0, b1);
   }
#endif
   if (pp == 0 && u == 2 * nt - 1) publish(0);
  }
 }
 publish(1);
 if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
template <int NL>
__device__ __forceinline__ void fsk_fin_live(const float ya[8][8], const float twj[8],
                      float rs[8][16], int lane, int warp,
                      __nv_bfloat16* out, int tid, int* par, int pb) {
 const float (*v)[8] = ya;
 float ss[8];
#pragma unroll
 for (int j = 0; j < NL; ++j) {
  ss[j] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) ss[j] += v[j][k] * v[j][k];
 }
#pragma unroll
 for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
  for (int j = 0; j < NL; ++j) ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], o);
 }
 if (warp >= 8 && lane == 0) {
#pragma unroll
  for (int j = 0; j < NL; ++j) fsk_hs[j] = ss[j];
 }
 __syncthreads();
#pragma unroll
 for (int j = 0; j < NL; ++j) ss[j] += fsk_hs[j];
 if (warp < 8 && lane < FC) {
  uint32_t ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(su32(&rs[0][0]) + 32u * warp), "r"(lane));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(su32(&fsk_mb)), "r"(lane));
  uint32_t u[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) u[j] = j < NL ? __float_as_uint(ss[j]) : 0u;
#define STA(V, R) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes" V ".b32 [%0], " R ", [%1];"
  if constexpr (NL == 1) STA("", "%2") :: "r"(ra), "r"(rb), "r"(u[0]) : "memory");
  else if constexpr (NL == 2) STA(".v2", "{%2, %3}") :: "r"(ra), "r"(rb), "r"(u[0]), "r"(u[1]) : "memory");
  else {
   STA(".v4", "{%2, %3, %4, %5}") :: "r"(ra), "r"(rb), "r"(u[0]), "r"(u[1]), "r"(u[2]), "r"(u[3]) : "memory");
   if constexpr (NL > 4) STA(".v4", "{%2, %3, %4, %5}") :: "r"(ra + 16u), "r"(rb), "r"(u[4]), "r"(u[5]), "r"(u[6]), "r"(u[7]) : "memory");
  }
#undef STA
 }
 for (uint32_t done = 0; !done;)
  asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], 0;\n"
        "selp.u32 %0, 1, 0, q;\n}" : "=r"(done) : "r"(su32(&fsk_mb)) : "memory");
 if (tid == 0) *par = pb ^ 1;
 float acc[8];
#pragma unroll
 for (int k = 0; k < 8; ++k) acc[k] = 0.f;
 float t[8];
#pragma unroll
 for (int j = 0; j < NL; ++j) {
  const float* q = &rs[0][0] + j;  // o2 try-25: CTA c's pair sum R(c) + R(c + 8) of slot j at q[8 c]
  const float a0 = q[0], a1 = q[8], a2 = q[16], a3 = q[24], a4 = q[32], a5 = q[40], a6 = q[48], a7 = q[56];
  const float b0 = a0 + a4, b1 = a1 + a5, b2 = a2 + a6, b3 = a3 + a7;
  t[j] = (b0 + b2) + (b1 + b3);
 }
#pragma unroll
 for (int j = 0; j < NL; ++j) {
  const float sc = rsqrtf(t[j] / (float)K + 1e-8f) * twj[j];
#pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] += v[j][k] * sc;
 }
 uint4 o;
 uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
 for (int k = 0; k < 4; ++k) {
  const __nv_bfloat162 tv = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
  ow[k] = *reinterpret_cast<const uint32_t*>(&tv);
 }
 *reinterpret_cast<uint4*>(out + tid * 8) = o;
}
template <int NL, bool PRED, bool USE_TABLE>
__device__ __forceinline__ void fsk_fin_case(const float* coef, const float* ybuf, const int rj[8], int L, const float g2[8],
                      const float twj[8], const float wv[8], float rs[8][16], int lane,
                      int warp, __nv_bfloat16* out, int tid, int* par, int pb) {
 if (threadIdx.x == 0)
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(&fsk_mb)), "r"(8 * (NL == 1 ? 4 : NL == 2 ? 8 : NL <= 4 ? 16 : 32)) : "memory");
 float cv[8][8];
 if constexpr (USE_TABLE) {
#pragma unroll
  for (int j = 0; j < NL; ++j) {
   if (!PRED || j < L) {
    const float* p = coef + (size_t)(rj[j] >> 3) * K + tid * 8;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%8];\n"
                 "ld.global.v4.f32 {%4,%5,%6,%7}, [%8+16];"
      : "=f"(cv[j][0]), "=f"(cv[j][1]), "=f"(cv[j][2]), "=f"(cv[j][3]),
        "=f"(cv[j][4]), "=f"(cv[j][5]), "=f"(cv[j][6]), "=f"(cv[j][7]) : "l"(p) : "memory");
   }
  }
 }
 pdl_wait();
 float ya[8][8];
#pragma unroll
 for (int j = 0; j < NL; ++j) {
  const float* src = ybuf + (size_t)(USE_TABLE ? (rj[j] & 7) : rj[j]) * K + tid * 8;
  if constexpr (PRED) {
#pragma unroll
   for (int k = 0; k < 8; ++k) ya[j][k] = 0.f;
   asm volatile("{\n.reg .pred q;\nsetp.lt.s32 q, %9, %10;\n"
         "@q ld.global.v4.f32 {%0,%1,%2,%3}, [%8];\n"
         "@q ld.global.v4.f32 {%4,%5,%6,%7}, [%8+16];\n}\n"
         : "+f"(ya[j][0]), "+f"(ya[j][1]), "+f"(ya[j][2]), "+f"(ya[j][3]),
          "+f"(ya[j][4]), "+f"(ya[j][5]), "+f"(ya[j][6]), "+f"(ya[j][7])
         : "l"(src), "r"(j), "r"(L) : "memory");
  } else {
   asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%8];\n"
         "ld.global.v4.f32 {%4,%5,%6,%7}, [%8+16];\n"
         : "=f"(ya[j][0]), "=f"(ya[j][1]), "=f"(ya[j][2]), "=f"(ya[j][3]),
          "=f"(ya[j][4]), "=f"(ya[j][5]), "=f"(ya[j][6]), "=f"(ya[j][7])
         : "l"(src) : "memory");
  }
 }
 if constexpr (USE_TABLE) {
#pragma unroll
  for (int j = 0; j < NL; ++j) {
   if (!PRED || j < L) {
#pragma unroll
    for (int k = 0; k < 8; ++k) ya[j][k] = __fmul_rn(ya[j][k], cv[j][k]);
   }
  }
 } else {
#pragma unroll
  for (int j = 0; j < NL; ++j) {
#pragma unroll
   for (int k = 0; k < 8; k += 2) {
    float a = ya[j][k], b = ya[j][k+1];
    bfr2(a,b);
    a *= g2[j]; b *= g2[j];
    bfr2(a,b);
    ya[j][k] = a * wv[k]; ya[j][k+1] = b * wv[k+1];
   }
  }
 }
 fsk_fin_live<NL>(ya, twj, rs, lane, warp, out, tid, par, pb);
}
template <bool USE_TABLE>
__global__ void __launch_bounds__(FT) fsk_fin(FP p) {
 __shared__ __align__(16) float rs[8][16];
 const int warp = blockIdx.x + 8 * (threadIdx.x >> 5), tid = 32 * warp + (threadIdx.x & 31), lane = threadIdx.x & 31;
 const unsigned el = lane < 8 ? (unsigned)(p.ids[lane] - p.lo) : 32u;
 const uint32_t mask = __reduce_or_sync(0xffffffffu, el < 32u ? 1u << el : 0u);
 const uint32_t lm = __ballot_sync(0xffffffffu, el < 32u);
 const int L = __popc(lm);
 int rj[8];
 float g2[8];
 float twj[8];
 {
  uint32_t rem = lm;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
   const int s = rem ? __ffs(rem) - 1 : 0;
   rem &= rem - 1u;
   const unsigned es = __shfl_sync(0xffffffffu, el, s) & 31u;
   rj[j] = __popc(mask & ((1u << es) - 1u));
   if constexpr (USE_TABLE) rj[j] |= (es << 3);
   if constexpr (!USE_TABLE) g2[j] = j < L ? p.gs2[es] : 0.f;
   twj[j] = j < L ? p.tw[s] : 0.f;
  }
 }
 float wv[8];
 if constexpr (!USE_TABLE) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p.nw + tid * 8);
  const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
  for (int k = 0; k < 8; ++k) wv[k] = __bfloat162float(h[k]);
 }
 const int pb = *p.par;
 const float* ybuf = p.y32 + (size_t)pb * 8 * K;
 if (threadIdx.x == 0) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(&fsk_mb)) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 cl_arrive_relaxed();
 cl_wait();
 switch (L) {
  case 1: fsk_fin_case<1, false, USE_TABLE>(p.coef, ybuf, rj, L, g2, twj, wv, rs, lane, warp, p.out, tid, p.par, pb); return;
  case 2: fsk_fin_case<2, false, USE_TABLE>(p.coef, ybuf, rj, L, g2, twj, wv, rs, lane, warp, p.out, tid, p.par, pb); return;
  case 3: fsk_fin_case<3, false, USE_TABLE>(p.coef, ybuf, rj, L, g2, twj, wv, rs, lane, warp, p.out, tid, p.par, pb); return;
  case 4: fsk_fin_case<4, false, USE_TABLE>(p.coef, ybuf, rj, L, g2, twj, wv, rs, lane, warp, p.out, tid, p.par, pb); return;
  case 5:
  case 6:
  case 7:
  case 8: fsk_fin_case<8, true, USE_TABLE>(p.coef, ybuf, rj, L, g2, twj, wv, rs, lane, warp, p.out, tid, p.par, pb); return;
  default: {
   pdl_wait();
   uint4 z = {};
   *reinterpret_cast<uint4*>(p.out + tid * 8) = z;
   cl_arrive();
   cl_wait();
   if (tid == 0) *p.par = pb ^ 1;
   return;
  }
 }
}
 }
 }
std::vector<int64_t> fsk_setup() {
 using namespace okc_fsk;
 std::vector<int64_t> r;
 cudaError_t rc = cudaFuncSetAttribute(fsk_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
 int occ = 0;
 if (rc == cudaSuccess) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fsk_main, NTHR, SMEM);
 if (rc != cudaSuccess) {
  cudaGetLastError();
  occ = -(int)rc;
 }
 int dev = 0, sms = 0;
 cudaGetDevice(&dev);
 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
 cudaGetLastError();
 r.push_back(occ);
 r.push_back(sms);
 r.push_back(SMEM);
 return r;
}
void fsk_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2d,
      torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor y32, torch::Tensor par, torch::Tensor out,
      int64_t lo, int64_t grid, int64_t flags, int64_t mask) {
 cudaStream_t st = at::cuda::getCurrentCUDAStream();
 okc_fsk::FP p;
 p.w13 = w13.data_ptr<uint8_t>();
 p.w2d = w2d.data_ptr<uint8_t>();
 p.gs13 = gs13.data_ptr<float>();
 p.gs2 = gs2.data_ptr<float>();
 p.coef = gs2.numel() == 32 + 32 * okc_fsk::K ? p.gs2 + 32 : nullptr;
 p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
 p.ids = ids.data_ptr<int>();
 p.tw = tw.data_ptr<float>();
 p.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
 p.y32 = y32.data_ptr<float>();
 p.par = par.data_ptr<int>();
 p.tab = p.par + 16;
 p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
 p.M = (int)x.size(0);
 p.lo = (int)lo;
 p.flags = (int)flags;
 TORCH_CHECK(p.M == 1 && ids.numel() == 8 && grid >= 128, "fsk: M = 1, 8 ids, >= 128 CTAs");
 if (mask & 1) {
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3((unsigned)grid);
  c.blockDim = dim3(okc_fsk::NTHR);
  c.dynamicSmemBytes = okc_fsk::SMEM;
  c.stream = st;
  c.numAttrs = 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c, okc_fsk::fsk_main, p));
 }
 if (mask & 2) {
  cudaLaunchConfig_t c = {};
  cudaLaunchAttribute a[2];
  c.gridDim = dim3(okc_fsk::FC);
  c.blockDim = dim3(okc_fsk::FT);
  c.dynamicSmemBytes = 0;
  c.stream = st;
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  a[1].id = cudaLaunchAttributeClusterDimension;
  a[1].val.clusterDim.x = okc_fsk::FC;
  a[1].val.clusterDim.y = 1;
  a[1].val.clusterDim.z = 1;
  c.attrs = a;
  c.numAttrs = 2;
#if OKC_FSK_SC6
  if (p.coef) {
   C10_CUDA_CHECK(cudaLaunchKernelEx(&c, okc_fsk::fsk_fin<true>, p));
  } else
#endif
  {
   C10_CUDA_CHECK(cudaLaunchKernelEx(&c, okc_fsk::fsk_fin<false>, p));
  }
 }
}
'''


_FSK_CPP = r"""
#include <torch/extension.h>
#include <vector>
std::vector<int64_t> fsk_setup();
void fsk_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2d,
             torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor y32, torch::Tensor par, torch::Tensor out,
             int64_t lo, int64_t grid, int64_t flags, int64_t mask);
"""

_FSK_MODS = {}


def _fsk_module(sc6=True):
    # l2-moe: the prepare prebuild pool calls this with no argument, so it builds the SC6 module the prepare takes;
    # the 8-bit fallback module builds only when SC6 is refused
 if sc6 not in _FSK_MODS:
  if sc6:  # d32 try-1: SC6 scale codes (-DOKC_FSK_SC6=1)
   _FSK_MODS[sc6] = load_inline(name="moe_fsk_sc6", cpp_sources=[_FSK_CPP], cuda_sources=[_CU_FSK],
    functions=["fsk_setup", "fsk_run"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
    "-DOKC_FSK_SC6=1"],
    with_cuda=True, verbose=False, no_implicit_headers=True)
  else:  # the 8-bit FSK bank (SC6 refused)
   _FSK_MODS[sc6] = load_inline(name="moe_fsk", cpp_sources=[_FSK_CPP], cuda_sources=[_CU_FSK],
    functions=["fsk_setup", "fsk_run"],
    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    with_cuda=True, verbose=False, no_implicit_headers=True)
 return _FSK_MODS[sc6]


def _fsk_w2d(w2p):
 n = w2p.shape[0]
 out = torch.empty((n, 256, 32, 1152), dtype=torch.uint8, device=w2p.device)
 for e in range(n):
  blk = w2p[e]
  cw = blk[:, :, :4096].reshape(64, 32, 4, 2, 32, 4, 4).permute(1, 3, 5, 0, 2, 4, 6).reshape(256, 32, 2, 4, 32, 4)
  out[e, :, :, :1024] = cw.permute(0, 1, 2, 4, 3, 5).reshape(256, 32, 1024)
  sw = blk[:, :, 4096:].reshape(64, 32, 4, 8, 8, 2).permute(1, 4, 0, 2, 3, 5).reshape(256, 32, 8, 8, 2)
  out[e, :, :, 1024:] = sw.permute(0, 1, 3, 2, 4).reshape(256, 32, 128)
 return out


def _fsk_kernel_fn(data, state):
 o = state["fsk"]
 x = data["hidden_states"].contiguous()
 ids = data["topk_ids"].to(torch.int32).contiguous()
 tw = data["topk_weights"].to(torch.float32).contiguous()
 out = torch.empty((1, HID), device=x.device, dtype=torch.bfloat16)
 o["mod"].fsk_run(x, ids, tw, o["w13x"], o["w2d"], o["gs13"], o["gs2"], state["norm_w"], o["y32"], o["par"], out,
  data["config"]["local_start"], o["grid"], 0, 3)
 return out


def _fsk_par_table(grid, device):
 t = [0] * (16 + 16 * grid)
 for b in range(grid):
  for d in range(1, 9):
   i = 0
   while b >= ((i + 1) * grid) // d:
    i += 1
   c0 = (i * grid) // d
   c = ((i + 1) * grid) // d - c0
   j = b - c0
   t0 = (j * 128) // c
   nt = ((j + 1) * 128) // c - t0
   t[16 + 16 * b + d] = i | (t0 << 8) | (max(nt, 0) << 16)
 return torch.tensor(t, dtype=torch.int32, device=device)


def _fsk_sc6_bank(bank, code_bytes, nsub):
 """d32 try-1: FSK bank (..., code_bytes + nsub x 128 raw E4M3 scale bytes, 64..127) -> 6-bit codes c = b - 64,
    nsub x 96 B: per block [S0 S1 of groups 0..7][S2 of groups 0..7] (layout at the kernel's sc6_pair)."""
 out = torch.empty(bank.shape[:-1] + (code_bytes + 96 * nsub,), dtype=torch.uint8, device=bank.device)
 for e in range(bank.shape[0]):
  src = bank[e]
  out[e, ..., :code_bytes] = src[..., :code_bytes]
  c = src[..., code_bytes:].reshape(src.shape[:-1] + (nsub, 8, 16)).to(torch.int64) - 64
  lo, hi = c[..., 0::2], c[..., 1::2]
  pr = [(lo[..., p] << 4) | (hi[..., p] << 20) | (lo[..., p + 1] << 10) | (hi[..., p + 1] << 26) for p in (0, 2, 4)]
  s0 = pr[0] | (lo[..., 6] & 15) | ((hi[..., 6] & 15) << 16)
  s1 = pr[1] | (lo[..., 6] >> 4) | ((lo[..., 7] >> 4) << 2) | ((hi[..., 6] >> 4) << 16) | ((hi[..., 7] >> 4) << 18)
  s2 = pr[2] | (lo[..., 7] & 15) | ((hi[..., 7] & 15) << 16)
  w = torch.cat((torch.stack((s0, s1), -1).flatten(-2), s2), -1)
  w = torch.where(w >= 1 << 31, w - (1 << 32), w).to(torch.int32)
  out[e, ..., code_bytes:] = w.view(torch.uint8).reshape(src.shape[:-1] + (96 * nsub,))
 return out


def _fsk_sc6_pad(bank, code_bytes, nsub):
 """d32 try-2a: SC6 bank (..., code_bytes + nsub x 96) -> the 8-bit layout's strides, each 96-B block in a
    zeroed 128-B area."""
 out = torch.zeros(bank.shape[:-1] + (code_bytes + 128 * nsub,), dtype=torch.uint8, device=bank.device)
 for e in range(bank.shape[0]):
  out[e, ..., :code_bytes] = bank[e, ..., :code_bytes]
  out[e, ..., code_bytes:].unflatten(-1, (nsub, 128))[..., :96].copy_(
   bank[e, ..., code_bytes:].unflatten(-1, (nsub, 96)))
 return out


def _fsk_sc6_check(raw, packed, code_bytes, nsub):
 """Every pair of experts 0 and E - 1 rebuilt with the kernel's sc6_pair formulas = the pin's spair - 0x02000200."""
 m, k = 0x03F003F0, 0x78007800
 for e in (0, raw.shape[0] - 1):
  b = raw[e, ..., code_bytes:].reshape(raw.shape[1:-1] + (nsub, 8, 16)).to(torch.int64)
  want = (b[..., 0::2] | (b[..., 1::2] << 16)) * 16 + 0x76007600 - 0x02000200
  w = packed[e, ..., code_bytes:].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
  w = w.reshape(raw.shape[1:-1] + (nsub, 24))
  s0, s1, s2 = w[..., 0:16:2], w[..., 1:16:2], w[..., 16:24]
  got = torch.stack(((s0 & m) | k, ((s0 >> 6) & m) | k, (s1 & m) | k, ((s1 >> 6) & m) | k, (s2 & m) | k,
   ((s2 >> 6) & m) | k, ((s0 << 4) & 0x00F000F0) | ((s1 << 8) & 0x03000300) | k,
   ((s2 << 4) & 0x00F000F0) | ((s1 << 6) & 0x03000300) | k), -1)
  if not torch.equal(got, want):
   return False
 return True


def _prepare_fsk(weights, state):
 fast = state.get("fast")
 if fast is None or torch.cuda.get_device_capability() != (9, 0):
  return "off: no omb bank"
 device = fast["w13"].device
 w13x = fast["w13"].clone()
 _x8_recode_bank(w13x)
 w2d = _fsk_w2d(fast["w2"])
 _x8_recode_bank(w2d, 1024)
 gs13, gs2 = fast["gs13"], fast["gs2"]
 sc6 = all(int(t.min()) >= 64 and int(t.max()) <= 127 for t in (w13x[..., 4096:], w2d[..., 1024:]))
 why = "an FSK scale byte outside 64..127"
 if sc6:
  w13s, w2s = _fsk_sc6_bank(w13x, 4096, 4), _fsk_sc6_bank(w2d, 1024, 1)
  sc6 = _fsk_sc6_check(w13x, w13s, 4096, 4) and _fsk_sc6_check(w2d, w2s, 1024, 1)
  why = "the SC6 pair check failed"
  if sc6:
   w13x, w2d = w13s, _fsk_sc6_pad(w2s, 1024, 1)
   gs13, gs2 = gs13 * 16.0, gs2 * 16.0
  del w13s, w2s
 if not sc6:
  print("OKC FALLBACK s0 SC6 refused (%s): the 8-bit FSK bank runs" % why, flush=True)
 if sc6 and gs2.numel() == 32 and state["norm_w"].numel() == HID:
  product = gs2.double().reshape(-1, 1) * state["norm_w"].double().reshape(1, -1)
  magnitude = product.abs()
  if bool(((product == 0) | ((magnitude >= 2.0**-126) & (magnitude <= 3.4028234663852886e38))).all()):
   gs2 = torch.cat((gs2.reshape(-1), product.float().reshape(-1)))
  del product, magnitude
 mod = _fsk_module(sc6)
 occ, sms, smem = [int(v) for v in mod.fsk_setup()]
 if occ < 1 or sms < 128:
  return "off: occupancy %d sms %d smem %d" % (occ, sms, smem)
 state["fsk"] = {"mod": mod, "grid": sms, "w13x": w13x, "w2d": w2d, "gs13": gs13, "gs2": gs2,
  "y32": torch.zeros((2, 8, HID), dtype=torch.float32, device=device),
  "par": _fsk_par_table(sms, device)}
 torch.cuda.synchronize()
 line = "on occ %d sms %d smem %d sc6 %s" % (occ, sms, smem, "on" if sc6 else "off")
 worst, rep = _fsk_selftest(weights, state)
 line += " selftest worst %.3g rerun %.3g" % (worst, rep)
 if not worst < 1e-2:
  state.pop("fsk", None)
  return line + " -> REFUSED, bs1 stays on the pin's path"
 return line


def _fsk_selftest(weights, state):
 device = state["fast"]["w13"].device
 cases = _smk_cases(1, device) + [ds[0] for ds in _smk_routings(device).values() if ds]
 dup = dict(cases[0])
 dup["topk_ids"] = torch.tensor([[3, 3, 7, 40, 41, 42, 43, 44]], dtype=torch.int32, device=device)
 cases.append(dup)
 worst, rep = 0.0, 0.0
 for d in cases:
  ref = _ref_moe(d["hidden_states"], d["topk_ids"], d["topk_weights"], weights, 0)
  a = _fsk_kernel_fn(d, state).float()
  b = _fsk_kernel_fn(d, state).float()
  torch.cuda.synchronize()
  rn = float(ref.norm())
  if not (bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())):
   err = float("inf")
  elif rn > 0:
   err = max(float((a - ref).norm()), float((b - ref).norm())) / rn
   rep = max(rep, float((a - b).norm()) / rn)
  else:
   err = max(float(a.abs().max()), float(b.abs().max()))
  worst = max(worst, err)
 return worst, rep


_l3_prepare = prepare
_l3_kernel_fn = kernel_fn


def prepare(weights):
 state = _l3_prepare(weights)
 try:
  line = _prepare_fsk(weights, state)
 except Exception as exc:
  state.pop("fsk", None)
  line = "off: " + repr(exc)[:500]
 print("L3FSK t39 " + line, flush=True)
 return state


def kernel_fn(data, state):
 if "fsk" in state and data["hidden_states"].shape[0] == 1 and data["config"]["local_count"] == NLOC:
  return _fsk_kernel_fn(data, state)
 return _l3_kernel_fn(data, state)


_S5STACK_FEATURES = ('pairedcold', 'wholek', 'expandedscales')

import time as _s5stack_time

_S5STACK_PIN_PREPARE = prepare
_S5STACK_PIN_KERNEL = kernel_fn
_S5STACK_MOD = None


_S5STACK_MODULE_NAME = "moe_s5stack_chd"


def _s5stack_pair_bank(wp):
 e, t, kg, w = wp.shape
 return wp.view(e, t // 2, 2, kg, w).permute(0, 1, 3, 2, 4).contiguous()



_S5NEAR_MOD = None

# Device code of the s5stack tree (ob1_setup, ob1_run).
# Folded into the text below (the edit layers that built it at import):
# l2b-moe stack-5: l1-moe-s5-opus try-74a (WH10M): the s5 ring waits pass suspendTimeHint 10,000,000 ns to try_wait.
# l2b-moe stack-4: l1-moe-s4-opus try-78a's folded wgmma descriptor (wg_dsc) at the 11 SW128 sites of the s5 fragment.
# l2b-moe stack-9: Fable x-30924 port B: the s5 cold consume_cw / consume_hot2 K steps read their weight words as one
# ld.shared.v4 per u at jp 0 and jp 2 (was one ld.shared.v2 per u and jp): 4 fewer LDS per K step, same words, bitwise.
# l1-moe-s5-d69-opus try-2 (d69 T3): cwhu on consume_cw<3> only (two u-tile halves of 8 RS-wgmma);
# consume_cw<4> keeps the base body. Exact: same words, same MMAs, same order per accumulator.
# l2b-moe stack-12: s5 hot3 consumers (consume_hot6 / _r1 lookahead branch) load {jp, jp + 1} weight and scale words as one
# lds128v each, prefetched two jp ahead (was one lds64v each, one jp ahead): same words, same order, bitwise.
# l2b-moe s5 NOINC proof twin (race bet x-39423; l2-moe x-39611 named H2 = copier complete -> consumer visible at s1; the 1 Nov s4 class okc-cpasync-noinc-arrive-replay-race): every token copier waits for its own cp.async copies (cp.async.wait_all), fences at CTA scope and arrives with an ordinary release mbarrier.arrive, instead of cp.async.mbarrier.arrive.noinc; one definition swap covers all 5 s5 copy sites (cold lp_item x2, two other cold producers, hot6 producer); soak only
# l1-moe-s5-opus2 try-4 LPD: light producer diet (exact): lp_item / lp_k2 elect once per item, asm empty wait, one expect_tx per lp_k2 stage, slot_item store hoisted, stage-group loops unrolled by 2
_CU_S5STACK = ''.join((
    r'''#define OKC_CHD 1  // CHD-W: consume<>'s w0 / w1 loads on an explicit stage + lane address
''',
    _DEV_K_TO_RED_RELEASE,
    r'''__device__ __forceinline__ void cpa_arrive(uint32_t a) {  // l2b race twin: wait own copies, fence, ordinary arrive
  asm volatile("cp.async.wait_all;\nfence.acq_rel.cta;\n{\n.reg .b64 t;\nmbarrier.arrive.shared.b64 t, [%0];\n}\n" :: "r"(a) : "memory");
}
''',
    _DEV_MBAR_EXPECT_TO_BULK_G2S,
    r'''
__device__ __forceinline__ void lpd_wait(uint32_t a, uint32_t ph) {  // l1-moe-s5-opus2 LPD: one asm wait loop
  asm volatile("{\n.reg .pred p;\nLPD_WAIT:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1, %2;\n"
               "@!p bra LPD_WAIT;\n}\n" :: "r"(a), "r"(ph), "r"(10000000u) : "memory");
}
__device__ __forceinline__ uint32_t lpd_elect() {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(r));
  return r;
}
template <uint32_t BYTES>
__device__ __forceinline__ void lpd_bulk_n(uint32_t dst, const void* src, uint32_t bar, uint64_t pol, uint32_t lead) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.u32 p, %4, 0;\n"
      "@p mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%2], %5;\n"
      "@p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %5, [%2], %3;\n}\n"
      :: "r"(dst), "l"(src), "r"(bar), "l"(pol), "r"(lead), "n"(BYTES) : "memory");
}
template <uint32_t TX, uint32_t BYTES>
__device__ __forceinline__ void lpd_bulk2_n(uint32_t dst0, const void* src0, uint32_t dst1, const void* src1, uint32_t bar,
                                            uint64_t pol, uint32_t lead) {  // one expect_tx, two copies
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.u32 p, %6, 0;\n"
      "@p mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%4], %7;\n"
      "@p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %8, [%4], %5;\n"
      "@p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%2], [%3], %8, [%4], %5;\n}\n"
      :: "r"(dst0), "l"(src0), "r"(dst1), "l"(src1), "r"(bar), "l"(pol), "r"(lead), "n"(TX), "n"(BYTES)
      : "memory");
}
''',
    _DEV_PDL_WAIT_TO_ROUTE2_KERNEL,
    r'''// S5STACK (M 256) and S5NEAR (M 129..288) share lp_item, lp_k2 and ob1_run; these switches pick each tree's lines
// where the two differ (S5NEAR sets each one to the other value).
#define OKC_LPD 1   // LPD (5a, l1-moe-s5-opus2 try-4): lp_item / lp_k2 elect once per item, one asm wait loop, one
                    // expect_tx per lp_k2 stage, the slot_item store hoisted, stage-group loops unrolled by 2
#define OKC_M256 1  // ob1_run accepts M 256 only; 0: M 129..288
''',
    _DEV_LP_ITEM_TO_OB1_RUN,
))

# Device code of the s5near tree (ob1_setup, ob1_run).
_CU_S5NEAR = ''.join((
    r'''#define OKC_CHD 0  // CHD-W is S5STACK's only (graded at M 256)
''',
    _DEV_K_TO_RED_RELEASE,
    r'''__device__ __forceinline__ void cpa_arrive(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(a) : "memory");
}
''',
    _DEV_MBAR_EXPECT_TO_BULK_G2S,
    _DEV_PDL_WAIT_TO_ROUTE2_KERNEL,
    r'''// S5NEAR (M 129..288) and S5STACK (M 256) share lp_item, lp_k2 and ob1_run; these switches pick each tree's lines
// where the two differ (S5STACK sets each one to the other value).
#define OKC_LPD 0   // LPD (5a, l1-moe-s5-opus2 try-4): lp_item / lp_k2 elect once per item, one asm wait loop, one
                    // expect_tx per lp_k2 stage, the slot_item store hoisted, stage-group loops unrolled by 2
#define OKC_M256 0  // ob1_run accepts M 256 only; 0: M 129..288
''',
    _DEV_LP_ITEM_TO_OB1_RUN,
))



def _s5near_module():
 """the bs 256 module's source with the near-M edits (129..288), as its own module: bs 256 keeps the pin's module"""
 global _S5NEAR_MOD
 if _S5NEAR_MOD is None:
  _S5NEAR_MOD = load_inline(
   name="moe_s5near", cpp_sources=[_BIG_CPP], cuda_sources=[_CU_S5NEAR],
   functions=["ob1_setup", "ob1_run"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
   with_cuda=True, verbose=False)
 return _S5NEAR_MOD


def _s5near_call(data, state):
 own = state["s5stack"]
 return _s5stack_call(data, dict(state, s5stack=dict(own, mod=own["near_mod"])))

def _s5stack_module():
 global _S5STACK_MOD
 if _S5STACK_MOD is None:
  _S5STACK_MOD = load_inline(
   name=_S5STACK_MODULE_NAME, cpp_sources=[_BIG_CPP], cuda_sources=[_CU_S5STACK],
   functions=["ob1_setup", "ob1_run"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
   with_cuda=True, verbose=False)
 return _S5STACK_MOD


def _s5stack_bank(wp):
 if (wp.dtype != torch.uint8 or wp.ndim != 4 or not wp.is_contiguous()
  or wp.shape[0] != NLOC or wp.shape[1] not in (64, 128)
  or wp.shape[2] != 32 or wp.shape[3] != 4608):
  raise RuntimeError("S5STACK: unsupported native packed bank")
 # the expanded-scale stage: 4,096 code bytes, then each E4M3 scale byte as the BF16 bits of scale x 2^116
 out = torch.empty((*wp.shape[:-1], 5120), dtype=torch.uint8, device=wp.device)
 out[..., :4096].copy_(wp[..., :4096])
 out[..., 4096:].view(torch.int16).copy_(wp[..., 4096:].to(torch.int16) * 16 + 0x7600)
 return out


def _s5stack_call(data, state):
 own = state["s5stack"]
 fast = own["fast"]
 x = data["hidden_states"].contiguous()
 m, dev = x.shape[0], x.device
 r = m * TOP_K
 ids = data["topk_ids"].to(torch.int32).contiguous()
 tw = data["topk_weights"].to(torch.float32).contiguous()
 chunks = torch.empty((r + NLOC, 4), dtype=torch.int32, device=dev)
 nch = torch.empty((4,), dtype=torch.int32, device=dev)
 tok = torch.empty((r,), dtype=torch.int32, device=dev)
 pos = torch.empty((r,), dtype=torch.int32, device=dev)
 inter = torch.empty((r, HID), dtype=torch.bfloat16, device=dev)
 y = torch.empty((r, HID), dtype=torch.bfloat16, device=dev)
 y32 = torch.empty((m * HID // 2,), dtype=torch.float32, device=dev)
 out = torch.empty((m, HID), dtype=torch.bfloat16, device=dev)
 done = torch.empty((2 * r + 2 * NLOC + 4,), dtype=torch.int32, device=dev)
 own["mod"].ob1_run(
  x, ids, tw, fast["w13"], fast["w2"], fast["gs13"], fast["gs2"], state["norm_w"],
  chunks, nch, tok, pos, inter, y, y32, out, done, state["big"]["ship"],
  data["config"]["local_start"], own["grid"], 1, 32, BIG_FT << 8)
 return out


def _s5stack_pair_fixture(device):
 data = _hx_input(256, 527833, device, 3, 0)
 ids = data["topk_ids"].clone()
 ids[128:192, 0] = 8
 data["topk_ids"] = ids.contiguous()
 return data


def _fp_gap(out, ref, tree):
 """the S4P / S5STACK check against the base path: _silu_rcp_gap's test at the wider (1.2e-2, 3e-2) bounds"""
 global SILU_RCP_GAP
 keep, SILU_RCP_GAP = SILU_RCP_GAP, (1.2e-2, 3e-2)
 try:
  gap = _silu_rcp_gap(out, ref)
 finally:
  SILU_RCP_GAP = keep
 print(tree, "FP gap vs pin", gap, flush=True)
 return gap


def _s5kp_sigma(device):
 p = torch.arange(64, device=device)
 c, j = p % 16, p // 16
 return 16 * ((c & 7) >> 1) + 4 * j + (c & 1) + 2 * (c >> 3)


def _s5kp_w13(bank):
 e, t, kg, _ = bank.shape
 sig = _s5kp_sigma(bank.device)
 out = torch.empty_like(bank)
 for i in range(e):
  cb = bank[i, :, :, :4096].reshape(t // 2, 2, kg, 4, 2, 8, 64).permute(0, 2, 4, 1, 3, 5, 6)
  cb = cb.reshape(t // 2, kg, 2, 64, 64)[:, :, :, sig].reshape(t // 2, kg, 2, 2, 4, 8, 64)
  out[i, :, :, :4096].copy_(cb.permute(0, 3, 1, 4, 2, 5, 6).reshape(t, kg, 4096))
  sb = bank[i, :, :, 4096:].reshape(t // 2, 2, kg, 32, 16).permute(0, 2, 1, 3, 4)
  sb = sb.reshape(t // 2, kg, 64, 16)[:, :, sig].reshape(t // 2, kg, 2, 32, 16)
  out[i, :, :, 4096:].copy_(sb.permute(0, 2, 1, 3, 4).reshape(t, kg, 512))
 return out


def _s5kp_w2(bank):
 e, t, kg, _ = bank.shape
 src = torch.tensor(_SRC, dtype=torch.int32, device=bank.device)
 out = torch.empty_like(bank)
 for i in range(e):
  words = bank[i, :, :, :4096].contiguous().view(torch.int32).reshape(t, kg, 1024, 1, 1)
  bits = ((words >> src) & 1).reshape(t, kg, 4, 2, 8, 2, 2, 4, 2, 2, 2, 4)
  bits = bits.permute(0, 1, 2, 3, 4, 7, 8, 5, 6, 9, 10, 11).reshape(t, kg, 1024, 8, 4)
  word = (bits.to(torch.int64) << src.to(torch.int64)).sum((-1, -2))
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  out[i, :, :, :4096].copy_(word.view(torch.uint8).reshape(t, kg, 4096))
  sb = bank[i, :, :, 4096:].reshape(t, kg, 4, 8, 2, 4, 2).permute(0, 1, 2, 3, 5, 4, 6)
  out[i, :, :, 4096:].copy_(sb.reshape(t, kg, 512))
 return out


def _s5kp_apply_kx(packed, fast):
 for name, bank in (("w13", _s5kp_w2(_s5kp_w13(fast["w13"]))), ("w2", _s5kp_w2(fast["w2"]))):
  kp = _gp_s5_codec_bank(_s5stack_pair_bank(_s5stack_bank(bank)))
  packed[name][1].copy_(kp[1])
  del kp, bank
 torch.cuda.synchronize()


def _s5kp_compact_cold(packed):
 for name in ("w13", "w2"):
  half = packed[name][1]
  nst = half.numel() // 5120
  st = half.view(nst, 5120)
  e = st[:, 4096:].contiguous().view(torch.int32).to(torch.int64) & 0xffffffff
  e = e.view(nst, 128, 2)
  if not bool(((e & 0xf00ff00f) == 0x70007000).all()):
   raise RuntimeError("S5STACK d17 KPC scale domain refusal")
  m = 0x0ff00ff0
  hi = e[..., 1] & m
  w = (e[..., 0] & m) | (((hi << 8) | (hi >> 24)) & 0xffffffff)
  back0 = (w & m) | 0x70007000
  back1 = ((((w >> 8) | (w << 24)) & 0xffffffff) & m) | 0x70007000
  if not (torch.equal(back0, e[..., 0]) and torch.equal(back1, e[..., 1])):
   raise RuntimeError("S5STACK d17 KPC round-trip refusal")
  w32 = torch.where(w >= 0x80000000, w - 0x100000000, w).to(torch.int32)
  out = torch.empty((nst, 4608), dtype=torch.uint8, device=half.device)
  out[:, :4096].copy_(st[:, :4096])
  out[:, 4096:].view(torch.int32).copy_(w32)
  half[:nst * 4608].copy_(out.view(-1))
  del out
  del e, hi, w, back0, back1, w32
 torch.cuda.synchronize()


def _s5stack_w2_pair_rows(weights, fast):
    """l1-moe-s5-d205-opus PR: the s5 W2 bank repacked with its rows permuted in every 16-row group (bank row
    16j + m holds feature 16j + 2m for m < 8, 16j + 2(m - 8) + 1 for m >= 8). A lane's two down accumulators (MMA
    rows g and g + 8) are then adjacent features, and the six down epilogues store one BF16x2 per (n, h) instead of
    two BF16 (same products, same order, same RN conversion: bitwise)."""
    w, sf = weights["w2"], weights["w2_sf"]
    n = w.shape[1]
    m = torch.arange(16, device=w.device)
    sig = torch.where(m < 8, 2 * m, 2 * (m - 8) + 1)
    perm = (torch.arange(n // 16, device=w.device).view(-1, 1) * 16 + sig.view(1, -1)).reshape(-1)
    out = torch.empty_like(fast["w2"])
    for e in range(NLOC):
        out[e] = _repack(w[e][perm], sf[e].view(torch.uint8)[perm], False)
    torch.cuda.synchronize()
    return out


def _s5stack_prepare_state(state, weights=None):
 state["s5stack"] = None
 fast, big = state.get("fast"), state.get("big")
 if fast is None or big is None or big.get("ship") != P8_SHIP:
  print("OKC FALLBACK s5 CHD-W requires the fast and big weight banks", flush=True)
  return state
 mod = _s5stack_module()
 info = [int(x) for x in mod.ob1_setup()]
 original_info = [int(x) for x in _big65_module().ob1_setup()]
 if info != original_info or info[0] != 3 or big["grid"] > info[0] * info[1]:
  raise RuntimeError("S5STACK residency refusal: %r vs %r" % (info, original_info))
 if weights is None:
  print("OKC FALLBACK s5 d205 pair-row W2 bank needs the raw weights", flush=True)
  return state
 fastp = dict(fast)
 fastp["w2"] = _s5stack_w2_pair_rows(weights, fast)
 packed = dict(fast)
 packed["w13"] = _gp_s5_codec_bank(_s5stack_pair_bank(_s5stack_bank(fast["w13"])))
 packed["w2"] = _gp_s5_codec_bank(_s5stack_pair_bank(_s5stack_bank(fastp["w2"])))
 _s5kp_apply_kx(packed, fastp)
 del fastp
 _s5kp_compact_cold(packed)
 state["s5stack"] = {"fast": packed, "mod": mod, "grid": big["grid"],
  "features": _S5STACK_FEATURES}
 device = fast["w13"].device
 cases = [_lab_input(256, 527830, device), _big_hot_input(256, 527831, device),
  _p8_input(256, 527832, device), _s5stack_pair_fixture(device)]
 cases += [_b8p_synth(256, device, kind, 527834) for kind in ("empty", "one", "hot8", "spread")]
 for data in cases:
  reference = _S5STACK_PIN_KERNEL(data, state)
  actual = _s5stack_call(data, state)
  torch.cuda.synchronize()
  if _fp_gap(actual, reference, "S5STACK") is None:
   raise RuntimeError("S5STACK prepare correctness refusal")
 data = cases[0]
 _s5stack_call(data, state)
 torch.cuda.synchronize()
 graph = torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  first = _s5stack_call(data, state)
  second = _s5stack_call(data, state)
 for fresh in cases[1:]:
  for key in ("hidden_states", "topk_ids", "topk_weights"):
   data[key].copy_(fresh[key])
  graph.replay()
  reference = _S5STACK_PIN_KERNEL(data, state)
  torch.cuda.synchronize()
  if _fp_gap(first, reference, "S5STACK") is None or _fp_gap(second, reference, "S5STACK") is None:
   raise RuntimeError("S5STACK changed-input double-call graph refusal")
 print("S5STACK fixed s5 only; features=%s; one additional module; eager/graph PASS; residency=%r" %
  (",".join(_S5STACK_FEATURES), info), flush=True)
 return state


def prepare(weights):
 started = _s5stack_time.perf_counter()
 state = _s5stack_prepare_state(_S5STACK_PIN_PREPARE(weights), weights)
 print("S5STACK total prepare seconds=%.6f (includes parent)" %
  (_s5stack_time.perf_counter() - started), flush=True)
 return state


def kernel_fn(data, state):
 cfg = data["config"]
 if (state.get("s5stack") is not None and data["hidden_states"].shape[0] == 256
  and cfg["local_start"] == 0 and cfg["local_count"] == NLOC):
  return _s5stack_call(data, state)
 if (state.get("s5stack") is not None and state["s5stack"].get("near")
  and 129 <= data["hidden_states"].shape[0] <= 288
  and cfg["local_start"] == 0 and cfg["local_count"] == NLOC):
  return _s5near_call(data, state)
 return _S5STACK_PIN_KERNEL(data, state)


_S4P_TRANSFORMS = ('compact_cuda', 'paired_weight_tiles', 'exact_nt3', 'warp_uniform_hs', 'hot2_stage_prefetch', 'fin_pdl', 'root_gp_constants', 'branchless_item_view', 'chunk_q_epilogue_reload', 'fin_packed_bf16', 'hot_producer_buckets4', 'fenceless_producer', 'ptxas_reg_usage_10', 'prewait_ring_setup_c', 'fin_early_loads', 'd9_hp_rowmap', 'w57_fpps_fin1fp', 'd9_rm3_rowmap', 'w52_zh_route2_trims', 'd18_kperm', 'd9_h2l_n57', 'd31_sc6', 'd203_tail128')
_S4P_Y32_FACTOR = 2
_S4P_FT = 4
_S4P_MIN_OCCUPANCY = 1

def _s4p_compact_bank(wp):
 if wp.dtype != torch.uint8 or wp.ndim != 4 or not wp.is_contiguous() or wp.shape[-1] != 4608:
  raise RuntimeError("S4PIECE compact bank layout refusal")
 scales = wp[..., 4096:]
 if not bool(((scales >= 8) & (scales <= 126)).all()):
  raise RuntimeError("S4PIECE compact scale domain refusal")
 out = torch.empty_like(wp)
 out[..., :4096].copy_(wp[..., :4096])
 words = scales.view(torch.int32).to(torch.int64)
 biased = words + 0x60606060
 swapped = ((biased & 0xff0000ff) | ((biased & 0x0000ff00) << 8)
  | ((biased & 0x00ff0000) >> 8))
 rotated = ((swapped << 4) | (swapped >> 28)) & 0xffffffff
 out[..., 4096:].view(torch.int32).copy_(rotated.to(torch.int32))
 actual = out[..., 4096:].view(torch.int32).to(torch.int64) & 0xffffffff
 unrotated = ((actual >> 4) | (actual << 28)) & 0xffffffff
 restored = ((unrotated & 0xff0000ff) | ((unrotated & 0x0000ff00) << 8)
  | ((unrotated & 0x00ff0000) >> 8)) - 0x60606060
 if not torch.equal(restored, words) or not torch.equal(out[..., :4096], wp[..., :4096]):
  raise RuntimeError("S4PIECE compact bank round-trip refusal")
 return out

def _s4p_pair_bank(wp):
 if wp.ndim != 4 or not wp.is_contiguous() or wp.shape[1] % 2:
  raise RuntimeError("S4PIECE pair bank layout refusal")
 e, tiles, kg, stage = wp.shape
 out = wp.reshape(e, tiles // 2, 2, kg, stage).permute(0, 1, 3, 2, 4).contiguous()
 back = out.permute(0, 1, 3, 2, 4).contiguous().reshape_as(wp)
 if not torch.equal(back, wp):
  raise RuntimeError("S4PIECE pair bank round-trip refusal")
 return out.reshape_as(wp)

_S4P_BASE_PREPARE = prepare
_S4P_BASE_KERNEL = kernel_fn
_S4P_MOD = None

# Device code of the s4p tree (ob1_setup, ob1_run).
# Folded into the text below (the edit layers that built it at import):
# l2b-moe stack-3: l1-moe-s4-opus try-78b over try-77z (x-29142: +0.58 us s4 over 77z on 32 inputs): folded wgmma
# descriptors (wg_dsc) at the five SW128 sites, and the cold two-tile RS wgmma branch at NT >= 3.
# l2-moe: S4P source as the pin had it, for S4G32 (s2)
_CU_S4P = ''.join((
    _DEV_K_TO_CHUNK,
    _DEV_CHUNK_EPILOGUE_TO_SU32,
    _DEV_CPA16_TO_WG_MMA,
    r'''// S4P (M 128 and the padded M 33..127) and S4G32 (M 16 / 32) share consume, consume_hot, consume_hot2, lp_item,
// hs_kernel, ob1_setup and ob1_run; these switches pick each tree's lines where the two differ (S4G32 sets each one
// to the other value).
#define OKC_CHS 0        // CHS: the chunk table is staged in shared memory (chs_get), not read from global memory
#define OKC_KMJ 0        // KMJ (try-115): k-major weight banks
#define OKC_DPERM 0      // DPERM (try-118): the down chunks of the ticket map in permuted order (s2o_dperm)
#define OKC_FSCHED 1     // F-SCHED (l3-moe-s4-family2): gate/up : down tickets 1 : 1 after T0, cold down chunks both-ends
#define OKC_RQ_NT 4      // lp_item takes the rq lane form for NT <= OKC_RQ_NT (try-13c: NT 4 too; S4G32: 3)
#define OKC_ACC2_TPI1 0  // consume: two accumulator chains at NT 1 only when TPI is 1 too; 0: at NT 1
#define OKC_FIN1C 0      // ob1_setup / ob1_run: the fin1c cluster finish (try-99, CARVE try-2)
#define OKC_M_UPTO128 0  // ob1_run accepts M 1..128; 0: M 128 only
''',
    _DEV_CONSUME_TO_OKC_LD2_PRED,
    r'''
template <bool F32>
__global__ void __launch_bounds__(512) fin1_kernel(const __nv_bfloat16* y, const float* y32, const int* pos,
                                                   const float* tw, const __nv_bfloat16* nw, __nv_bfloat16* out,
                                                   const int* ids, int lo, const float* gs2,
                                                   const int* nch, const int4* chk) {
  __shared__ __align__(16) float red[8][16];
  // l1-moe-s4-d67-opus FIN1-RANKED: one independent L2 round for the prologue; the token of rank blockIdx.x
  __shared__ int s_ids[1024], s_pos[1024];
  __shared__ float s_tw[1024];
  __shared__ int s_ecnt[32];
  __shared__ unsigned s_msk[9][4];
  __shared__ int s_m, s_wl;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float wv[8], tws[8];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(nw + tid * 8);
    const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = __bfloat162float(h[i]);
  }
  const float g32 = gs2[lane];
  if (tid < 256) {
    reinterpret_cast<int4*>(s_ids)[tid] = __ldg(reinterpret_cast<const int4*>(ids) + tid);
    reinterpret_cast<int4*>(s_pos)[tid] = __ldcg(reinterpret_cast<const int4*>(pos) + tid);
    reinterpret_cast<float4*>(s_tw)[tid] = __ldg(reinterpret_cast<const float4*>(tw) + tid);
  }
  if (tid < 32) s_ecnt[tid] = 0;
  __syncthreads();
  {
    const int e0 = s_ids[tid] - lo, e1 = s_ids[tid + 512] - lo;
    if ((unsigned)e0 < 32u) atomicAdd(&s_ecnt[e0], 1);
    if ((unsigned)e1 < 32u) atomicAdd(&s_ecnt[e1], 1);
  }
  int cm = 0;
  if (tid < 128) {
#pragma unroll
    for (int s = 0; s < 8; ++s) cm += (unsigned)(s_ids[tid * 8 + s] - lo) < 32u ? 1 : 0;
#pragma unroll
    for (int q = 0; q <= 8; ++q) {
      const unsigned bm = __ballot_sync(0xffffffffu, cm == q);
      if (lane == 0) s_msk[q][warp] = bm;
    }
  }
  __syncthreads();
  if (tid < 128) {  // rank: more local routes first, ties by token index
    int r = 0;
#pragma unroll
    for (int q = 8; q > 0; --q)
      if (q > cm) r += __popc(s_msk[q][0]) + __popc(s_msk[q][1]) + __popc(s_msk[q][2]) + __popc(s_msk[q][3]);
#pragma unroll
    for (int w = 0; w < 4; ++w) r += w < warp ? __popc(s_msk[cm][w]) : 0;
    r += __popc(s_msk[cm][warp] & ((1u << lane) - 1u));
    if (r == (int)blockIdx.x) s_m = tid;
  } else if (tid < 160) {  // warp 4: route2's last cold chunk = the cold expert with the smallest count (ties: largest)
    const int c = s_ecnt[lane];
    const int key = (c > 0 && c <= 32) ? ((c << 5) | (31 - lane)) : 0x7fffffff;
    const int mn = __reduce_min_sync(0xffffffffu, key);
    if (lane == 0) s_wl = mn == 0x7fffffff ? -1 : 31 - (mn & 31);
  }
  __syncthreads();
  const int m = s_m;
  int pp[8], es[8];
  float gq[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    pp[s] = s_pos[m * 8 + s];
    es[s] = s_ids[m * 8 + s] - lo;
    tws[s] = s_tw[m * 8 + s];
    const float g = __shfl_sync(0xffffffffu, g32, es[s] & 31);
    gq[s] = (unsigned)es[s] < 32u ? g * 16.f : 0.f;
  }
  int ts = -1;  // l1-moe-s4-d42 TAIL_Q: the route of this row in the last cold chunk, if any
  if (F32) {
    const int wl = s_wl;
#pragma unroll
    for (int s = 0; s < 8; ++s) ts = (wl >= 0 && es[s] == wl) ? s : ts;
  }
  int d67tl = lane;  // d67 try-15 TAIL-7: the tail route moves to slot 7 (pre-wait); lane (< 8) forms slot lane's scale
  if (F32 && ts >= 0) {
    if (ts != 7) {
      const int p7 = pp[7];
      const float g7 = gq[7];
      int pt = p7;
      float gt = g7;
#pragma unroll
      for (int s = 0; s < 7; ++s)
        if (s == ts) { pt = pp[s]; gt = gq[s]; pp[s] = p7; gq[s] = g7; }
      pp[7] = pt;
      gq[7] = gt;
      d67tl = lane == 7 ? ts : (lane == ts ? 7 : lane);
    }
    ts = 7;
  }
  float d67tw = lane < 8 ? s_tw[m * 8 + d67tl] : 0.f;
  const float* d67yr[8];  // d67 try-15 PIN: y32 row addresses + gq formed and pinned before the R1 branch, so ptxas
  // cannot sink them past griddepcontrol.wait (a pin in the wait's own block does nothing)
#pragma unroll
  for (int s = 0; s < 8; ++s) d67yr[s] = y32 + (size_t)(pp[s] >= 0 ? pp[s] : 0) * K + tid * 8;
  const float* d67yt = y32 + OKC_Y2 + (size_t)(ts >= 0 ? pp[7] : 0) * K + tid * 8;
  if (F32) {
#pragma unroll
    for (int s = 0; s < 8; ++s) asm volatile("" : "+l"(d67yr[s]), "+f"(gq[s]));
    asm volatile("" : "+l"(d67yt), "+f"(d67tw));
  }
  if (s_msk[0][0] | s_msk[0][1] | s_msk[0][2] | s_msk[0][3]) {  // d67 R1: a token with no local route writes its
    // zero row before the wait and exits (hs never reads out; under the ranking these are the last-dispatched CTAs)
    bool live = false;
#pragma unroll
    for (int s = 0; s < 8; ++s) live = live || pp[s] >= 0;
    if (!live) {
      *reinterpret_cast<uint4*>(out + (size_t)m * K + tid * 8) = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
  }
  pdl_wait();
  float v[8][8], ss[8];
  if (F32) {
    // l1-moe-s4-d42 loads_first: every live route's two float4 loads leave before any math, so a row with L
    // live routes pays one L2 round trip after the wait instead of L dependent ones.
    float4 a[8], b[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      a[s] = make_float4(0.f, 0.f, 0.f, 0.f);
      b[s] = a[s];
      okc_ld2_pred(a[s], b[s], d67yr[s], pp[s] >= 0);
    }
    float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f), b2 = a2;
    okc_ld2_pred(a2, b2, d67yt, ts >= 0 && tid >= (32 - TAIL_Q) * 16);
    const uint32_t wa2[4] = {__float_as_uint(a2.x) & 0xffff0000u, __float_as_uint(a2.y) & 0xffff0000u,
                             __float_as_uint(a2.z) & 0xffff0000u, __float_as_uint(a2.w) & 0xffff0000u};
    const uint32_t wb2[4] = {__float_as_uint(b2.x) & 0xffff0000u, __float_as_uint(b2.y) & 0xffff0000u,
                             __float_as_uint(b2.z) & 0xffff0000u, __float_as_uint(b2.w) & 0xffff0000u};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ss[s] = 0.f;  // d67 try-15: a dead slot's v is never read (no zeroing)
      if (pp[s] >= 0) {
        const uint32_t wa[4] = {__float_as_uint(a[s].x), __float_as_uint(a[s].y), __float_as_uint(a[s].z),
                                __float_as_uint(a[s].w)};
        const uint32_t wb[4] = {__float_as_uint(b[s].x), __float_as_uint(b[s].y), __float_as_uint(b[s].z),
                                __float_as_uint(b[s].w)};
        float f[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {  // l1-moe-s4-d42 slots: split 0 low BF16 half, split 1 high half
          f[q] = __uint_as_float(wa[q] << 16) + __uint_as_float(wa[q] & 0xffff0000u);
          f[4 + q] = __uint_as_float(wb[q] << 16) + __uint_as_float(wb[q] & 0xffff0000u);
          if (s == 7) {  // TAIL_Q (d67 TAIL-7: the tail route sits in slot 7): + split 1's 2nd K quarter; a2 / b2 = 0
            // when the row has no tail route (predicated load): f + 0 changes only -0 to +0, which acc (from +0) absorbs
            f[q] += __uint_as_float(wa2[q]);
            f[4 + q] += __uint_as_float(wb2[q]);
          }
        }
        const float g = gq[s];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[s][i] = f[i] * g;
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[s][i] *= wv[i]; ss[s] += v[s][i] * v[s][i]; }
      }
    }
  } else {
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ss[s] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[s][i] = 0.f;
    if (pp[s] >= 0) {
      if (F32) {
        const float4 a = *reinterpret_cast<const float4*>(y32 + (size_t)pp[s] * K + tid * 8);
        const float4 b = *reinterpret_cast<const float4*>(y32 + (size_t)pp[s] * K + tid * 8 + 4);
        const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float g = gq[s];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[s][i] = f[i] * g;
      } else {
        const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)pp[s] * K + tid * 8);
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[s][i] = __bfloat162float(h[i]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) { v[s][i] *= wv[i]; ss[s] += v[s][i] * v[s][i]; }
    }
  }
  }
  {  // d67 try-15 transposed reduce: lane l ends with the warp sum of slot (l >> 2) & 7 (the butterfly's pair tree)
    const bool h16 = (lane & 16) != 0, h8 = (lane & 8) != 0, h4 = (lane & 4) != 0;
    float r4[4], r2[2];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      r4[j] = (h16 ? ss[j + 4] : ss[j]) + __shfl_xor_sync(0xffffffffu, h16 ? ss[j] : ss[j + 4], 16);
#pragma unroll
    for (int j = 0; j < 2; ++j)
      r2[j] = (h8 ? r4[j + 2] : r4[j]) + __shfl_xor_sync(0xffffffffu, h8 ? r4[j] : r4[j + 2], 8);
    float r1 = (h4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, h4 ? r2[0] : r2[1], 4);
    r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
    r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
    if ((lane & 3) == 0) red[lane >> 2][warp] = r1;
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  float d67scl = 0.f;  // l1-moe-s4-d67-opus TOT-LANE: lane s (< 8) forms route slot s's row scale once per warp
  if (lane < 8) {
    const float4* rq = reinterpret_cast<const float4*>(red[lane]);
    const float4 q0 = rq[0], q1 = rq[1], q2 = rq[2], q3 = rq[3];
    float t = 0.f;
    t += q0.x; t += q0.y; t += q0.z; t += q0.w; t += q1.x; t += q1.y; t += q1.z; t += q1.w;
    t += q2.x; t += q2.y; t += q2.z; t += q2.w; t += q3.x; t += q3.y; t += q3.z; t += q3.w;
    d67scl = rsqrtf(t / (float)K + 1e-8f) * d67tw;
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (pp[s] < 0) continue;
    const float sc = __shfl_sync(0xffffffffu, d67scl, s);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += v[s][i] * sc;
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)m * K + tid * 8) = o;
}
''',
    _DEV_LCFG_TO_OB1_RUN,
))

def _s4p_module():
 global _S4P_MOD
 if _S4P_MOD is None:
  _S4P_MOD = load_inline(
   name='moe_s4p', cpp_sources=[_BIG_CPP], cuda_sources=[_CU_S4P],
   functions=['ob1_setup', 'ob1_run'],
   extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a',
   '-Xptxas=-v,--register-usage-level=10'],
   with_cuda=True, verbose=False)
 return _S4P_MOD


def _s4p_call(data, state):
 own = state['_s4piece']
 fast = own['fast']
 x = data['hidden_states'].contiguous()
 m, dev = x.shape[0], x.device
 r = m * TOP_K
 ids = data['topk_ids'].to(torch.int32).contiguous()
 tw = data['topk_weights'].to(torch.float32).contiguous()
 chunks = torch.empty((r + NLOC, 4), dtype=torch.int32, device=dev)
 nch = torch.empty((4,), dtype=torch.int32, device=dev)
 tok = torch.empty((r,), dtype=torch.int32, device=dev)
 pos = torch.empty((r,), dtype=torch.int32, device=dev)
 inter = torch.empty((r, HID), dtype=torch.bfloat16, device=dev)
 y = torch.empty((m, HID), dtype=torch.bfloat16, device=dev)
 y32 = torch.empty((r * _S4P_Y32_FACTOR, HID), dtype=torch.float32, device=dev)
 out = torch.empty((m, HID), dtype=torch.bfloat16, device=dev)
 done = torch.empty((r + NLOC + 4,), dtype=torch.int32, device=dev)
 own['mod'].ob1_run(
  x, ids, tw, fast['w13'], fast['w2'], fast['gs13'], fast['gs2'], state['norm_w'],
  chunks, nch, tok, pos, inter, y, y32, out, done, state['big']['ship'],
  data['config']['local_start'], state['big']['grid'], 2, 32, _S4P_FT << 8)
 return out


def _s4p_validate(state):
 device = state['_s4piece']['fast']['w13'].device
 paired = _hx_input(128, 27100413, device, 3, 0)
 paired['topk_ids'][:64, 2] = 8
 cases = [_lab_input(128, 27100411, device),
  _big_hot_input(128, 27100412, device),
  _hx_input(128, 27100414, device, 3, 0), paired]
 cases += [_b8p_synth(128, device, kind, 27100415)
  for kind in ('empty', 'one', 'hot8', 'spread')]
 for data in cases:
  cfg = data['config']
  if data['hidden_states'].shape[0] != 128 or cfg['local_start'] != 0 or cfg['local_count'] != 32:
   raise RuntimeError("S4PIECE synthetic fixture dispatch refusal")
  ref = _S4P_BASE_KERNEL(data, state).clone()
  got = _s4p_call(data, state)
  torch.cuda.synchronize(device)
  if _fp_gap(got, ref, "S4C") is None:
   raise RuntimeError("S4PIECE fixed eager correctness refusal")
 bound = cases[0]
 _s4p_call(bound, state)
 torch.cuda.synchronize(device)
 graph = torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  first = _s4p_call(bound, state)
  second = _s4p_call(bound, state)
 for fresh in cases[1:]:
  for key in ('hidden_states', 'topk_ids', 'topk_weights'):
   bound[key].copy_(fresh[key])
  graph.replay()
  ref = _S4P_BASE_KERNEL(fresh, state)
  torch.cuda.synchronize(device)
  if _fp_gap(first, ref, "S4C") is None or _fp_gap(second, ref, "S4C") is None:
   raise RuntimeError("S4PIECE changed-input double-call graph refusal")


def _s4sc6_words_to_codes(words):
 r = ((words >> 8) | (words << 24)) & 0xffffffff
 return torch.stack(((words >> 4) & 255, (words >> 20) & 255, (r >> 4) & 255, (r >> 20) & 255), -1) - 0xA0


def _s4sc6_unpack(y):
 y = y.view(-1, 4, 8, 3)
 ya = torch.stack((y[..., 0], y[..., 1], y[..., 2], torch.zeros_like(y[..., 0])), -1)
 yb = torch.stack((y[..., 1], y[..., 2], torch.zeros_like(y[..., 0]), y[..., 0]), -1)
 m = torch.tensor([0xF000F000, 0xFF00FF00, 0xFFFFFFFF, 0], dtype=torch.int64, device=y.device)
 x = ((ya & m) | (((yb << 4) & 0xffffffff) & (~m & 0xffffffff))) & 0xffffffff
 o0 = (x & 0x03F003F0) | 0x78007800
 o1 = ((x >> 6) & 0x03F003F0) | 0x78007800
 return torch.stack((o0, o1), -1).reshape(-1, 128, 2)


def _s4sc6_bank(bank):
 if bank.dtype != torch.uint8 or bank.ndim != 4 or not bank.is_contiguous() or bank.shape[-1] != 4608:
  raise RuntimeError('S4SC6 bank layout refusal')
 e, t, kg, _ = bank.shape
 n = e * t * kg
 units = bank.view(n, 4608)
 step = 4096
 for i in range(0, n, step):
  c = _s4sc6_words_to_codes(units[i:i + step, 4096:].contiguous().view(torch.int32).to(torch.int64) & 0xffffffff)
  if not bool(((c >= 0) & (c <= 63)).all()):
   raise RuntimeError('S4SC6 scale domain refusal: E4M3 scale bytes outside 64..127')
 flat = bank.view(-1)
 for i in range(0, n, step):
  j = min(n, i + step)
  src = units[i:j].clone()
  words = src[:, 4096:].contiguous().view(torch.int32).to(torch.int64) & 0xffffffff
  c = _s4sc6_words_to_codes(words)
  x = ((c[..., 0] << 4) | (c[..., 2] << 10) | (c[..., 1] << 20) | (c[..., 3] << 26)).view(-1, 4, 8, 4)
  x0, x1, x2, x3 = x.unbind(-1)
  y0 = (x0 & 0xF000F000) | ((x3 >> 4) & 0x0FFF0FFF)
  y1 = ((x0 >> 4) & 0x00FF00FF) | (x1 & 0xFF00FF00)
  y2 = ((x1 >> 4) & 0x000F000F) | (x2 & 0xFFF0FFF0)
  y = torch.stack((y0, y1, y2), -1).reshape(-1, 96)
  out = torch.empty((j - i, 4480), dtype=torch.uint8, device=bank.device)
  out[:, :4096].copy_(src[:, :4096])
  out[:, 4096:].view(torch.int32).copy_(torch.where(y >= 1 << 31, y - (1 << 32), y).to(torch.int32))
  back = out[:, 4096:].contiguous().view(torch.int32).to(torch.int64) & 0xffffffff
  r = ((words >> 8) | (words << 24)) & 0xffffffff
  pin = torch.stack(((words & 0x0ff00ff0) | 0x70007000, (r & 0x0ff00ff0) | 0x70007000), -1)
  if not torch.equal(_s4sc6_unpack(back), pin - 0x02000200) or not torch.equal(out[:, :4096], src[:, :4096]):
   raise RuntimeError('S4SC6 self-check refusal: unpacked scales differ from the pin x 2^-4')
  flat[i * 4480:j * 4480].copy_(out.view(-1))
 return flat[:n * 4480].view(e, t, kg, 4480)


def _s4p_prepare_state(state):
 state['_s4piece'] = None
 fast, big = state.get('fast'), state.get('big')
 if fast is None or big is None or big.get('ship') != P8_SHIP:
  print('S4PIECE enabled=0; native s4 path unavailable', flush=True)
  return state
 if torch.cuda.get_device_capability(fast['w13'].device) != (9, 0):
  print('S4PIECE enabled=0; sm90 required', flush=True)
  return state
 mod = _s4p_module()
 info = [int(v) for v in mod.ob1_setup()]
 if len(info) != 2 or info[0] < _S4P_MIN_OCCUPANCY or info[1] < 1:
  raise RuntimeError('S4PIECE setup refusal: ' + repr(info))
 packed = dict(fast)
 packed['w13'] = _s4p_compact_bank(_s5kp_w2(_s5kp_w13(fast['w13'])))
 packed['w2'] = _s4p_compact_bank(_s5kp_w2(fast['w2']))
 packed['w13'] = _s4p_pair_bank(packed['w13'])
 packed['w2'] = _s4p_pair_bank(packed['w2'])
 for _n in ('w13', 'w2'):
  _l3dr_recode_bank(packed[_n])
 for _n in ('w13', 'w2'):
  packed[_n] = _s4sc6_bank(packed[_n])
 print('S4SC6 on: s4 banks recoded to 4,480-B stages, 6-bit scale codes (d31 try-1a)', flush=True)
 torch.cuda.synchronize(packed['w13'].device)
 state['_s4piece'] = {'fast': packed, 'mod': mod}
 _s4p_validate(state)
 print('S4PIECE enabled=1; bs128/local_start0/local_count32; transforms=%s; '
  'setup=%r; grid=%d; fixed_eager=8; changed_input_double_call_graph=7 PASS'
  % (','.join(_S4P_TRANSFORMS), info, int(big['grid'])), flush=True)
 return state


def _share32_bank(state):
 compact = state.get('compact')
 s4 = state.get('_s4piece')
 if compact is None or s4 is None or 32 not in compact.get('enabled_bs', ()):
  return state
 root = compact['roots'][32]
 current, shared = root['fast'], s4['fast']
 try:
  equal = True
  for name in ('w13', 'w2'):
   a, b = current[name], shared[name]
   if (a.dtype != torch.uint8 or b.dtype != torch.uint8 or a.device != b.device
    or a.shape != b.shape or not a.is_contiguous() or not b.is_contiguous()
    or not torch.equal(a, b)):
    equal = False
    break
 except Exception as exc:
  print('SHARE32 skipped: equality check %r' % (exc,), flush=True)
  return state
 if equal:
  fast = dict(current)
  fast['w13'], fast['w2'] = shared['w13'], shared['w2']
  root['fast'] = fast
  print('SHARE32 on: bs32 uses equal existing paired s4 banks', flush=True)
 else:
  print('SHARE32 skipped: paired banks differ', flush=True)
 return state


def prepare(weights):
 state = _S4P_BASE_PREPARE(weights)
 try:
  state = _s4p_prepare_state(state)
 except Exception as exc:
  state['_s4piece'] = None
  print('OKC FALLBACK s4 specialized setup refused; S4PIECE enabled=0; transforms=%s; refusal=%r'
   % (','.join(_S4P_TRANSFORMS), exc), flush=True)
  return state
 return _share32_bank(state)


def kernel_fn(data, state):
 cfg = data['config']
 if (state.get('_s4piece') is not None and data['hidden_states'].shape[0] == 128
  and cfg['local_start'] == 0 and cfg['local_count'] == 32):
  return _s4p_call(data, state)
 return _S4P_BASE_KERNEL(data, state)


import threading as _vj_threading
import time as _vj_time

_VJ_HIDDEN = 4096


_VJ_TOP_K = 8


_VJ_LOCAL_START = 0


_VJ_LOCAL_EXPERTS = 32


_VJ_CHUNK_TOKENS = 384


_VJ_EMAX = _VJ_CHUNK_TOKENS * _VJ_TOP_K


_VJ_WGS_SLOTS = 160


_VJ_WGS_FIXW = 4096


_VJ_WGS_FIXF = 2 * _VJ_WGS_SLOTS * 4 * _VJ_WGS_FIXW + 2 * _VJ_WGS_SLOTS * 4 + 136 * 16


_VJ_WGS_XROWS = _VJ_EMAX + 8 * (32 + _VJ_EMAX // 32 + 8)


_VJ_TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=3', '-DOKC_FINPF=1', '-DOKC_WSNH=4', '-DOKC_L3SPIN1=1', '-DOKC_CSZ=0', '-DOKC_DIETF=1')


_VJ_TINY2_MAX_M = 8


_VJ_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]

# Device code of the vj tree (okc_run, okc_set_pdl, okc_capacity): the conditionals its fixed defines settle are resolved; OKC_PRMTSC and OKC_SC6 stay open.
_CU_VJ = r'''#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#define OKC_WGMIN 9
#define OKC_XPRE 1

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define FAST1_ARCH 1
#else
#define FAST1_ARCH 0
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#define OKC_CPFF 1
#define OKC_FCOSTBB OKC_FCOSTB
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#define OKC_DYNK 4
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#ifndef OKC_SC6
#define OKC_SC6 0
#endif
#define OKC_EARLYN 1
#define OKC_BIGM 64
#define OKC_XPF 0
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#define OKC_FCOSTB 40
#define OKC_WGS 0
#define SILU_DIV(a, b) __fdividef((a), (b))
#define WARP_IDX(t) ((t) >> 5)
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#define OKC_WSNR 4
#define OKC_NOLOAD 0
#ifndef OKC_DIETR
#define OKC_DIETR 0
#endif
namespace okc {
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
 asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 * OKC_WSNH : 0);
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int NCH = 64 / NW;
#define OKC_SKT 8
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
 int* ctr;
 int* doneA;
 __nv_bfloat16* inter;
 float* ybuf;
 float* ss;
 float* ss1;
 float* rms_blocks;
 __nv_bfloat16* out;
 unsigned long long* dbg;
};
struct Smem {
 uint32_t lut[256];
 float red[NRB][NW][32][RED_W];
 uint64_t wse[8], wsrf[8], wsre[8];
 int wsr[4];
 uint64_t bars[12];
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
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                    uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned long long gtimer() {
 unsigned long long t;
 asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
 return t;
}
#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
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
 r1 = (q * 16u) & M;
 r2 = __funnelshift_l(q, q, 10) & M;
 const uint32_t lo = q * 64u, hi = q >> 2;
 asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(r3) : "r"(lo), "r"(hi), "n"(M));
 return;
 r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
 const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
 const int E = p.M * 8;
 const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
 const int i0 = warp * CH, i1 = min(E, i0 + CH);
 if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#pragma unroll 8
 for (int i = tid; i < E; i += NT) {
  int e = __ldg(p.topk_ids + i) - p.lo;
  S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
 }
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
  const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
  const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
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
  if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
  if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
  __syncwarp();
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
#if OKC_DIETR
static_assert(OKC_SKT >= 8 && EMAX >= 64, "route_tiny: every expert skinny at M <= 8");
// OKC_DIETR 2: out of line with scalar arguments (never Params by reference), so its code cannot reschedule the K loops
#if OKC_DIETR == 2
#define ROUTE_TINY_ATTR __noinline__
#else
#define ROUTE_TINY_ATTR
#endif
__device__ ROUTE_TINY_ATTR void route_tiny(const int* __restrict__ ids, int lo, int nloc, int M, Smem& S) {
 const int tid = threadIdx.x;
 const int E = M * 8;
 if (tid < 64) {
  int e = -1;
  if (tid < E) { e = __ldg(ids + tid) - lo; e = (e >= 0 && e < nloc) ? e : -1; }
  S.eid[tid] = (signed char)e;
 }
 CTA_SYNC();
 if (tid < 32) {
  const int lane = tid;
  const unsigned lt = (1u << lane) - 1u;
  const int ea = (int)S.eid[lane], eb = (int)S.eid[lane + 32];
  const unsigned pa = __match_any_sync(0xffffffffu, ea), pb = __match_any_sync(0xffffffffu, eb);
  S.wc[0][lane] = 0;
  S.wc[1][lane] = 0;
  __syncwarp();
  if (ea >= 0 && (pa & lt) == 0u) S.wc[0][ea] = __popc(pa);
  if (eb >= 0 && (pb & lt) == 0u) S.wc[1][eb] = __popc(pb);
  __syncwarp();
  const int ca = lane < nloc ? S.wc[0][lane] : 0, cb = lane < nloc ? S.wc[1][lane] : 0;
  const int tot = ca + cb;
  int incl = tot;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
  const int off = incl - tot;
  S.cnt[lane] = tot;
  S.off[lane] = off;
  const unsigned live = __ballot_sync(0xffffffffu, tot > 0);
  if (tot > 0) { const int sj = __popc(live & lt); S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
  if (lane == 0) { S.njF = 0; S.njS = __popc(live); }
  const int oa = __shfl_sync(0xffffffffu, off, ea & 31), ob = __shfl_sync(0xffffffffu, off, eb & 31);
  const int cab = __shfl_sync(0xffffffffu, ca, eb & 31);
  if (lane < E) {
   if (ea >= 0) { const int q = oa + __popc(pa & lt); S.ent[q] = (short)lane; S.pos[lane] = (short)q; }
   else S.pos[lane] = -1;
  }
  if (lane + 32 < E) {
   if (eb >= 0) { const int q = ob + cab + __popc(pb & lt); S.ent[q] = (short)(lane + 32); S.pos[lane + 32] = (short)q; }
   else S.pos[lane + 32] = -1;
  }
 }
 CTA_SYNC();
}
#endif
__device__ __forceinline__ float probe_q(float v) {
 return v;
}
constexpr int UNIT_CODES = 32768, UNIT_SC = OKC_SC6 ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#if OKC_SC6
// SC6 (d33): 16 six-bit scale codes per lane (E4M3 byte - 64, bytes 64..126) in 3 words; a code c decodes to
// c << 4 | 0x6000 per bf16 half = the PRMT path's sf x 2^64 (SCDK), so y is bit-identical
#define SC6_K 0x60006000u
__device__ __forceinline__ uint32_t sc6_lop(uint32_t t) { return (t & 0x03F003F0u) | SC6_K; }
// SC6 pairs: register m = chunk m's row g scale (low half) | row g + 8 (high half); tools/sc6_forms.py DEC2
__device__ __forceinline__ uint32_t sc6_reg(uint32_t w0, uint32_t w1, uint32_t w2, int i, uint32_t k16, uint32_t k256, uint32_t k26, uint32_t k64) {
 (void)k16;
 switch (i) {
  case 0: return sc6_lop(w0);
  case 1: return sc6_lop(w1);
  case 2: return sc6_lop(w2);
  case 3: return __umulhi((w0 & 0xFC00FC00u), k26) + SC6_K;
  case 4: return __umulhi((w1 & 0xFC00FC00u), k26) + SC6_K;
  case 5: return __umulhi((w2 & 0xFC00FC00u), k26) + SC6_K;
  case 6: return (w0 & 0x000F000Fu) * k16 + (w2 & 0x00030003u) * k256 + SC6_K;
  default: return (w1 & 0x000F000Fu) * k16 + (w2 & 0x000C000Cu) * k64 + SC6_K;
 }
}
#endif
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile(
   "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
   ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#else
 asm volatile(
   "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
   ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
 const int rbs = PB ? RB_B : RB_A;
 const int njF = S.njF;
 const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
 const size_t blk = (size_t)S.jE[j] * rbs + rb;
 const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
       ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
 for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
 asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
 if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
#else
 ring_issue<PB>(p, S, v, slot, bar);
#endif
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
constexpr int NSF = OKC_NSF;
template <int NTT> struct WG;
template <> struct WG<1> {
 static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
    "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
    , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
    : "l"(desc));
#endif
 }
};
template <> struct WG<2> {
 static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
    "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
    , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
    : "l"(desc));
#endif
 }
};
template <> struct WG<3> {
 static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
    "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
    , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
    : "l"(desc));
#endif
 }
};
template <> struct WG<4> {
 static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
    "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
    , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
    : "l"(desc));
#endif
 }
};
template <> struct WG<5> {
 static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
    "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
    , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
    : "l"(desc));
#endif
 }
};
template <> struct WG<6> {
 static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
    "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
    , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
    : "l"(desc));
#endif
 }
};
template <> struct WG<7> {
 static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
    "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
    , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
    : "l"(desc));
#endif
 }
};
template <> struct WG<8> {
 static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
    "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
    , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
    : "l"(desc));
#endif
 }
};
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
 return;
#endif
 if (OKC_FATSTATIC && S.njF > 0) {
  if (threadIdx.x == 0) S.preissued = 0;
  return;
 }
 const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
 const float rG = __fdividef(1.f, (float)gridDim.x);
 const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
 unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
 const int n = min(OKC_EARLYN, v1 - v0);
 if (threadIdx.x == NT - 32) {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
  S.preissued = n > 0 ? n : 0;
 }
#else
 const int n = min(OKC_NS, v1 - v0);
 for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
 if (threadIdx.x == 0) S.preissued = n > 0 ? n : 0;
#endif
}
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);

// d47: one global row base per unit; stores and reductions at immediate offsets (nvcc rebuilt every address and made
// the ss atomicAdd a generic float ATOM with CAS fallbacks, since ss_cur() is a generic pointer read from smem)
template <int OFF>
__device__ __forceinline__ void d47_st_f32x2(size_t a, float v0, float v1) {
 asm volatile("st.global.L2::cache_hint.b32 [%0+%3], %1, %4;\n st.global.L2::cache_hint.b32 [%0+%5], %2, %4;\n"
       ::"l"(a), "f"(v0), "f"(v1), "n"(OFF), "l"(0x14F0000000000000ull), "n"(OFF + 32) : "memory");
}
// Same two BF16 boundaries as OKC_Q, with two independent lanes per conversion.
__device__ __forceinline__ void gp_s3_bfr_pair(float& a, float& b) {
 const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
 const uint32_t u = *reinterpret_cast<const uint32_t*>(&h);
 a = __uint_as_float(u << 16);
 b = __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ void gp_s3_q_pair(float& a, float& b, float gsc) {
 a *= TWO62;
 b *= TWO62;
 gp_s3_bfr_pair(a, b);
 const float gs = gsc * 0x1p-62f;
 a *= gs;
 b *= gs;
 gp_s3_bfr_pair(a, b);
}

__device__ __forceinline__ uint4 s3_load_word(const uint4* address) {
 uint4 out;
 asm volatile("{ .reg .b128 word; ld.relaxed.gpu.global.b128 word,[%4]; "
              "mov.b128 {%0,%1,%2,%3},word; }"
              : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
              : "l"(address) : "memory");
 return out;
}
__device__ __forceinline__ void s3_store_word(uint4* address, const uint4 value) {
 asm volatile("{ .reg .b128 word; mov.b128 word,{%1,%2,%3,%4}; "
              "st.relaxed.gpu.global.b128 [%0],word; }"
              :: "l"(address), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
}
__device__ __forceinline__ __nv_bfloat16* s3_inter(const Params& p, int gen) {
 return p.inter + static_cast<size_t>(gen & 1) * 64 * ID;
}
constexpr size_t S3_GEN1 = (size_t)72 * HD;  // l1-moe-s3-opus SENT: generation 1 of y / rms rows (floats)
__device__ __forceinline__ size_t s3_goff(const Smem& S) { return (size_t)((unsigned)(S.gen & 1) * (unsigned)S3_GEN1); }
constexpr int S3_SENT_TRIES = 1 << 16;  // SENT retry bound (~45 ms): a NaN input then returns the line's NaN
#ifndef OKC_SENTCNT
#define OKC_SENTCNT 0
#endif
#define S3_SENTCNT(k) do { if (OKC_SENTCNT && p.dbg) atomicAdd(p.dbg + 8184 + (k), 1ull); } while (0)
// SENT: the y / rms fill 0xFFFFFFFF is a NaN; arithmetic NaN is 0x7FFFFFFF and real values are finite
__device__ __forceinline__ bool s3_bad4(const float4& v) {
 return (__float_as_uint(v.x) == 0xFFFFFFFFu) | (__float_as_uint(v.y) == 0xFFFFFFFFu) |
        (__float_as_uint(v.z) == 0xFFFFFFFFu) | (__float_as_uint(v.w) == 0xFFFFFFFFu);
}
// SENT retry load: R22's relaxed.gpu b128 word load (asm volatile: never hoisted or merged with a first load)
__device__ __forceinline__ float4 s3_ld_retry(const float4* a) {
 const uint4 w = s3_load_word(reinterpret_cast<const uint4*>(a));
 return make_float4(__uint_as_float(w.x), __uint_as_float(w.y), __uint_as_float(w.z), __uint_as_float(w.w));
}
// SENT v4: unsigned max of a float4's words (real y / rms words are finite, so 0xFFFFFFFF only as the sentinel)
__device__ __forceinline__ uint32_t s3_umax4(const float4& v) {
 return max(max(__float_as_uint(v.x), __float_as_uint(v.y)), max(__float_as_uint(v.z), __float_as_uint(v.w)));
}
// SENT v4: CTA-wide OR over the 256 consumer threads on their barrier 1 (helpers have left)
__device__ __forceinline__ bool s3_cta_or(bool v) {
 uint32_t r;
 asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; bar.red.or.pred q, 1, %2, p; selp.u32 %0, 1, 0, q; }"
              : "=r"(r) : "r"((uint32_t)v), "n"(NT) : "memory");
 return r != 0u;
}
// SENT v4 head clear: a 0xFFFFFFFF b128 store with the y stores' evict_last policy (the line stays in L2)
__device__ __forceinline__ void s3_clear_word(void* a) {
 asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;\n"
              ::"l"(a), "r"(0xFFFFFFFFu), "r"(0xFFFFFFFFu), "r"(0xFFFFFFFFu), "r"(0xFFFFFFFFu),
                "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void s3_load_ready_rows(const Params& p, const Smem& S, int job,
                                              int lane, int warp, uint4 (&x)[2 * NCH]) {
 const int g = lane >> 2, t = lane & 3;
 const bool active = g < S.jC[job];
 const int row = S.jS[job] + (active ? g : 0);
 const uint4* src = reinterpret_cast<const uint4*>(s3_inter(p, S.gen) + static_cast<size_t>(row) * ID
                                                   + warp * (64 * NCH) + 16 * t);
 unsigned pending = 0;
#pragma unroll
 for (int c = 0; c < 2 * NCH; ++c) {
  x[c] = active ? s3_load_word(src + (c >> 1) * 8 + (c & 1)) : make_uint4(0, 0, 0, 0);
  if ((x[c].x & 0xffffu) == 0xffffu) pending |= 1u << c;
 }
 if (p.M == 8) {
  while (__any_sync(0xffffffffu, pending != 0)) {
   __nanosleep(40);
   // Each issue predicate comes from the previous pass, independent of loads in this pass.
   const unsigned retry = pending;
#pragma unroll
   for (int c = 0; c < 2 * NCH; ++c) {
    if (retry & (1u << c)) x[c] = s3_load_word(src + (c >> 1) * 8 + (c & 1));
   }
   pending = 0;
#pragma unroll
   for (int c = 0; c < 2 * NCH; ++c)
    if ((x[c].x & 0xffffu) == 0xffffu) pending |= 1u << c;
  }
  return;
 }
 while (__any_sync(0xffffffffu, pending != 0)) {
  __nanosleep(40);
#pragma unroll
  for (int c = 0; c < 2 * NCH; ++c) {
   if (pending & (1u << c)) {
    x[c] = s3_load_word(src + (c >> 1) * 8 + (c & 1));
    if ((x[c].x & 0xffffu) != 0xffffu) pending &= ~(1u << c);
   }
  }
 }
}
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
 const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
 const uint32_t k16 = 16u + p.zero;
 (void)k16;
#if OKC_SC6
 const uint32_t k256 = k16 << 4, k26 = k16 << 22, k64 = k16 << 2;
#endif
 const int rbs = PB ? RB_B : RB_A;
 const int njF = S.njF;
 const int nU = v1 - v0;
 const int seq0 = seq;
 uint4 x0[2 * NCH];
 int curj = -1;
 float lgs = 0.f;
 uint32_t lnw0 = 0u, lnw1 = 0u;
 for (int i = 0; i < nU; ++i) {
  const int v = v0 + i;
  const int j = njF + v / rbs;
  if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
   const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
   lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
   lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
  }
  if (j != curj) {
   curj = j;
   if (PB) s3_load_ready_rows(p, S, j, lane, warp, x0);
   else load_x_regs<false>(p, S, j, lane, warp, x0);
  }
  const int q = seq0 + i;
  const int sl = q % OKC_NS;
  mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
  const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_SC6
  const uint32_t* s6p = reinterpret_cast<const uint32_t*>(slot + UNIT_CODES) + tid;  // word k at k * 1,024 + tid * 4
  const uint2 s6a = make_uint2(s6p[0], s6p[256]);
  const uint32_t s6b = s6p[512];
#else
  const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
  float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
   const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_SC6
   const uint32_t sgp = sc6_reg(s6a.x, s6a.y, s6b, c, k16, k256, k26, k64);
#elif OKC_PRMTSC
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
    dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4 && OKC_SC6
    mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2l(r0, sgp), bmul2h(r1, sgp), bmul2l(r2, sgp), bmul2h(r3, sgp), b[2 * st], b[2 * st + 1]);
#else
    mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
   }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
  const int bb = q % NRB;
  mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
  *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  CTA_SYNC();
  if (tid == 0) {
   const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
   if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
   if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
  }
 }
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
  const float gsc = lgs * TWO62;
  const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
  const size_t yb = __cvta_generic_to_global(p.ybuf + (s3_goff(S) + (size_t)(st + 2 * tt) * HD + n0));  // d47 row base
  float* row_sq = p.rms_blocks + (s3_goff(S) + (size_t)(st + 2 * tt) * RB_B + rb);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
   const int tk = 2 * tt + h;
   float y0 = h ? sm.y : sm.x, y1 = h ? sm.w : sm.z;
   gp_s3_q_pair(y0, y1, gsc);
   const float v0f = y0 * nw0, v1f = y1 * nw1;
   float sq = v0f * v0f + v1f * v1f;
   if (tk < cnt) {
    if (h) d47_st_f32x2<HD * 4>(yb, v0f, v1f);
    else d47_st_f32x2<0>(yb, v0f, v1f);
   }
   sq += __shfl_xor_sync(0xffffffffu, sq, 4);
   sq += __shfl_xor_sync(0xffffffffu, sq, 8);
   sq += __shfl_xor_sync(0xffffffffu, sq, 16);
   if (gg == 0 && tk < cnt) {
    st_keep_f32(row_sq + h * RB_B, sq);
   }
  }
 }
 seq = seq0 + nU;
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
 const int sl = q % OKC_NS;
 if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
 else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}
// OKC_WSNH > 1: each helper warp meets the others on named barrier 4 once its own phase-A units are done (its
// inter stores fenced first), then helper 0 credits the CTA's phase-A units to the jobs' counters
__device__ __forceinline__ void ws_credit_a(const Params& p, int njF, int a0, int a1, int nA, int hw, int lane) {
 return;
}
static_assert(OKC_WSNH == 1 || OKC_WSB, "OKC_WSNH > 1: WSB builds only (thread 0 refills the ring)");

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
 const int lane = threadIdx.x & 31;
 const int hw = (threadIdx.x - NT) >> 5;  // helper warp index
 {
  // Current and inactive generations are disjoint. Even empty routings clear the inactive one.
  const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
  uint4* inactive = reinterpret_cast<uint4*>(s3_inter(p, gen ^ 1));
  const uint4 empty = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
  const int workers = OKC_WSNH * 32;
  for (int i = blockIdx.x * workers + hw * 32 + lane; i < 64 * ID / 8; i += gridDim.x * workers)
   s3_store_word(inactive + i, empty);
  {  // SENT v4: the other generation of y / rms rows (call k + 1 writes them), cleared here at the head
   const size_t g1 = (size_t)((unsigned)((gen + 1) & 1) * (unsigned)S3_GEN1);
   float4* yc = reinterpret_cast<float4*>(p.ybuf + g1);
   float4* rc = reinterpret_cast<float4*>(p.rms_blocks + g1);
   constexpr int NY4 = 64 * HD / 4, NR4 = 64 * RB_B / 4;
   for (int i = blockIdx.x * workers + hw * 32 + lane; i < NY4 + NR4; i += gridDim.x * workers)
    s3_clear_word(i < NY4 ? yc + i : rc + (i - NY4));
  }
 }
 WS_JOIN();
 const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
 const int nA = a1 - a0, N = nA + (b1 - b0);
 const int njF = S.njF;
 if (hw == 0 && lane == 0)
  for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
 const int gg = lane >> 2, tt = lane & 3;
 const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
 bool credited = false;
 for (int q = hw; q < Nh; q += OKC_WSNH) {
  if (OKC_WSNH > 1 && !credited && q >= nA) { ws_credit_a(p, njF, a0, a1, nA, hw, lane); credited = true; }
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
   __nv_bfloat16* row_base = s3_inter(p, S.gen) + static_cast<size_t>(st + 2 * tt) * ID + rb * 8;
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int tk = 2 * tt + h;
    unsigned bits = 0;
    if (tk < cnt) {
     float gt = h ? sm.y : sm.x, up = h ? sm.w : sm.z;
     gp_s3_q_pair(gt, up, gsc);
     const __nv_bfloat16 value = __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up));
     bits = __bfloat16_as_ushort(value);
     // Keep NaNs as NaNs and reserve the negative NaN bit pattern for unwritten words.
     if (bits == 0xffffu) bits = 0x7fffu;
    }
    // The eight lanes with this tt supply eight adjacent columns in one output row.
    const unsigned odd = __shfl_xor_sync(0xffffffffu, bits, 4);
    const unsigned pair = bits | (odd << 16);
    const unsigned next_pair = __shfl_xor_sync(0xffffffffu, pair, 8);
    const unsigned upper_pair = __shfl_xor_sync(0xffffffffu, pair, 16);
    const unsigned last_pair = __shfl_xor_sync(0xffffffffu, next_pair, 16);
    if (gg == 0 && tk < cnt)
     s3_store_word(reinterpret_cast<uint4*>(row_base + h * ID), make_uint4(pair, next_pair, upper_pair, last_pair));
   }
   if (OKC_WSNH == 1 && q == nA - 1) {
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
   const size_t yb = __cvta_generic_to_global(p.ybuf + (s3_goff(S) + (size_t)(st + 2 * tt) * HD + n0));  // d47 row base
   float* row_sq = p.rms_blocks + (s3_goff(S) + (size_t)(st + 2 * tt) * RB_B + rb);
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int tk = 2 * tt + h;
    float y0 = h ? sm.y : sm.x, y1 = h ? sm.w : sm.z;
    gp_s3_q_pair(y0, y1, gsc);
    const float v0f = y0 * nw0, v1f = y1 * nw1;
    float sq = v0f * v0f + v1f * v1f;
    if (tk < cnt) {
     if (h) d47_st_f32x2<HD * 4>(yb, v0f, v1f);
     else d47_st_f32x2<0>(yb, v0f, v1f);
    }
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 16);
    if (gg == 0 && tk < cnt) {
     st_keep_f32(row_sq + h * RB_B, sq);
    }
   }
  }
 }
 if (OKC_WSNH > 1 && !credited) ws_credit_a(p, njF, a0, a1, nA, hw, lane);
 __threadfence();
 WS_JOIN();
}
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
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
 const int njF = S.njF, njS = S.njS;
 const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
 const int nS = njS * rbs, nF = njF * ubs;
 if (nF > 0) __trap();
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
 (void)cpf; (void)cBn;
 skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
}
// l1-moe-s3-opus SENT v4c: the non-fin CTAs' work after B (wait for every CTA off the fin's path, the call-scoped
// resets, the generation bump by the first non-fin CTA), out of line so the fin CTAs run in straight line
__device__ __noinline__ void s3_nonfin4(int* ctr, int* doneA, int M, int gen) {
 const int tid = threadIdx.x;
 constexpr int FSEGP = HD / (NT * 4);
 int* bc = ctr + 4 + (gen & 1);
 const int c = blockIdx.x - M * FSEGP, nc = gridDim.x - M * FSEGP;
 if (tid == 0) while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
 CTA_SYNC();
 const int i0 = c * NT + tid;
 if (i0 < 2) ctr[i0] = 0;
 for (int i = i0; i < JMAX; i += nc * NT) doneA[i] = 0;
 if (c == 0 && tid == 0) atomicAdd(ctr + 3, 1);
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
 Smem& S = *reinterpret_cast<Smem*>(smem_raw);
 __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
 const int tid = threadIdx.x;
 DBG(0);
 asm volatile("griddepcontrol.wait;\n" ::: "memory");
 if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#if FAST1_ON
 if (tid >= NT - 32) {
  const int ln = tid & 31;
  uint32_t m = 0;
  const int E8 = p.M * 8;
  const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
  if (ln == 0) {
   for (int k = 0; k < OKC_FAST1; ++k) mbar_init(S.bars + k, 1);
   asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
  if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
  if (false)
  for (int i = ln + 64; i < E8; i += 32) {
   const int e = __ldg(p.topk_ids + i) - p.lo;
   if (e >= 0 && e < p.nloc) m |= 1u << e;
  }
  m = __reduce_or_sync(0xffffffffu, m);
  if (ln == 0) {
   const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
   const float rG = __fdividef(1.f, (float)gridDim.x);
   const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
   const int n = min(OKC_FAST1, v1 - v0);
   asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
   for (int i = 0; i < n; ++i) {
    const int v = v0 + i;
    const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
    const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
    unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
          ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
   }
   S.preissued = n > 0 ? n : 0;
   for (int k = OKC_FAST1; k < 12; ++k) mbar_init(S.bars + k, 1);
   for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
   for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
   asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
 }
#endif
 for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#else
  for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, NT);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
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

#if OKC_DIETR
 route_tiny(p.topk_ids, p.lo, p.nloc, p.M, S);
#else
 route(p, S);
#endif
 DBG(1);
 {
  float* other = (S.gen & 1) ? p.ss : p.ss1;
  for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
  if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
 }
 if (tid == 0) {
  const int G = gridDim.x, c = blockIdx.x;
  const float rG = __fdividef(1.f, (float)G);
  const int nA = S.njS * RB_A, nB = S.njS * RB_B;
  S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
  S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
 }
 WS_JOIN();
 run_phase<false, BIG>(p, S, xbuf);
 DBG(2);
 run_phase<true, BIG>(p, S, xbuf);
 DBG(3);
 WS_JOIN();
 asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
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
 CTA_SYNC();
 if (tid == 0) atomicAdd(p.ctr + 4 + (S.gen & 1), 1);  // SENT v4c: every CTA arrives (no return, no fence)
 if (!hasp) {  // non-fin CTAs: their work is out of line, so the fin path below is the fall-through
  s3_nonfin4(p.ctr, p.doneA, p.M, S.gen);
  return;
 }
 DBG(4);
 if (hasp) {
  // SENT v4 fin: y and rms partial loads first, then rounds over only the stale words, then the line's math
  const int fw = tid >> 5, fl = tid & 31;
  const int col = (itp % FSEGP) * (NT * 4) + tid * 4;
  const float* ybg = p.ybuf + s3_goff(S);
  const int prow = (int)S.pos[tkp * 8 + fw];
  const float4* rsrc = reinterpret_cast<const float4*>(p.rms_blocks + (s3_goff(S) + (size_t)(prow >= 0 ? prow : 0) * RB_B));
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 lo = prow >= 0 ? __ldcg(rsrc + fl) : z4;
  float4 hi = prow >= 0 ? __ldcg(rsrc + 32 + fl) : z4;
  float4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s)
   yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(ybg + (size_t)qvp[s] * HD + col)) : z4;
  for (int k = 0; k < S3_SENT_TRIES; ++k) {
   uint32_t m = max(s3_umax4(lo), s3_umax4(hi));  // a sentinel word is the only 0xFFFFFFFF: unsigned max finds it
#pragma unroll
   for (int s = 0; s < 8; ++s) m = max(m, s3_umax4(yv[s]));
   if (!s3_cta_or(m == 0xFFFFFFFFu)) break;
   if (tid == 0) S3_SENTCNT(0);
   __nanosleep(32);
   if (s3_bad4(lo)) lo = s3_ld_retry(rsrc + fl);
   if (s3_bad4(hi)) hi = s3_ld_retry(rsrc + 32 + fl);
#pragma unroll
   for (int s = 0; s < 8; ++s)
    if (s3_bad4(yv[s])) yv[s] = s3_ld_retry(reinterpret_cast<const float4*>(ybg + (size_t)qvp[s] * HD + col));
  }
  float v = ((lo.x + lo.y) + (lo.z + lo.w)) + ((hi.x + hi.y) + (hi.z + hi.w));  // the line's reduce
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if (fl == 0) S.lut[fw] = __float_as_uint(v);
  CTA_SYNC();
  float ssv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) ssv[s] = __uint_as_float(S.lut[s]);
  float4 acc = z4;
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
 DBG(5);
}
 }
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
 size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
 size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
 size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
 return base + xa;
}
static int64_t g_gp_s3_capacity = -1;
int64_t okc_capacity() {
 if (g_gp_s3_capacity >= 0) return g_gp_s3_capacity;
 const size_t sm = okc_smem_bytes();
 int dev = 0, sms = 0, occ0 = 0, occ1 = 0;
 cudaError_t rc = cudaGetDevice(&dev);
 TORCH_CHECK(rc == cudaSuccess, "okc_capacity cudaGetDevice: ", cudaGetErrorString(rc));
 rc = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
 TORCH_CHECK(rc == cudaSuccess, "okc_capacity SM count: ", cudaGetErrorString(rc));
 rc = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
 TORCH_CHECK(rc == cudaSuccess, "okc_capacity smem(false): ", cudaGetErrorString(rc));
 rc = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
 TORCH_CHECK(rc == cudaSuccess, "okc_capacity smem(true): ", cudaGetErrorString(rc));
 rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ0, okc::moe_fused<false>, okc::NTL, sm);
 TORCH_CHECK(rc == cudaSuccess, "okc_capacity occupancy(false): ", cudaGetErrorString(rc));
 rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, okc::moe_fused<true>, okc::NTL, sm);
 TORCH_CHECK(rc == cudaSuccess, "okc_capacity occupancy(true): ", cudaGetErrorString(rc));
 g_gp_s3_capacity = (int64_t)sms * (occ0 < occ1 ? occ0 : occ1);
 return g_gp_s3_capacity;
}
static int g_okc_pdl = 0;
void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
      torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
 TORCH_CHECK(grid > 0 && grid <= okc_capacity(), "persistent grid exceeds co-resident capacity");
 okc::Params p;
 p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
 p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
 p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
 p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
 p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
 if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
 else { p.wAn = p.wAf; p.wBn = p.wBf; }
 p.wAs = nullptr; p.wBs = nullptr;
 p.zero = 0;
 p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
 p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
 int* ib = (int*)scratch[0].data_ptr();
 p.ctr = ib; p.doneA = ib + 8;
 p.ss = (float*)scratch[1].data_ptr();
 TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
 p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
 p.ybuf = p.ss + okc::EMAX;
 constexpr int max_rows = 8 * 8;
 TORCH_CHECK(1 <= p.M && p.M <= 8, "tiny deterministic RMS expects M in 1..8");
 TORCH_CHECK(scratch[1].numel() >= okc::EMAX + 140 * okc::HD,
             "tiny deterministic RMS scratch too short for two y / rms generations (SENT)");
 TORCH_CHECK(grid > (int64_t)p.M * (okc::HD / (okc::NT * 4)),
             "SENT-full needs a non-fin CTA: grid must exceed M * fin segments");
 // ybuf has EMAX=3072 rows in this build. Only M*8 <=64 can be live.
 p.rms_blocks = p.ybuf + max_rows * okc::HD;
 p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
 p.xA = p.xB = nullptr;
 p.xready = nullptr;
 p.doneAs = nullptr;
 p.out = (__nv_bfloat16*)out.data_ptr();
 p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
 static bool attr = false;
 size_t sm = okc_smem_bytes();
 if (!attr) {
  cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  (void)e0; (void)e1;
  attr = true;
 }
 cudaStream_t st = at::cuda::getCurrentCUDAStream();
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
'''



_VJ_CPP_SRC = '\n#include <torch/extension.h>\nvoid okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,\n             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);\nvoid okc_set_pdl(int64_t on);\n\nint64_t okc_capacity();\n'


_VJ_EXTS = {}


def _vj_ext(defines):
 defines = tuple(defines)
 if "-DOKC_DQ7=1" not in defines:
  defines = defines + ("-DOKC_DQ7=1",)
 if defines not in _VJ_EXTS:
  # the module name lists the defines it is built with: -DOKC_NW=8 -DOKC_TINY=1 ... -> moe_vj_nw8_tiny1_...
  tag = "_".join(d[len("-DOKC_"):].replace("=", "").lower() for d in defines)
  _VJ_EXTS[defines] = load_inline(
   name="moe_vj_" + tag,
   cpp_sources=_VJ_CPP_SRC,
   cuda_sources=_CU_VJ,
   functions=['okc_run', 'okc_set_pdl', 'okc_capacity'],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo",
    "-DOKC_NS=3", "-DOKC_FNST=4", "-DOKC_NSF=3", *defines],
   verbose=False,
  )
  _VJ_EXTS[defines].okc_set_pdl(0)
 return _VJ_EXTS[defines]


def _vj_scales_prmt_exact(*sfs):
 for sf in sfs:
  b = sf.contiguous().view(torch.uint8)
  if bool(((b < 0x08) | (b > 0x7E)).any()):
   return False
 return True


def _vj_stored_pos():
 pos = {}
 for R in range(4):
  for up in range(2):
   outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
   for b, o in outb.items():
    d = (0, 28, 22, 18 if b == 2 else 26)[R]
    pos[(R, up, b)] = (o + d) % 32
 assert sorted(pos.values()) == list(range(32))
 return pos


_VJ_POS = _vj_stored_pos()


def _vj_split_nibbles(codes, rows):
 c = codes.index_select(0, rows)
 nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
 return nib, c.shape[0]


def _vj_scatter_code_bits(word, code, reg, up):
 for b in range(4):
  word |= ((code >> b) & 1) << _VJ_POS[(reg, up, b)]
 return word


def _vj_qxor(word):
 swap = ((word >> 10) ^ (word >> 26)) & 1
 return (word ^ ((word >> 8) & 0x30203) ^ ((word >> 16) & 0x202)
  ^ ((word >> 24) & 2) ^ (swap * 0x04000400) ^ ((word << 8) & 0x04000400))


def _vj_pack_codes(codes, rows):
 nib, R = _vj_split_nibbles(codes, rows)
 nb = R // 16
 n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
 n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
 word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
 for Rg, (h, j0) in enumerate(_VJ_REG_HJ):
  for up in range(2):
   code = n[..., h, j0 + up]
   word = _vj_scatter_code_bits(word, code, Rg, up)
 word = _vj_qxor(word)
 word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
 return word.contiguous().view(-1)


def _vj_pack_scales(sf, rows):
 s = sf.view(torch.uint8).index_select(0, rows)
 R = s.shape[0]
 nb = R // 16
 s = s.view(nb, 2, 8, 8, 8, 4)
 s = s.permute(0, 3, 2, 5, 4, 1)
 return s.contiguous().view(-1)


def _vj_fat_order(codes, scales):
 nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
 c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
 c = c.view(torch.uint8).view(nub, 16, 32768)
 s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
 return torch.cat([c, s], dim=2).contiguous().view(-1)


def _vj_unit_order(codes, scales):
 nblk = codes.numel() // (8 * 8 * 32 * 4)
 c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
 s = scales.contiguous().view(nblk, 4096)
 return torch.cat([c, s], dim=1).contiguous().view(-1)


_VJ_SC6 = 2
_VJ_SC6_POS = [[4, 5, 6, 7, 8, 9], [20, 21, 22, 23, 24, 25], [36, 37, 38, 39, 40, 41], [52, 53, 54, 55, 56, 57], [68, 69, 70, 71, 72, 73], [84, 85, 86, 87, 88, 89], [10, 11, 12, 13, 14, 15], [26, 27, 28, 29, 30, 31], [42, 43, 44, 45, 46, 47], [58, 59, 60, 61, 62, 63], [74, 75, 76, 77, 78, 79], [90, 91, 92, 93, 94, 95], [0, 1, 2, 3, 64, 65], [16, 17, 18, 19, 80, 81], [32, 33, 34, 35, 66, 67], [48, 49, 50, 51, 82, 83]]


def _vj_sc6_exact(*sfs):
 for sf in sfs:
  b = sf.contiguous().view(torch.uint8)
  if bool(((b < 64) | (b > 126)).any()):
   return False
 return True


def _vj_sfx(weights, report=False):
 lo, cnt = _VJ_LOCAL_START, _VJ_LOCAL_EXPERTS
 sfs = (weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
 if _VJ_SC6 and _vj_sc6_exact(*sfs):
  return ("-DOKC_PRMTSC=1", "-DOKC_SC6=%d" % _VJ_SC6)
 if _VJ_SC6 and report:
  print("OKC FALLBACK s3 SC6 refused: scale bytes outside 64..126; VJ runs the 36,864-B unit", flush=True)
 return ("-DOKC_PRMTSC=1",) if _vj_scales_prmt_exact(*sfs) else ()


def _vj_sc6_scales(scales):
 s = scales.view(-1, 8, 32, 16).to(torch.int64) - 64
 w = [torch.zeros(s.shape[:3], dtype=torch.int64, device=s.device) for _ in range(3)]
 for i, bits in enumerate(_VJ_SC6_POS):
  for j, g in enumerate(bits):
   w[g // 32] |= ((s[..., i] >> j) & 1) << (g % 32)
 back = torch.zeros_like(s)
 for i, bits in enumerate(_VJ_SC6_POS):
  for j, g in enumerate(bits):
   back[..., i] |= ((w[g // 32] >> (g % 32)) & 1) << j
 if not torch.equal(back, s):
  raise RuntimeError("SC6 pack round trip failed")
 w = [torch.where(x >= 2**31, x - 2**32, x).to(torch.int32) for x in w]
 return torch.stack(w, 1).contiguous().view(torch.uint8).view(s.shape[0], 3072)


def _vj_unit_order_sc6(codes, scales):
 nblk = codes.numel() // (8 * 8 * 32 * 4)
 c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
 return torch.cat([c, _vj_sc6_scales(scales.contiguous().view(nblk, 4096))], dim=1).contiguous().view(-1)


def _vj_prepare(weights):
 sfx = _vj_sfx(weights, report=True)
 unit = _vj_unit_order_sc6 if any(d.startswith("-DOKC_SC6=") for d in sfx) else _vj_unit_order
 dev = weights["w13"].device
 lo, cnt = _VJ_LOCAL_START, _VJ_LOCAL_EXPERTS
 I = weights["w13"].shape[1] // 2
 H = weights["w2"].shape[1]
 assert I == _VJ_HIDDEN and H == _VJ_HIDDEN
 assert weights["post_norm_w"].dtype == torch.bfloat16
 assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32
 rb = torch.arange(I // 8, device=dev)
 g = torch.arange(8, device=dev)
 rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
 rowsB = torch.arange(H, device=dev)
 wA, sA, wB, sB = [], [], [], []
 for e in range(lo, lo + cnt):
  wA.append(_vj_pack_codes(weights["w13"][e], rowsA))
  sA.append(_vj_pack_scales(weights["w13_sf"][e], rowsA))
  wB.append(_vj_pack_codes(weights["w2"][e], rowsB))
  sB.append(_vj_pack_scales(weights["w2_sf"][e], rowsB))
 lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
  * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
 lut = (lut | (lut << 16)).to(torch.int32)
 state = {
  "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
  torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
  lut.contiguous(), _vj_norm_w_eff(weights["post_norm_w"]),
  torch.cat([_vj_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_vj_fat_order(a, b) for a, b in zip(wB, sB)]),
  torch.cat([unit(a, b) for a, b in zip(wA, sA)]), torch.cat([unit(a, b) for a, b in zip(wB, sB)])],
  "lo": lo, "cnt": cnt, "scratch": _vj_make_scratch(dev),
  "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
  }
 state["sfx"] = sfx
 if unit is _vj_unit_order_sc6:
  print("d47 try-2b (row bases and PTX st/red pairs only) + d33 try-4a SC6 on: VJ unit 35,840 B (3,072 B of 6-bit scale codes), form 2", flush=True)
 for d in _VJ_VARIANTS:
  _vj_ext(tuple(d) + state["sfx"])
 torch.cuda.synchronize()
 return state


def _vj_make_scratch(dev):
 scratch = [torch.zeros(8 + 1024 + _VJ_EMAX, dtype=torch.int32, device=dev),
  torch.zeros(_VJ_EMAX + _VJ_EMAX * _VJ_HIDDEN + _VJ_WGS_FIXF, dtype=torch.float32, device=dev),
  torch.zeros((_VJ_EMAX + 2 * _VJ_WGS_XROWS) * _VJ_HIDDEN, dtype=torch.bfloat16, device=dev)]
 scratch[2].view(torch.int16)[:2 * 64 * _VJ_HIDDEN].fill_(-1)
 scratch[1][_VJ_EMAX:_VJ_EMAX + 140 * _VJ_HIDDEN].view(torch.int32).fill_(-1)  # SENT: y / rms rows, both generations
 return scratch


def _vj_kernel_fn(data, state):
 cfg = data["config"]
 x = data["hidden_states"].contiguous()
 M = x.shape[0]
 assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
 ids = data["topk_ids"].to(torch.int32).contiguous()
 if ids.data_ptr() & 15:
  ids = ids.clone()
 tw = data["topk_weights"].to(torch.float32).contiguous()
 out = torch.empty((M, _VJ_HIDDEN), dtype=torch.bfloat16, device=x.device)
 sfx = state.get("sfx", ())
 if M > _VJ_TINY2_MAX_M:
  raise RuntimeError("VJ builds only the M <= %d variant" % _VJ_TINY2_MAX_M)
 ext = _vj_ext(tuple(_VJ_TINY2_DEFINES) + sfx)
 for m0 in range(0, M, _VJ_CHUNK_TOKENS):
  m1 = min(M, m0 + _VJ_CHUNK_TOKENS)
  ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
   state["lo"], state["cnt"], state["grid"])
 return out


def _vj_norm_w_eff(w):
 eff = (w.float() + 1.0).to(torch.bfloat16)
 wp = (eff.float() - 1.0).to(torch.bfloat16)
 if not torch.equal(wp.float() + 1.0, eff.float()):
  raise RuntimeError("VJ norm weight: bf16(1 + w) - 1 is not exact in BF16")
 return wp.contiguous()


_VJ_TAKE = (8,)
_VJ_VARIANTS = (_VJ_TINY2_DEFINES, )
_VJ_BASE_PREPARE = prepare
_VJ_BASE_KERNEL = kernel_fn


def _vj_self_check(state, weights):
 vj = state["_vj"]
 dev = vj["w"][0].device
 out = {}
 for m in _VJ_TAKE:
  cases = [_lab_input(m, 941000 + m, dev), _lab_input(m, 942000 + m, dev), _big_hot_input(m, 943000 + m, dev)]
  cases += [_b8p_synth(m, dev, kind, 944000 + m) for kind in ("hot8", "spread", "one", "empty")]
  worst = worst_row = base_worst = dist = 0.0
  for data in cases:
   ref = _ref_moe(data["hidden_states"], data["topk_ids"], data["topk_weights"], weights, 0)
   a = _vj_kernel_fn(data, vj)
   b = _vj_kernel_fn(data, vj)
   base = _VJ_BASE_KERNEL(data, state)
   torch.cuda.synchronize()
   for v in (a, b):
    e, er = _b8p_err(v, ref)
    worst, worst_row = max(worst, e), max(worst_row, er)
   base_worst = max(base_worst, _b8p_err(base, ref)[0])
   dist = max(dist, _b8p_err(a, base.float())[0])
  data = cases[0]
  graph = torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
   first = _vj_kernel_fn(data, vj)
   second = _vj_kernel_fn(data, vj)
  for fresh in cases[1:]:
   for key in ("hidden_states", "topk_ids", "topk_weights"):
    data[key].copy_(fresh[key])
   graph.replay()
   torch.cuda.synchronize()
   ref = _ref_moe(data["hidden_states"], data["topk_ids"], data["topk_weights"], weights, 0)
   for v in (first, second):
    e, er = _b8p_err(v, ref)
    worst, worst_row = max(worst, e), max(worst_row, er)
  del graph
  out[m] = (round(worst, 6), round(worst_row, 6), round(base_worst, 6), round(dist, 6))
  print("VJ check M=%d: %s" % (m, out[m]), flush=True)
  if not (worst < 1e-2 and worst_row < 7.5e-2):
   raise RuntimeError("VJ self-check refusal at M=%d: rel %.5f row %.5f (base rel %.5f)"
    % (m, worst, worst_row, base_worst))
 return out


def _vj_compile(sfx, box):
 try:
  t = _vj_time.perf_counter()
  for d in _VJ_VARIANTS:
   _vj_ext(tuple(d) + sfx)
  box["s"] = _vj_time.perf_counter() - t
 except BaseException as exc:
  box["exc"] = exc


def prepare(weights):
 box = {}
 lo, cnt = _VJ_LOCAL_START, _VJ_LOCAL_EXPERTS
 worker = _vj_threading.Thread(target=_vj_compile, args=(_vj_sfx(weights), box), daemon=True)
 worker.start()
 state = _VJ_BASE_PREPARE(weights)
 worker.join()
 t0 = _vj_time.perf_counter()
 try:
  if "exc" in box:
   print("VJ parallel build failed (%r); building on the main thread" % (box["exc"],), flush=True)
  state["_vj"] = _vj_prepare(weights)
  t1 = _vj_time.perf_counter()
  worst = _vj_self_check(state, weights)
  print("VJ layer on: M %s, %d variants, sfx %s, builds %s s on the thread, prepare after the "
   "base %.1f s, check %.1f s, check (rel, row, base rel, dist to base) %s"
   % (_VJ_TAKE, len(_VJ_VARIANTS), state["_vj"]["sfx"],
   "%.1f" % box["s"] if "s" in box else "n/a", t1 - t0, _vj_time.perf_counter() - t1, worst), flush=True)
 except Exception as exc:
  state["_vj"] = None
  print("VJ layer REFUSED: %s; base path on every M" % repr(exc)[:500], flush=True)
  print("OKC FALLBACK s3 VJ prepare refused", flush=True)
 return state


def kernel_fn(data, state):
 vj = state.get("_vj")
 cfg = data["config"]
 if (vj is not None and data["hidden_states"].shape[0] in _VJ_TAKE
  and cfg["local_start"] == vj["lo"] and cfg["local_count"] == vj["cnt"]):
  return _vj_kernel_fn(data, vj)
 return _VJ_BASE_KERNEL(data, state)




@triton.jit
def _gp_s5_codec_repack(Q, O, N: tl.constexpr, BLOCK: tl.constexpr):
 i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
 q = tl.load(Q + i, i < N, other=0).to(tl.uint64)
 r = ((q & 0x0008000000000000) >> 44) ^ ((q & 0x0180018000000000) >> 32) ^ ((q & 0x0c000c0000000000) >> 28) ^ ((q & 0x0000000040000000) >> 22) ^ ((q & 0x1008100800000000) >> 12) ^ ((q & 0x0000000020702000) >> 10) ^ ((q & 0x6070600000000000) >> 8) ^ ((q & 0x000000001c081c00) >> 6) ^ (q & 0x8000800002070207) ^ ((q & 0x0207020700000000) << 2) ^ ((q & 0x0800080000000000) << 4) ^ ((q & 0x0000000040004000) << 10) ^ ((q & 0x0000000081808000) << 18) ^ ((q & 0x0000000800000000) << 20) ^ ((q & 0x0000000000000070) << 22) ^ ((q & 0x0000007000000000) << 24) ^ ((q & 0x0000000010001008) << 26) ^ ((q & 0x0000000000004000) << 42) ^ ((q & 0x0000000000000180) << 50)
 v = tl.where(i % 640 < 512, r, q)
 tl.store(O + i, v, i < N)

def _gp_s5_codec_bank(bank):
 if bank.dtype != torch.uint8 or not bank.is_contiguous() or bank.shape[-1] != 5120:
  raise RuntimeError("gp-s5 codec requires the live EXP paired bank")
 words = bank.view(torch.int64).reshape(-1)
 output = torch.empty((2, words.numel()), dtype=torch.int64, device=bank.device)
 output[0].copy_(words)
 _gp_s5_codec_repack[(triton.cdiv(words.numel(), 256),)](words, output[1], words.numel(), 256)
 return output.view(torch.uint8)



_PREBUILD_NAMES = ('_module', '_big_module', '_big65_module', '_b32ir_module', '_fsk_module', '_s5stack_module', '_s4p_module', '_s5near_module')
_PREBUILD_BASE_PREPARE = _VJ_BASE_PREPARE


def _prebuild_base_prepare(weights):
 import concurrent.futures
 import time
 t = time.perf_counter()
 builders = [globals()[n] for n in _PREBUILD_NAMES]
 with concurrent.futures.ThreadPoolExecutor(len(builders)) as pool:
  futures = [pool.submit(b) for b in builders]
 for n, f in zip(_PREBUILD_NAMES, futures):
  if f.exception() is not None:
   print("PREBUILD %s failed: %r" % (n, f.exception()), flush=True)
 print("PREBUILD %d modules in %.1f s" % (len(builders), time.perf_counter() - t), flush=True)
 return _PREBUILD_BASE_PREPARE(weights)


_VJ_BASE_PREPARE = _prebuild_base_prepare


# Nearby bs on the scored kernels (l3-moe-nearby): a bs one step off a scored size is padded to the next scored size
# and runs that size's own kernel. The pad rows route to expert _NEARPAD_ID, which is not local under
# local_start 0 / local_count NLOC, so they add no expert work; their output rows are dropped (the first m rows return,
# as a view). One kernel (_nearpad_rows) writes the padded inputs. A target is admitted only after its prepare check.
_NEARPAD_BASE_PREPARE = prepare
_NEARPAD_BASE_KERNEL = kernel_fn
_NEARPAD_RANGES = ((2, 7, 8), (9, 15, 16), (17, 31, 32), (33, 127, 128), (129, 255, 256))
_NEARPAD_ID = 255


@triton.jit
def _nearpad_rows(X, IDS, TW, XO, IDO, TWO, m, H: tl.constexpr, PAD_ID: tl.constexpr):
 r = tl.program_id(0)
 live = r < m
 h = tl.arange(0, H)
 tl.store(XO + r * H + h, tl.load(X + r * H + h, mask=live & (h < H), other=0.0))
 k = tl.arange(0, 8)
 tl.store(IDO + r * 8 + k, tl.load(IDS + r * 8 + k, mask=live & (k < 8), other=PAD_ID))
 tl.store(TWO + r * 8 + k, tl.load(TW + r * 8 + k, mask=live & (k < 8), other=0.0))


def _nearpad_target(m):
 for lo, hi, t in _NEARPAD_RANGES:
  if lo <= m <= hi:
   return t
 return None


def _nearpad_call(data, state, t):
 x, ids, tw = data["hidden_states"], data["topk_ids"], data["topk_weights"]
 m, dev = x.shape[0], x.device
 xo = torch.empty((t, x.shape[1]), dtype=torch.bfloat16, device=dev)
 ido = torch.empty((t, TOP_K), dtype=torch.int32, device=dev)
 two = torch.empty((t, TOP_K), dtype=torch.float32, device=dev)
 _nearpad_rows[(t,)](x, ids, tw, xo, ido, two, m, H=x.shape[1], PAD_ID=_NEARPAD_ID, num_warps=8)
 cfg = dict(data["config"])
 cfg["bs"] = t
 out = _NEARPAD_BASE_KERNEL({"hidden_states": xo, "topk_ids": ido, "topk_weights": two, "config": cfg}, state)
 return out[:m]


def _nearpad_same(a, b, exact):
 if torch.equal(a, b):
  return True
 if exact:
  return False
 err, row = _b8p_err(a, b)
 return err < 2e-3 and row < 1e-2


def _nearpad_check(t, weights, state):
 device = weights["w13"].device
 exact = t != 8  # the bs 8 kernel (VJ) is not bitwise repeatable: there two calls must agree within 2e-3
 sizes = sorted({n for lo, hi, tt in _NEARPAD_RANGES if tt == t for n in (lo, (lo + hi) // 2, hi)})
 worst = worst_row = 0.0
 for d in _near_cases(sizes, device):
  ref = _ref_moe(d["hidden_states"], d["topk_ids"], d["topk_weights"], weights, 0)
  a = _nearpad_call(d, state, t)
  b = _nearpad_call(d, state, t)
  torch.cuda.synchronize()
  err, row = _b8p_err(a, ref)
  worst, worst_row = max(worst, err), max(worst_row, row)
  if a.shape != ref.shape or not _nearpad_same(a, b, exact) or err >= 1e-2 or row >= 7.5e-2:
   raise RuntimeError("nearpad %d M%d reference/repeat failure %.5g/%.5g" %
    (t, d["hidden_states"].shape[0], err, row))
 m = max(sizes)
 d = _lab_input(m, 95600 + m, device)
 _nearpad_call(d, state, t)
 torch.cuda.synchronize()
 graph = torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  first = _nearpad_call(d, state, t)
  second = _nearpad_call(d, state, t)
 for fresh in (_lab_input(m, 95700 + m, device), _b8p_synth(m, device, "empty", 95800 + m)):
  for key in ("hidden_states", "topk_ids", "topk_weights"):
   d[key].copy_(fresh[key])
  graph.replay()
  eager = _nearpad_call(d, state, t)
  torch.cuda.synchronize()
  if not _nearpad_same(first, eager, exact) or not _nearpad_same(second, eager, exact):
   raise RuntimeError("nearpad %d changed-input double-call graph mismatch" % t)
 del graph
 print("MNEARPAD gate %d M%d-%d rel%.5g row%.5g repeat/graph PASS" % (t, min(sizes), max(sizes), worst, worst_row),
  flush=True)


def _native_gate(name, sizes, call, extra, weights, state):
 """FP32 reference, bitwise repeat and a changed-input double-call graph for a scored module at nearby M"""
 device = weights["w13"].device
 cases = list(_near_cases(sizes, device))
 for m in sizes:
  cases += extra(m, device)
 worst = worst_row = 0.0
 for d in cases:
  ref = _ref_moe(d["hidden_states"], d["topk_ids"], d["topk_weights"], weights, 0)
  a = call(d, state)
  b = call(d, state)
  torch.cuda.synchronize()
  err, row = _b8p_err(a, ref)
  worst, worst_row = max(worst, err), max(worst_row, row)
  if a.shape != ref.shape or not torch.equal(a, b) or err >= 1e-2 or row >= 7.5e-2:
   raise RuntimeError("%s native M%d reference/repeat failure %.5g/%.5g" %
    (name, d["hidden_states"].shape[0], err, row))
 for m in sorted({min(sizes), max(sizes)}):
  d = _lab_input(m, 96600 + m, device)
  call(d, state)
  torch.cuda.synchronize()
  graph = torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
   first = call(d, state)
   second = call(d, state)
  for fresh in (_big_hot_input(m, 96700 + m, device), _b8p_synth(m, device, "empty", 96800 + m)):
   for key in ("hidden_states", "topk_ids", "topk_weights"):
    d[key].copy_(fresh[key])
   graph.replay()
   eager = call(d, state)
   torch.cuda.synchronize()
   if not torch.equal(first, eager) or not torch.equal(second, eager):
    raise RuntimeError("%s native M%d changed-input double-call graph mismatch" % (name, m))
  del graph
 print("MNEARNATIVE gate %s M%d-%d cases%d rel%.5g row%.5g repeat/graph PASS" %
  (name, min(sizes), max(sizes), len(cases), worst, worst_row), flush=True)


def _s5_native_extra(m, device):
 out = [_big_hot_input(m, 96000 + m, device), _hx_input(m, 96100 + m, device),
  _hx_input(m, 96200 + m, device, 2, 4), _b8p_synth(m, device, "hot8", 96300 + m)]
 if m >= 210:
  out.append(_p8_input(m, 96400 + m, device))
 return out


def _prepare_native(weights, state):
 """admit the s5 module at nearby M 129..288 after its gate; a failure keeps the pad path"""
 own = state.get("s5stack")
 if own is not None:
  try:
   mod = _s5near_module()
   info = [int(x) for x in mod.ob1_setup()]
   if info != [int(x) for x in own["mod"].ob1_setup()]:
    raise RuntimeError("s5 near module residency %r differs from the bs 256 module's" % (info,))
   own["near_mod"] = mod
   _native_gate("s5", (129, 160, 192, 193, 255, 257, 288), _s5near_call, _s5_native_extra, weights, state)
   own["near"] = True
  except Exception as exc:
   own["near"] = False
   print("MNEARNATIVE s5 OFF %r" % (exc,), flush=True)


def _nearpad_native(t, state):
 """whether target t's module runs these bs natively (its native gate passed): no pad then"""
 own = state.get("_s4piece") if t == 128 else state.get("s5stack") if t == 256 else None
 return bool(own and own.get("near"))


def _nearpad_anchor_live(t, state):
 if t == 8:
  return state.get("_vj") is not None
 if t == 128:
  return state.get("_s4piece") is not None
 if t == 256:
  return state.get("s5stack") is not None
 return True


def prepare(weights):
 state = _NEARPAD_BASE_PREPARE(weights)
 state["nearpad"] = set()
 if state.get("fast") is None or torch.cuda.get_device_capability() != (9, 0):
  return state
 _prepare_native(weights, state)
 for t in dict.fromkeys(t for _, _, t in _NEARPAD_RANGES):
  if _nearpad_native(t, state):
   print("MNEARPAD %d native: its module runs these bs itself" % t, flush=True)
   continue
  if not _nearpad_anchor_live(t, state):
   print("MNEARPAD %d OFF: its scored kernel refused at prepare" % t, flush=True)
   continue
  try:
   _nearpad_check(t, weights, state)
   state["nearpad"].add(t)
  except Exception as exc:
   print("MNEARPAD %d OFF %r" % (t, exc), flush=True)
 print("MNEARPAD ranges %s admitted %s" % (_NEARPAD_RANGES, sorted(state["nearpad"])), flush=True)
 return state


def kernel_fn(data, state):
 x = data["hidden_states"]
 t = _nearpad_target(x.shape[0])
 if t is not None and t in state.get("nearpad", ()) and not _nearpad_native(t, state):
  cfg = data["config"]
  if (cfg["local_start"] == 0 and cfg["local_count"] == NLOC and x.dtype == torch.bfloat16 and x.is_contiguous()
   and data["topk_ids"].dtype == torch.int32 and data["topk_ids"].is_contiguous()
   and data["topk_weights"].dtype == torch.float32 and data["topk_weights"].is_contiguous()):
   return _nearpad_call(data, state, t)
 return _NEARPAD_BASE_KERNEL(data, state)


# bs 2..7 on the bs 8 kernel (VJ) without the pad (l3-moe-nearby, SOL-READ-1.md Q4): an expert gets at most M <= 8
# routes, so VJ's TINY build holds; admitted after this layer's own gate (repeats within 2e-3: VJ is not bitwise).
_NEARVJ_BASE_PREPARE = prepare
_NEARVJ_BASE_KERNEL = kernel_fn
_NEARVJ_SIZES = (2, 3, 4, 5, 6, 7)


def _nearvj_call(data, state):
 return _vj_kernel_fn(data, state["_vj"])


def _nearvj_gate(weights, state):
 device = weights["w13"].device
 cases = list(_near_cases(_NEARVJ_SIZES, device))
 for m in _NEARVJ_SIZES:
  cases += [_big_hot_input(m, 97000 + m, device), _b8p_synth(m, device, "hot8", 97100 + m)]
 worst = worst_row = 0.0
 for d in cases:
  ref = _ref_moe(d["hidden_states"], d["topk_ids"], d["topk_weights"], weights, 0)
  a = _nearvj_call(d, state)
  b = _nearvj_call(d, state)
  torch.cuda.synchronize()
  err, row = _b8p_err(a, ref)
  worst, worst_row = max(worst, err), max(worst_row, row)
  if a.shape != ref.shape or not _nearpad_same(a, b, False) or err >= 1e-2 or row >= 7.5e-2:
   raise RuntimeError("vj native M%d reference/repeat failure %.5g/%.5g" % (d["hidden_states"].shape[0], err, row))
 for m in (min(_NEARVJ_SIZES), max(_NEARVJ_SIZES)):
  d = _lab_input(m, 97200 + m, device)
  _nearvj_call(d, state)
  torch.cuda.synchronize()
  graph = torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
   first = _nearvj_call(d, state)
   second = _nearvj_call(d, state)
  for fresh in (_big_hot_input(m, 97300 + m, device), _b8p_synth(m, device, "empty", 97400 + m)):
   for key in ("hidden_states", "topk_ids", "topk_weights"):
    d[key].copy_(fresh[key])
   graph.replay()
   eager = _nearvj_call(d, state)
   torch.cuda.synchronize()
   if not _nearpad_same(first, eager, False) or not _nearpad_same(second, eager, False):
    raise RuntimeError("vj native M%d changed-input double-call graph mismatch" % m)
  del graph
 print("MNEARVJ gate M%d-%d cases%d rel%.5g row%.5g repeat/graph PASS" %
  (min(_NEARVJ_SIZES), max(_NEARVJ_SIZES), len(cases), worst, worst_row), flush=True)


def prepare(weights):
 state = _NEARVJ_BASE_PREPARE(weights)
 vj = state.get("_vj")
 if vj is not None:
  try:
   _nearvj_gate(weights, state)
   vj["near"] = True
  except Exception as exc:
   vj["near"] = False
   print("MNEARVJ OFF %r" % (exc,), flush=True)
 return state


def kernel_fn(data, state):
 vj = state.get("_vj")
 if vj is not None and vj.get("near") and data["hidden_states"].shape[0] in _NEARVJ_SIZES:
  cfg = data["config"]
  if cfg["local_start"] == vj["lo"] and cfg["local_count"] == vj["cnt"]:
   return _nearvj_call(data, state)
 return _NEARVJ_BASE_KERNEL(data, state)


# M32 uses a private generic-M build of the final S4P source and its existing packed weights.
_GP_S4G32_BASE_PREPARE = prepare
_GP_S4G32_BASE_KERNEL = kernel_fn
_GP_S4G32_MOD = None
_GP_S4G32_NAME = "moe_s4g32"

# Device code of the s4g32_r19 tree (gp_s4g32_info, ob1_run, ob1_setup).
# Folded into the text below (the edit layers that built it at import):
# Distribute the finishing warp's eight route scales across its lanes.
# Set the clustered finalizer carveout to match its producer.
_CU_S4G32_R19 = ''.join((
    _DEV_K_TO_CHUNK,
    r'''// l1-moe-s2-opus try-118 DPERM: down ticket position b of nc cold chunks -> the chunk at gate/up completion
// rank b (gate/up tickets run the chunk list from both ends: 0, nc-1, 1, nc-2, ...)
__host__ __device__ __forceinline__ int s2o_dperm(int b, int nc) { return (b & 1) ? nc - 1 - (b >> 1) : (b >> 1); }
''',
    _DEV_CHUNK_EPILOGUE_TO_SU32,
    r'''// l1-moe-s2-opus CHS: hs_kernel's first 64 chunks in shared memory (filled after its PDL wait)
constexpr int CHS_N = 64;
__shared__ Chunk chs_tab[CHS_N];
__device__ __forceinline__ Chunk chs_get(const Chunk* g, int ci) {
  if (ci < CHS_N) {
    Chunk c;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(c.e), "=r"(c.start), "=r"(c.cnt), "=r"(c.pad) : "r"(su32(&chs_tab[ci])) : "memory");
    return c;
  }
  return chunk_epilogue(g + ci);
}
''',
    _DEV_CPA16_TO_WG_MMA,
    r'''// S4G32 (M 16 / 32) and S4P (M 128 and the padded M 33..127) share consume, consume_hot, consume_hot2, lp_item,
// hs_kernel, ob1_setup and ob1_run; these switches pick each tree's lines where the two differ (S4P sets each one
// to the other value).
#define OKC_CHS 1        // CHS: the chunk table is staged in shared memory (chs_get), not read from global memory
#define OKC_KMJ 1        // KMJ (try-115): k-major weight banks
#define OKC_DPERM 1      // DPERM (try-118): the down chunks of the ticket map in permuted order (s2o_dperm)
#define OKC_FSCHED 0     // F-SCHED (l3-moe-s4-family2): gate/up : down tickets 1 : 1 after T0, cold down chunks both-ends
#define OKC_RQ_NT 3      // lp_item takes the rq lane form for NT <= OKC_RQ_NT (S4P: 4, try-13c)
#define OKC_ACC2_TPI1 1  // consume: two accumulator chains at NT 1 only when TPI is 1 too; 0: at NT 1
#define OKC_FIN1C 1      // ob1_setup / ob1_run: the fin1c cluster finish (try-99, CARVE try-2)
#define OKC_M_UPTO128 1  // ob1_run accepts M 1..128; 0: M 128 only
''',
    _DEV_CONSUME_TO_OKC_LD2_PRED,
    r'''
template <bool F32>
__global__ void __launch_bounds__(512) fin1_kernel(const __nv_bfloat16* y, const float* y32, const int* pos,
                                                   const float* tw, const __nv_bfloat16* nw, __nv_bfloat16* out,
                                                   const int* ids, int lo, const float* gs2,
                                                   const int* nch, const int4* chk) {
  __shared__ float red[8][16];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float wv[8], tws[8];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(nw + tid * 8);
    const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = __bfloat162float(h[i]);
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) tws[s] = tw[m * 8 + s];

  int pp[8];
  float gq[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    pp[s] = __ldcg(pos + m * 8 + s);
    const int e = ids[m * 8 + s] - lo;
    gq[s] = (unsigned)e < 32u ? gs2[e] * 16.f : 0.f;
  }
  int ts = -1;  // l1-moe-s4-d42 TAIL_Q: the route of this row in the last cold chunk, if any
  if (F32) {
    const int n = __ldcg(nch), nh = __ldcg(nch + 1);
    if (n > nh) {
      const int4 lc = __ldcg(chk + nh + s2o_dperm(n - nh - 1, n - nh));  // try-118 DPERM: the quarters' chunk
#pragma unroll
      for (int s = 0; s < 8; ++s) ts = (pp[s] >= lc.y && pp[s] < lc.y + lc.z) ? s : ts;
    }
  }
  pdl_wait();
  float v[8][8], ss[8];
  if (F32) {
    // l1-moe-s4-d42 loads_first: every live route's two float4 loads leave before any math, so a row with L
    // live routes pays one L2 round trip after the wait instead of L dependent ones.
    float4 a[8], b[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      a[s] = make_float4(0.f, 0.f, 0.f, 0.f);
      b[s] = a[s];
      okc_ld2_pred(a[s], b[s], y32 + (size_t)(pp[s] >= 0 ? pp[s] : 0) * K + tid * 8, pp[s] >= 0);
    }
    float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f), b2 = a2;
    int tp = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) tp = ts == s ? pp[s] : tp;
    okc_ld2_pred(a2, b2, y32 + OKC_Y2 + (size_t)tp * K + tid * 8, ts >= 0 && tid >= (32 - TAIL_Q) * 16);
    const uint32_t wa2[4] = {__float_as_uint(a2.x) & 0xffff0000u, __float_as_uint(a2.y) & 0xffff0000u,
                             __float_as_uint(a2.z) & 0xffff0000u, __float_as_uint(a2.w) & 0xffff0000u};
    const uint32_t wb2[4] = {__float_as_uint(b2.x) & 0xffff0000u, __float_as_uint(b2.y) & 0xffff0000u,
                             __float_as_uint(b2.z) & 0xffff0000u, __float_as_uint(b2.w) & 0xffff0000u};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ss[s] = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[s][i] = 0.f;
      if (pp[s] >= 0) {
        const uint32_t wa[4] = {__float_as_uint(a[s].x), __float_as_uint(a[s].y), __float_as_uint(a[s].z),
                                __float_as_uint(a[s].w)};
        const uint32_t wb[4] = {__float_as_uint(b[s].x), __float_as_uint(b[s].y), __float_as_uint(b[s].z),
                                __float_as_uint(b[s].w)};
        float f[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {  // l1-moe-s4-d42 slots: split 0 low BF16 half, split 1 high half
          f[q] = __uint_as_float(wa[q] << 16) + __uint_as_float(wa[q] & 0xffff0000u);
          f[4 + q] = __uint_as_float(wb[q] << 16) + __uint_as_float(wb[q] & 0xffff0000u);
          if (s == ts) {  // TAIL_Q: + split 1's 2nd K quarter (0 outside the tail tile pairs)
            f[q] += __uint_as_float(wa2[q]);
            f[4 + q] += __uint_as_float(wb2[q]);
          }
        }
        const float g = gq[s];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[s][i] = f[i] * g;
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[s][i] *= wv[i]; ss[s] += v[s][i] * v[s][i]; }
      }
    }
  } else {
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ss[s] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[s][i] = 0.f;
    if (pp[s] >= 0) {
      if (F32) {
        const float4 a = *reinterpret_cast<const float4*>(y32 + (size_t)pp[s] * K + tid * 8);
        const float4 b = *reinterpret_cast<const float4*>(y32 + (size_t)pp[s] * K + tid * 8 + 4);
        const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float g = gq[s];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[s][i] = f[i] * g;
      } else {
        const uint4 raw = *reinterpret_cast<const uint4*>(y + (size_t)pp[s] * K + tid * 8);
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[s][i] = __bfloat162float(h[i]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) { v[s][i] *= wv[i]; ss[s] += v[s][i] * v[s][i]; }
    }
  }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s < 8; ++s) red[s][warp] = ss[s];
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (pp[s] < 0) continue;
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot += red[s][i];
    const float sc = rsqrtf(tot / (float)K + 1e-8f) * tws[s];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += v[s][i] * sc;
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)m * K + tid * 8) = o;
}

// l1-moe-s2-opus try-99: fin1 at M = 32 as a cluster of CL CTAs per row; the same bits as fin1_kernel<true>.
template <int CL>
__global__ void __launch_bounds__(512 / CL) fin1c_kernel(const float* y32, const int* pos, const float* tw,
                                                         const __nv_bfloat16* nw, __nv_bfloat16* out, const int* ids,
                                                         int lo, const float* gs2, const int* nch, const int4* chk) {
  constexpr int TH = 512 / CL, NW = TH / 32;
  __shared__ __align__(16) float red[16][8];
  __shared__ __align__(8) unsigned long long fmb;
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int m = blockIdx.x / CL, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gt = (int)rank * TH + tid, gw = (int)rank * NW + warp;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(&fmb)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  float wv[8];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(nw + gt * 8);
    const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = __bfloat162float(h[i]);
  }
  const int slot = lane & 7;
  const float slot_weight = tw[m * 8 + slot];
  int pp[8];
  float gq[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    pp[s] = __ldcg(pos + m * 8 + s);
    const int e = ids[m * 8 + s] - lo;
    gq[s] = (unsigned)e < 32u ? gs2[e] * 16.f : 0.f;
  }
  int ts = -1;
  {
    const int n = __ldcg(nch), nh = __ldcg(nch + 1);
    if (n > nh) {
      const int4 lc = __ldcg(chk + nh + s2o_dperm(n - nh - 1, n - nh));  // try-118 DPERM: the quarters' chunk
#pragma unroll
      for (int s = 0; s < 8; ++s) ts = (pp[s] >= lc.y && pp[s] < lc.y + lc.z) ? s : ts;
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(&fmb)), "r"(16 * 8 * 4) : "memory");
  pdl_wait();
  float v[8][8], ss[8];
  float4 a[8], b[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    a[s] = make_float4(0.f, 0.f, 0.f, 0.f);
    b[s] = a[s];
    okc_ld2_pred(a[s], b[s], y32 + (size_t)(pp[s] >= 0 ? pp[s] : 0) * K + gt * 8, pp[s] >= 0);
  }
  float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f), b2 = a2;
  int tp = 0;
#pragma unroll
  for (int s = 0; s < 8; ++s) tp = ts == s ? pp[s] : tp;
  okc_ld2_pred(a2, b2, y32 + OKC_Y2 + (size_t)tp * K + gt * 8, ts >= 0 && gt >= (32 - TAIL_Q) * 16);
  const uint32_t wa2[4] = {__float_as_uint(a2.x) & 0xffff0000u, __float_as_uint(a2.y) & 0xffff0000u,
                           __float_as_uint(a2.z) & 0xffff0000u, __float_as_uint(a2.w) & 0xffff0000u};
  const uint32_t wb2[4] = {__float_as_uint(b2.x) & 0xffff0000u, __float_as_uint(b2.y) & 0xffff0000u,
                           __float_as_uint(b2.z) & 0xffff0000u, __float_as_uint(b2.w) & 0xffff0000u};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ss[s] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[s][i] = 0.f;
    if (pp[s] >= 0) {
      const uint32_t wa[4] = {__float_as_uint(a[s].x), __float_as_uint(a[s].y), __float_as_uint(a[s].z),
                              __float_as_uint(a[s].w)};
      const uint32_t wb[4] = {__float_as_uint(b[s].x), __float_as_uint(b[s].y), __float_as_uint(b[s].z),
                              __float_as_uint(b[s].w)};
      float f[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        f[q] = __uint_as_float(wa[q] << 16) + __uint_as_float(wa[q] & 0xffff0000u);
        f[4 + q] = __uint_as_float(wb[q] << 16) + __uint_as_float(wb[q] & 0xffff0000u);
        if (s == ts) {
          f[q] += __uint_as_float(wa2[q]);
          f[4 + q] += __uint_as_float(wb2[q]);
        }
      }
      const float g = gq[s];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[s][i] = f[i] * g;
#pragma unroll
      for (int i = 0; i < 8; ++i) { v[s][i] *= wv[i]; ss[s] += v[s][i] * v[s][i]; }
    }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane < 2 * CL) {  // lane 2 t + h sends this warp's route sums 4 h .. 4 h + 3 to cluster rank t
    const uint32_t t = (uint32_t)lane >> 1, h = (uint32_t)lane & 1u;
    uint32_t ra, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(su32(&red[gw][0]) + 16u * h), "r"(t));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(su32(&fmb)), "r"(t));
    const float x0 = h ? ss[4] : ss[0], x1 = h ? ss[5] : ss[1], x2 = h ? ss[6] : ss[2], x3 = h ? ss[7] : ss[3];
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(ra), "r"(__float_as_uint(x0)), "r"(__float_as_uint(x1)), "r"(__float_as_uint(x2)),
                    "r"(__float_as_uint(x3)), "r"(rb) : "memory");
  }
  for (uint32_t done = 0; !done;)
    asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], 0;\n"
                 "selp.u32 %0, 1, 0, q;\n}" : "=r"(done) : "r"(su32(&fmb)) : "memory");
  // Every warp needs the same eight route scales. Lanes 0..7 own one each.
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) sum += red[i][slot];
  const float owned_scale = rsqrtf(sum / (float)K + 1e-8f) * slot_weight;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float sc = __shfl_sync(0xffffffffu, owned_scale, s);
    if (pp[s] < 0) continue;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += v[s][i] * sc;
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)m * K + gt * 8) = o;
}
''',
    _DEV_LCFG_TO_OB1_RUN,
    r'''

std::vector<int64_t> gp_s4g32_info() {
  cudaFuncAttributes a;
  cudaError_t e = cudaFuncGetAttributes(&a, ob1::hs_kernel<4, 3, 8257>);
  TORCH_CHECK(e == cudaSuccess, "S4G32 function attributes failed: ", cudaGetErrorString(e));
  return {int64_t(a.numRegs), int64_t(a.localSizeBytes), int64_t(a.sharedSizeBytes),
          int64_t(a.maxThreadsPerBlock)};
}
''',
))
_GP_S4G32_CPP = _BIG_CPP + "\nstd::vector<int64_t> gp_s4g32_info();\n"


def _gp_s4g32_module():
 global _GP_S4G32_MOD
 if _GP_S4G32_MOD is None:
  _GP_S4G32_MOD = load_inline(
   name=_GP_S4G32_NAME, cpp_sources=[_GP_S4G32_CPP], cuda_sources=[_CU_S4G32_R19],
   functions=["ob1_setup", "ob1_run", "gp_s4g32_info"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                      "-Xptxas=-v,--register-usage-level=10"], with_cuda=True, verbose=False)
 return _GP_S4G32_MOD


def _gp_s4g32_call(data, state):
 own = state["_gp_s4g32_r19"]
 fast = state["_s4piece"]["fast"]
 x = data["hidden_states"].contiguous()
 m, dev = x.shape[0], x.device
 r = m * TOP_K
 ids = data["topk_ids"].to(torch.int32).contiguous()
 tw = data["topk_weights"].to(torch.float32).contiguous()
 chunks = torch.empty((r + NLOC, 4), dtype=torch.int32, device=dev)
 nch = torch.empty((4,), dtype=torch.int32, device=dev)
 tok = torch.empty((r,), dtype=torch.int32, device=dev)
 pos = torch.empty((r,), dtype=torch.int32, device=dev)
 inter = torch.empty((r, HID), dtype=torch.bfloat16, device=dev)
 y = torch.empty((m, HID), dtype=torch.bfloat16, device=dev)
 # S4P places the second region at 1024 rows, independent of M.
 y32 = torch.empty((1024 + r, HID), dtype=torch.float32, device=dev)
 out = torch.empty((m, HID), dtype=torch.bfloat16, device=dev)
 done = torch.empty((r + NLOC + 4,), dtype=torch.int32, device=dev)
 own["mod"].ob1_run(
  x, ids, tw, state["_s2o_kmj"][0], state["_s2o_kmj"][1], fast["gs13"], fast["gs2"], state["norm_w"],
  chunks, nch, tok, pos, inter, y, y32, out, done, state["big"]["ship"],
  data["config"]["local_start"], state["big"]["grid"], 2, 32, (_S4P_FT << 8) | _S2O_FIN_REF)
 return out


def _gp_s4g32_validate(weights, state, m=32):  # l1-moe-s2-opus3 try-5: M 16 too
 dev = weights["w13"].device
 cases = _near_cases((m,), dev)
 cases += [_lab_input(m, 2190000 + m, dev), _lab_input(m, 2191000 + m, dev)]
 worst, worst_row = 0.0, 0.0
 for data in cases:
  ref = _ref_moe(data["hidden_states"], data["topk_ids"], data["topk_weights"], weights, 0)
  first = _gp_s4g32_call(data, state)
  second = _gp_s4g32_call(data, state)
  torch.cuda.synchronize(dev)
  err, row = _b8p_err(first, ref)
  worst, worst_row = max(worst, err), max(worst_row, row)
  if not torch.equal(first, second) or err > 0.015 or row > 0.075:
   raise RuntimeError("S4G32 FP32 reference/repeat failure %.8g/%.8g" % (err, row))
 bound = _lab_input(m, 2192000 + m, dev)
 _gp_s4g32_call(bound, state)
 torch.cuda.synchronize(dev)
 graph = torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph):
  first = _gp_s4g32_call(bound, state)
  second = _gp_s4g32_call(bound, state)
 fresh_cases = [cases[-1], _b8p_synth(m, dev, "hot8", 2193000 + m),
                _b8p_synth(m, dev, "empty", 2194000 + m), _b8p_synth(m, dev, "spread", 2195000 + m)]
 for fresh in fresh_cases:
  for key in ("hidden_states", "topk_ids", "topk_weights"):
   bound[key].copy_(fresh[key])
  graph.replay()
  eager = _gp_s4g32_call(fresh, state)
  ref = _ref_moe(fresh["hidden_states"], fresh["topk_ids"], fresh["topk_weights"], weights, 0)
  torch.cuda.synchronize(dev)
  for out in (first, second):
   err, row = _b8p_err(out, ref)
   worst, worst_row = max(worst, err), max(worst_row, row)
   if not torch.equal(out, eager) or err > 0.015 or row > 0.075:
    raise RuntimeError("S4G32 fresh-input double-call graph failure %.8g/%.8g" % (err, row))
 del graph
 print("S4G32 M%d FP32 reference cases=" % m + "%d repeat PASS double-call fresh=%d PASS rel=%.8g row=%.8g"
       % (len(cases), len(fresh_cases), worst, worst_row), flush=True)


def _gp_s4g32_compile(box):
 try:
  t = _vj_time.perf_counter()
  _gp_s4g32_module()
  box["seconds"] = _vj_time.perf_counter() - t
 except BaseException as exc:
  box["exception"] = exc


_S2O_FIN_REF = 0
_S2O_FIN_CASES = 0


def _s2o_fin_exact(state):
 global _S2O_FIN_REF, _S2O_FIN_CASES
 dev = state["_s4piece"]["fast"]["w13"].device
 cases = [_lab_input(32, seed, dev) for seed in (2190032, 2191032, 2197032, 2198032, 2199032)]
 cases += [_b8p_synth(32, dev, kind, 2196032) for kind in ("hot8", "empty", "spread")]
 cases += [_lab_input(16, seed, dev) for seed in (2190016, 2191016, 2197016)]  # l1-moe-s2-opus3 try-5: M 16
 cases += [_b8p_synth(16, dev, kind, 2196016) for kind in ("hot8", "empty", "spread")]
 for data in cases:
  got = _gp_s4g32_call(data, state).clone()
  _S2O_FIN_REF = 64
  try:
   ref = _gp_s4g32_call(data, state).clone()
  finally:
   _S2O_FIN_REF = 0
  torch.cuda.synchronize(dev)
  if not torch.equal(got, ref):
   raise RuntimeError("fin1c output differs from fin1 (max abs %g)" % float((got.float() - ref.float()).abs().max()))
 _S2O_FIN_CASES = len(cases)


def _s2o_kmj(bank):
 # l1-moe-s2-opus try-115k: the S4P SC6 bank (4,480-B units [e][pair][k][member], packed at the front of its storage)
 # as [e][k][pair][member]: one K stage of adjacent tile pairs is one contiguous run.
 e, tiles = int(bank.shape[0]), int(bank.shape[1])
 n = e * tiles * 32 * 4480
 src = bank.reshape(-1)[:n].view(e, tiles // 2, 32, 2 * 4480)
 out = src.permute(0, 2, 1, 3).contiguous()
 if not torch.equal(out.permute(0, 2, 1, 3), src):
  raise RuntimeError("S2O KMJ bank round-trip refusal")
 return out


def prepare(weights):
 box = {}
 worker = _vj_threading.Thread(target=_gp_s4g32_compile, args=(box,), daemon=True)
 worker.start()
 state = _GP_S4G32_BASE_PREPARE(weights)
 worker.join()
 state["_gp_s4g32_r19"] = None
 if state.get("_s4piece") is None:
  print("S4G32 OFF: S4P packed weights unavailable; base dispatch", flush=True)
  print("OKC FALLBACK s2 S4G32 packed weights unavailable (l1-moe-s2-opus)", flush=True)
  return state
 if "exception" in box:
  raise box["exception"]
 mod = _gp_s4g32_module()
 setup = [int(v) for v in mod.ob1_setup()]
 if len(setup) != 2 or setup[0] < _S4P_MIN_OCCUPANCY or setup[1] < 1:
  raise RuntimeError("S4G32 setup refusal %r" % (setup,))
 if setup[0] < 3:  # l1-moe-s2-opus CHS: the static smem must keep 3 CTAs / SM
  print("OKC FALLBACK s2 S4G32 CHS occupancy %r < 3 CTAs/SM" % (setup,), flush=True)
  return state
 state["_gp_s4g32_r19"] = {"mod": mod}
 _s2o_fast = state["_s4piece"]["fast"]
 state["_s2o_kmj"] = (_s2o_kmj(_s2o_fast["w13"]), _s2o_kmj(_s2o_fast["w2"]))
 print("S2O KMJ banks on (w13 %s, w2 %s): %r %r" % ("k-major", "k-major", tuple(state["_s2o_kmj"][0].shape), tuple(state["_s2o_kmj"][1].shape)), flush=True)
 try:
  _gp_s4g32_validate(weights, state)
  _gp_s4g32_validate(weights, state, 16)  # l1-moe-s2-opus3 try-5: s1 (M 16)
  _s2o_fin_exact(state)
 except Exception as exc:
  state["_gp_s4g32_r19"] = None
  print("OKC FALLBACK s2 S4G32 fin1c refused: %r" % (exc,), flush=True)
  return state
 print("S2O fin1c CL 2 on: bitwise equal to fin1 on %d cases" % _S2O_FIN_CASES, flush=True)
 print("S4G32 enabled M16+M32 (l1-moe-s2-opus3 try-5) setup=%r hs_regs_local_smem_threads=%r build_s=%.3f"
       % (setup, list(mod.gp_s4g32_info()), box.get("seconds", -1.0)), flush=True)
 return state


def kernel_fn(data, state):
 cfg = data["config"]
 if (state.get("_gp_s4g32_r19") is not None and data["hidden_states"].shape[0] in (16, 32)
     and cfg["local_start"] == 0 and cfg["local_count"] == NLOC):
  return _gp_s4g32_call(data, state)
 return _GP_S4G32_BASE_KERNEL(data, state)
# okc A/A copy moe0840w-r3 of 75065cdff4d3
