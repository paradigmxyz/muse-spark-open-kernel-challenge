# okc: problem=muse_moe_w4a16
# checkpoint 21
# intermediate check point
from typing import TypedDict
import os
import threading
import time
import types
import torch
import triton
import triton.language as tl
from sgl_kernel.scalar_type import scalar_types
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin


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
N_EXPERTS = 256
TOP_K = 8
POST_NORM_EPS = 1e-8
MARLIN_IS_EP = True
SMALL_MAX_TOKENS = 8

SELF_ROUTE_MAX_IDS = 2048   
CUSTOM_MAX_TOKENS = 1024  


WIDE_HALVES_SWITCH = 64



FUSE_MAX_TOKENS = 63
SVC_ALL_MAX_TOKENS = 16   
MAX_GROUPS = 32       
MAX_PAIRS = 1024      
K_DIM = 4096          
STEP_BYTES = 576      
SLAB_BYTES = 64 * STEP_BYTES

_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
#include <stdexcept>
#include <sstream>
#include <string>
namespace okc {

enum ScalarCode : int { kByte = 0, kChar = 1, kShort = 2, kInt32 = 3, kInt64 = 4, kHalf = 5, kFloat32 = 6, kDouble = 7, kBFloat16 = 15 };
struct Tensor {
  void* ptr; int64_t numel_; int64_t size_[2]; int scalar_;
  template <class T> T* data_ptr() const { return reinterpret_cast<T*>(ptr); }
  void* data_ptr() const { return ptr; }
  int64_t numel() const { return numel_; }
  int64_t size(int d) const { return size_[d]; }
  int scalar_type() const { return scalar_; }
};
}  
namespace okc {
inline cudaStream_t& current_stream() { static thread_local cudaStream_t s = nullptr; return s; }
inline void append(std::ostringstream&) {}
template <class T, class... R> inline void append(std::ostringstream& os, const T& v, const R&... r) { os << v; append(os, r...); }
}  
void okc_set_stream(cudaStream_t s) { okc::current_stream() = s; }
#define TORCH_CHECK(cond, ...) do { if (!(cond)) { std::ostringstream _okc_os; _okc_os << "okc check failed (" #cond "): "; okc::append(_okc_os, __VA_ARGS__); throw std::runtime_error(_okc_os.str()); } } while (0)
#define OKC_MAX_LOCAL 256
#define OKC_THREADS 256
#define OKC_PER_THREAD 8
#define OKC_MAX_GROUPS 32
#define OKC_MAX_PAIRS 1024
#define OKC_ALIGN_ROUNDS 32                       
#define OKC_ALIGN_SLOTS (OKC_ALIGN_ROUNDS * 8)    
__global__ void __launch_bounds__(OKC_THREADS)
okc_align_kernel(const int* __restrict__ topk_ids, int numel, int local_start,
                 int local_count, int block_size, int* __restrict__ sorted_ids,
                 int sorted_len, int* __restrict__ expert_ids,
                 int* __restrict__ n_padded, int* __restrict__ local_ids,
                 int* __restrict__ grp_expert, int* __restrict__ grp_count,
                 int* __restrict__ grp_pairs, int* __restrict__ n_groups) {
  __shared__ int cnt[OKC_MAX_LOCAL];
  __shared__ int cur[OKC_MAX_LOCAL];
  __shared__ int start[OKC_MAX_LOCAL + 1];
  __shared__ int gidx[OKC_MAX_LOCAL];
  __shared__ int slot[OKC_ALIGN_SLOTS][32];       
  __shared__ int ctot[8][32];                     
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int rounds = (numel + OKC_THREADS - 1) / OKC_THREADS;
  const bool det = (local_count <= 32) && (rounds <= OKC_ALIGN_ROUNDS);
  for (int e = tid; e < local_count; e += OKC_THREADS) { cnt[e] = 0; cur[e] = 0; }
  for (int i = tid; i < sorted_len; i += OKC_THREADS) sorted_ids[i] = numel;
  if (det) {
    const int nslots = rounds * 8;
    for (int i = tid; i < nslots * 32; i += OKC_THREADS) (&slot[0][0])[i] = 0;
    __syncthreads();
    for (int j = 0; j < rounds; ++j) {
      const int i = tid + j * OKC_THREADS;
      int e = -1;
      if (i < numel) {
        e = __ldg(topk_ids + i) - local_start;
        if ((unsigned)e >= (unsigned)local_count) e = -1;
        local_ids[i] = e;
      }
      const unsigned m = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && (m & ((1u << lane) - 1u)) == 0) slot[j * 8 + warp][e] = __popc(m);   
    }
    __syncthreads();
    {
      const int e = tid & 31, c = tid >> 5;
      const int cs = (nslots + 7) / 8;
      const int lo = c * cs, hi = min(nslots, lo + cs);
      int acc = 0;
      for (int k = lo; k < hi; ++k) { const int v = slot[k][e]; slot[k][e] = acc; acc += v; }
      ctot[c][e] = acc;
      __syncthreads();
      int off = 0;
      for (int cc = 0; cc < c; ++cc) off += ctot[cc][e];
      if (off) for (int k = lo; k < hi; ++k) slot[k][e] += off;
      if (c == 7 && e < local_count) cnt[e] = off + acc;
    }
    __syncthreads();
  } else {
    int my_e[OKC_PER_THREAD];
#pragma unroll
    for (int j = 0; j < OKC_PER_THREAD; ++j) {
      int i = tid + j * OKC_THREADS;
      int e = -1;
      if (i < numel) {
        e = __ldg(topk_ids + i) - local_start;
        if ((unsigned)e >= (unsigned)local_count) e = -1;
      }
      my_e[j] = e;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < OKC_PER_THREAD; ++j) {
      int i = tid + j * OKC_THREADS;
      if (i < numel) {
        local_ids[i] = my_e[j];
        if (my_e[j] >= 0) atomicAdd(&cnt[my_e[j]], 1);
      }
    }
    for (int i = tid + OKC_PER_THREAD * OKC_THREADS; i < numel; i += OKC_THREADS) {
      int e = __ldg(topk_ids + i) - local_start;
      bool ok = (unsigned)e < (unsigned)local_count;
      local_ids[i] = ok ? e : -1;
      if (ok) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
  }
  if (tid < 32) {
    if (local_count <= 32) {
      int c = lane < local_count ? cnt[lane] : 0;
      int padded = (c + block_size - 1) / block_size * block_size;
      int incl = padded;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += n;
      }
      if (lane < local_count) start[lane] = incl - padded;
      int total = __shfl_sync(0xffffffffu, incl, 31);
      unsigned bal = __ballot_sync(0xffffffffu, c > 0);
      int g = __popc(bal & ((1u << lane) - 1u));
      if (lane < local_count) {
        gidx[lane] = (c > 0) ? g : -1;
        if (c > 0) { grp_expert[g] = lane; grp_count[g] = c; }
      }
      if (lane == 0) { start[local_count] = total; *n_padded = total; *n_groups = __popc(bal); }
    } else if (lane == 0) {
      int acc = 0, g = 0;
      for (int e = 0; e < local_count; ++e) {
        start[e] = acc;
        acc += (cnt[e] + block_size - 1) / block_size * block_size;
        if (cnt[e] > 0 && g < OKC_MAX_GROUPS) { gidx[e] = g; grp_expert[g] = e; grp_count[g] = cnt[e]; ++g; }
        else gidx[e] = -1;
      }
      start[local_count] = acc;
      *n_padded = acc;
      *n_groups = g;
    }
  }
  __syncthreads();
  if (det) {
    for (int j = 0; j < rounds; ++j) {
      const int i = tid + j * OKC_THREADS;
      int e = -1;
      if (i < numel) {
        e = __ldg(topk_ids + i) - local_start;
        if ((unsigned)e >= (unsigned)local_count) e = -1;
      }
      const unsigned m = __match_any_sync(0xffffffffu, e);
      if (e >= 0) {
        const int r = slot[j * 8 + warp][e] + __popc(m & ((1u << lane) - 1u));
        sorted_ids[start[e] + r] = i;
        const int g = gidx[e];
        if (g >= 0 && r < OKC_MAX_PAIRS) grp_pairs[g * OKC_MAX_PAIRS + r] = i;
      }
    }
  } else {
    for (int i = tid; i < numel; i += OKC_THREADS) {
      int e = __ldg(topk_ids + i) - local_start;
      if ((unsigned)e < (unsigned)local_count) {
        int r = atomicAdd(&cur[e], 1);
        sorted_ids[start[e] + r] = i;
        int g = gidx[e];
        if (g >= 0 && r < OKC_MAX_PAIRS) grp_pairs[g * OKC_MAX_PAIRS + r] = i;
      }
    }
  }
  if (tid < local_count) {
    for (int b = start[tid] / block_size; b < start[tid + 1] / block_size; ++b) expert_ids[b] = tid;
  }
}
void okc_align_impl(okc::Tensor topk_ids, int64_t local_start, int64_t local_count, int64_t block_size,
               okc::Tensor sorted_ids, okc::Tensor expert_ids, okc::Tensor n_padded,
               okc::Tensor local_ids, okc::Tensor grp_expert, okc::Tensor grp_count,
               okc::Tensor grp_pairs, okc::Tensor n_groups) {
  TORCH_CHECK(local_count <= OKC_MAX_LOCAL, "okc_align: too many local experts");
  const int numel = (int)topk_ids.numel();
  auto stream = okc::current_stream();
  okc_align_kernel<<<1, OKC_THREADS, 0, stream>>>(
      topk_ids.data_ptr<int>(), numel, (int)local_start, (int)local_count, (int)block_size,
      sorted_ids.data_ptr<int>(), (int)sorted_ids.numel(), expert_ids.data_ptr<int>(),
      n_padded.data_ptr<int>(), local_ids.data_ptr<int>(), grp_expert.data_ptr<int>(),
      grp_count.data_ptr<int>(), grp_pairs.data_ptr<int>(), n_groups.data_ptr<int>());
}
namespace {
constexpr int kStepBytes = 576;            
constexpr int kStepsPerSlab = 64;          
constexpr int kSlabBytes = kStepsPerSlab * kStepBytes;
constexpr int kKSplit = 4;                 
constexpr int kStepsPerWarp = kStepsPerSlab / kKSplit;
constexpr int kThreads = 256;              
constexpr int kKDim = 4096;
constexpr int kWideN = 32;                 
constexpr int kSmallMaxN = 8;
constexpr int kSvcAllMaxTokens = 16;   
constexpr bool kC18Jit = true;   
__device__ __forceinline__ bool svc_all(int numel) { return numel <= kSvcAllMaxTokens * 8; }   
__device__ __forceinline__ void mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 x = *reinterpret_cast<__nv_bfloat162*>(&a);
  __nv_bfloat162 y = *reinterpret_cast<__nv_bfloat162*>(&b);
  __nv_bfloat162 z = __hmul2(x, y);
  return *reinterpret_cast<uint32_t*>(&z);
}
__device__ __forceinline__ void dequant_word_x18(const uint4& w, int j, uint32_t sg, uint32_t sg8, uint32_t* a) {
  const uint32_t M = 0x81C081C0u;
  uint32_t p0, p1, p2, p3;
  if (j == 0) {                                   
    p0 = w.x & M; p1 = w.y & M; p2 = w.z & M; p3 = w.w & M;
  } else if (j == 1) {                            
    p0 = __funnelshift_r(w.x, w.y, 20) & M; p1 = __funnelshift_r(w.y, w.x, 20) & M;
    p2 = __funnelshift_r(w.z, w.w, 22) & M; p3 = __funnelshift_r(w.w, w.z, 22) & M;
  } else if (j == 2) {                            
    p0 = (w.x << 6) & M; p1 = (w.y << 6) & M; p2 = (w.z << 4) & M; p3 = (w.w << 4) & M;
  } else {                                        
    const uint32_t f23 = __funnelshift_r(w.z, w.w, 18), f32 = __funnelshift_r(w.w, w.z, 18);
    p0 = (f23 ^ (w.x << 2)) & M; p1 = (f23 ^ __byte_perm(w.x, w.w, 0x6143u)) & M;
    p2 = (f32 ^ (w.y << 2)) & M; p3 = (f32 ^ __byte_perm(w.y, w.z, 0x6341u)) & M;
  }
  a[0] = bf16x2_mul(p0, sg);    
  a[1] = bf16x2_mul(p1, sg8);   
  a[2] = bf16x2_mul(p2, sg);    
  a[3] = bf16x2_mul(p3, sg8);   
}
__device__ __forceinline__ uint32_t scale_pair(uint32_t word, uint32_t sel) {
  return __byte_perm(word, 0u, sel | 0x4400u) * 0x00100010u + 0x70007000u;   
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
constexpr int kPrefetchSteps = 4;
struct XStep {
  uint4 x[2];
};
template <bool kCoh = false>
__device__ __forceinline__ void load_x(XStep& xs, const uint16_t* __restrict__ xg, int t) {
  if constexpr (kCoh) {   
    const uint16_t* p = xg + 16 * t;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xs.x[0].x), "=r"(xs.x[0].y), "=r"(xs.x[0].z), "=r"(xs.x[0].w) : "l"(p));
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xs.x[1].x), "=r"(xs.x[1].y), "=r"(xs.x[1].z), "=r"(xs.x[1].w) : "l"(p + 8));
  } else {
    xs.x[0] = __ldg(reinterpret_cast<const uint4*>(xg + 16 * t));
    xs.x[1] = __ldg(reinterpret_cast<const uint4*>(xg + 16 * t + 8));
  }
}
__device__ __forceinline__ unsigned ld_acquire_gpu(const int* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void step_scales(const uint2& s, int t, uint32_t selg, uint32_t& sg, uint32_t& sg8) {
  const uint32_t sw = (t < 2) ? s.x : s.y;
  sg = scale_pair(sw, selg);
  sg8 = scale_pair(sw, selg + 0x0101u);
}
__device__ __forceinline__ void compute_step(const uint4& w, const uint2& s, const XStep& xs, float* acc, int t,
                                             uint32_t selg) {
  const uint32_t xw[8] = {xs.x[0].x, xs.x[0].y, xs.x[0].z, xs.x[0].w, xs.x[1].x, xs.x[1].y, xs.x[1].z, xs.x[1].w};
  uint32_t sg, sg8;
  step_scales(s, t, selg, sg, sg8);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a[4];
    dequant_word_x18(w, j, sg, sg8, a);   
    mma_bf16_16816(acc, a, xw[2 * j], xw[2 * j + 1]);
  }
}
__device__ __forceinline__ void compute_step32(const uint4& w, uint32_t sw, const XStep& xs, float* acc, int t, uint32_t selg) {
  const uint32_t xw[8] = {xs.x[0].x, xs.x[0].y, xs.x[0].z, xs.x[0].w, xs.x[1].x, xs.x[1].y, xs.x[1].z, xs.x[1].w};
  const uint32_t sg = scale_pair(sw, selg);
  const uint32_t sg8 = scale_pair(sw, selg + 0x0101u);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a[4];
    dequant_word_x18(w, j, sg, sg8, a);   
    mma_bf16_16816(acc, a, xw[2 * j], xw[2 * j + 1]);
  }
}
__device__ __forceinline__ void compute_step_b(const uint4& w, uint32_t b, uint32_t b8, const XStep& xs, float* acc) {
  const uint32_t xw[8] = {xs.x[0].x, xs.x[0].y, xs.x[0].z, xs.x[0].w, xs.x[1].x, xs.x[1].y, xs.x[1].z, xs.x[1].w};
  const uint32_t sg = b * 0x00100010u + 0x70007000u;
  const uint32_t sg8 = b8 * 0x00100010u + 0x70007000u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a[4];
    dequant_word_x18(w, j, sg, sg8, a);   
    mma_bf16_16816(acc, a, xw[2 * j], xw[2 * j + 1]);
  }
}
__device__ __forceinline__ void compute_step_u16(const uint4& w, uint32_t s16, const XStep& xs, float* acc) {
  const uint32_t xw[8] = {xs.x[0].x, xs.x[0].y, xs.x[0].z, xs.x[0].w, xs.x[1].x, xs.x[1].y, xs.x[1].z, xs.x[1].w};
  const uint32_t sg = __byte_perm(s16, 0u, 0x4040u) * 16u + 0x70007000u;
  const uint32_t sg8 = __byte_perm(s16, 0u, 0x4141u) * 16u + 0x70007000u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a[4];
    dequant_word_x18(w, j, sg, sg8, a);   
    mma_bf16_16816(acc, a, xw[2 * j], xw[2 * j + 1]);
  }
}
__device__ __forceinline__ void compute_step_u16h(const uint4& w, uint32_t s32, const XStep& xs, float* acc) {
  const uint32_t xw[8] = {xs.x[0].x, xs.x[0].y, xs.x[0].z, xs.x[0].w, xs.x[1].x, xs.x[1].y, xs.x[1].z, xs.x[1].w};
  const uint32_t sg = __byte_perm(s32, 0u, 0x4242u) * 16u + 0x70007000u;
  const uint32_t sg8 = __byte_perm(s32, 0u, 0x4343u) * 16u + 0x70007000u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a[4];
    dequant_word_x18(w, j, sg, sg8, a);   
    mma_bf16_16816(acc, a, xw[2 * j], xw[2 * j + 1]);
  }
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}"
               ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(policy) : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void cp_async16_hint(uint32_t dst, const void* src, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "l"(policy) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
template <int kNS, int kR, int kPS>
struct WRing {
  uint32_t base;    
  uint32_t bar;     
  uint32_t stage;   
  uint32_t par;     
  uint64_t pol;
  static constexpr uint32_t kSlabBytesS = kPS * kStepBytes;      
  static constexpr uint32_t kStageBytes = kNS * kSlabBytesS;
  __device__ __forceinline__ void advance() { if (++stage == kR) { stage = 0; par ^= 1u; } }
  __device__ __forceinline__ void issue(uint32_t s, const uint8_t* p0, const uint8_t* p1) const {
    const uint32_t b = bar + s * 8;
    if (true) fence_proxy_async();   
    mbar_expect_tx(b, kStageBytes);
    const uint32_t d = base + s * kStageBytes;
    bulk_g2s(d, p0, kSlabBytesS, b, pol);
    if constexpr (kNS == 2) bulk_g2s(d + kSlabBytesS, p1, kSlabBytesS, b, pol);
  }
  __device__ __forceinline__ void issue_cp(uint32_t s, const uint8_t* p0, const uint8_t* p1, int lane) const {
    const uint32_t b = bar + s * 8;
    const uint32_t d = base + s * kStageBytes;
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int k = 0; k < kPS; ++k) {
      cp_async16_hint(d + k * kStepBytes + lane * 16, p0 + k * kStepBytes + lane * 16, pol);
      if (t == 0) cp_async8(d + k * kStepBytes + 512 + g * 8, p0 + k * kStepBytes + 512 + g * 8);
      if constexpr (kNS == 2) {
        cp_async16_hint(d + kSlabBytesS + k * kStepBytes + lane * 16, p1 + k * kStepBytes + lane * 16, pol);
        if (t == 0) cp_async8(d + kSlabBytesS + k * kStepBytes + 512 + g * 8, p1 + k * kStepBytes + 512 + g * 8);
      }
    }
    cp_async_mbar_arrive_noinc(b);
  }
};
struct SUnit {
  const uint8_t* sp0;   
  const uint8_t* sp1;   
  const uint16_t* xg;   
  int id, gi, j, e, N;
  unsigned gate;        
  bool valid, k2u;
};
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {   
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint32_t lds8(uint32_t addr) {   
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint4 ldcs_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldcs_v2(const void* p) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)64 << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
template <int kNB>
__device__ __forceinline__ void fence_acc(float (&acc)[kNB][4]) {
#pragma unroll
  for (int nb = 0; nb < kNB; ++nb)
#pragma unroll
    for (int r = 0; r < 4; ++r) asm volatile("" : "+f"(acc[nb][r])::"memory");
}
template <int kNB>
__device__ __forceinline__ void wgmma_rs(float (&acc)[kNB][4], const uint32_t (&a)[4], uint64_t db);
template <>
__device__ __forceinline__ void wgmma_rs<1>(float (&acc)[1][4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma_rs<2>(float (&acc)[2][4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma_rs<3>(float (&acc)[3][4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
        "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma_rs<4>(float (&acc)[4][4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
        "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <>
__device__ __forceinline__ void wgmma_rs<8>(float (&acc)[8][4], const uint32_t (&a)[4], uint64_t db) {   
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
      : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
        "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
        "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]),
        "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
constexpr int kRouteMaxIds = 1024;
constexpr int kRoutePairs = 128;   
struct Routing {
  int pref[32][32];                  
  uint16_t pairs[32 * kRoutePairs];  
  int gidx[32], gexp[32], gcnt[32];
  int ng;
};
constexpr int kRoute2MaxIds = 2048;
constexpr int kRoute2Slots = kRoute2MaxIds / 32;   
struct RoutingB {
  int gidx[32], gexp[32], gcnt[32], gstart[33];   
  int ng;
  uint16_t pref[kRoute2Slots][32];                
  uint16_t pairs[kRoute2MaxIds];                  
};
static_assert(sizeof(Routing) % 4 == 0 && sizeof(RoutingB) % 4 == 0, "routing structs are whole words");
constexpr int kRtWords = (int)((sizeof(Routing) > sizeof(RoutingB) ? sizeof(Routing) : sizeof(RoutingB)) / 4);
__device__ __align__(16) uint32_t g_rt_tables[4][kRtWords];
constexpr bool kTfn = false;   
constexpr bool kRtr = true;   
__device__ __align__(16) uint32_t g_rt_wide[kRtWords];
__device__ int g_rt_wide_flag = 0;
__device__ int g_rt_pair_flag = 0;   
__device__ __forceinline__ void okc_st_release_gpu(int* p, int v) { asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
template <int T, typename RT>
__device__ __forceinline__ void rt_publish(const RT& rt, uint32_t* __restrict__ dst) {   
  const uint32_t* s = reinterpret_cast<const uint32_t*>(&rt);
  constexpr int W = (int)(sizeof(RT) / 4);
  for (int i = threadIdx.x; i < W; i += T) dst[i] = s[i];
}
template <int T, typename RT>
__device__ __forceinline__ void rt_fetch(RT& rt, const uint32_t* __restrict__ src) {   
  uint32_t* d = reinterpret_cast<uint32_t*>(&rt);
  constexpr int W = (int)(sizeof(RT) / 4);
  for (int i = threadIdx.x; i < W; i += T) d[i] = src[i];
}
template <int T, typename RT>
__device__ __forceinline__ void rt_fetch_tf(RT& rt, const uint32_t* __restrict__ src) {
  constexpr int W = (int)(sizeof(RT) / 4);
  constexpr int P0 = (int)(__builtin_offsetof(RT, pref) / 4), P1 = P0 + (int)(sizeof(RT::pref) / 4);
  constexpr int NW = W - (P1 - P0);
  constexpr int NI = (NW + T - 1) / T;
  static_assert(P0 >= 0 && P1 <= W && NW > 0 && NI >= 1, "rt_fetch_tf: the pref words lie inside the struct");
  uint32_t* d = reinterpret_cast<uint32_t*>(&rt);
  uint32_t v[NI];
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int j = (int)threadIdx.x + k * T;
    const int i = (j < P0) ? j : j + (P1 - P0);
    if (j < NW) v[k] = src[i];
  }
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int j = (int)threadIdx.x + k * T;
    const int i = (j < P0) ? j : j + (P1 - P0);
    if (j < NW) d[i] = v[k];
  }
}
template <int T, int W>
__device__ __forceinline__ void rt_copy_g(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src) {
  for (int i = threadIdx.x; i < W; i += T) dst[i] = src[i];
}
template <int T>
__device__ __forceinline__ void route_cta(const int* __restrict__ ids, int numel, int local_start, int local_count,
                                          Routing& rt) {
  constexpr int W = T / 32, R = kRouteMaxIds / T;
  static_assert(R * W == 32, "route_cta: (round, warp) slots");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 32 * 32; i += T) (&rt.pref[0][0])[i] = 0;
  __syncthreads();
  int e[R], rw[R];
#pragma unroll
  for (int j = 0; j < R; ++j) {
    const int i = tid + j * T;
    e[j] = -1;
    if (i < numel) {
      const int v = __ldg(ids + i) - local_start;
      if ((unsigned)v < (unsigned)local_count) e[j] = v;
    }
    const unsigned m = __match_any_sync(0xffffffffu, e[j]);
    rw[j] = __popc(m & ((1u << lane) - 1u));
    if (e[j] >= 0 && rw[j] == 0) rt.pref[j * W + warp][e[j]] = __popc(m);   
  }
  __syncthreads();
  if (tid < 32) {
    int acc = 0;
    for (int jw = 0; jw < 32; ++jw) { const int c = rt.pref[jw][tid]; rt.pref[jw][tid] = acc; acc += c; }
    const int c = (tid < local_count) ? acc : 0;
    const unsigned bal = __ballot_sync(0xffffffffu, c > 0);
    const int gi = __popc(bal & ((1u << tid) - 1u));
    rt.gidx[tid] = (c > 0) ? gi : -1;
    if (c > 0) { rt.gexp[gi] = tid; rt.gcnt[gi] = c; }
    if (tid == 0) rt.ng = __popc(bal);
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < R; ++j) {
    if (e[j] >= 0) {
      const int r = rt.pref[j * W + warp][e[j]] + rw[j];
      rt.pairs[rt.gidx[e[j]] * kRoutePairs + r] = (uint16_t)(tid + j * T);
    }
  }
  __syncthreads();
}
template <int T>
__device__ __forceinline__ void route_cta32(const int* __restrict__ ids, int numel, int local_start, int local_count, Routing& rt) {
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 32) {
    int e = -1;
    if (lane < numel) {
      const int v = __ldg(ids + lane) - local_start;
      if ((unsigned)v < (unsigned)local_count) e = v;
    }
    rt.pref[0][lane] = 0;
    __syncwarp();
    const unsigned m = __match_any_sync(0xffffffffu, e);
    const int rw = __popc(m & ((1u << lane) - 1u));
    if (e >= 0 && rw == 0) rt.pref[0][e] = __popc(m);
    __syncwarp();
    const int c = (lane < local_count) ? rt.pref[0][lane] : 0;
    const unsigned bal = __ballot_sync(0xffffffffu, c > 0);
    const int gi = __popc(bal & ((1u << lane) - 1u));
    rt.gidx[lane] = (c > 0) ? gi : -1;
    if (c > 0) { rt.gexp[gi] = lane; rt.gcnt[gi] = c; }
    if (lane == 0) rt.ng = __popc(bal);
    __syncwarp();
    if (e >= 0) rt.pairs[rt.gidx[e] * kRoutePairs + rw] = (uint16_t)lane;
  }
  __syncthreads();
}
template <int T>
__device__ __forceinline__ void route_cta64(const int* __restrict__ ids, int numel, int local_start, int local_count, Routing& rt) {
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 32) {
    int e0 = -1, e1 = -1;
    if (lane < numel) {
      const int v = __ldg(ids + lane) - local_start;
      if ((unsigned)v < (unsigned)local_count) e0 = v;
    }
    if (lane + 32 < numel) {
      const int v = __ldg(ids + lane + 32) - local_start;
      if ((unsigned)v < (unsigned)local_count) e1 = v;
    }
    rt.pref[0][lane] = 0;
    rt.pref[1][lane] = 0;
    __syncwarp();
    const unsigned m0 = __match_any_sync(0xffffffffu, e0);
    const int rw0 = __popc(m0 & ((1u << lane) - 1u));
    if (e0 >= 0 && rw0 == 0) rt.pref[0][e0] = __popc(m0);   
    const unsigned m1 = __match_any_sync(0xffffffffu, e1);
    const int rw1 = __popc(m1 & ((1u << lane) - 1u));
    if (e1 >= 0 && rw1 == 0) rt.pref[1][e1] = __popc(m1);   
    __syncwarp();
    const int c0 = rt.pref[0][lane];
    const int c = (lane < local_count) ? c0 + rt.pref[1][lane] : 0;
    const unsigned bal = __ballot_sync(0xffffffffu, c > 0);
    const int gi = __popc(bal & ((1u << lane) - 1u));
    rt.gidx[lane] = (c > 0) ? gi : -1;
    if (c > 0) { rt.gexp[gi] = lane; rt.gcnt[gi] = c; }
    if (lane == 0) rt.ng = __popc(bal);
    __syncwarp();
    rt.pref[0][lane] = 0;    
    rt.pref[1][lane] = c0;
    __syncwarp();
    if (e0 >= 0) rt.pairs[rt.gidx[e0] * kRoutePairs + rw0] = (uint16_t)lane;
    if (e1 >= 0) rt.pairs[rt.gidx[e1] * kRoutePairs + rt.pref[1][e1] + rw1] = (uint16_t)(lane + 32);
  }
  __syncthreads();
}
template <int T>
__device__ __forceinline__ void route_cta2(const int* __restrict__ ids, int numel, int local_start, int local_count,
                                           RoutingB& rt) {
  constexpr int W = T / 32, R = kRoute2MaxIds / T;
  static_assert(R * W == kRoute2Slots, "route_cta2: (round, warp) slots");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < kRoute2Slots * 32; i += T) (&rt.pref[0][0])[i] = 0;
  __syncthreads();
  int e[R], rw[R];
#pragma unroll
  for (int j = 0; j < R; ++j) {
    const int i = tid + j * T;
    e[j] = -1;
    if (i < numel) {
      const int v = __ldg(ids + i) - local_start;
      if ((unsigned)v < (unsigned)local_count) e[j] = v;
    }
    const unsigned m = __match_any_sync(0xffffffffu, e[j]);
    rw[j] = __popc(m & ((1u << lane) - 1u));
    if (e[j] >= 0 && rw[j] == 0) rt.pref[j * W + warp][e[j]] = (uint16_t)__popc(m);   
  }
  __syncthreads();
  if (tid < 32) {
    int acc = 0;
    for (int jw = 0; jw < kRoute2Slots; ++jw) { const int c = rt.pref[jw][tid]; rt.pref[jw][tid] = (uint16_t)acc; acc += c; }
    const int c = (tid < local_count) ? acc : 0;
    const unsigned bal = __ballot_sync(0xffffffffu, c > 0);
    const int gi = __popc(bal & ((1u << tid) - 1u));
    int incl = c;   
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int nb = __shfl_up_sync(0xffffffffu, incl, o); if (tid >= o) incl += nb; }
    rt.gidx[tid] = (c > 0) ? gi : -1;
    if (c > 0) { rt.gexp[gi] = tid; rt.gcnt[gi] = c; rt.gstart[gi] = incl - c; }
    if (tid == 0) rt.ng = __popc(bal);
    if (tid == 31) rt.gstart[__popc(bal)] = incl;   
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < R; ++j) {
    if (e[j] >= 0) {
      const int r = rt.pref[j * W + warp][e[j]] + rw[j];
      rt.pairs[rt.gstart[rt.gidx[e[j]]] + r] = (uint16_t)(tid + j * T);
    }
  }
  __syncthreads();
}
__device__ __forceinline__ void bar_sync_1_256() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ void bar_sync_2_288() { asm volatile("bar.sync 2, 288;" ::: "memory"); }
constexpr int kSvcThreads = 288;   
template <int T>
__device__ __forceinline__ void route_cta_nb(const int* __restrict__ ids, int numel, int local_start, int local_count,
                                          Routing& rt) {
  constexpr int W = T / 32, R = kRouteMaxIds / T;
  static_assert(R * W == 32, "route_cta: (round, warp) slots");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 32 * 32; i += T) (&rt.pref[0][0])[i] = 0;
  bar_sync_1_256();
  int e[R], rw[R];
#pragma unroll
  for (int j = 0; j < R; ++j) {
    const int i = tid + j * T;
    e[j] = -1;
    if (i < numel) {
      const int v = __ldg(ids + i) - local_start;
      if ((unsigned)v < (unsigned)local_count) e[j] = v;
    }
    const unsigned m = __match_any_sync(0xffffffffu, e[j]);
    rw[j] = __popc(m & ((1u << lane) - 1u));
    if (e[j] >= 0 && rw[j] == 0) rt.pref[j * W + warp][e[j]] = __popc(m);   
  }
  bar_sync_1_256();
  if (tid < 32) {
    int acc = 0;
    for (int jw = 0; jw < 32; ++jw) { const int c = rt.pref[jw][tid]; rt.pref[jw][tid] = acc; acc += c; }
    const int c = (tid < local_count) ? acc : 0;
    const unsigned bal = __ballot_sync(0xffffffffu, c > 0);
    const int gi = __popc(bal & ((1u << tid) - 1u));
    rt.gidx[tid] = (c > 0) ? gi : -1;
    if (c > 0) { rt.gexp[gi] = tid; rt.gcnt[gi] = c; }
    if (tid == 0) rt.ng = __popc(bal);
  }
  bar_sync_1_256();
#pragma unroll
  for (int j = 0; j < R; ++j) {
    if (e[j] >= 0) {
      const int r = rt.pref[j * W + warp][e[j]] + rw[j];
      rt.pairs[rt.gidx[e[j]] * kRoutePairs + r] = (uint16_t)(tid + j * T);
    }
  }
  bar_sync_1_256();
}
template <int T>
__device__ __forceinline__ void route_cta128_nb(const int (&rid)[4], int numel, int local_start, int local_count, Routing& rt) {
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 32) {
    int e[4], rw[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      e[s] = -1;
      if (lane + 32 * s < numel) {
        const int v = rid[s] - local_start;
        if ((unsigned)v < (unsigned)local_count) e[s] = v;
      }
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) rt.pref[s][lane] = 0;
    __syncwarp();
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const unsigned m = __match_any_sync(0xffffffffu, e[s]);
      rw[s] = __popc(m & ((1u << lane) - 1u));
      if (e[s] >= 0 && rw[s] == 0) rt.pref[s][e[s]] = __popc(m);   
    }
    __syncwarp();
    int cs[4], pre[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) cs[s] = rt.pref[s][lane];
    pre[0] = 0; pre[1] = cs[0]; pre[2] = cs[0] + cs[1]; pre[3] = cs[0] + cs[1] + cs[2];
    const int c = (lane < local_count) ? (pre[3] + cs[3]) : 0;
    const unsigned bal = __ballot_sync(0xffffffffu, c > 0);
    const int gi = __popc(bal & ((1u << lane) - 1u));
    rt.gidx[lane] = (c > 0) ? gi : -1;
    if (c > 0) { rt.gexp[gi] = lane; rt.gcnt[gi] = c; }
    if (lane == 0) rt.ng = __popc(bal);
    __syncwarp();
#pragma unroll
    for (int s = 0; s < 4; ++s) rt.pref[s][lane] = pre[s];   
    __syncwarp();
#pragma unroll
    for (int s = 0; s < 4; ++s)
      if (e[s] >= 0) rt.pairs[rt.gidx[e[s]] * kRoutePairs + rt.pref[s][e[s]] + rw[s]] = (uint16_t)(lane + 32 * s);
  }
  bar_sync_1_256();
}
__device__ __forceinline__ float silu_f32(float v) { return __fdividef(v, 1.0f + __expf(-v)); }
template <int kSteps, int kNS, int kR, int kPS, bool kCoh>
__device__ __forceinline__ void stream_unit(WRing<kNS, kR, kPS>& rg, const SUnit& cur, const SUnit& nxt,
                                            float* acc0, float* acc1, int lane) {
  static_assert(kR * kPS <= kSteps, "the ring must not reach past the next unit");
  static_assert(kSteps % kPS == 0, "whole pieces per unit");
  constexpr int kPieces = kSteps / kPS;
  const int g = lane >> 2, t = lane & 3;
  XStep xb[2];
  load_x<kCoh>(xb[0], cur.xg, t);
  load_x<kCoh>(xb[1], cur.xg + 64, t);
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const uint32_t s = rg.stage;
    if (i % kPS == 0) mbar_wait(rg.bar + s * 8, rg.par);
    const uint32_t a = rg.base + s * WRing<kNS, kR, kPS>::kStageBytes + (i % kPS) * kStepBytes;
    const uint4 w0 = lds128(a + lane * 16);
    const uint32_t s0 = lds8(a + 512 + 2 * lane), s08 = lds8(a + 512 + 2 * lane + 1);   
    compute_step_b(w0, s0, s08, xb[i & 1], acc0);
    if constexpr (kNS == 2) {
      const uint4 w1 = lds128(a + WRing<kNS, kR, kPS>::kSlabBytesS + lane * 16);
      const uint32_t s1 = lds8(a + WRing<kNS, kR, kPS>::kSlabBytesS + 512 + 2 * lane), s18 = lds8(a + WRing<kNS, kR, kPS>::kSlabBytesS + 512 + 2 * lane + 1);
      compute_step_b(w1, s1, s18, xb[i & 1], acc1);
    }
    if (i % kPS == kPS - 1) {
      const int p = i / kPS + kR;   
      const uint8_t* q0; const uint8_t* q1; bool ok;
      if (p < kPieces) { q0 = cur.sp0 + p * (kPS * kStepBytes); q1 = cur.sp1 + p * (kPS * kStepBytes); ok = true; }
      else { q0 = nxt.sp0 + (p - kPieces) * (kPS * kStepBytes); q1 = nxt.sp1 + (p - kPieces) * (kPS * kStepBytes); ok = nxt.valid; }
      if (true) { if (lane == 0 && ok) rg.issue(s, q0, q1); }
      else { if (ok) rg.issue_cp(s, q0, q1, lane); }
      rg.advance();
    }
    if (i + 2 < kSteps) load_x<kCoh>(xb[i & 1], cur.xg + (i + 2) * 64, t);
  }
}
template <bool kK1, int kPairs, bool kFused, bool kR2 = false>
__global__ void __launch_bounds__(kThreads, (kPairs == 1) ? 3 : 3)
okc_moe_small_kernel(const uint8_t* __restrict__ wbase, const float* __restrict__ gs_eff,
                     const uint16_t* __restrict__ xin, void* __restrict__ out,
                     const int* __restrict__ grp_expert, const int* __restrict__ grp_count,
                     const int* __restrict__ grp_pairs, const int* __restrict__ n_groups_ptr,
                     int* __restrict__ unit_ctr, int wait_entry, int self_route,
                     const int* __restrict__ topk_ids, int numel, int local_start, int local_count,
                     const uint8_t* __restrict__ wbase2, const float* __restrict__ gs_eff2, void* __restrict__ out2,
                     int* __restrict__ exp_ctr, int fused_flag) {
  constexpr bool fused = kFused;   
  (void)fused_flag;
  constexpr int kR = (kPairs == 1) ? 2 : 2;
  constexpr int kPS = (kPairs == 1) ? 4 : 2;
  constexpr int kNS = kPairs;
  constexpr uint32_t kRingWarpBytes = kR * kNS * kPS * kStepBytes;
  extern __shared__ __align__(128) uint8_t ring_smem[];   
  __shared__ __align__(8) uint64_t s_bar[kThreads / 32][kR];
  __shared__ float red[8 * kPairs][32][4];
  __shared__ int s_ustart[OKC_MAX_GROUPS + 1];
  __shared__ int s_ustart2[OKC_MAX_GROUPS + 1];   
  __shared__ int s_off[OKC_MAX_GROUPS];
  __shared__ int s_cnt[OKC_MAX_GROUPS];
  __shared__ int s_unit[2];
  using RT = typename std::conditional<kR2, RoutingB, Routing>::type;   
  __shared__ RT rt;   
  constexpr int kUnitsPerGroup = (kPairs == 1) ? 128 : (kK1 ? 256 : 128);   
  constexpr int kUnitsPerGroup2 = 128;                                         
  constexpr int kSlabsPerExpert = kK1 ? 512 : 256;
  constexpr int kSteps = (kPairs == 2) ? 8 : (kK1 ? 32 : 16);          
  constexpr int kSteps2 = (kPairs == 1) ? 16 : 8;                      
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2;
  pdl_trigger();
  constexpr bool kTf = kK1 && !kFused && (kPairs == 1);   
  const bool tf = kTf && (wait_entry == 3) && (self_route != 0);
  if (tf) {
    if constexpr (kTf) {
      if (tid == 0) { while (ld_acquire_gpu(&g_rt_pair_flag) == 0u) __nanosleep(64); }
      __syncthreads();
      rt_fetch_tf<kThreads>(rt, g_rt_tables[kR2 ? 1 : 0]);   
      __syncthreads();
      if constexpr (kR2) { if (blockIdx.x == 0) rt_copy_g<kThreads, (int)(sizeof(RT) / 4)>(g_rt_tables[2 + (kR2 ? 1 : 0)], g_rt_tables[kR2 ? 1 : 0]); }   
    }
  } else if (wait_entry != 2 || !kR2) {   
    if constexpr (kR2) {
      if (self_route) route_cta2<kThreads>(topk_ids, numel, local_start, local_count, rt);
    } else {
      if (self_route) route_cta<kThreads>(topk_ids, numel, local_start, local_count, rt);
    }
    if constexpr (kK1 && !kFused && kR2) {
      if (self_route && blockIdx.x == 0) rt_publish<kThreads>(rt, g_rt_tables[2 + (kR2 ? 1 : 0)]);
    }
  }
  if (wait_entry == 2) {
    if (tid == 0) { while (ld_acquire_gpu(unit_ctr + 4) < (unsigned)gridDim.x) __nanosleep(128); }
    __syncthreads();
    if constexpr (kR2) {
      if (self_route) {   
        rt_fetch<kThreads>(rt, g_rt_tables[2 + (kR2 ? 1 : 0)]);
        __syncthreads();
      }
    }
  } else if (wait_entry && !tf) {   
    pdl_wait();
  }
  int n_groups;
  if (self_route) {
    n_groups = rt.ng;
  } else {
    n_groups = __ldg(n_groups_ptr);
  }
  if (warp == 0) {
    const int c = (lane < n_groups) ? (self_route ? rt.gcnt[lane] : __ldg(grp_count + lane)) : 0;
    const int r = c % kWideN;
    const bool mine = (lane < n_groups) && (r > 0 && r <= kSmallMaxN);
    const unsigned bal = __ballot_sync(0xffffffffu, mine);
    const int before = __popc(bal & ((1u << lane) - 1u));
    if (lane < n_groups) {
      if constexpr (kFused) s_ustart[lane] = before * kUnitsPerGroup;
      else if (mine) s_ustart[before] = lane;   
      s_ustart2[lane] = before * kUnitsPerGroup2;
      s_off[lane] = c - r;
      s_cnt[lane] = r;
    }
    if (lane == 0) {
      s_ustart[n_groups] = __popc(bal) * kUnitsPerGroup;
      s_ustart2[n_groups] = __popc(bal) * kUnitsPerGroup2;
      s_unit[0] = atomicAdd(unit_ctr, 1);   
    }
  }
  WRing<kNS, kR, kPS> rg;
  rg.base = smem_u32(ring_smem) + warp * kRingWarpBytes;
  rg.bar = smem_u32(&s_bar[warp][0]);
  rg.stage = 0;
  rg.par = 0;
  rg.pol = policy_evict_first();
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < kR; ++r) mbar_init(rg.bar + r * 8, true ? 1u : 32u);
    fence_barrier_init();
  }
  __syncthreads();
  const int n1 = s_ustart[n_groups];
  const int n_units = fused ? n1 + s_ustart2[n_groups] : n1;   
  const int u0 = s_unit[0];
  if (tid == 0 && u0 < n_units) s_unit[1] = atomicAdd(unit_ctr, 1);   
  auto pair_row = [&](int gi, int N, int n) {
    if constexpr (kR2) {
      return self_route ? (int)rt.pairs[rt.gstart[gi] + s_off[gi] + min(n, N - 1)]
                        : __ldg(grp_pairs + gi * OKC_MAX_PAIRS + s_off[gi] + min(n, N - 1));
    } else {
      return self_route ? (int)rt.pairs[gi * kRoutePairs + s_off[gi] + min(n, N - 1)]
                        : __ldg(grp_pairs + gi * OKC_MAX_PAIRS + s_off[gi] + min(n, N - 1));
    }
  };
  auto decode = [&](int u, SUnit& U, int hgi, bool hk2) {
    U.id = u;
    U.valid = (u < n_units);
    if (!U.valid) return;
    U.k2u = fused && (u >= n1);   
    const int uu = U.k2u ? u - n1 : u;
    int gi;
    if constexpr (!kFused) {   
      static_assert((kUnitsPerGroup & (kUnitsPerGroup - 1)) == 0, "compact small map requires a power-of-two unit count per group");
      gi = s_ustart[uu / kUnitsPerGroup];
      U.j = uu % kUnitsPerGroup;
    } else {
      const int* ust = U.k2u ? s_ustart2 : s_ustart;
      gi = (U.k2u == hk2) ? hgi : 0;   
      while (gi + 1 < n_groups && ust[gi + 1] <= uu) ++gi;
      U.j = uu - ust[gi];
    }
    U.gi = gi;
    U.e = self_route ? rt.gexp[gi] : __ldg(grp_expert + gi);
    U.N = s_cnt[gi];
    U.gate = 0u;
    if (U.k2u && tid == 0) U.gate = ld_acquire_gpu(exp_ctr + U.e);   
    const int pr = pair_row(gi, U.N, g);
    const uint16_t* xrow = U.k2u ? reinterpret_cast<const uint16_t*>(out) + (size_t)pr * kKDim
                                 : xin + (size_t)(kK1 ? (pr >> 3) : pr) * kKDim;
    const uint8_t* ebase = U.k2u ? wbase2 + (size_t)U.e * 256 * kSlabBytes : wbase + (size_t)U.e * kSlabsPerExpert * kSlabBytes;
    if constexpr (kPairs == 1) {
      int slab, q, steps;
      const int wq = warp & 3;
      if (U.k2u) { slab = 2 * U.j + (warp >> 2); q = wq; steps = kSteps2; }                       
      else if (kK1) { slab = ((warp < 4) ? 0 : 256) + 2 * U.j + (wq >> 1); q = wq & 1; steps = kSteps; }   
      else { slab = 2 * U.j + (warp >> 2); q = wq; steps = kSteps; }                               
      U.sp0 = ebase + (size_t)slab * kSlabBytes + (size_t)q * steps * kStepBytes;
      U.sp1 = U.sp0;
      U.xg = xrow + q * steps * 64;
    } else {
      const int q = warp;
      int slab0, slab1;
      if (U.k2u) { slab0 = 2 * U.j; slab1 = 2 * U.j + 1; }
      else { slab0 = kK1 ? U.j : 2 * U.j; slab1 = kK1 ? 256 + U.j : 2 * U.j + 1; }
      U.sp0 = ebase + (size_t)slab0 * kSlabBytes + (size_t)q * kSteps * kStepBytes;
      U.sp1 = ebase + (size_t)slab1 * kSlabBytes + (size_t)q * kSteps * kStepBytes;
      U.xg = xrow + q * kSteps * 64;
    }
  };
  SUnit cur, nxt;
  decode(u0, cur, 0, false);
  __syncthreads();   
  if (!cur.valid) {
    if (u0 == n_units + (int)gridDim.x - 1) {   
      *unit_ctr = 0;
      if constexpr (!kK1 && !kFused) unit_ctr[4] = 0;   
      if (tf && tid == 0) *reinterpret_cast<volatile int*>(&g_rt_pair_flag) = 0;   
    }
    if constexpr (kK1 && !kFused) { if (tid == 0) { __threadfence(); atomicAdd(unit_ctr + 5, 1); } }
    pdl_wait();
    return;
  }
  decode(s_unit[1], nxt, cur.gi, cur.k2u);
  if (true) {
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < kR; ++k) rg.issue((uint32_t)k, cur.sp0 + k * (kPS * kStepBytes), cur.sp1 + k * (kPS * kStepBytes));
    }
  } else {
#pragma unroll
    for (int k = 0; k < kR; ++k) rg.issue_cp((uint32_t)k, cur.sp0 + k * (kPS * kStepBytes), cur.sp1 + k * (kPS * kStepBytes), lane);
  }
  int slot = 0;   
  for (;;) {
    if (cur.k2u) {
      if (tid == 0) {   
        unsigned v = cur.gate;
        while (v < (unsigned)kUnitsPerGroup) { __nanosleep(128); v = ld_acquire_gpu(exp_ctr + cur.e); }
      }
      __syncthreads();   
    }
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (fused && cur.k2u) stream_unit<kSteps2, kNS, kR, kPS, true>(rg, cur, nxt, acc0, acc1, lane);
    else stream_unit<kSteps, kNS, kR, kPS, false>(rg, cur, nxt, acc0, acc1, lane);
    if constexpr (kPairs == 1) {
      red[warp][lane][0] = acc0[0];
      red[warp][lane][1] = acc0[1];
      red[warp][lane][2] = acc0[2];
      red[warp][lane][3] = acc0[3];
    } else {
#pragma unroll
      for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[8 + warp][lane][r] = acc1[r]; }
    }
    __syncthreads();
    if (tid == 0 && nxt.valid) s_unit[slot] = atomicAdd(unit_ctr, 1);   
    const int e = cur.e, j = cur.j, N = cur.N, gi = cur.gi;
    const bool k2u = cur.k2u;
    const float gse = __ldg((k2u ? gs_eff2 : gs_eff) + e);
    void* __restrict__ outu = k2u ? out2 : out;
    if (kK1 && !k2u) {
      if constexpr (kPairs == 1) {
        const int n = tid >> 5, c = tid & 31, r = c & 15, h = c >> 4;
        const int ln = (r & 7) * 4 + (n >> 1), rg_ = (r >> 3) * 2 + (n & 1);
        float gate = red[2 * h][ln][rg_] + red[2 * h + 1][ln][rg_];
        float up = red[4 + 2 * h][ln][rg_] + red[5 + 2 * h][ln][rg_];
        if (n < N) {
          gate *= gse; up *= gse;
          const float v = silu_f32(gate) * up;
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pair_row(gi, N, n) * kKDim + j * 32 + c] = __float2bfloat16(v);
        }
      } else if (tid < 128) {
        const int n = tid >> 4, r = tid & 15;
        const int ln = (r & 7) * 4 + (n >> 1), rg_ = (r >> 3) * 2 + (n & 1);
        float gate = 0.f, up = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { gate += red[w][ln][rg_]; up += red[8 + w][ln][rg_]; }
        if (n < N) {
          gate *= gse; up *= gse;
          const float v = silu_f32(gate) * up;
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pair_row(gi, N, n) * kKDim + j * 16 + r] = __float2bfloat16(v);
        }
      }
    } else {
      if constexpr (kPairs == 1) {
        const int n = tid >> 5, c = tid & 31, r = c & 15, h = c >> 4;
        const int ln = (r & 7) * 4 + (n >> 1), rg_ = (r >> 3) * 2 + (n & 1);
        const float y = red[4 * h][ln][rg_] + red[4 * h + 1][ln][rg_] + red[4 * h + 2][ln][rg_] + red[4 * h + 3][ln][rg_];
        if (n < N) reinterpret_cast<__nv_bfloat16*>(outu)[(size_t)pair_row(gi, N, n) * kKDim + j * 32 + c] = __float2bfloat16(y * gse);
      } else {
        const int n = tid >> 5, r = tid & 31, hs = r >> 4, rr = r & 15;   
        const int ln = (rr & 7) * 4 + (n >> 1), rg_ = (rr >> 3) * 2 + (n & 1);
        float y = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) y += red[hs * 8 + w][ln][rg_];
        if (n < N) reinterpret_cast<__nv_bfloat16*>(outu)[(size_t)pair_row(gi, N, n) * kKDim + j * 32 + r] = __float2bfloat16(y * gse);
      }
    }
    __syncthreads();   
    if constexpr (fused) {
      if (!k2u) { if (tid == 0) { __threadfence(); atomicAdd(exp_ctr + e, 1); } }
      else if (tid == 0 && atomicAdd(exp_ctr + e, 1) == kUnitsPerGroup + kUnitsPerGroup2 - 1) exp_ctr[e] = 0;   
    }
    if (!nxt.valid) {
      if (nxt.id == n_units + (int)gridDim.x - 1) {   
        *unit_ctr = 0;
        if constexpr (!kK1 && !kFused) unit_ctr[4] = 0;   
        if (tf && tid == 0) *reinterpret_cast<volatile int*>(&g_rt_pair_flag) = 0;   
      }
      break;
    }
    const int nn = s_unit[slot];
    cur = nxt;
    decode(nn, nxt, cur.gi, cur.k2u);
    slot ^= 1;
  }
  if constexpr (kK1 && !kFused) {
    if (tid == 0) { __threadfence(); atomicAdd(unit_ctr + 5, 1); }
  }
  pdl_wait();
}
template <bool kK1, int kPairs, bool kFused, bool kR2 = false>
void launch_small(const okc::Tensor& w, const okc::Tensor& gs_eff, const okc::Tensor& xin, okc::Tensor& out,
                  const okc::Tensor& grp_expert, const okc::Tensor& grp_count, const okc::Tensor& grp_pairs,
                  const okc::Tensor& n_groups, const okc::Tensor& ctr, int grid, int wait_entry,
                  int self_route, const okc::Tensor& topk_ids, int local_start, int local_count,
                  const okc::Tensor& w2, const okc::Tensor& gs2, okc::Tensor& out2, const okc::Tensor& ectr, int fused) {
  auto stream = okc::current_stream();
  constexpr int kR = (kPairs == 1) ? 2 : 2;
  constexpr int kSmem = (kThreads / 32) * kR * kPairs * ((kPairs == 1) ? 4 : 2) * kStepBytes;   
  static bool attr_set = false;                  
  if (!attr_set) {
    auto e = cudaFuncSetAttribute(okc_moe_small_kernel<kK1, kPairs, kFused, kR2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    TORCH_CHECK(e == cudaSuccess, "okc_moe_small smem attribute: ", cudaGetErrorString(e));
    attr_set = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_moe_small_kernel<kK1, kPairs, kFused, kR2>,
      (const uint8_t*)w.data_ptr(), gs_eff.data_ptr<float>(), (const uint16_t*)xin.data_ptr(),
      (void*)out.data_ptr(), grp_expert.data_ptr<int>(), grp_count.data_ptr<int>(),
      grp_pairs.data_ptr<int>(), n_groups.data_ptr<int>(), ctr.data_ptr<int>() + (kK1 ? 0 : 1), wait_entry,
      self_route, topk_ids.data_ptr<int>(), (int)topk_ids.numel(), local_start, local_count,
      (const uint8_t*)w2.data_ptr(), gs2.data_ptr<float>(), (void*)out2.data_ptr(), ectr.data_ptr<int>(), fused);
  TORCH_CHECK(err == cudaSuccess, "okc_moe_small launch failed: ", cudaGetErrorString(err));
}
struct CF { int id, gi, j, e, N, valid, k2u; unsigned gse; int po, mul; };   
template <int kSteps, int kNS, int kR, int kPS, bool kCoh, class NW>
__device__ __forceinline__ void stream_unit_nw(WRing<kNS, kR, kPS>& rg, const SUnit& cur, NW&& nxt_w,
                                               float* acc0, float* acc1, int lane) {
  static_assert(kR * kPS <= kSteps, "the ring must not reach past the next unit");
  static_assert(kSteps % kPS == 0, "whole pieces per unit");
  constexpr int kPieces = kSteps / kPS;
  static_assert(kPieces % (2 * kR) == 0, "r6 v53: every unit consumes whole ring cycles with an even wrap count");
  const int g = lane >> 2, t = lane & 3;
  const uint32_t woff = rg.base + lane * 16;                       
  const uint32_t soff = rg.base + 512 + 2 * lane;                  
  XStep xb[2];
  load_x<kCoh>(xb[0], cur.xg, t);
  load_x<kCoh>(xb[1], cur.xg + 64, t);
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const int pc = i / kPS;                       
    const uint32_t s = (uint32_t)(pc % kR);       
    const uint32_t par = (uint32_t)((pc / kR) & 1);
    if (i % kPS == 0) mbar_wait(rg.bar + s * 8, par);
    const uint32_t a = s * WRing<kNS, kR, kPS>::kStageBytes + (i % kPS) * kStepBytes;
    const uint4 w0 = lds128(woff + a);
    const uint32_t s0 = lds8(soff + a), s08 = lds8(soff + a + 1);   
    compute_step_b(w0, s0, s08, xb[i & 1], acc0);
    if constexpr (kNS == 2) {
      const uint4 w1 = lds128(woff + a + WRing<kNS, kR, kPS>::kSlabBytesS);
      const uint32_t s1 = lds8(soff + a + WRing<kNS, kR, kPS>::kSlabBytesS), s18 = lds8(soff + a + WRing<kNS, kR, kPS>::kSlabBytesS + 1);
      compute_step_b(w1, s1, s18, xb[i & 1], acc1);
    }
    if (i % kPS == kPS - 1) {
      const int p = pc + kR;   
      if (lane == 0) {
        if (p < kPieces) rg.issue(s, cur.sp0 + p * (kPS * kStepBytes), cur.sp1 + p * (kPS * kStepBytes));
        else {
          const uint8_t* q0; const uint8_t* q1;
          if (nxt_w(q0, q1)) rg.issue(s, q0 + (p - kPieces) * (kPS * kStepBytes), q1 + (p - kPieces) * (kPS * kStepBytes));
        }
      }
    }
    if (i + 2 < kSteps) load_x<kCoh>(xb[i & 1], cur.xg + (i + 2) * 64, t);
  }
}
template <int kPairs, bool kParallelTables, bool kSvcAll>   
__global__ void __launch_bounds__(kSvcThreads, 3)
okc_moe_svc_kernel(const uint8_t* __restrict__ wbase, const float* __restrict__ gs_eff,
                   const uint16_t* __restrict__ xin, void* __restrict__ out,
                   const int* __restrict__ grp_expert, const int* __restrict__ grp_count,
                   const int* __restrict__ grp_pairs, const int* __restrict__ n_groups_ptr,
                   int* __restrict__ unit_ctr, int wait_entry, int self_route,
                   const int* __restrict__ topk_ids, int numel, int local_start, int local_count,
                   const uint8_t* __restrict__ wbase2, const float* __restrict__ gs_eff2, void* __restrict__ out2,
                   int* __restrict__ exp_ctr) {
  constexpr bool kK1 = true;
  constexpr int kR = 2;
  constexpr int kPS = (kPairs == 1) ? 4 : 2;
  constexpr int kNS = kPairs;
  constexpr uint32_t kRingWarpBytes = kR * kNS * kPS * kStepBytes;
  extern __shared__ __align__(128) uint8_t ring_smem[];   
  __shared__ __align__(8) uint64_t s_bar[kThreads / 32][kR];
  __shared__ float red[8 * kPairs][32][4];
  __shared__ int s_ustart[(kSvcAll ? 2 : 1) * OKC_MAX_GROUPS + 1];   
  __shared__ int s_ustart2[OKC_MAX_GROUPS + 1];   
  __shared__ int s_off[OKC_MAX_GROUPS];
  __shared__ int s_cnt[OKC_MAX_GROUPS];
  __shared__ int s_cf[2][8];   
  __shared__ int s_seq[2];     
  __shared__ int s_go[2];      
  __shared__ int s_pr[2][8];                      
  __shared__ __align__(8) unsigned long long s_wp[2][8];   
  __shared__ Routing rt;       
  constexpr int kUnitsPerGroup = (kPairs == 1) ? 128 : 256;   
  constexpr int kUnitsPerGroup2 = 128;                         
  constexpr int kSlabsPerExpert = 512;
  constexpr int kSteps = (kPairs == 2) ? 8 : 32;      
  constexpr int kSteps2 = (kPairs == 1) ? 16 : 8;     
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2;
  const bool svc = (warp == 8);
  int rid[4] = {0, 0, 0, 0};   
  if constexpr (kRtr && kSvcAll) {
    if (self_route && tid < 32) {
#pragma unroll
      for (int s = 0; s < 4; ++s) if (lane + 32 * s < numel) rid[s] = __ldg(topk_ids + lane + 32 * s);
    }
  }
  pdl_trigger();
  int u0 = 0;   
  if constexpr (kSvcAll) {   
    if (tid == kThreads) { if (wait_entry) pdl_wait(); u0 = atomicAdd(unit_ctr, 1); }
  } else {   
    if (tid == kThreads) u0 = atomicAdd(unit_ctr, 1);
  }
  if (self_route && !svc) {
    if constexpr (kSvcAll) {   
      if constexpr (kRtr) { if (numel <= 128) route_cta128_nb<kThreads>(rid, numel, local_start, local_count, rt); else route_cta_nb<kThreads>(topk_ids, numel, local_start, local_count, rt); }
      else route_cta_nb<kThreads>(topk_ids, numel, local_start, local_count, rt);
    } else {   
      if constexpr (!kTfn) route_cta_nb<kThreads>(topk_ids, numel, local_start, local_count, rt);
    }
  }
  if constexpr (kTfn && !kSvcAll) {   
    if (self_route && tid == kThreads) { while (ld_acquire_gpu(&g_rt_wide_flag) == 0u) __nanosleep(64); }
  }
  if (wait_entry) pdl_wait();
  __syncthreads();   
  const Routing* __restrict__ grt = reinterpret_cast<const Routing*>(g_rt_wide);
  auto rt_ng = [&]() -> int { if constexpr (kSvcAll || !kTfn) return rt.ng; else return __ldg(&grt->ng); };
  auto rt_gcnt = [&](int i) -> int { if constexpr (kSvcAll || !kTfn) return rt.gcnt[i]; else return __ldg(grt->gcnt + i); };
  auto rt_gexp = [&](int i) -> int { if constexpr (kSvcAll || !kTfn) return rt.gexp[i]; else return __ldg(grt->gexp + i); };
  auto rt_pair = [&](int i) -> int { if constexpr (kSvcAll || !kTfn) return (int)rt.pairs[i]; else return (int)__ldg(grt->pairs + i); };
  const int n_groups = self_route ? rt_ng() : __ldg(n_groups_ptr);
  int n1 = 0, n_units = 0;   
  if constexpr (kParallelTables) {
  if (svc) {
    if constexpr (kSvcAll) {   
    const bool all = svc_all(numel);   
    const int c = (lane < n_groups) ? (self_route ? rt_gcnt(lane) : __ldg(grp_count + lane)) : 0;
    const int r = all ? c : (c % kWideN);   
    const bool mine = (lane < n_groups) && (r > 0) && (all || r <= kSmallMaxN);
    const int nsub = mine ? ((r + kSmallMaxN - 1) / kSmallMaxN) : 0;   
    const unsigned below = (1u << lane) - 1u;
    int before = 0, nblk = 0;   
#pragma unroll
    for (int bit = 0; bit < 5; ++bit) {
      const unsigned bb = __ballot_sync(0xffffffffu, (nsub >> bit) & 1);
      before += __popc(bb & below) << bit;
      nblk += __popc(bb) << bit;
    }
    if (mine) {   
      const int word = lane | (nsub << 8) | (before << 16);
      for (int s = 0; s < nsub; ++s) s_ustart[before + s] = word;
    }
    if (lane < n_groups) {
      s_ustart2[lane] = before * kUnitsPerGroup2;
      s_off[lane] = c - r;
      s_cnt[lane] = r;
    }
    if (lane == 0) {
      n1 = nblk * kUnitsPerGroup;
      n_units = n1 + nblk * kUnitsPerGroup2;
      s_ustart2[n_groups] = n_units - n1;   
      s_seq[0] = -1; s_seq[1] = -1; s_go[0] = -1; s_go[1] = -1;
    }
    __syncwarp();   
    } else {   
    const int c = (lane < n_groups) ? (self_route ? rt_gcnt(lane) : __ldg(grp_count + lane)) : 0;
    const int r = c % kWideN;
    const bool mine = (lane < n_groups) && (r > 0 && r <= kSmallMaxN);
    const unsigned bal = __ballot_sync(0xffffffffu, mine);
    const int before = __popc(bal & ((1u << lane) - 1u));
    if (mine) s_ustart[before] = lane;   
    if (lane < n_groups) {
      s_ustart2[lane] = before * kUnitsPerGroup2;
      s_off[lane] = c - r;
      s_cnt[lane] = r;
    }
    if (lane == 0) {
      n1 = __popc(bal) * kUnitsPerGroup;
      n_units = n1 + __popc(bal) * kUnitsPerGroup2;
      s_ustart[n_groups] = n1;
      s_ustart2[n_groups] = n_units - n1;
      s_seq[0] = -1; s_seq[1] = -1; s_go[0] = -1; s_go[1] = -1;
    }
    __syncwarp();   
    }
  }
  } else {
  if (tid == kThreads) {   
    int acc_u = 0, acc_u2 = 0;
    for (int gi = 0; gi < n_groups; ++gi) {
      const int c = self_route ? rt_gcnt(gi) : __ldg(grp_count + gi);
      const int r = c % kWideN;
      s_ustart[gi] = acc_u;
      s_ustart2[gi] = acc_u2;
      s_off[gi] = c - r;
      s_cnt[gi] = r;
      const bool mine = (r > 0 && r <= kSmallMaxN);
      acc_u += mine ? kUnitsPerGroup : 0;
      acc_u2 += mine ? kUnitsPerGroup2 : 0;
    }
    s_ustart[n_groups] = acc_u;
    s_ustart2[n_groups] = acc_u2;
    n1 = acc_u;
    n_units = acc_u + acc_u2;   
    s_seq[0] = -1; s_seq[1] = -1; s_go[0] = -1; s_go[1] = -1;
  }
  }
  auto pair_row = [&](int gi, int N, int n, int po) {   
    if constexpr (kSvcAll) {
    return self_route ? rt_pair(gi * kRoutePairs + s_off[gi] + po + min(n, N - 1))
                      : __ldg(grp_pairs + gi * OKC_MAX_PAIRS + s_off[gi] + po + min(n, N - 1));
    } else {
    return self_route ? rt_pair(gi * kRoutePairs + s_off[gi] + min(n, N - 1))
                      : __ldg(grp_pairs + gi * OKC_MAX_PAIRS + s_off[gi] + min(n, N - 1));
    }
  };
  auto decode_cta = [&](int u, CF& F, int hgi, bool hk2) {
    F.id = u;
    F.valid = (u < n_units);
    F.gi = 0; F.j = 0; F.e = 0; F.N = 1; F.k2u = 0; F.gse = 0u; F.po = 0; F.mul = 1;
    if (!F.valid) return;
    F.k2u = (u >= n1);   
    const int uu = F.k2u ? u - n1 : u;
    int gi;
    if constexpr (kParallelTables) {   
      static_assert(kUnitsPerGroup == 128 && kUnitsPerGroup2 == 128, "compact service map requires uniform 128-unit groups");
      if constexpr (kSvcAll) {   
      const int m = s_ustart[uu >> 7];   
      gi = m & 0xff;
      const int ns = (m >> 8) & 0x1f;
      const int q = uu - ((m >> 16) << 7);   
      F.j = (ns == 1) ? q : ((ns == 2) ? (q >> 1) : (q / ns));   
      F.po = (q - F.j * ns) * kSmallMaxN;
      F.mul = ns;
      } else {   
      gi = s_ustart[uu >> 7];
      F.j = uu & 127;
      }
    } else {
      const int* ust = F.k2u ? s_ustart2 : s_ustart;
      gi = ((F.k2u != 0) == hk2) ? hgi : 0;   
      while (gi + 1 < n_groups && ust[gi + 1] <= uu) ++gi;
      F.j = uu - ust[gi];
    }
    F.gi = gi;
    F.e = self_route ? rt_gexp(gi) : __ldg(grp_expert + gi);
    F.N = s_cnt[gi];
    if constexpr (kSvcAll) { if (F.mul > 1) F.N = min(kSmallMaxN, F.N - F.po); }   
    F.gse = __float_as_uint(__ldg((F.k2u ? gs_eff2 : gs_eff) + F.e));
  };
  auto need_units = [&](const CF& F) -> unsigned { if constexpr (kSvcAll) return (unsigned)(kUnitsPerGroup * F.mul); else return (unsigned)kUnitsPerGroup; };
  auto wptrs = [&](const CF& F, const uint8_t*& p0, const uint8_t*& p1) {
    const uint8_t* ebase = F.k2u ? wbase2 + (size_t)F.e * 256 * kSlabBytes : wbase + (size_t)F.e * kSlabsPerExpert * kSlabBytes;
    if constexpr (kPairs == 1) {
      int slab, q, steps;
      const int wq = warp & 3;
      if (F.k2u) { slab = 2 * F.j + (warp >> 2); q = wq; steps = kSteps2; }                            
      else { slab = ((warp < 4) ? 0 : 256) + 2 * F.j + (wq >> 1); q = wq & 1; steps = kSteps; }        
      p0 = ebase + (size_t)slab * kSlabBytes + (size_t)q * steps * kStepBytes;
      p1 = p0;
    } else {
      const int q = warp;
      int slab0, slab1;
      if (F.k2u) { slab0 = 2 * F.j; slab1 = 2 * F.j + 1; }
      else { slab0 = F.j; slab1 = 256 + F.j; }
      p0 = ebase + (size_t)slab0 * kSlabBytes + (size_t)q * kSteps * kStepBytes;
      p1 = ebase + (size_t)slab1 * kSlabBytes + (size_t)q * kSteps * kStepBytes;
    }
  };
  auto derive = [&](const CF& F, SUnit& U) {
    U.id = F.id; U.gi = F.gi; U.j = F.j; U.e = F.e; U.N = F.N; U.valid = F.valid; U.k2u = F.k2u; U.gate = F.gse;
    if (!U.valid) return;
    const int pr = pair_row(F.gi, F.N, g, F.po);
    const uint16_t* xrow = F.k2u ? reinterpret_cast<const uint16_t*>(out) + (size_t)pr * kKDim
                                 : xin + (size_t)(pr >> 3) * kKDim;
    wptrs(F, U.sp0, U.sp1);
    if constexpr (kPairs == 1) {
      const int wq = warp & 3;
      int q, steps;
      if (F.k2u) { q = wq; steps = kSteps2; }
      else { q = wq & 1; steps = kSteps; }
      U.xg = xrow + q * steps * 64;
    } else {
      U.xg = xrow + warp * kSteps * 64;
    }
  };
  auto derive2 = [&](const CF& F, SUnit& U, int bb) {
    U.id = F.id; U.gi = F.gi; U.j = F.j; U.e = F.e; U.N = F.N; U.valid = F.valid; U.k2u = F.k2u; U.gate = F.gse;
    if (!U.valid) return;
    const int pr = s_pr[bb][g];
    const uint16_t* xrow = F.k2u ? reinterpret_cast<const uint16_t*>(out) + (size_t)pr * kKDim
                                 : xin + (size_t)(pr >> 3) * kKDim;
    U.sp0 = reinterpret_cast<const uint8_t*>(s_wp[bb][warp]);
    U.sp1 = U.sp0;
    const int wq = warp & 3;
    int q, steps;
    if (F.k2u) { q = wq; steps = kSteps2; }
    else { q = wq & 1; steps = kSteps; }
    U.xg = xrow + q * steps * 64;
  };
  auto publish_fields = [&](const CF& F, int b) {
    s_cf[b][0] = F.id; s_cf[b][1] = F.gi; s_cf[b][2] = F.j; s_cf[b][3] = F.e;
    s_cf[b][4] = F.N; s_cf[b][5] = F.valid; s_cf[b][6] = F.k2u; s_cf[b][7] = (int)F.gse;
  };
  auto aux_pr = [&](const CF& F, int b, int gq) { s_pr[b][gq] = F.valid ? pair_row(F.gi, F.N, gq, F.po) : 0; };
  auto aux_wp = [&](const CF& F, int b, int w) {   
    if (!F.valid) { s_wp[b][w] = 0ull; return; }
    const uint8_t* ebase = F.k2u ? wbase2 + (size_t)F.e * 256 * kSlabBytes : wbase + (size_t)F.e * kSlabsPerExpert * kSlabBytes;
    int slab, q, steps;
    const int wq = w & 3;
    if (F.k2u) { slab = 2 * F.j + (w >> 2); q = wq; steps = kSteps2; }                            
    else { slab = ((w < 4) ? 0 : 256) + 2 * F.j + (wq >> 1); q = wq & 1; steps = kSteps; }        
    s_wp[b][w] = reinterpret_cast<unsigned long long>(ebase + (size_t)slab * kSlabBytes + (size_t)q * steps * kStepBytes);
  };
  auto publish_seq = [&](int b, int seq) {
    __threadfence_block();
    *reinterpret_cast<volatile int*>(&s_seq[b]) = seq;
  };
  static_assert(kPairs == 1, "r6 v55: the descriptor-side derive is written for the kPairs-1 layout");
  auto fetch = [&](CF& F, int b) {
    F.id = s_cf[b][0]; F.gi = s_cf[b][1]; F.j = s_cf[b][2]; F.e = s_cf[b][3];
    F.N = s_cf[b][4]; F.valid = s_cf[b][5]; F.k2u = s_cf[b][6]; F.gse = (unsigned)s_cf[b][7];
  };
  WRing<kNS, kR, kPS> rg;
  if (!svc) {
    rg.base = smem_u32(ring_smem) + warp * kRingWarpBytes;
    rg.bar = smem_u32(&s_bar[warp][0]);
    rg.stage = 0;
    rg.par = 0;
    rg.pol = policy_evict_first();
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < kR; ++r) mbar_init(rg.bar + r * 8, 1u);
      fence_barrier_init();
    }
  }
  CF cur_s, nxt_s;   
  int nid = 0;       
  if (tid == kThreads) {
    decode_cta(u0, cur_s, 0, false);
    if (cur_s.valid) {
      if constexpr (!(kC18Jit && kSvcAll)) nid = atomicAdd(unit_ctr, 1);   
      if (cur_s.k2u) {   
        unsigned v = ld_acquire_gpu(exp_ctr + cur_s.e);
        while (v < need_units(cur_s)) { __nanosleep(128); v = ld_acquire_gpu(exp_ctr + cur_s.e); }   
      }
      s_go[0] = 0;   
    } else if (u0 == n_units + (int)gridDim.x - 1) {
      *unit_ctr = 0;   
    }
    publish_fields(cur_s, 0);
    for (int q = 0; q < 8; ++q) { aux_pr(cur_s, 0, q); aux_wp(cur_s, 0, q); }
    publish_seq(0, 0);
  }
  __syncthreads();   
  if (svc) {
    int b = 0, seq = 0;
    int nvalid = __shfl_sync(0xffffffffu, cur_s.valid, 0);
    while (nvalid) {
      int nn = 0;
      int go = 1;   
      if (lane == 0) {
        if constexpr (kC18Jit && kSvcAll) nid = atomicAdd(unit_ctr, 1);   
        decode_cta(nid, nxt_s, cur_s.gi, cur_s.k2u);
        publish_fields(nxt_s, b ^ 1);
      }
      {   
        CF A;
        A.id = 0; A.gse = 0u; A.mul = 1;
        A.valid = __shfl_sync(0xffffffffu, nxt_s.valid, 0); A.k2u = __shfl_sync(0xffffffffu, nxt_s.k2u, 0);
        A.gi = __shfl_sync(0xffffffffu, nxt_s.gi, 0); A.N = __shfl_sync(0xffffffffu, nxt_s.N, 0);
        A.j = __shfl_sync(0xffffffffu, nxt_s.j, 0); A.e = __shfl_sync(0xffffffffu, nxt_s.e, 0);
        if constexpr (kSvcAll) A.po = __shfl_sync(0xffffffffu, nxt_s.po, 0); else A.po = 0;   
        if (lane < 8) { aux_pr(A, b ^ 1, lane); aux_wp(A, b ^ 1, lane); }
        __syncwarp();
      }
      if (lane == 0) {
        publish_seq(b ^ 1, seq + 1);   
        if constexpr (!(kC18Jit && kSvcAll)) { if (nxt_s.valid) nn = atomicAdd(unit_ctr, 1); }   
        if (nxt_s.valid && nxt_s.k2u) {
          const unsigned need = need_units(nxt_s) - ((!cur_s.k2u && cur_s.e == nxt_s.e) ? 1u : 0u);   
          go = (ld_acquire_gpu(exp_ctr + nxt_s.e) >= need) ? 1 : 0;
          if (go) { __threadfence_block(); *reinterpret_cast<volatile int*>(&s_go[b ^ 1]) = seq + 1; }
        }
      }
      __syncwarp();
      bar_sync_2_288();   
      nvalid = __shfl_sync(0xffffffffu, nxt_s.valid, 0);
      if (lane == 0) {
        { __threadfence(); atomicAdd(exp_ctr + cur_s.e, 1); }   
        if (nvalid && nxt_s.k2u && !go) {   
          unsigned v = ld_acquire_gpu(exp_ctr + nxt_s.e);
          while (v < need_units(nxt_s)) { __nanosleep(128); v = ld_acquire_gpu(exp_ctr + nxt_s.e); }   
          __threadfence_block(); *reinterpret_cast<volatile int*>(&s_go[b ^ 1]) = seq + 1;
        }
        if (!nvalid && nxt_s.id == n_units + (int)gridDim.x - 1) *unit_ctr = 0;   
      }
      if (!nvalid) break;
      cur_s = nxt_s; if constexpr (!(kC18Jit && kSvcAll)) nid = nn; b ^= 1; ++seq;
    }
    pdl_wait();
    return;
  }
  SUnit cur;
  int b = 0, seq = 0;
  {
    CF F;
    fetch(F, 0);
    if (!F.valid) { pdl_wait(); return; }
    derive2(F, cur, 0);
  }
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < kR; ++k) rg.issue((uint32_t)k, cur.sp0 + k * (kPS * kStepBytes), cur.sp1 + k * (kPS * kStepBytes));
  }
  for (;;) {
    auto nxt_w = [&](const uint8_t*& q0, const uint8_t*& q1) -> bool {
      while (*reinterpret_cast<volatile int*>(&s_seq[b ^ 1]) != seq + 1) { __nanosleep(32); }
      __threadfence_block();
      if (!s_cf[b ^ 1][5]) return false;   
      q0 = reinterpret_cast<const uint8_t*>(s_wp[b ^ 1][warp]);
      q1 = q0;
      return true;
    };
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    if (cur.k2u) stream_unit_nw<kSteps2, kNS, kR, kPS, true>(rg, cur, nxt_w, acc0, acc1, lane);
    else stream_unit_nw<kSteps, kNS, kR, kPS, false>(rg, cur, nxt_w, acc0, acc1, lane);
    if constexpr (kPairs == 1) {
      red[warp][lane][0] = acc0[0];
      red[warp][lane][1] = acc0[1];
      red[warp][lane][2] = acc0[2];
      red[warp][lane][3] = acc0[3];
    } else {
#pragma unroll
      for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[8 + warp][lane][r] = acc1[r]; }
    }
    bar_sync_1_256();   
    const int j = cur.j, N = cur.N, gi = cur.gi;
    const bool k2u = cur.k2u;
    const float gse = __uint_as_float(cur.gate);   
    if (!k2u) {
      if constexpr (kPairs == 1) {
        const int n = tid >> 5, c = tid & 31, r = c & 15, h = c >> 4;
        const int ln = (r & 7) * 4 + (n >> 1), rg_ = (r >> 3) * 2 + (n & 1);
        float gate = red[2 * h][ln][rg_] + red[2 * h + 1][ln][rg_];
        float up = red[4 + 2 * h][ln][rg_] + red[5 + 2 * h][ln][rg_];
        if (n < N) {
          gate *= gse; up *= gse;
          const float v = silu_f32(gate) * up;
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)s_pr[b][n] * kKDim + j * 32 + c] = __float2bfloat16(v);   
        }
      } else if (tid < 128) {
        const int n = tid >> 4, r = tid & 15;
        const int ln = (r & 7) * 4 + (n >> 1), rg_ = (r >> 3) * 2 + (n & 1);
        float gate = 0.f, up = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { gate += red[w][ln][rg_]; up += red[8 + w][ln][rg_]; }
        if (n < N) {
          gate *= gse; up *= gse;
          const float v = silu_f32(gate) * up;
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pair_row(gi, N, n) * kKDim + j * 16 + r] = __float2bfloat16(v);
        }
      }
    } else {
      if constexpr (kPairs == 1) {
        const int n = tid >> 5, c = tid & 31, r = c & 15, h = c >> 4;
        const int ln = (r & 7) * 4 + (n >> 1), rg_ = (r >> 3) * 2 + (n & 1);
        const float y = red[4 * h][ln][rg_] + red[4 * h + 1][ln][rg_] + red[4 * h + 2][ln][rg_] + red[4 * h + 3][ln][rg_];
        if (n < N) reinterpret_cast<__nv_bfloat16*>(out2)[(size_t)s_pr[b][n] * kKDim + j * 32 + c] = __float2bfloat16(y * gse);   
      } else {
        const int n = tid >> 5, r = tid & 31, hs = r >> 4, rr = r & 15;   
        const int ln = (rr & 7) * 4 + (n >> 1), rg_ = (rr >> 3) * 2 + (n & 1);
        float y = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) y += red[hs * 8 + w][ln][rg_];
        if (n < N) reinterpret_cast<__nv_bfloat16*>(out2)[(size_t)pair_row(gi, N, n) * kKDim + j * 32 + r] = __float2bfloat16(y * gse);
      }
    }
    bar_sync_2_288();   
    {
      CF F;
      fetch(F, b ^ 1);
      if (!F.valid) break;
      if (F.k2u) {   
        while (*reinterpret_cast<volatile int*>(&s_go[b ^ 1]) != seq + 1) { __nanosleep(32); }
        __threadfence_block();
      }
      derive2(F, cur, b ^ 1);
    }
    b ^= 1;
    ++seq;
  }
  pdl_wait();
}
static bool svc_attrs_set = false;
template <int kPairs, bool kParallelTables, bool kSvcAll>
void launch_svc(const okc::Tensor& w, const okc::Tensor& gs_eff, const okc::Tensor& xin, okc::Tensor& out,
                const okc::Tensor& grp_expert, const okc::Tensor& grp_count, const okc::Tensor& grp_pairs,
                const okc::Tensor& n_groups, const okc::Tensor& ctr, int grid, int wait_entry,
                int self_route, const okc::Tensor& topk_ids, int local_start, int local_count,
                const okc::Tensor& w2, const okc::Tensor& gs2, okc::Tensor& out2, const okc::Tensor& ectr) {
  auto stream = okc::current_stream();
  constexpr int kR = 2;
  constexpr int kSmem = (kThreads / 32) * kR * kPairs * ((kPairs == 1) ? 4 : 2) * kStepBytes;   
  if (!svc_attrs_set) {
    auto e = cudaFuncSetAttribute(okc_moe_svc_kernel<kPairs, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    TORCH_CHECK(e == cudaSuccess, "okc_moe_svc serial smem attribute: ", cudaGetErrorString(e));
    e = cudaFuncSetAttribute(okc_moe_svc_kernel<kPairs, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    TORCH_CHECK(e == cudaSuccess, "okc_moe_svc parallel (all pairs) smem attribute: ", cudaGetErrorString(e));
    e = cudaFuncSetAttribute(okc_moe_svc_kernel<kPairs, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    TORCH_CHECK(e == cudaSuccess, "okc_moe_svc parallel (trailing pairs) smem attribute: ", cudaGetErrorString(e));
    svc_attrs_set = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kSvcThreads);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_moe_svc_kernel<kPairs, kParallelTables, kSvcAll>,
      (const uint8_t*)w.data_ptr(), gs_eff.data_ptr<float>(), (const uint16_t*)xin.data_ptr(),
      (void*)out.data_ptr(), grp_expert.data_ptr<int>(), grp_count.data_ptr<int>(),
      grp_pairs.data_ptr<int>(), n_groups.data_ptr<int>(), ctr.data_ptr<int>(), wait_entry,
      self_route, topk_ids.data_ptr<int>(), (int)topk_ids.numel(), local_start, local_count,
      (const uint8_t*)w2.data_ptr(), gs2.data_ptr<float>(), (void*)out2.data_ptr(), ectr.data_ptr<int>());
  TORCH_CHECK(err == cudaSuccess, "okc_moe_svc launch failed: ", cudaGetErrorString(err));
}
constexpr int kWD = 4;   
template <int kSteps, bool kCoh = false>
__device__ __forceinline__ void warp_slab(const uint8_t* __restrict__ slab, int q,
                                          const uint16_t* __restrict__ xrow, float* acc, int lane) {
  const int t = lane & 3;
  const uint8_t* sp = slab + q * kSteps * kStepBytes;
  const uint16_t* xg = xrow + q * kSteps * 64;
  constexpr int kSG = 2;   
  constexpr int kPre = (kWD < kSteps) ? kWD : kSteps;
  uint4 wq[kWD];
  uint2 sg[kSG];   
#pragma unroll
  for (int i = 0; i < kPre; ++i) {
    wq[i] = __ldcs(reinterpret_cast<const uint4*>(sp + ((i) >> 2) * 2304 + ((i) & 3) * 512 + lane * 16));
    if ((i & 3) == 0) sg[((i) >> 2) % kSG] = __ldcs(reinterpret_cast<const uint2*>(sp + ((i) >> 2) * 2304 + 2048 + lane * 8));
  }
  XStep xb[2];
  load_x<kCoh>(xb[0], xg, t);
  if (kSteps > 1) load_x<kCoh>(xb[1], xg + 64, t);
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const uint2& gw = sg[(i >> 2) % kSG];
    const uint32_t s32 = (i & 2) ? gw.y : gw.x;   
    compute_step(wq[i % kWD], make_uint2(s32, s32), xb[i & 1], acc, t, 0x4040u + 0x0202u * (i & 1));   
    if (i + kWD < kSteps) {
      wq[i % kWD] = __ldcs(reinterpret_cast<const uint4*>(sp + ((i + kWD) >> 2) * 2304 + ((i + kWD) & 3) * 512 + lane * 16));
      if (((i + kWD) & 3) == 0) sg[((i + kWD) >> 2) % kSG] = __ldcs(reinterpret_cast<const uint2*>(sp + ((i + kWD) >> 2) * 2304 + 2048 + lane * 8));
    }
    if (i + 2 < kSteps) load_x<kCoh>(xb[i & 1], xg + (i + 2) * 64, t);
  }
}
constexpr int kWD2 = 3;   
template <int kSteps, bool kCoh = false>
__device__ __forceinline__ void warp_slab2(const uint8_t* __restrict__ slab0, const uint8_t* __restrict__ slab1, int q,
                                           const uint16_t* __restrict__ xrow, float* acc0, float* acc1, int lane) {
  const int g = lane >> 2, t = lane & 3;
  const uint32_t selg = 0x4040u + 0x0202u * (t & 1);
  const uint8_t* sp0 = slab0 + q * kSteps * kStepBytes;
  const uint8_t* sp1 = slab1 + q * kSteps * kStepBytes;
  const uint16_t* xg = xrow + q * kSteps * 64;
  constexpr int kPre = (kWD2 < kSteps) ? kWD2 : kSteps;
  uint4 wq0[kWD2], wq1[kWD2];
  uint2 sq0[kWD2], sq1[kWD2];
#pragma unroll
  for (int i = 0; i < kPre; ++i) {
    wq0[i] = __ldcs(reinterpret_cast<const uint4*>(sp0 + i * kStepBytes + lane * 16));
    sq0[i] = __ldcs(reinterpret_cast<const uint2*>(sp0 + i * kStepBytes + 512 + g * 8));
    wq1[i] = __ldcs(reinterpret_cast<const uint4*>(sp1 + i * kStepBytes + lane * 16));
    sq1[i] = __ldcs(reinterpret_cast<const uint2*>(sp1 + i * kStepBytes + 512 + g * 8));
  }
  XStep xb[2];
  load_x<kCoh>(xb[0], xg, t);
  if (kSteps > 1) load_x<kCoh>(xb[1], xg + 64, t);
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    compute_step(wq0[i % kWD2], sq0[i % kWD2], xb[i & 1], acc0, t, selg);
    compute_step(wq1[i % kWD2], sq1[i % kWD2], xb[i & 1], acc1, t, selg);
    if (i + kWD2 < kSteps) {
      wq0[i % kWD2] = __ldcs(reinterpret_cast<const uint4*>(sp0 + (i + kWD2) * kStepBytes + lane * 16));
      sq0[i % kWD2] = __ldcs(reinterpret_cast<const uint2*>(sp0 + (i + kWD2) * kStepBytes + 512 + g * 8));
      wq1[i % kWD2] = __ldcs(reinterpret_cast<const uint4*>(sp1 + (i + kWD2) * kStepBytes + lane * 16));
      sq1[i % kWD2] = __ldcs(reinterpret_cast<const uint2*>(sp1 + (i + kWD2) * kStepBytes + 512 + g * 8));
    }
    if (i + 2 < kSteps) load_x<kCoh>(xb[i & 1], xg + (i + 2) * 64, t);
  }
}
template <int kSteps, bool kCoh = false>
__device__ __forceinline__ void warp_slab_b(const uint8_t* __restrict__ slab, int q,
                                          const uint16_t* __restrict__ xrow, float* acc, int lane) {
  const int t = lane & 3;
  const uint8_t* sp = slab + q * kSteps * kStepBytes;
  const uint16_t* xg = xrow + q * kSteps * 64;
  constexpr int kD = 6;   
  constexpr int kSQ = 3;   
  constexpr int kPre = (kD < kSteps) ? kD : kSteps;
  uint4 wq[kD];
  uint2 sq[kSQ];   
#pragma unroll
  for (int i = 0; i < kPre; ++i) {
    wq[i] = __ldcs(reinterpret_cast<const uint4*>(sp + ((i) >> 2) * 2304 + ((i) & 3) * 512 + lane * 16));
    if ((i & 3) == 0) sq[((i) >> 2) % kSQ] = __ldcs(reinterpret_cast<const uint2*>(sp + ((i) >> 2) * 2304 + 2048 + lane * 8));
  }
  XStep xb[2];
  load_x<kCoh>(xb[0], xg, t);
  if (kSteps > 1) load_x<kCoh>(xb[1], xg + 64, t);
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const uint32_t s32 = (i & 2) ? sq[(i >> 2) % kSQ].y : sq[(i >> 2) % kSQ].x;   
    if (i & 1) compute_step_u16h(wq[i % kD], s32, xb[i & 1], acc);
    else compute_step_u16(wq[i % kD], s32, xb[i & 1], acc);
    if (i + kD < kSteps) {
      wq[i % kD] = __ldcs(reinterpret_cast<const uint4*>(sp + ((i + kD) >> 2) * 2304 + ((i + kD) & 3) * 512 + lane * 16));
      if (((i + kD) & 3) == 0) sq[((i + kD) >> 2) % kSQ] = __ldcs(reinterpret_cast<const uint2*>(sp + ((i + kD) >> 2) * 2304 + 2048 + lane * 8));
    }
    if (i + 2 < kSteps) load_x<kCoh>(xb[i & 1], xg + (i + 2) * 64, t);
  }
}
template <int kSteps, bool kCoh = false>
__device__ __forceinline__ void warp_slab2_b(const uint8_t* __restrict__ slab0, const uint8_t* __restrict__ slab1, int q,
                                           const uint16_t* __restrict__ xrow, float* acc0, float* acc1, int lane) {
  const int g = lane >> 2, t = lane & 3;
  const uint8_t* sp0 = slab0 + q * kSteps * kStepBytes;
  const uint8_t* sp1 = slab1 + q * kSteps * kStepBytes;
  const uint16_t* xg = xrow + q * kSteps * 64;
  constexpr int kPre = (kWD2 < kSteps) ? kWD2 : kSteps;
  uint4 wq0[kWD2], wq1[kWD2];
  uint32_t sq0[kWD2], sq1[kWD2];   
#pragma unroll
  for (int i = 0; i < kPre; ++i) {
    wq0[i] = __ldcs(reinterpret_cast<const uint4*>(sp0 + i * kStepBytes + lane * 16));
    sq0[i] = __ldcs(reinterpret_cast<const unsigned short*>(sp0 + i * kStepBytes + 512 + 2 * lane));
    wq1[i] = __ldcs(reinterpret_cast<const uint4*>(sp1 + i * kStepBytes + lane * 16));
    sq1[i] = __ldcs(reinterpret_cast<const unsigned short*>(sp1 + i * kStepBytes + 512 + 2 * lane));
  }
  XStep xb[2];
  load_x<kCoh>(xb[0], xg, t);
  if (kSteps > 1) load_x<kCoh>(xb[1], xg + 64, t);
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    compute_step_u16(wq0[i % kWD2], sq0[i % kWD2], xb[i & 1], acc0);
    compute_step_u16(wq1[i % kWD2], sq1[i % kWD2], xb[i & 1], acc1);
    if (i + kWD2 < kSteps) {
      wq0[i % kWD2] = __ldcs(reinterpret_cast<const uint4*>(sp0 + (i + kWD2) * kStepBytes + lane * 16));
      sq0[i % kWD2] = __ldcs(reinterpret_cast<const unsigned short*>(sp0 + (i + kWD2) * kStepBytes + 512 + 2 * lane));
      wq1[i % kWD2] = __ldcs(reinterpret_cast<const uint4*>(sp1 + (i + kWD2) * kStepBytes + lane * 16));
      sq1[i % kWD2] = __ldcs(reinterpret_cast<const unsigned short*>(sp1 + (i + kWD2) * kStepBytes + 512 + 2 * lane));
    }
    if (i + 2 < kSteps) load_x<kCoh>(xb[i & 1], xg + (i + 2) * 64, t);
  }
}
constexpr float kFoldEps = 1e-8f;
__device__ __forceinline__ unsigned ld_relaxed_gpu_u32(const int* p) {
  unsigned v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ float fold_bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float fold_bf16hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t fold_pack_bf16x2(float lo, float hi) {
  return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(lo)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(hi)) << 16);
}
template <int T, int kReleased, int kR>
__device__ __forceinline__ void fold_unit(int tk, const uint16_t* __restrict__ y, uint16_t* __restrict__ fout,
                                          const int* __restrict__ topk_ids, const float* __restrict__ topk_w,
                                          const uint16_t* __restrict__ pnw, int local_start, int local_count,
                                          int* __restrict__ exp_ctr, int* __restrict__ exp8, int* __restrict__ fin_ctr, const int* __restrict__ s_ecnt,
                                          float* __restrict__ scr, const Routing* __restrict__ rtp) {   
  static_assert(T == 256, "fold_unit: 16 columns per thread over 4096");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c0 = tid * 16;
  static_assert(kR == 2 || kR == 4, "fold_unit: 2 or 4 rows per L2 round trip");
  float* s_q = scr;                                
  float* s_rs = scr + 32;                          
  float* s_g = scr + 36;                           
  int* s_row = reinterpret_cast<int*>(scr + 44);   
  int* s_nlive = reinterpret_cast<int*>(scr + 52);
  const uint4* __restrict__ pw = reinterpret_cast<const uint4*>(pnw + c0);   
  int es = -1, fret = 0;
  if (warp == 0) {   
    if (lane < 8) {
      es = __ldg(topk_ids + tk * 8 + lane) - local_start;
      if ((unsigned)es >= (unsigned)local_count) es = -1;
    }
    bool summed = es >= 0;
    if (summed && rtp != nullptr) {
      const int gi = rtp->gidx[es];
      const int n = min(rtp->gcnt[gi], kSmallMaxN);
      const uint16_t* __restrict__ pp = rtp->pairs + gi * kRoutePairs;
      bool found = false;
#pragma unroll
      for (int r = 0; r < kSmallMaxN; ++r) found |= (r < n) && ((int)pp[r] == tk * 8 + lane);
      summed = found;
    }
    const unsigned bal = __ballot_sync(0xffffffffu, summed);
    if (summed) {
      const int k = __popc(bal & ((1u << lane) - 1u));
      s_row[k] = tk * 8 + lane;
      s_g[k] = __ldg(topk_w + tk * 8 + lane);
    }
    if (es >= 0) {
      {   
        while (ld_acquire_gpu(exp_ctr + es) < (unsigned)kReleased) { }
      }
      fret = atomicAdd(fin_ctr + es, 1);   
    }
    if (lane == 0) *s_nlive = __popc(bal);
  }
  __syncthreads();   
  const int nlive = *s_nlive;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  for (int g0 = 0; g0 < nlive; g0 += kR) {   
    uint4 r[kR][2];
#pragma unroll
    for (int k = 0; k < kR; ++k) {
      if (g0 + k < nlive) {
        const uint4* p = reinterpret_cast<const uint4*>(y + (size_t)s_row[g0 + k] * kKDim + c0);
        r[k][0] = __ldcg(p);
        r[k][1] = __ldcg(p + 1);
      } else {
        r[k][0] = make_uint4(0u, 0u, 0u, 0u);
        r[k][1] = r[k][0];
      }
    }
    const uint4 w0q = __ldg(pw), w1q = __ldg(pw + 1);   
    const uint32_t wp[8] = {w0q.x, w0q.y, w0q.z, w0q.w, w1q.x, w1q.y, w1q.z, w1q.w};
#pragma unroll
    for (int k = 0; k < kR; ++k) {
      const uint32_t rw[8] = {r[k][0].x, r[k][0].y, r[k][0].z, r[k][0].w, r[k][1].x, r[k][1].y, r[k][1].z, r[k][1].w};
      float q = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float vlo = fold_bf16lo(rw[i]) * (1.f + fold_bf16lo(wp[i])), vhi = fold_bf16hi(rw[i]) * (1.f + fold_bf16hi(wp[i]));
        q += vlo * vlo + vhi * vhi;
      }
      q += __shfl_xor_sync(0xffffffffu, q, 16);
      q += __shfl_xor_sync(0xffffffffu, q, 8);
      q += __shfl_xor_sync(0xffffffffu, q, 4);
      q += __shfl_xor_sync(0xffffffffu, q, 2);
      q += __shfl_xor_sync(0xffffffffu, q, 1);
      if (lane == 0) s_q[k * 8 + warp] = q;
    }
    __syncthreads();
    if (tid < kR) {
      float tt = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tt += s_q[tid * 8 + w];
      s_rs[tid] = (g0 + tid < nlive) ? s_g[g0 + tid] * rsqrtf(tt * (1.f / kKDim) + kFoldEps) : 0.f;
    }
    __syncthreads();
    const uint4 w0a = __ldg(pw), w1a = __ldg(pw + 1);   
    const uint32_t wpa[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w1a.x, w1a.y, w1a.z, w1a.w};
#pragma unroll
    for (int k = 0; k < kR; ++k) {
      const float rs = s_rs[k];
      const uint32_t rw[8] = {r[k][0].x, r[k][0].y, r[k][0].z, r[k][0].w, r[k][1].x, r[k][1].y, r[k][1].z, r[k][1].w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[2 * i] += (fold_bf16lo(rw[i]) * (1.f + fold_bf16lo(wpa[i]))) * rs;
        acc[2 * i + 1] += (fold_bf16hi(rw[i]) * (1.f + fold_bf16hi(wpa[i]))) * rs;
      }
    }
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = fold_pack_bf16x2(acc[2 * i], acc[2 * i + 1]);
  uint4* dst = reinterpret_cast<uint4*>(fout + (size_t)tk * kKDim + c0);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
  if (es >= 0 && fret == s_ecnt[es] - 1) {   
    exp_ctr[es] = 0; fin_ctr[es] = 0;
    if (exp8 != nullptr) {
#pragma unroll
      for (int w = 0; w < 8; ++w) exp8[(es * 8 + w) * 32] = 0;
    }
  }
  __syncthreads();   
}
template <bool kK1, int kPairs, bool kFused>
__global__ void __launch_bounds__(kThreads, kFused ? 4 : 3)   
okc_moe_small_reg_kernel(const uint8_t* __restrict__ wbase, const float* __restrict__ gs_eff,
                     const uint16_t* __restrict__ xin, void* __restrict__ out,
                     const int* __restrict__ grp_expert, const int* __restrict__ grp_count,
                     const int* __restrict__ grp_pairs, const int* __restrict__ n_groups_ptr,
                     int* __restrict__ unit_ctr, int wait_entry, int self_route,
                     const int* __restrict__ topk_ids, int numel, int local_start, int local_count,
                     const uint8_t* __restrict__ wbase2, const float* __restrict__ gs_eff2, void* __restrict__ out2,
                     int* __restrict__ exp_ctr, int fused_flag,
                     const float* __restrict__ topk_w, const uint16_t* __restrict__ pnw, uint16_t* __restrict__ fout,
                     int* __restrict__ fin_ctr) {   
  constexpr bool fused = kFused;   
  (void)fused_flag;
  __shared__ float red[8 * kPairs][32][4];
  __shared__ int s_ustart[OKC_MAX_GROUPS + 1];
  __shared__ int s_ustart2[OKC_MAX_GROUPS + 1];   
  __shared__ int s_off[OKC_MAX_GROUPS];
  __shared__ int s_cnt[OKC_MAX_GROUPS];
  __shared__ int s_unit;
  __shared__ Routing rt;   
  __shared__ int s_ecnt[OKC_MAX_GROUPS];   
  constexpr int kUnitsPerGroup = (kK1 || kPairs == 1) ? 256 : 128;   
  constexpr int kUnitsPerGroup2 = (kPairs == 1) ? 256 : 128;           
  constexpr int kSlabsPerExpert = kK1 ? 512 : 256;
  constexpr int kSteps = (kPairs == 2) ? 8 : (kK1 ? 16 : 8);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2;
  pdl_trigger();
  if (self_route) {   
    if (numel <= 32) route_cta32<kThreads>(topk_ids, numel, local_start, local_count, rt);
    else route_cta<kThreads>(topk_ids, numel, local_start, local_count, rt);
  }
  if constexpr (kK1 && kPairs == 1 && kFused) {
    if (self_route && lane == 0 && (int)blockIdx.x < kUnitsPerGroup * rt.ng) {
      const int gi0 = (int)blockIdx.x / kUnitsPerGroup, j0 = (int)blockIdx.x - gi0 * kUnitsPerGroup;
      const int e0 = rt.gexp[gi0];
      const int slab0 = ((warp < 4) ? 0 : 256) + j0;
      const int q0 = warp & 3;
      prefetch_l2(wbase + ((size_t)e0 * kSlabsPerExpert + slab0) * kSlabBytes + (size_t)q0 * kSteps * kStepBytes, kWD * kStepBytes);
    }
  }
  if (wait_entry) pdl_wait();
  int n_groups;
  if (self_route) {
    n_groups = rt.ng;
  } else {
    n_groups = __ldg(n_groups_ptr);
  }
  if (tid == 0) {
    int acc_u = 0, acc_u2 = 0;
    for (int gi = 0; gi < n_groups; ++gi) {
      const int c = self_route ? rt.gcnt[gi] : __ldg(grp_count + gi);
      s_ustart[gi] = acc_u;
      s_ustart2[gi] = acc_u2;
      s_off[gi] = 0;
      s_cnt[gi] = min(c, kSmallMaxN);
      const bool mine = (c > 0);
      acc_u += mine ? kUnitsPerGroup : 0;
      acc_u2 += mine ? kUnitsPerGroup2 : 0;
    }
    s_ustart[n_groups] = acc_u;
    s_ustart2[n_groups] = acc_u2;
  }
  if constexpr (fused) {   
    if (tid < n_groups) {
      const int ee = self_route ? (int)rt.gexp[tid] : __ldg(grp_expert + tid);
      s_ecnt[ee] = self_route ? (int)rt.gcnt[tid] : __ldg(grp_count + tid);
    }
  }
  __syncthreads();
  const int n1 = s_ustart[n_groups];
  const int n12 = fused ? n1 + s_ustart2[n_groups] : n1;   
  const int n_units = fused ? n12 + (numel >> 3) : n12;   
  int pend = -1;   
  int* __restrict__ exp8 = exp_ctr + 2 * OKC_MAX_GROUPS;   
  bool first_unit = true;
  int pgi = 0; bool pk2 = false;   
  for (;;) {
    if (tid == 0) s_unit = (first_unit && (int)blockIdx.x < n_units) ? (int)blockIdx.x : (int)gridDim.x + atomicAdd(unit_ctr, 1);   
    __syncthreads();   
    pend = -1;
    const int u = s_unit;
    first_unit = false;
    if (u >= n_units) {
      if (u == max(n_units, (int)gridDim.x) + (int)gridDim.x - 1 - (fused ? (numel >> 3) : 0)) *unit_ctr = 0;   
      break;
    }
    if constexpr (fused) {
      if (u >= n12) {   
        fold_unit<kThreads, kUnitsPerGroup + kUnitsPerGroup2, 2>(u - n12, reinterpret_cast<const uint16_t*>(out2), fout, topk_ids, topk_w, pnw,
                                                             local_start, local_count, exp_ctr, exp8, fin_ctr, s_ecnt, &red[0][0][0],
                                                             self_route ? &rt : nullptr);   
        break;   
      }
    }
    const bool k2u = fused && (u >= n1);   
    const int uu = k2u ? u - n1 : u;
    const int* ust = k2u ? s_ustart2 : s_ustart;
    int gi = (k2u == pk2) ? pgi : 0;
    while (gi + 1 < n_groups && ust[gi + 1] <= uu) ++gi;
    pgi = gi; pk2 = k2u;
    const int j = uu - ust[gi];
    const int e = self_route ? rt.gexp[gi] : __ldg(grp_expert + gi);
    const int N = s_cnt[gi];
    const int* __restrict__ gp = grp_pairs + gi * OKC_MAX_PAIRS + s_off[gi];
    const uint16_t* __restrict__ rp = rt.pairs + gi * kRoutePairs + s_off[gi];
    auto pair_row = [&](int n) { return self_route ? (int)rp[min(n, N - 1)] : __ldg(gp + min(n, N - 1)); };
    const int pr = pair_row(g);
    const uint16_t* xrow = k2u ? reinterpret_cast<const uint16_t*>(out) + (size_t)pr * kKDim
                               : xin + (size_t)(kK1 ? (pr >> 3) : pr) * kKDim;
    const uint8_t* ebase = k2u ? wbase2 + (size_t)e * 256 * kSlabBytes : wbase + (size_t)e * kSlabsPerExpert * kSlabBytes;
    if constexpr (kPairs == 1) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      if (k2u) {
        if (lane == 0) { while (ld_acquire_gpu(exp8 + (e * 8 + warp) * 32) < 32u) __nanosleep(128); }   
        __syncwarp();   
        warp_slab<8, true>(ebase + (size_t)j * kSlabBytes, warp, xrow, acc, lane);
      } else {
        const int slab = kK1 ? ((warp < 4) ? j : 256 + j) : j;
        const int q = kK1 ? (warp & 3) : warp;
        warp_slab<kSteps>(ebase + (size_t)slab * kSlabBytes, q, xrow, acc, lane);
      }
      red[warp][lane][0] = acc[0];
      red[warp][lane][1] = acc[1];
      red[warp][lane][2] = acc[2];
      red[warp][lane][3] = acc[3];
    } else {
      float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
      if (k2u) {
        if (tid == 0) { while (ld_acquire_gpu(exp_ctr + e) < (unsigned)kUnitsPerGroup) __nanosleep(128); }
        __syncthreads();
        warp_slab2<8, true>(ebase + (size_t)(2 * j) * kSlabBytes, ebase + (size_t)(2 * j + 1) * kSlabBytes, warp, xrow, acc0, acc1, lane);
      } else {
        const int slab0 = kK1 ? j : 2 * j, slab1 = kK1 ? 256 + j : 2 * j + 1;
        warp_slab2<kSteps>(ebase + (size_t)slab0 * kSlabBytes, ebase + (size_t)slab1 * kSlabBytes, warp, xrow, acc0, acc1, lane);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[8 + warp][lane][r] = acc1[r]; }
    }
    __syncthreads();
    const float gse = __ldg((k2u ? gs_eff2 : gs_eff) + e);
    void* __restrict__ outu = k2u ? out2 : out;
    if (kK1 && !k2u) {
      if (tid < 128) {
        const int n = tid >> 4, r = tid & 15;
        const int ln = (r & 7) * 4 + (n >> 1), rg = (r >> 3) * 2 + (n & 1);
        float gate, up;
        if constexpr (kPairs == 1) {
          gate = red[0][ln][rg] + red[1][ln][rg] + red[2][ln][rg] + red[3][ln][rg];
          up = red[4][ln][rg] + red[5][ln][rg] + red[6][ln][rg] + red[7][ln][rg];
        } else {
          gate = 0.f; up = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) { gate += red[w][ln][rg]; up += red[8 + w][ln][rg]; }
        }
        if (n < N) {
          gate *= gse; up *= gse;
          const float v = silu_f32(gate) * up;
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pair_row(n) * kKDim + j * 16 + r] = __float2bfloat16(v);
        }
      }
    } else {
      if constexpr (kPairs == 1) {
        if (tid < 128) {
          const int n = tid >> 4, r = tid & 15;
          const int ln = (r & 7) * 4 + (n >> 1), rg = (r >> 3) * 2 + (n & 1);
          float y = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) y += red[w][ln][rg];
          if (n < N) reinterpret_cast<__nv_bfloat16*>(outu)[(size_t)pair_row(n) * kKDim + j * 16 + r] = __float2bfloat16(y * gse);
        }
      } else {
        const int n = tid >> 5, r = tid & 31, hs = r >> 4, rr = r & 15;   
        const int ln = (rr & 7) * 4 + (n >> 1), rg = (rr >> 3) * 2 + (n & 1);
        float y = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) y += red[hs * 8 + w][ln][rg];
        if (n < N) reinterpret_cast<__nv_bfloat16*>(outu)[(size_t)pair_row(n) * kKDim + j * 32 + r] = __float2bfloat16(y * gse);
      }
    }
    __syncthreads();
    if (fused && (tid == 32 || (tid == 33 && !k2u))) {   
      __threadfence();          
      if (tid == 32) atomicAdd(exp_ctr + e, 1);   
      else atomicAdd(exp8 + (e * 8 + (j >> 5)) * 32, 1);   
    }
  }
  pdl_wait();
}
template <bool kK1, int kPairs, bool kFused>
void launch_small_reg(const okc::Tensor& w, const okc::Tensor& gs_eff, const okc::Tensor& xin, okc::Tensor& out,
                  const okc::Tensor& grp_expert, const okc::Tensor& grp_count, const okc::Tensor& grp_pairs,
                  const okc::Tensor& n_groups, const okc::Tensor& ctr, int grid, int wait_entry,
                  int self_route, const okc::Tensor& topk_ids, int local_start, int local_count,
                  const okc::Tensor& w2, const okc::Tensor& gs2, okc::Tensor& out2, const okc::Tensor& ectr, int fused,
                  const okc::Tensor& topk_w, const okc::Tensor& pnw, okc::Tensor& fout, const okc::Tensor& fctr) {
  auto stream = okc::current_stream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_moe_small_reg_kernel<kK1, kPairs, kFused>,
      (const uint8_t*)w.data_ptr(), gs_eff.data_ptr<float>(), (const uint16_t*)xin.data_ptr(),
      (void*)out.data_ptr(), grp_expert.data_ptr<int>(), grp_count.data_ptr<int>(),
      grp_pairs.data_ptr<int>(), n_groups.data_ptr<int>(), ctr.data_ptr<int>() + (kK1 ? 0 : 1), wait_entry,
      self_route, topk_ids.data_ptr<int>(), (int)topk_ids.numel(), local_start, local_count,
      (const uint8_t*)w2.data_ptr(), gs2.data_ptr<float>(), (void*)out2.data_ptr(), ectr.data_ptr<int>(), fused,
      topk_w.data_ptr<float>(), (const uint16_t*)pnw.data_ptr(), (uint16_t*)fout.data_ptr(), fctr.data_ptr<int>());
  TORCH_CHECK(err == cudaSuccess, "okc_moe_small launch failed: ", cudaGetErrorString(err));
}
template <bool kK1, int kPairs, bool kFused>
__global__ void __launch_bounds__(kThreads, 3)
okc_moe_small_reg2_kernel(const uint8_t* __restrict__ wbase, const float* __restrict__ gs_eff,
                     const uint16_t* __restrict__ xin, void* __restrict__ out,
                     const int* __restrict__ grp_expert, const int* __restrict__ grp_count,
                     const int* __restrict__ grp_pairs, const int* __restrict__ n_groups_ptr,
                     int* __restrict__ unit_ctr, int wait_entry, int self_route,
                     const int* __restrict__ topk_ids, int numel, int local_start, int local_count,
                     const uint8_t* __restrict__ wbase2, const float* __restrict__ gs_eff2, void* __restrict__ out2,
                     int* __restrict__ exp_ctr, int fused_flag,
                     const float* __restrict__ topk_w, const uint16_t* __restrict__ pnw, uint16_t* __restrict__ fout,
                     int* __restrict__ fin_ctr) {   
  constexpr bool fused = kFused;   
  (void)fused_flag;
  __shared__ float red[8 * kPairs][32][4];
  __shared__ int s_ustart[OKC_MAX_GROUPS + 1];
  __shared__ int s_ustart2[OKC_MAX_GROUPS + 1];   
  __shared__ int s_off[OKC_MAX_GROUPS];
  __shared__ int s_cnt[OKC_MAX_GROUPS];
  __shared__ int s_unit;
  __shared__ Routing rt;   
  __shared__ int s_ecnt[OKC_MAX_GROUPS];   
  __shared__ int s_map[OKC_MAX_GROUPS];    
  constexpr int kUnitsPerGroup = (kPairs == 1) ? 128 : (kK1 ? 256 : 128);   
  constexpr int kUnitsPerGroup2 = 128;                                         
  constexpr int kSlabsPerExpert = kK1 ? 512 : 256;
  constexpr int kSteps = (kPairs == 2) ? 8 : (kK1 ? 32 : 16);   
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2;
  pdl_trigger();
  if (self_route) {   
    if (numel <= 64) route_cta64<kThreads>(topk_ids, numel, local_start, local_count, rt);
    else route_cta<kThreads>(topk_ids, numel, local_start, local_count, rt);
  }
  if constexpr (kK1 && kPairs == 1) {
    if (self_route && lane == 0 && (int)blockIdx.x < kUnitsPerGroup * rt.ng) {
      const int gi0 = (int)blockIdx.x / kUnitsPerGroup, j0 = (int)blockIdx.x - gi0 * kUnitsPerGroup;
      const int e0 = rt.gexp[gi0];
      const int wq0 = warp & 3;
      const int slab0 = ((warp < 4) ? 0 : 256) + 2 * j0 + (wq0 >> 1);
      prefetch_l2(wbase + ((size_t)e0 * kSlabsPerExpert + slab0) * kSlabBytes + (size_t)(wq0 & 1) * kSteps * kStepBytes, kWD * kStepBytes);
    }
  }
  if (wait_entry) pdl_wait();
  int n_groups;
  if (self_route) {
    n_groups = rt.ng;
  } else {
    n_groups = __ldg(n_groups_ptr);
  }
  if (tid == 0) {
    int acc_u = 0, acc_u2 = 0;
    for (int gi = 0; gi < n_groups; ++gi) {
      const int c = self_route ? rt.gcnt[gi] : __ldg(grp_count + gi);
      s_ustart[gi] = acc_u;
      s_ustart2[gi] = acc_u2;
      s_off[gi] = 0;
      s_cnt[gi] = min(c, kSmallMaxN);
      const bool mine = (c > 0);
      if (mine) s_map[acc_u / kUnitsPerGroup] = gi;   
      acc_u += mine ? kUnitsPerGroup : 0;
      acc_u2 += mine ? kUnitsPerGroup2 : 0;
    }
    s_ustart[n_groups] = acc_u;
    s_ustart2[n_groups] = acc_u2;
  }
  if constexpr (fused) {   
    if (tid < n_groups) {
      const int ee = self_route ? (int)rt.gexp[tid] : __ldg(grp_expert + tid);
      s_ecnt[ee] = self_route ? (int)rt.gcnt[tid] : __ldg(grp_count + tid);
    }
  }
  __syncthreads();
  const int n1 = s_ustart[n_groups];
  const int n12 = fused ? n1 + s_ustart2[n_groups] : n1;   
  const int n_units = fused ? n12 + (numel >> 3) : n12;   
  int pend = -1;   
  bool first_unit = true;
  int pgi = 0; bool pk2 = false;   
  for (;;) {
    if (tid == 0) s_unit = (first_unit && (int)blockIdx.x < n_units) ? (int)blockIdx.x : (int)gridDim.x + atomicAdd(unit_ctr, 1);   
    __syncthreads();   
    pend = -1;
    const int u = s_unit;
    first_unit = false;
    if (u >= n_units) {
      if (u == max(n_units, (int)gridDim.x) + (int)gridDim.x - 1 - (fused ? (numel >> 3) : 0)) *unit_ctr = 0;   
      break;
    }
    if constexpr (fused) {
      if (u >= n12) {   
        fold_unit<kThreads, kUnitsPerGroup + kUnitsPerGroup2, 2>(u - n12, reinterpret_cast<const uint16_t*>(out2), fout, topk_ids, topk_w, pnw,
                                                             local_start, local_count, exp_ctr, nullptr, fin_ctr, s_ecnt, &red[0][0][0],
                                                             self_route ? &rt : nullptr);   
        break;   
      }
    }
    const bool k2u = fused && (u >= n1);   
    const int uu = k2u ? u - n1 : u;
    const int* ust = k2u ? s_ustart2 : s_ustart;
    static_assert((kUnitsPerGroup & (kUnitsPerGroup - 1)) == 0 && (kUnitsPerGroup2 & (kUnitsPerGroup2 - 1)) == 0, "direct unit decode needs power-of-two unit counts");
    const int gi = s_map[k2u ? (uu / kUnitsPerGroup2) : (uu / kUnitsPerGroup)];   
    pgi = gi; pk2 = k2u;
    const int j = uu - ust[gi];
    const int e = self_route ? rt.gexp[gi] : __ldg(grp_expert + gi);
    const int N = s_cnt[gi];
    const int* __restrict__ gp = grp_pairs + gi * OKC_MAX_PAIRS + s_off[gi];
    const uint16_t* __restrict__ rp = rt.pairs + gi * kRoutePairs + s_off[gi];
    auto pair_row = [&](int n) { return self_route ? (int)rp[min(n, N - 1)] : __ldg(gp + min(n, N - 1)); };
    const int pr = pair_row(g);
    const uint16_t* xrow = k2u ? reinterpret_cast<const uint16_t*>(out) + (size_t)pr * kKDim
                               : xin + (size_t)(kK1 ? (pr >> 3) : pr) * kKDim;
    const uint8_t* ebase = k2u ? wbase2 + (size_t)e * 256 * kSlabBytes : wbase + (size_t)e * kSlabsPerExpert * kSlabBytes;
    if constexpr (kPairs == 1) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      if (k2u) {
        if (tid == 0) { while (ld_acquire_gpu(exp_ctr + e) < (unsigned)kUnitsPerGroup) __nanosleep(128); }
        __syncthreads();   
        warp_slab_b<16, true>(ebase + (size_t)(2 * j + (warp >> 2)) * kSlabBytes, warp & 3, xrow, acc, lane);   
      } else {
        const int wq = warp & 3;
        const int slab = kK1 ? (((warp < 4) ? 0 : 256) + 2 * j + (wq >> 1)) : (2 * j + (warp >> 2));   
        const int q = kK1 ? (wq & 1) : wq;
        warp_slab_b<kSteps>(ebase + (size_t)slab * kSlabBytes, q, xrow, acc, lane);
      }
      red[warp][lane][0] = acc[0];
      red[warp][lane][1] = acc[1];
      red[warp][lane][2] = acc[2];
      red[warp][lane][3] = acc[3];
    } else {
      float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
      if (k2u) {
        if (tid == 0) { while (ld_acquire_gpu(exp_ctr + e) < (unsigned)kUnitsPerGroup) __nanosleep(128); }
        __syncthreads();
        warp_slab2_b<8, true>(ebase + (size_t)(2 * j) * kSlabBytes, ebase + (size_t)(2 * j + 1) * kSlabBytes, warp, xrow, acc0, acc1, lane);
      } else {
        const int slab0 = kK1 ? j : 2 * j, slab1 = kK1 ? 256 + j : 2 * j + 1;
        warp_slab2_b<kSteps>(ebase + (size_t)slab0 * kSlabBytes, ebase + (size_t)slab1 * kSlabBytes, warp, xrow, acc0, acc1, lane);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) { red[warp][lane][r] = acc0[r]; red[8 + warp][lane][r] = acc1[r]; }
    }
    __syncthreads();
    const float gse = __ldg((k2u ? gs_eff2 : gs_eff) + e);
    void* __restrict__ outu = k2u ? out2 : out;
    if (kK1 && !k2u) {
      if constexpr (kPairs == 1) {
        const int n = tid >> 5, c = tid & 31, r = c & 15, h = c >> 4;
        const int ln = (r & 7) * 4 + (n >> 1), rg = (r >> 3) * 2 + (n & 1);
        float gate = red[2 * h][ln][rg] + red[2 * h + 1][ln][rg];
        float up = red[4 + 2 * h][ln][rg] + red[5 + 2 * h][ln][rg];
        if (n < N) {
          gate *= gse; up *= gse;
          const float v = silu_f32(gate) * up;
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pair_row(n) * kKDim + j * 32 + c] = __float2bfloat16(v);
        }
      } else if (tid < 128) {
        const int n = tid >> 4, r = tid & 15;
        const int ln = (r & 7) * 4 + (n >> 1), rg = (r >> 3) * 2 + (n & 1);
        float gate = 0.f, up = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { gate += red[w][ln][rg]; up += red[8 + w][ln][rg]; }
        if (n < N) {
          gate *= gse; up *= gse;
          const float v = silu_f32(gate) * up;
          reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pair_row(n) * kKDim + j * 16 + r] = __float2bfloat16(v);
        }
      }
    } else {
      if constexpr (kPairs == 1) {
        const int n = tid >> 5, c = tid & 31, r = c & 15, h = c >> 4;
        const int ln = (r & 7) * 4 + (n >> 1), rg = (r >> 3) * 2 + (n & 1);
        const float y = red[4 * h][ln][rg] + red[4 * h + 1][ln][rg] + red[4 * h + 2][ln][rg] + red[4 * h + 3][ln][rg];
        if (n < N) reinterpret_cast<__nv_bfloat16*>(outu)[(size_t)pair_row(n) * kKDim + j * 32 + c] = __float2bfloat16(y * gse);
      } else {
        const int n = tid >> 5, r = tid & 31, hs = r >> 4, rr = r & 15;   
        const int ln = (rr & 7) * 4 + (n >> 1), rg = (rr >> 3) * 2 + (n & 1);
        float y = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) y += red[hs * 8 + w][ln][rg];
        if (n < N) reinterpret_cast<__nv_bfloat16*>(outu)[(size_t)pair_row(n) * kKDim + j * 32 + r] = __float2bfloat16(y * gse);
      }
    }
    __syncthreads();
    if (fused && tid == 32) {   
      __threadfence();          
      atomicAdd(exp_ctr + e, 1);   
    }
  }
  pdl_wait();
}
template <bool kK1, int kPairs, bool kFused>
void launch_small_reg2(const okc::Tensor& w, const okc::Tensor& gs_eff, const okc::Tensor& xin, okc::Tensor& out,
                  const okc::Tensor& grp_expert, const okc::Tensor& grp_count, const okc::Tensor& grp_pairs,
                  const okc::Tensor& n_groups, const okc::Tensor& ctr, int grid, int wait_entry,
                  int self_route, const okc::Tensor& topk_ids, int local_start, int local_count,
                  const okc::Tensor& w2, const okc::Tensor& gs2, okc::Tensor& out2, const okc::Tensor& ectr, int fused,
                  const okc::Tensor& topk_w, const okc::Tensor& pnw, okc::Tensor& fout, const okc::Tensor& fctr) {
  auto stream = okc::current_stream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_moe_small_reg2_kernel<kK1, kPairs, kFused>,
      (const uint8_t*)w.data_ptr(), gs_eff.data_ptr<float>(), (const uint16_t*)xin.data_ptr(),
      (void*)out.data_ptr(), grp_expert.data_ptr<int>(), grp_count.data_ptr<int>(),
      grp_pairs.data_ptr<int>(), n_groups.data_ptr<int>(), ctr.data_ptr<int>() + (kK1 ? 0 : 1), wait_entry,
      self_route, topk_ids.data_ptr<int>(), (int)topk_ids.numel(), local_start, local_count,
      (const uint8_t*)w2.data_ptr(), gs2.data_ptr<float>(), (void*)out2.data_ptr(), ectr.data_ptr<int>(), fused,
      topk_w.data_ptr<float>(), (const uint16_t*)pnw.data_ptr(), (uint16_t*)fout.data_ptr(), fctr.data_ptr<int>());
  TORCH_CHECK(err == cudaSuccess, "okc_moe_small launch failed: ", cudaGetErrorString(err));
}
constexpr int kXStages = 8;                  
constexpr int kXStepBytes = kWideN * 128;    
constexpr int kBatch = 2;                    
constexpr int kLook = kXStages / kBatch - 1; 
struct WideCtx {
  const uint8_t* sp[2];      
  const uint16_t* xsrc[2];   
  uint32_t xdst[2];          
  uint32_t xs_base;          
  uint32_t xo[2];            
  int n0;
};
template <int kNB, int kHS>
__device__ __forceinline__ void wide_issue(const WideCtx& c, int b) {
#pragma unroll
  for (int k = 0; k < kBatch; ++k) {
    const int s = b * kBatch + k;
    if (s < kHS) {
      const uint32_t dst = c.xs_base + (s & (kXStages - 1)) * kXStepBytes;
      if (c.n0 < 8 * kNB) cp_async16(dst + c.xdst[0], c.xsrc[0] + s * 64);
      if (kNB > 2 && c.n0 + 16 < 8 * kNB) cp_async16(dst + c.xdst[1], c.xsrc[1] + s * 64);
    }
  }
  cp_async_commit();
}
template <int kNB, int kHS>
__device__ __forceinline__ void wide_loop(const WideCtx& c, int lane, int g, int t, float (&acc)[2][kNB][4]) {
#pragma unroll
  for (int b = 0; b < kLook; ++b) wide_issue<kNB, kHS>(c, b);
  uint4 wb[4][2];
  uint32_t sb[4][2], sb8[4][2];   
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wb[0][i] = __ldcs(reinterpret_cast<const uint4*>(c.sp[i] + lane * 16));
    sb[0][i] = __ldcs(c.sp[i] + 512 + 2 * lane);
    sb8[0][i] = __ldcs(c.sp[i] + 512 + 2 * lane + 1);
    wb[1][i] = __ldcs(reinterpret_cast<const uint4*>(c.sp[i] + kStepBytes + lane * 16));
    sb[1][i] = __ldcs(c.sp[i] + kStepBytes + 512 + 2 * lane);
    sb8[1][i] = __ldcs(c.sp[i] + kStepBytes + 512 + 2 * lane + 1);
  }
  constexpr int kHH = (kNB <= 2) ? 2 : 1;      
  for (int o = 0; o < kHS / 4; ++o) {   
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
      cp_async_wait<kLook - 1>();                
      __syncthreads();                           
      wide_issue<kNB, kHS>(c, 2 * o + bb + kLook);    
#pragma unroll
      for (int k = 0; k < kBatch; ++k) {
        const int r = 2 * bb + k;                
        const int s = 4 * o + r;
        if (s + 2 < kHS) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            wb[(r + 2) & 3][i] = __ldcs(reinterpret_cast<const uint4*>(c.sp[i] + (s + 2) * kStepBytes + lane * 16));
            sb[(r + 2) & 3][i] = __ldcs(c.sp[i] + (s + 2) * kStepBytes + 512 + 2 * lane);
            sb8[(r + 2) & 3][i] = __ldcs(c.sp[i] + (s + 2) * kStepBytes + 512 + 2 * lane + 1);
          }
        }
        const uint32_t xb = c.xs_base + (s & (kXStages - 1)) * kXStepBytes;
        uint32_t sg[2], sg8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) { sg[i] = sb[r][i] * 0x00100010u + 0x70007000u; sg8[i] = sb8[r][i] * 0x00100010u + 0x70007000u; }   
#pragma unroll
        for (int h0 = 0; h0 < 2; h0 += kHH) {
          uint4 xv[kHH][kNB];
#pragma unroll
          for (int hh = 0; hh < kHH; ++hh)
#pragma unroll
            for (int nb = 0; nb < kNB; ++nb) xv[hh][nb] = lds128(xb + c.xo[h0 + hh] + nb * 1024);
#pragma unroll
          for (int hh = 0; hh < kHH; ++hh) {
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
              const int ccx = 2 * (h0 + hh) + jj;
#pragma unroll
              for (int i = 0; i < 2; ++i) {
                uint32_t a[4];
                dequant_word_x18(wb[r][i], ccx, sg[i], sg8[i], a);   
#pragma unroll
                for (int nb = 0; nb < kNB; ++nb) {
                  const uint32_t b0 = jj ? xv[hh][nb].z : xv[hh][nb].x;
                  const uint32_t b1 = jj ? xv[hh][nb].w : xv[hh][nb].y;
                  mma_bf16_16816(acc[i][nb], a, b0, b1);
                }
              }
            }
          }
        }
      }
    }
  }
}
template <int kNB>
__device__ __forceinline__ void wide_epilogue(const float (&acc)[2][kNB][4], float gse, void* __restrict__ out,
                                              const int* s_pairs, int N, int j, int warp, int g, int t, bool k1e) {
#pragma unroll
  for (int nb = 0; nb < kNB; ++nb) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int n = nb * 8 + 2 * t + (r & 1);
      const int row = g + ((r >> 1) << 3);
      if (n < N) {
        const size_t prow = (size_t)s_pairs[n] * kKDim;
        if (k1e) {
          const float gate = acc[0][nb][r] * gse, up = acc[1][nb][r] * gse;
          reinterpret_cast<__nv_bfloat16*>(out)[prow + 64 * j + 16 * warp + row] = __float2bfloat16(silu_f32(gate) * up);
        } else {
          reinterpret_cast<__nv_bfloat16*>(out)[prow + 128 * j + 32 * warp + row] = __float2bfloat16(acc[0][nb][r] * gse);
          reinterpret_cast<__nv_bfloat16*>(out)[prow + 128 * j + 32 * warp + 16 + row] = __float2bfloat16(acc[1][nb][r] * gse);
        }
      }
    }
  }
}
template <int kNB, int kHalves>
__device__ __forceinline__ void wide_unit(const WideCtx& c, int lane, int g, int t, int half, int cwarp, float* red,
                                          float gse, void* __restrict__ out, const int* s_pairs, int N, int j, bool k1e) {
  constexpr int kHS = kStepsPerSlab / kHalves;
  float acc[2][kNB][4] = {};
  wide_loop<kNB, kHS>(c, lane, g, t, acc);
  if constexpr (kHalves == 2) {
    __syncthreads();                                 
    const int ln = cwarp * 32 + lane;
    if (half == 1) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int nb = 0; nb < kNB; ++nb)
#pragma unroll
          for (int r = 0; r < 4; ++r) red[((i * kNB + nb) * 4 + r) * 128 + ln] = acc[i][nb][r];
    }
    __syncthreads();
    if (half == 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int nb = 0; nb < kNB; ++nb)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[i][nb][r] += red[((i * kNB + nb) * 4 + r) * 128 + ln];
      wide_epilogue<kNB>(acc, gse, out, s_pairs, N, j, cwarp, g, t, k1e);
    }
  } else {
    wide_epilogue<kNB>(acc, gse, out, s_pairs, N, j, cwarp, g, t, k1e);
  }
}
template <bool kK1, int kHalves, bool kFused>
__global__ void __launch_bounds__(128 * kHalves, 4 / kHalves)
okc_moe_wide_kernel(const uint8_t* __restrict__ wbase, const float* __restrict__ gs_eff,
                    const uint16_t* __restrict__ xin, void* __restrict__ out,
                    const int* __restrict__ grp_expert, const int* __restrict__ grp_count,
                    const int* __restrict__ grp_pairs, const int* __restrict__ n_groups_ptr,
                    int* __restrict__ unit_ctr, int self_route, const int* __restrict__ topk_ids, int numel,
                    int local_start, int local_count, const uint8_t* __restrict__ wbase2,
                    const float* __restrict__ gs_eff2, void* __restrict__ out2, int* __restrict__ exp_ctr) {
  constexpr int kUnitsPerGroup = kK1 ? 64 : 32;     
  constexpr int kSlabsPerExpert = kK1 ? 512 : 256;
  extern __shared__ __align__(128) uint8_t xs[];   
  constexpr int kHS = kStepsPerSlab / kHalves;
  __shared__ int s_pairs[kWideN];
  __shared__ int s_ustart[OKC_MAX_GROUPS + 1];
  __shared__ int s_ustart2[OKC_MAX_GROUPS + 1];   
  __shared__ int s_nng[OKC_MAX_GROUPS];
  __shared__ int s_unit;
  Routing& rt = *reinterpret_cast<Routing*>(xs + kHalves * kXStages * kXStepBytes);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int half = warp >> 2, cwarp = warp & 3, htid = tid & 127;   
  if constexpr (kFused && kTfn) { if (self_route && blockIdx.x == 0 && tid == 0) *reinterpret_cast<volatile int*>(&g_rt_wide_flag) = 0; }   
  if (self_route) route_cta<128 * kHalves>(topk_ids, numel, local_start, local_count, rt);
  if constexpr (kFused && kTfn) {   
    if (self_route && blockIdx.x == 0) {
      rt_publish<128 * kHalves>(rt, g_rt_wide);
      __threadfence();
      __syncthreads();
      if (tid == 0) okc_st_release_gpu(&g_rt_wide_flag, 1);
    }
  }
  pdl_wait();
  pdl_trigger();
  const int n_groups = self_route ? rt.ng : __ldg(n_groups_ptr);
  if (tid == 0) {
    int acc_u = 0, acc_u2 = 0;
    for (int gi = 0; gi < n_groups; ++gi) {
      const int c = self_route ? rt.gcnt[gi] : __ldg(grp_count + gi);
      const int nng = (kFused && svc_all(numel)) ? 0 : (c / kWideN + ((c % kWideN) > kSmallMaxN ? 1 : 0));   
      s_nng[gi] = nng;
      s_ustart[gi] = acc_u;
      s_ustart2[gi] = acc_u2;
      acc_u += nng * kUnitsPerGroup;
      acc_u2 += nng * 32;
    }
    s_ustart[n_groups] = acc_u;
    s_ustart2[n_groups] = acc_u2;
  }
  __syncthreads();
  const int n1 = s_ustart[n_groups];
  const int n_units = kFused ? n1 + s_ustart2[n_groups] : n1;   
  int pend = -1;   
  int did_k1 = 0, k1_closed = 0;   
  WideCtx c;
  c.xs_base = (uint32_t)__cvta_generic_to_shared(&xs[0]) + half * (kXStages * kXStepBytes);
  c.n0 = htid >> 3;
  const int cch = htid & 7;
  c.xdst[0] = c.n0 * 128 + ((cch ^ (c.n0 & 1)) << 4);
  c.xdst[1] = c.xdst[0] + 16 * 128;             
  c.xo[0] = g * 128 + (((2 * t) ^ (g & 1)) << 4);
  c.xo[1] = g * 128 + (((2 * t + 1) ^ (g & 1)) << 4);
  for (;;) {
    if (tid == 0) {
      int v;
      if constexpr (kFused) {   
        if (!k1_closed) {
          v = atomicAdd(unit_ctr, 1);
          if (v >= n1) {
            if (v == n1 + (int)gridDim.x - 1) *unit_ctr = 0;   
            k1_closed = 1;
          }
        }
        if (k1_closed) {
          if (did_k1 == 0) v = n_units;   
          else {
            const int v2 = atomicAdd(unit_ctr + 1, 1);   
            v = (v2 >= n_units - n1) ? n_units : n1 + v2;
          }
          if (v >= n_units) {   
            __threadfence();
            const int x = atomicAdd(unit_ctr + 2, 1);
            if (x == (int)gridDim.x - 1) { __threadfence(); unit_ctr[1] = 0; unit_ctr[2] = 0; }
          }
        }
      } else v = atomicAdd(unit_ctr, 1);
      s_unit = v;
    }
    __syncthreads();   
    if (kFused && tid == 0 && pend >= 0) { __threadfence(); atomicAdd(exp_ctr + pend, 1); }
    pend = -1;
    const int u = s_unit;
    if (u >= n_units) {
      if constexpr (!kFused) { if (u == n_units + (int)gridDim.x - 1) *unit_ctr = 0; }   
      break;
    }
    const bool k2u = kFused && (u >= n1);   
    const int uu = k2u ? u - n1 : u;
    const int* ust = k2u ? s_ustart2 : s_ustart;
    int gi = 0;
    while (gi + 1 < n_groups && ust[gi + 1] <= uu) ++gi;
    const int rem = uu - ust[gi];
    const int nng = s_nng[gi];
    const int j = rem / nng, ng = rem - j * nng;    
    const int e = self_route ? rt.gexp[gi] : __ldg(grp_expert + gi);
    const int N = min(kWideN, (self_route ? rt.gcnt[gi] : __ldg(grp_count + gi)) - ng * kWideN);
    if (tid < kWideN) s_pairs[tid] = self_route ? (int)rt.pairs[gi * kRoutePairs + ng * kWideN + min(tid, N - 1)]
                                                : __ldg(grp_pairs + gi * OKC_MAX_PAIRS + ng * kWideN + min(tid, N - 1));
    __syncthreads();
    {
      const int p0 = s_pairs[c.n0], p1 = s_pairs[c.n0 + 16];
      const uint16_t* xb = k2u ? reinterpret_cast<const uint16_t*>(out) : xin;   
      const bool tokrow = kK1 && !k2u;   
      c.xsrc[0] = xb + (size_t)(tokrow ? (p0 >> 3) : p0) * kKDim + cch * 8 + half * (kHS * 64);
      c.xsrc[1] = xb + (size_t)(tokrow ? (p1 >> 3) : p1) * kKDim + cch * 8 + half * (kHS * 64);
    }
    const bool k1e = kK1 && !k2u;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int slab = k1e ? ((i == 0) ? 4 * j + cwarp : 256 + 4 * j + cwarp) : (8 * j + 2 * cwarp + i);
      const uint8_t* eb = k2u ? wbase2 + (size_t)e * 256 * kSlabBytes : wbase + (size_t)e * kSlabsPerExpert * kSlabBytes;
      c.sp[i] = eb + (size_t)slab * kSlabBytes + half * (kHS * kStepBytes);
    }
    const float gse = __ldg((k2u ? gs_eff2 : gs_eff) + e);
    void* __restrict__ outu = k2u ? out2 : out;
    if (k2u) {   
      if (tid == 0) { while (ld_acquire_gpu(exp_ctr + e) < (unsigned)(64 * nng)) __nanosleep(128); }
      __syncthreads();   
    }
    const int nbe = (N + 7) >> 3;
    float* red = reinterpret_cast<float*>(xs);   
    if (nbe == 1) wide_unit<1, kHalves>(c, lane, g, t, half, cwarp, red, gse, outu, s_pairs, N, j, k1e);
    else if (nbe == 2) wide_unit<2, kHalves>(c, lane, g, t, half, cwarp, red, gse, outu, s_pairs, N, j, k1e);
    else if (nbe == 3) wide_unit<3, kHalves>(c, lane, g, t, half, cwarp, red, gse, outu, s_pairs, N, j, k1e);
    else wide_unit<4, kHalves>(c, lane, g, t, half, cwarp, red, gse, outu, s_pairs, N, j, k1e);
    __syncthreads();
    if constexpr (kFused) {   
      pend = e;               
      if (!k2u) ++did_k1;     
    }
  }
}
template <bool kK1, int kHalves, bool kFused>
void launch_wide(const okc::Tensor& w, const okc::Tensor& gs_eff, const okc::Tensor& xin, okc::Tensor& out,
                 const okc::Tensor& grp_expert, const okc::Tensor& grp_count, const okc::Tensor& grp_pairs,
                 const okc::Tensor& n_groups, const okc::Tensor& ctr, int grid, int self_route,
                 const okc::Tensor& topk_ids, int local_start, int local_count,
                 const okc::Tensor& w2, const okc::Tensor& gs2, okc::Tensor& out2, const okc::Tensor& ectr) {
  auto stream = okc::current_stream();
  constexpr int kSmem = kHalves * kXStages * kXStepBytes;
  constexpr int kSmemRoute = kSmem + (int)sizeof(Routing);
  static bool attr_set = false;                  
  if (!attr_set) {
    auto e = cudaFuncSetAttribute(okc_moe_wide_kernel<kK1, kHalves, kFused>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemRoute);
    TORCH_CHECK(e == cudaSuccess, "okc_moe_wide smem attribute: ", cudaGetErrorString(e));
    attr_set = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(128 * kHalves);
  cfg.dynamicSmemBytes = self_route ? kSmemRoute : kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_moe_wide_kernel<kK1, kHalves, kFused>,
      (const uint8_t*)w.data_ptr(), gs_eff.data_ptr<float>(), (const uint16_t*)xin.data_ptr(),
      (void*)out.data_ptr(), grp_expert.data_ptr<int>(), grp_count.data_ptr<int>(),
      grp_pairs.data_ptr<int>(), n_groups.data_ptr<int>(), ctr.data_ptr<int>() + (kK1 ? 2 : 3), self_route,
      topk_ids.data_ptr<int>(), (int)topk_ids.numel(), local_start, local_count,
      (const uint8_t*)w2.data_ptr(), gs2.data_ptr<float>(), (void*)out2.data_ptr(), ectr.data_ptr<int>());
  TORCH_CHECK(err == cudaSuccess, "okc_moe_wide launch failed: ", cudaGetErrorString(err));
}
constexpr int kW2Threads = 256;
template <bool B> struct W2Last { static constexpr bool value = B; };   
constexpr int kW2XStages = 8;                    
constexpr int kW2Look = 2;                       
constexpr int kW2WSlot = kW2Threads / 32 * kStepBytes;   
constexpr int kW2WRing = 8 * kW2WSlot;                
constexpr int kW2Ahead = 0;                      
constexpr int kW2Wait = 2;                  
constexpr int kW2Ring = kW2XStages * kXStepBytes;   
constexpr int kW2Pad = 1024;                     
__device__ __forceinline__ int xperm64(int e) {   
  const int w = e >> 1;
  return 2 * (4 * (w & 7) + 2 * (w >> 4) + ((w >> 3) & 1)) + (e & 1);
}
__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {   
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
template <int kNB, bool kK1, int kXS, int kLK, int kCH>
__device__ __forceinline__ void wide2_unit(const uint8_t* __restrict__ sp, const uint16_t* __restrict__ xb, uint32_t xs_base, uint32_t ws_base,
                                           int lane, int g, int t, int warp, int wg, int cw, float* red, float gse,
                                           void* __restrict__ out, const int* s_pairs, int N, int j) {
  constexpr int kHS = kStepsPerSlab;   
  constexpr int kXSB = kNB * 8 * 128;  
  static_assert(kNB == 4 || kNB == 8, "n64: the unit kinds");
  static_assert(kXS * kXSB == kW2Ring && kXS >= 2 * (kLK + 1), "n64: the x ring is the 32-KB ring; the stages cover the look-ahead");
  const int nb0 = 4 * warp;
  const bool xcopy = nb0 < ((N + 7) & ~7);                   
  uint32_t xoff, xso, xso2 = 0;
  const uint8_t* xbase;
  {
    int ln = lane;
    asm volatile("" : "+r"(ln));   
    const int n = nb0 + (ln >> 3), c = ln & 7;
    xbase = reinterpret_cast<const uint8_t*>(xb) + 16 * c;
    xoff = xs_base + n * 128 + ((c ^ (n & 7)) << 4);
    const int p = s_pairs[n];                                   
    xso = (uint32_t)(kK1 ? (p >> 3) : p) * (uint32_t)(kKDim * 2);   
    if constexpr (kNB == 8) { const int p2 = s_pairs[n + 32]; xso2 = (uint32_t)(kK1 ? (p2 >> 3) : p2) * (uint32_t)(kKDim * 2); }   
  }
  const uint8_t* xs_cur = xbase + xso;
  const uint8_t* xs_cur2 = xbase + xso2;   
  const uint8_t* sp_cur = sp;
  const uint64_t wpol = policy_evict_first();   
  auto issue = [&](int rel, bool valid, int xm) {   
    uint32_t xo = xoff;
    asm volatile("" : "+r"(xo));   
#pragma unroll
    for (int k = 0; k < kBatch; ++k) {
      const int r = rel + k;              
      if (valid) {
        if (xcopy && ((xm >> k) & 1)) {
          const uint32_t st = (uint32_t)(r & (kXS - 1)) * kXSB;
          cp_async16_ca(xo + st, xs_cur + r * 128);   
          if constexpr (kNB == 8) cp_async16_ca(xo + st + 32 * 128, xs_cur2 + r * 128);   
        }
        const uint32_t wd = ws_base + (uint32_t)(r & 7) * kW2WSlot + warp * kStepBytes;
        const uint8_t* wsrc = sp_cur + r * kStepBytes;
        cp_async16_hint(wd + lane * 16, wsrc + lane * 16, wpol);
        if (lane < 4) cp_async16_hint(wd + 512 + lane * 16, wsrc + 512 + lane * 16, wpol);
      }
    }
    cp_async_commit();
  };
  auto issue_x = [&](int r, bool valid) {   
    uint32_t xo = xoff;
    asm volatile("" : "+r"(xo));
    if (valid && xcopy) {
      const uint32_t st = (uint32_t)(r & (kXS - 1)) * kXSB;
      cp_async16_ca(xo + st, xs_cur + r * 128);
      if constexpr (kNB == 8) cp_async16_ca(xo + st + 32 * 128, xs_cur2 + r * 128);
    }
    cp_async_commit();
  };
  float acc[kNB][4] = {};
#pragma unroll
  for (int b = 0; b < kLK; ++b) issue(2 * b, true, 3);   
  const uint64_t dbase = make_desc_sw128(xs_base);
  auto body = [&](auto last_tag) {
    constexpr bool kLast = decltype(last_tag)::value;
    asm volatile("" : "+l"(xs_cur), "+l"(sp_cur));   
    if constexpr (kNB == 8) asm volatile("" : "+l"(xs_cur2));
#pragma unroll
    for (int bb = 0; bb < 4; ++bb) {
      cp_async_wait<kLK - 1>();             
      fence_proxy_async();                  
      __syncthreads();                      
      if constexpr (kLK == 2) issue(2 * bb + 4, !kLast || bb < 2, 3);   
      else issue(2 * bb + 2, !kLast || bb < 3, 1);   
      uint4 wpf[kBatch];                    
      uint32_t spf[kBatch], spf8[kBatch];   
#pragma unroll
      for (int k = 0; k < kBatch; ++k) {
        if constexpr (kCH != 0) break;      
        const uint32_t wsl = ws_base + (uint32_t)(2 * bb + k) * kW2WSlot + warp * kStepBytes;
        wpf[k] = lds128(wsl + lane * 16);
        spf[k] = lds8(wsl + 512 + 2 * lane);
        spf8[k] = lds8(wsl + 512 + 2 * lane + 1);
      }
#pragma unroll
      for (int k = 0; k < kBatch; ++k) {
        if constexpr (kCH != 0) {           
          const uint32_t wsl = ws_base + (uint32_t)(2 * bb + k) * kW2WSlot + warp * kStepBytes;
          wpf[k] = lds128(wsl + lane * 16);
          spf[k] = lds8(wsl + 512 + 2 * lane);
          spf8[k] = lds8(wsl + 512 + 2 * lane + 1);
        }
        const int r8 = 2 * bb + k;          
        uint64_t db = dbase;
        asm volatile("" : "+l"(db));
        const uint4 wcur = wpf[k];           
        const uint32_t sg = spf[k] * 0x00100010u + 0x70007000u, sg8 = spf8[k] * 0x00100010u + 0x70007000u;   
        const uint64_t dstep = db + (uint64_t)((r8 & (kXS - 1)) * (kXSB >> 4));   
        if constexpr (kCH != 0) {          
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            uint32_t a1[4];
            dequant_word_x18(wcur, w, sg, sg8, a1);   
            wgmma_fence();
            wgmma_rs<kNB>(acc, a1, dstep + (uint64_t)(2 * w));
            wgmma_commit();
            wgmma_wait<(kCH == 3) ? 2 : 1>();
            if constexpr (kLK == 1) { if (k == 0 && w == 0) issue_x(2 * bb + 3, !kLast || bb < 3); }   
          }
        } else {
#pragma unroll
        for (int jp = 0; jp < 2; ++jp) {   
          uint32_t a2[2][4];
          dequant_word_x18(wcur, 2 * jp, sg, sg8, a2[0]);       
          dequant_word_x18(wcur, 2 * jp + 1, sg, sg8, a2[1]);
          wgmma_fence();                    
          wgmma_rs<kNB>(acc, a2[0], dstep + (uint64_t)(4 * jp));
          wgmma_rs<kNB>(acc, a2[1], dstep + (uint64_t)(4 * jp + 2));
          wgmma_commit();
          wgmma_wait<1>();              
          if constexpr (kLK == 1) { if (k == 0 && jp == 0) issue_x(2 * bb + 3, !kLast || bb < 3); }   
        }
        }   
      }
      if (bb == 3) {                        
        xs_cur += 8 * 128;
        if constexpr (kNB == 8) xs_cur2 += 8 * 128;
        sp_cur += 8 * kStepBytes;
      }
    }
  };
#pragma unroll 1
  for (int oo = 0; oo < kHS / 8 - 1; ++oo) body(W2Last<false>{});
  body(W2Last<true>{});
  cp_async_wait<0>();
  wgmma_wait<0>();
  fence_acc<kNB>(acc);
  if constexpr (kK1) {
    __syncthreads();                        
    const int ln = cw * 32 + lane;
    if (wg == 0) {
#pragma unroll
      for (int nb = 0; nb < kNB; ++nb)
#pragma unroll
        for (int r = 0; r < 4; ++r) red[(nb * 4 + r) * 128 + ln] = acc[nb][r];
    }
    __syncthreads();
    if (wg == 1) {
#pragma unroll
      for (int nb = 0; nb < kNB; ++nb)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int n = nb * 8 + 2 * t + (r & 1);
          const int row = g + ((r >> 1) << 3);
          if (n < N) {
            const float gate = red[(nb * 4 + r) * 128 + ln] * gse, up = acc[nb][r] * gse;
            reinterpret_cast<__nv_bfloat16*>(out)[(size_t)s_pairs[n] * kKDim + 64 * j + xperm64(16 * cw + row)] = __float2bfloat16(silu_f32(gate) * up);   
          }
        }
    }
  } else {
#pragma unroll
    for (int nb = 0; nb < kNB; ++nb)
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int n = nb * 8 + 2 * t + (r & 1);
        const int row = g + ((r >> 1) << 3);
        if (n < N) reinterpret_cast<__nv_bfloat16*>(out)[(size_t)s_pairs[n] * kKDim + 128 * j + 32 * cw + 16 * wg + row] = __float2bfloat16(acc[nb][r] * gse);
      }
  }
}
template <bool kK1>
__device__ __forceinline__ void wide2_unit64(const uint8_t* __restrict__ sp, const uint16_t* __restrict__ xb, uint32_t xs_base, uint32_t ws_base,
                                             int lane, int g, int t, int warp, int wg, int cw, float* red, float gse,
                                             void* __restrict__ out, const int* s_pairs, int N, int j) {   
  wide2_unit<8, kK1, 4, 1, 4>(sp, xb, xs_base, ws_base, lane, g, t, warp, wg, cw, red, gse, out, s_pairs, N, j);
}
template <bool kK1, bool kR2 = false>
__global__ void __maxnreg__(88)   
okc_moe_wide2_kernel(const uint8_t* __restrict__ wbase, const float* __restrict__ gs_eff,
                     const uint16_t* __restrict__ xin, void* __restrict__ out,
                     const int* __restrict__ grp_expert, const int* __restrict__ grp_count,
                     const int* __restrict__ grp_pairs, const int* __restrict__ n_groups_ptr,
                     int* __restrict__ unit_ctr, int self_route, const int* __restrict__ topk_ids, int numel,
                     int local_start, int local_count) {
  constexpr int kUnitsPerGroup = kK1 ? 64 : 32;     
  constexpr int kSlabsPerExpert = kK1 ? 512 : 256;
  extern __shared__ __align__(128) uint8_t xs[];
  constexpr bool kN64 = !kK1 && kR2;   
  __shared__ int s_pairs[kN64 ? 2 * kWideN : kWideN];   
  __shared__ int s_ustart[OKC_MAX_GROUPS + 1];
  __shared__ int s_nng[OKC_MAX_GROUPS];
  __shared__ int s_nsl[OKC_MAX_GROUPS];   
  __shared__ int s_unit;
  const uint32_t xs_u32 = (uint32_t)__cvta_generic_to_shared(&xs[0]);
  const uint32_t ring_u32 = (xs_u32 + 1023u) & ~1023u;
  uint8_t* const ringp = xs + (ring_u32 - xs_u32);
  using RT = typename std::conditional<kR2, RoutingB, Routing>::type;   
  RT& rt = *reinterpret_cast<RT*>(ringp + kW2Ring + kW2WRing);   
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, cw = warp & 3;
  if constexpr (!kK1) pdl_trigger();   
  if constexpr (kK1 || !kR2) {   
    if constexpr (kR2) {
      if (self_route) route_cta2<kW2Threads>(topk_ids, numel, local_start, local_count, rt);
    } else {
      if (self_route) route_cta<kW2Threads>(topk_ids, numel, local_start, local_count, rt);
    }
    if constexpr (kK1 && kR2) { if (self_route && blockIdx.x == 0) rt_publish<kW2Threads>(rt, g_rt_tables[kR2 ? 1 : 0]); }
  }
  if constexpr (kK1) {
    pdl_wait();
    pdl_trigger();
  } else {
    if (tid == 0) { while (ld_acquire_gpu(unit_ctr + 1) < (unsigned)gridDim.x) __nanosleep(128); }
    __syncthreads();
    if constexpr (kR2) {
      if (self_route) {   
        rt_fetch<kW2Threads>(rt, g_rt_tables[kR2 ? 1 : 0]);
        __syncthreads();
      }
    }
  }
  const int n_groups = self_route ? rt.ng : __ldg(n_groups_ptr);
  if (warp == 0) {
    const int c = (lane < n_groups) ? (self_route ? rt.gcnt[lane] : __ldg(grp_count + lane)) : 0;
    const int nng = (lane < n_groups) ? c / kWideN + ((c % kWideN) > kSmallMaxN ? 1 : 0) : 0;   
    const int nsl = kN64 ? ((nng + 1) >> 1) : nng;   
    int incl = nsl * kUnitsPerGroup;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int nb = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += nb; }
    if (lane < n_groups) { s_nng[lane] = nng; if constexpr (kN64) s_nsl[lane] = nsl; s_ustart[lane] = incl - nsl * kUnitsPerGroup; }
    if (lane == 31) s_ustart[n_groups] = incl;   
  }
  __syncthreads();
  const int n_units = s_ustart[n_groups];
  bool first_unit = true;
  for (;;) {
    if (tid == 0) s_unit = (first_unit && (int)blockIdx.x < n_units) ? (int)blockIdx.x : (int)gridDim.x + atomicAdd(unit_ctr, 1);
    __syncthreads();
    const int u = s_unit;
    first_unit = false;
    if (u >= n_units) {
      if (u == max(n_units, (int)gridDim.x) + (int)gridDim.x - 1) {   
        *unit_ctr = 0;
        if constexpr (!kK1) unit_ctr[1] = 0;   
      }
      break;
    }
    const int gi = __popc(__ballot_sync(0xffffffffu, (lane + 1 < n_groups) && (s_ustart[lane + 1] <= u)));
    const int rem = u - s_ustart[gi];
    const int nsl = kN64 ? s_nsl[gi] : s_nng[gi];
    const int j = rem / nsl, sl = rem - j * nsl;    
    const int ng = kN64 ? 2 * sl : sl;              
    const bool wide64 = kN64 && (ng + 1 < s_nng[gi]);   
    const int e = self_route ? rt.gexp[gi] : __ldg(grp_expert + gi);
    const int N = min(wide64 ? 2 * kWideN : kWideN, (self_route ? rt.gcnt[gi] : __ldg(grp_count + gi)) - ng * kWideN);
    if constexpr (kR2) {
      if (tid < (kN64 ? 2 * kWideN : kWideN)) s_pairs[tid] = self_route ? (int)rt.pairs[rt.gstart[gi] + ng * kWideN + min(tid, N - 1)]
                                                  : __ldg(grp_pairs + gi * OKC_MAX_PAIRS + ng * kWideN + min(tid, N - 1));
    } else {
      if (tid < (kN64 ? 2 * kWideN : kWideN)) s_pairs[tid] = self_route ? (int)rt.pairs[gi * kRoutePairs + ng * kWideN + min(tid, N - 1)]
                                                  : __ldg(grp_pairs + gi * OKC_MAX_PAIRS + ng * kWideN + min(tid, N - 1));
    }
    __syncthreads();
    const int slab = kK1 ? ((wg == 0) ? 4 * j + cw : 256 + 4 * j + cw) : (8 * j + 2 * cw + wg);
    const uint8_t* sp = wbase + (size_t)e * kSlabsPerExpert * kSlabBytes + (size_t)slab * kSlabBytes;
    const float gse = __ldg(gs_eff + e);
    float* red = reinterpret_cast<float*>(ringp);
    if constexpr (kN64) {
      if (wide64) wide2_unit64<kK1>(sp, xin, ring_u32, ring_u32 + kW2Ring, lane, g, t, warp, wg, cw, red, gse, out, s_pairs, N, j);   
      else wide2_unit<4, kK1, kW2XStages, kW2Look, 0>(sp, xin, ring_u32, ring_u32 + kW2Ring, lane, g, t, warp, wg, cw, red, gse, out, s_pairs, N, j);
    } else {
      wide2_unit<4, kK1, kW2XStages, kW2Look, 0>(sp, xin, ring_u32, ring_u32 + kW2Ring, lane, g, t, warp, wg, cw, red, gse, out, s_pairs, N, j);   
    }
    __syncthreads();
  }
  if constexpr (kK1) {
    if (tid == 0) { __threadfence(); atomicAdd(unit_ctr + 2, 1); }
  } else {
    pdl_wait();   
  }
}
template <bool kK1, bool kR2 = false>
void launch_wide2(const okc::Tensor& w, const okc::Tensor& gs_eff, const okc::Tensor& xin, okc::Tensor& out,
                  const okc::Tensor& grp_expert, const okc::Tensor& grp_count, const okc::Tensor& grp_pairs,
                  const okc::Tensor& n_groups, const okc::Tensor& ctr, int grid, int self_route,
                  const okc::Tensor& topk_ids, int local_start, int local_count) {
  auto stream = okc::current_stream();
  constexpr int kSmem = kW2Ring + kW2WRing + kW2Pad;
  constexpr int kSmemRoute = kSmem + (int)sizeof(typename std::conditional<kR2, RoutingB, Routing>::type);
  static bool attr_set = false;                  
  if (!attr_set) {
    auto e = cudaFuncSetAttribute(okc_moe_wide2_kernel<kK1, kR2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemRoute);
    TORCH_CHECK(e == cudaSuccess, "okc_moe_wide2 smem attribute: ", cudaGetErrorString(e));
    e = cudaFuncSetAttribute(okc_moe_wide2_kernel<kK1, kR2>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
    TORCH_CHECK(e == cudaSuccess, "okc_moe_wide2 carveout attribute: ", cudaGetErrorString(e));
    attr_set = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kW2Threads);
  cfg.dynamicSmemBytes = self_route ? kSmemRoute : kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_moe_wide2_kernel<kK1, kR2>,
      (const uint8_t*)w.data_ptr(), gs_eff.data_ptr<float>(), (const uint16_t*)xin.data_ptr(),
      (void*)out.data_ptr(), grp_expert.data_ptr<int>(), grp_count.data_ptr<int>(),
      grp_pairs.data_ptr<int>(), n_groups.data_ptr<int>(), ctr.data_ptr<int>() + (kK1 ? 2 : 3), self_route,
      topk_ids.data_ptr<int>(), (int)topk_ids.numel(), local_start, local_count);
  TORCH_CHECK(err == cudaSuccess, "okc_moe_wide2 launch failed: ", cudaGetErrorString(err));
}
template <int kNB, bool kK1, int kXS, int kLK, int kCH>
__device__ __forceinline__ void wide2_pair_unit(const uint8_t* __restrict__ sp, const uint16_t* __restrict__ xb, uint32_t xs_base, uint32_t ws_base,
                                           int lane, int g, int t, int warp, int wg, int cw, float* red, float gse,
                                           void* __restrict__ out, const int* s_pairs, int N, int j) {
  constexpr int kHS = kStepsPerSlab;   
  constexpr int kXSB = kNB * 8 * 128;  
  static_assert(kNB == 4 || kNB == 8, "n64: the unit kinds");
  static_assert(kXS * kXSB == kW2Ring && kXS >= 2 * (kLK + 1), "n64: the x ring is the 32-KB ring; the stages cover the look-ahead");
  const int nb0 = 4 * warp;
  const bool xcopy = nb0 < ((N + 7) & ~7);                   
  uint32_t xoff, xso, xso2 = 0;
  const uint8_t* xbase;
  {
    int ln = lane;
    asm volatile("" : "+r"(ln));   
    const int n = nb0 + (ln >> 3), c = ln & 7;
    xbase = reinterpret_cast<const uint8_t*>(xb) + 16 * c;
    xoff = xs_base + n * 128 + ((c ^ (n & 7)) << 4);
    const int p = s_pairs[n];                                   
    xso = (uint32_t)(kK1 ? (p >> 3) : p) * (uint32_t)(kKDim * 2);   
    if constexpr (kNB == 8) { const int p2 = s_pairs[n + 32]; xso2 = (uint32_t)(kK1 ? (p2 >> 3) : p2) * (uint32_t)(kKDim * 2); }   
  }
  const uint8_t* xs_cur = xbase + xso;
  const uint8_t* xs_cur2 = xbase + xso2;   
  const uint8_t* sp_cur = sp;
  const uint64_t wpol = policy_evict_first();   
  auto issue = [&](int rel, bool valid, int xm) {   
    uint32_t xo = xoff;
    asm volatile("" : "+r"(xo));   
#pragma unroll
    for (int k = 0; k < kBatch; ++k) {
      const int r = rel + k;              
      if (valid) {
        if (xcopy && ((xm >> k) & 1)) {
          const uint32_t st = (uint32_t)(r & (kXS - 1)) * kXSB;
          cp_async16_ca(xo + st, xs_cur + r * 128);   
          if constexpr (kNB == 8) cp_async16_ca(xo + st + 32 * 128, xs_cur2 + r * 128);   
        }
        const uint32_t wd = ws_base + (uint32_t)(r & 7) * kW2WSlot + warp * kStepBytes;
        const uint8_t* wsrc = sp_cur + r * kStepBytes;
        cp_async16_hint(wd + lane * 16, wsrc + lane * 16, wpol);
        if (lane < 4) cp_async16_hint(wd + 512 + lane * 16, wsrc + 512 + lane * 16, wpol);
      }
    }
    cp_async_commit();
  };
  auto issue_x = [&](int r, bool valid) {   
    uint32_t xo = xoff;
    asm volatile("" : "+r"(xo));
    if (valid && xcopy) {
      const uint32_t st = (uint32_t)(r & (kXS - 1)) * kXSB;
      cp_async16_ca(xo + st, xs_cur + r * 128);
      if constexpr (kNB == 8) cp_async16_ca(xo + st + 32 * 128, xs_cur2 + r * 128);
    }
    cp_async_commit();
  };
  float acc[kNB][4] = {};
#pragma unroll
  for (int b = 0; b < kLK; ++b) issue(2 * b, true, 3);   
  const uint64_t dbase = make_desc_sw128(xs_base);
  auto body = [&](auto last_tag) {
    constexpr bool kLast = decltype(last_tag)::value;
    asm volatile("" : "+l"(xs_cur), "+l"(sp_cur));   
    if constexpr (kNB == 8) asm volatile("" : "+l"(xs_cur2));
#pragma unroll
    for (int bb = 0; bb < 4; ++bb) {
      cp_async_wait<kLK - 1>();             
      fence_proxy_async();                  
      __syncthreads();                      
      if constexpr (kLK == 2) issue(2 * bb + 4, !kLast || bb < 2, 3);   
      else issue(2 * bb + 2, !kLast || bb < 3, 1);   
      uint4 wpf[kBatch];                    
      uint32_t spf[kBatch], spf8[kBatch];   
#pragma unroll
      for (int k = 0; k < kBatch; ++k) {
        if constexpr (kCH != 0) break;      
        const uint32_t wsl = ws_base + (uint32_t)(2 * bb + k) * kW2WSlot + warp * kStepBytes;
        wpf[k] = lds128(wsl + lane * 16);
        spf[k] = lds8(wsl + 512 + 2 * lane);
        spf8[k] = lds8(wsl + 512 + 2 * lane + 1);
      }
#pragma unroll
      for (int k = 0; k < kBatch; ++k) {
        if constexpr (kCH != 0) {           
          const uint32_t wsl = ws_base + (uint32_t)(2 * bb + k) * kW2WSlot + warp * kStepBytes;
          wpf[k] = lds128(wsl + lane * 16);
          spf[k] = lds8(wsl + 512 + 2 * lane);
          spf8[k] = lds8(wsl + 512 + 2 * lane + 1);
        }
        const int r8 = 2 * bb + k;          
        uint64_t db = dbase;
        asm volatile("" : "+l"(db));
        const uint4 wcur = wpf[k];           
        const uint32_t sg = spf[k] * 0x00100010u + 0x70007000u, sg8 = spf8[k] * 0x00100010u + 0x70007000u;   
        const uint64_t dstep = db + (uint64_t)((r8 & (kXS - 1)) * (kXSB >> 4));   
        if constexpr (kCH != 0) {          
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            uint32_t a1[4];
            dequant_word_x18(wcur, w, sg, sg8, a1);   
            wgmma_fence();
            wgmma_rs<kNB>(acc, a1, dstep + (uint64_t)(2 * w));
            wgmma_commit();
            wgmma_wait<(kCH == 3) ? 2 : 1>();
            if constexpr (kLK == 1) { if (k == 0 && w == 0) issue_x(2 * bb + 3, !kLast || bb < 3); }   
          }
        } else {
#pragma unroll
        for (int jp = 0; jp < 2; ++jp) {   
          uint32_t a2[2][4];
          dequant_word_x18(wcur, 2 * jp, sg, sg8, a2[0]);       
          dequant_word_x18(wcur, 2 * jp + 1, sg, sg8, a2[1]);
          wgmma_fence();                    
          wgmma_rs<kNB>(acc, a2[0], dstep + (uint64_t)(4 * jp));
          wgmma_rs<kNB>(acc, a2[1], dstep + (uint64_t)(4 * jp + 2));
          wgmma_commit();
          wgmma_wait<1>();              
          if constexpr (kLK == 1) { if (k == 0 && jp == 0) issue_x(2 * bb + 3, !kLast || bb < 3); }   
        }
        }   
      }
      if (bb == 3) {                        
        xs_cur += 8 * 128;
        if constexpr (kNB == 8) xs_cur2 += 8 * 128;
        sp_cur += 8 * kStepBytes;
      }
    }
  };
#pragma unroll 1
  for (int oo = 0; oo < kHS / 8 - 1; ++oo) body(W2Last<false>{});
  body(W2Last<true>{});
  cp_async_wait<0>();
  wgmma_wait<0>();
  fence_acc<kNB>(acc);
  static_assert(kK1, "rowpair entry is K1 only");
#pragma unroll
  for (int nb = 0; nb < kNB; ++nb)
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = nb * 8 + 2 * t + q;
      if (n < N) {
        const float gate = acc[nb][q] * gse, up = acc[nb][q + 2] * gse;
        reinterpret_cast<__nv_bfloat16*>(out)[(size_t)s_pairs[n] * kKDim + 64 * j + xperm64(32 * wg + 8 * cw + g)] =   
            __float2bfloat16(silu_f32(gate) * up);
      }
    }
}
template <bool kK1>
__device__ __forceinline__ void wide2_pair_unit64(const uint8_t* __restrict__ sp, const uint16_t* __restrict__ xb, uint32_t xs_base, uint32_t ws_base,
                                              int lane, int g, int t, int warp, int wg, int cw, float* red, float gse,
                                              void* __restrict__ out, const int* s_pairs, int N, int j) {   
  wide2_pair_unit<8, kK1, 4, 1, 4>(sp, xb, xs_base, ws_base, lane, g, t, warp, wg, cw, red, gse, out, s_pairs, N, j);
}
template <bool kK1, bool kR2 = false>
__global__ void __maxnreg__(88)   
okc_moe_wide2_pair_kernel(const uint8_t* __restrict__ wbase, const float* __restrict__ gs_eff,
                     const uint16_t* __restrict__ xin, void* __restrict__ out,
                     const int* __restrict__ grp_expert, const int* __restrict__ grp_count,
                     const int* __restrict__ grp_pairs, const int* __restrict__ n_groups_ptr,
                     int* __restrict__ unit_ctr, int self_route, const int* __restrict__ topk_ids, int numel,
                     int local_start, int local_count) {
  constexpr int kUnitsPerGroup = kK1 ? 64 : 32;     
  constexpr int kSlabsPerExpert = kK1 ? 512 : 256;
  extern __shared__ __align__(128) uint8_t xs[];
  constexpr bool kN64 = kR2;   
  __shared__ int s_pairs[kN64 ? 2 * kWideN : kWideN];   
  __shared__ int s_ustart[OKC_MAX_GROUPS + 1];
  __shared__ int s_nng[OKC_MAX_GROUPS];
  __shared__ int s_nsl[OKC_MAX_GROUPS];   
  __shared__ int s_unit;
  const uint32_t xs_u32 = (uint32_t)__cvta_generic_to_shared(&xs[0]);
  const uint32_t ring_u32 = (xs_u32 + 1023u) & ~1023u;
  uint8_t* const ringp = xs + (ring_u32 - xs_u32);
  using RT = typename std::conditional<kR2, RoutingB, Routing>::type;   
  RT& rt = *reinterpret_cast<RT*>(ringp + kW2Ring + kW2WRing);   
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, cw = warp & 3;
  if constexpr (!kK1) pdl_trigger();   
  if constexpr (kK1) { if (self_route && blockIdx.x == 0 && tid == 0) *reinterpret_cast<volatile int*>(&g_rt_pair_flag) = 0; }   
  if constexpr (kK1 || !kR2) {   
    if constexpr (kR2) {
      if (self_route) route_cta2<kW2Threads>(topk_ids, numel, local_start, local_count, rt);
    } else {
      if (self_route) route_cta<kW2Threads>(topk_ids, numel, local_start, local_count, rt);
    }
  }
  if constexpr (kK1) {
    pdl_wait();
    pdl_trigger();
    if (self_route && blockIdx.x == 0) {
      rt_publish<kW2Threads>(rt, g_rt_tables[kR2 ? 1 : 0]);
      __threadfence();
      __syncthreads();
      if (tid == 0) okc_st_release_gpu(&g_rt_pair_flag, 1);
    }
  } else {
    if (tid == 0) { while (ld_acquire_gpu(unit_ctr + 1) < (unsigned)gridDim.x) __nanosleep(128); }
    __syncthreads();
    if constexpr (kR2) {
      if (self_route) {   
        rt_fetch<kW2Threads>(rt, g_rt_tables[kR2 ? 1 : 0]);
        __syncthreads();
      }
    }
  }
  const int n_groups = self_route ? rt.ng : __ldg(n_groups_ptr);
  if (warp == 0) {
    const int c = (lane < n_groups) ? (self_route ? rt.gcnt[lane] : __ldg(grp_count + lane)) : 0;
    const int nng = (lane < n_groups) ? c / kWideN + ((c % kWideN) > kSmallMaxN ? 1 : 0) : 0;   
    const int nsl = kN64 ? ((nng + 1) >> 1) : nng;   
    int incl = nsl * kUnitsPerGroup;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int nb = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += nb; }
    if (lane < n_groups) { s_nng[lane] = nng; if constexpr (kN64) s_nsl[lane] = nsl; s_ustart[lane] = incl - nsl * kUnitsPerGroup; }
    if (lane == 31) s_ustart[n_groups] = incl;   
  }
  __syncthreads();
  const int n_units = s_ustart[n_groups];
  bool first_unit = true;
  for (;;) {
    if (tid == 0) s_unit = (first_unit && (int)blockIdx.x < n_units) ? (int)blockIdx.x : (int)gridDim.x + atomicAdd(unit_ctr, 1);
    __syncthreads();
    const int u = s_unit;
    first_unit = false;
    if (u >= n_units) {
      if (u == max(n_units, (int)gridDim.x) + (int)gridDim.x - 1) {   
        *unit_ctr = 0;
        if constexpr (!kK1) unit_ctr[1] = 0;   
      }
      break;
    }
    const int gi = __popc(__ballot_sync(0xffffffffu, (lane + 1 < n_groups) && (s_ustart[lane + 1] <= u)));
    const int rem = u - s_ustart[gi];
    const int nsl = kN64 ? s_nsl[gi] : s_nng[gi];
    const int j = rem / nsl, sl = rem - j * nsl;    
    const int ng = kN64 ? 2 * sl : sl;              
    const bool wide64 = kN64 && (ng + 1 < s_nng[gi]);   
    const int e = self_route ? rt.gexp[gi] : __ldg(grp_expert + gi);
    const int N = min(wide64 ? 2 * kWideN : kWideN, (self_route ? rt.gcnt[gi] : __ldg(grp_count + gi)) - ng * kWideN);
    if constexpr (kR2) {
      if (tid < (kN64 ? 2 * kWideN : kWideN)) s_pairs[tid] = self_route ? (int)rt.pairs[rt.gstart[gi] + ng * kWideN + min(tid, N - 1)]
                                                  : __ldg(grp_pairs + gi * OKC_MAX_PAIRS + ng * kWideN + min(tid, N - 1));
    } else {
      if (tid < (kN64 ? 2 * kWideN : kWideN)) s_pairs[tid] = self_route ? (int)rt.pairs[gi * kRoutePairs + ng * kWideN + min(tid, N - 1)]
                                                  : __ldg(grp_pairs + gi * OKC_MAX_PAIRS + ng * kWideN + min(tid, N - 1));
    }
    __syncthreads();
    static_assert(kK1, "rowpair kernel is K1 only");
    const int slab = 8 * j + 4 * wg + cw;
    const uint8_t* sp = wbase + (size_t)e * kSlabsPerExpert * kSlabBytes + (size_t)slab * kSlabBytes;
    const float gse = __ldg(gs_eff + e);
    float* red = reinterpret_cast<float*>(ringp);
    if constexpr (kN64) {
      if (wide64) wide2_pair_unit64<kK1>(sp, xin, ring_u32, ring_u32 + kW2Ring, lane, g, t, warp, wg, cw, red, gse, out, s_pairs, N, j);   
      else wide2_pair_unit<4, kK1, kW2XStages, kW2Look, 0>(sp, xin, ring_u32, ring_u32 + kW2Ring, lane, g, t, warp, wg, cw, red, gse, out, s_pairs, N, j);
    } else {
      wide2_pair_unit<4, kK1, kW2XStages, kW2Look, 0>(sp, xin, ring_u32, ring_u32 + kW2Ring, lane, g, t, warp, wg, cw, red, gse, out, s_pairs, N, j);   
    }
    __syncthreads();
  }
  if constexpr (kK1) {
    if (tid == 0) { __threadfence(); atomicAdd(unit_ctr + 2, 1); }
  } else {
    pdl_wait();   
  }
}
template <bool kK1, bool kR2 = false>
void launch_wide2_pair(const okc::Tensor& w, const okc::Tensor& gs_eff, const okc::Tensor& xin, okc::Tensor& out,
                  const okc::Tensor& grp_expert, const okc::Tensor& grp_count, const okc::Tensor& grp_pairs,
                  const okc::Tensor& n_groups, const okc::Tensor& ctr, int grid, int self_route,
                  const okc::Tensor& topk_ids, int local_start, int local_count) {
  auto stream = okc::current_stream();
  constexpr int kSmem = kW2Ring + kW2WRing + kW2Pad;
  constexpr int kSmemRoute = kSmem + (int)sizeof(typename std::conditional<kR2, RoutingB, Routing>::type);
  static bool attr_set = false;                  
  if (!attr_set) {
    auto e = cudaFuncSetAttribute(okc_moe_wide2_pair_kernel<kK1, kR2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemRoute);
    TORCH_CHECK(e == cudaSuccess, "okc_moe_wide2 smem attribute: ", cudaGetErrorString(e));
    e = cudaFuncSetAttribute(okc_moe_wide2_pair_kernel<kK1, kR2>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
    TORCH_CHECK(e == cudaSuccess, "okc_moe_wide2 carveout attribute: ", cudaGetErrorString(e));
    attr_set = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kW2Threads);
  cfg.dynamicSmemBytes = self_route ? kSmemRoute : kSmem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_moe_wide2_pair_kernel<kK1, kR2>,
      (const uint8_t*)w.data_ptr(), gs_eff.data_ptr<float>(), (const uint16_t*)xin.data_ptr(),
      (void*)out.data_ptr(), grp_expert.data_ptr<int>(), grp_count.data_ptr<int>(),
      grp_pairs.data_ptr<int>(), n_groups.data_ptr<int>(), ctr.data_ptr<int>() + (kK1 ? 2 : 3), self_route,
      topk_ids.data_ptr<int>(), (int)topk_ids.numel(), local_start, local_count);
  TORCH_CHECK(err == cudaSuccess, "okc_moe_wide2 launch failed: ", cudaGetErrorString(err));
}
__global__ void __launch_bounds__(256) okc_moe_xperm_kernel(const uint32_t* __restrict__ x, uint4* __restrict__ xp, int n_chunks) {
  pdl_wait();
  pdl_trigger();
  const int i = blockIdx.x * 256 + threadIdx.x;   
  if (i < n_chunks) {
    const uint32_t* src = x + (size_t)(i >> 3) * 32 + (i & 7);   
    uint4 v;
    v.x = __ldg(src); v.y = __ldg(src + 8); v.z = __ldg(src + 16); v.w = __ldg(src + 24);
    xp[i] = v;
  }
}
void launch_xperm(const okc::Tensor& x, okc::Tensor& xp) {   
  const int n_chunks = (int)(x.numel() / 8);
  auto stream = okc::current_stream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((n_chunks + 255) / 256);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_moe_xperm_kernel, (const uint32_t*)x.data_ptr(), (uint4*)xp.data_ptr(), n_chunks);
  TORCH_CHECK(err == cudaSuccess, "okc_moe_xperm launch failed: ", cudaGetErrorString(err));
}
constexpr float kPostNormEps = 1e-8f;
__device__ __forceinline__ float bf16lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(lo)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(hi)) << 16);
}
__global__ void __launch_bounds__(256, 2)
okc_finalize_kernel(const uint16_t* __restrict__ y, const uint16_t* __restrict__ pnw, const float* __restrict__ topk_w,
                    const int* __restrict__ ids, int local_start, int local_count, uint16_t* __restrict__ out) {
  __shared__ float s_q[4][8];
  __shared__ float s_rs[4];
  __shared__ float s_g[8];
  __shared__ int s_row[8];
  __shared__ int s_nlive;
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c0 = tid * 16;
  if (warp == 0) {   
    int e = -1;
    if (lane < 8) {
      e = __ldg(ids + tok * 8 + lane) - local_start;
      if ((unsigned)e >= (unsigned)local_count) e = -1;
    }
    const unsigned bal = __ballot_sync(0xffffffffu, e >= 0);
    if (e >= 0) {
      const int k = __popc(bal & ((1u << lane) - 1u));
      s_row[k] = tok * 8 + lane;
      s_g[k] = __ldg(topk_w + tok * 8 + lane);
    }
    if (lane == 0) s_nlive = __popc(bal);
  }
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(pnw + c0)), w1 = __ldg(reinterpret_cast<const uint4*>(pnw + c0 + 8));
  const uint32_t wp[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  pdl_wait();      
  pdl_trigger();
  __syncthreads();
  const int nlive = s_nlive;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  for (int g0 = 0; g0 < nlive; g0 += 4) {   
    uint4 r[4][2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (g0 + k < nlive) {
        const uint4* p = reinterpret_cast<const uint4*>(y + (size_t)s_row[g0 + k] * kKDim + c0);
        r[k][0] = __ldcg(p);
        r[k][1] = __ldcg(p + 1);
      } else {
        r[k][0] = make_uint4(0u, 0u, 0u, 0u);
        r[k][1] = r[k][0];
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t rw[8] = {r[k][0].x, r[k][0].y, r[k][0].z, r[k][0].w, r[k][1].x, r[k][1].y, r[k][1].z, r[k][1].w};
      float q = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float vlo = bf16lo(rw[i]) * (1.f + bf16lo(wp[i])), vhi = bf16hi(rw[i]) * (1.f + bf16hi(wp[i]));
        q += vlo * vlo + vhi * vhi;
      }
      q += __shfl_xor_sync(0xffffffffu, q, 16);
      q += __shfl_xor_sync(0xffffffffu, q, 8);
      q += __shfl_xor_sync(0xffffffffu, q, 4);
      q += __shfl_xor_sync(0xffffffffu, q, 2);
      q += __shfl_xor_sync(0xffffffffu, q, 1);
      if (lane == 0) s_q[k][warp] = q;
    }
    __syncthreads();
    if (tid < 4) {
      float t = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) t += s_q[tid][w];
      s_rs[tid] = (g0 + tid < nlive) ? s_g[g0 + tid] * rsqrtf(t * (1.f / kKDim) + kPostNormEps) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float rs = s_rs[k];
      const uint32_t rw[8] = {r[k][0].x, r[k][0].y, r[k][0].z, r[k][0].w, r[k][1].x, r[k][1].y, r[k][1].z, r[k][1].w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[2 * i] += (bf16lo(rw[i]) * (1.f + bf16lo(wp[i]))) * rs;
        acc[2 * i + 1] += (bf16hi(rw[i]) * (1.f + bf16hi(wp[i]))) * rs;
      }
    }
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = pack_bf16x2(acc[2 * i], acc[2 * i + 1]);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * kKDim + c0);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}
void launch_finalize(const okc::Tensor& y, const okc::Tensor& pnw, const okc::Tensor& topk_w, const okc::Tensor& ids,
                     int local_start, int local_count, okc::Tensor& out) {
  auto stream = okc::current_stream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_finalize_kernel, (const uint16_t*)y.data_ptr(), (const uint16_t*)pnw.data_ptr(),
                                topk_w.data_ptr<float>(), ids.data_ptr<int>(), local_start, local_count, (uint16_t*)out.data_ptr());
  TORCH_CHECK(err == cudaSuccess, "okc_finalize launch failed: ", cudaGetErrorString(err));
}
__global__ void __launch_bounds__(512, 1)
okc_finalize512_kernel(const uint16_t* __restrict__ y, const uint16_t* __restrict__ pnw, const float* __restrict__ topk_w,
                    const int* __restrict__ ids, int local_start, int local_count, uint16_t* __restrict__ out) {
  __shared__ float s_q[8][16];
  __shared__ float s_rs[8];
  __shared__ float s_g[8];
  __shared__ int s_row[8];
  __shared__ int s_nlive;
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c0 = tid * 8;
  if (warp == 0) {   
    int e = -1;
    if (lane < 8) {
      e = __ldg(ids + tok * 8 + lane) - local_start;
      if ((unsigned)e >= (unsigned)local_count) e = -1;
    }
    const unsigned bal = __ballot_sync(0xffffffffu, e >= 0);
    if (e >= 0) {
      const int k = __popc(bal & ((1u << lane) - 1u));
      s_row[k] = tok * 8 + lane;
      s_g[k] = __ldg(topk_w + tok * 8 + lane);
    }
    if (lane == 0) s_nlive = __popc(bal);
  }
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(pnw + c0));
  const uint32_t wp[4] = {w0.x, w0.y, w0.z, w0.w};
  pdl_wait();      
  pdl_trigger();
  __syncthreads();
  const int nlive = s_nlive;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  uint4 r[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < nlive) {
      r[k] = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)s_row[k] * kKDim + c0));
    } else {
      r[k] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t rw[4] = {r[k].x, r[k].y, r[k].z, r[k].w};
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float vlo = bf16lo(rw[i]) * (1.f + bf16lo(wp[i])), vhi = bf16hi(rw[i]) * (1.f + bf16hi(wp[i]));
      q += vlo * vlo + vhi * vhi;
    }
    q += __shfl_xor_sync(0xffffffffu, q, 16);
    q += __shfl_xor_sync(0xffffffffu, q, 8);
    q += __shfl_xor_sync(0xffffffffu, q, 4);
    q += __shfl_xor_sync(0xffffffffu, q, 2);
    q += __shfl_xor_sync(0xffffffffu, q, 1);
    if (lane == 0) s_q[k][warp] = q;
  }
  __syncthreads();
  if (tid < 8) {
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) t += s_q[tid][w];
    s_rs[tid] = (tid < nlive) ? s_g[tid] * rsqrtf(t * (1.f / kKDim) + kPostNormEps) : 0.f;
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float rs = s_rs[k];
    const uint32_t rw[4] = {r[k].x, r[k].y, r[k].z, r[k].w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[2 * i] += (bf16lo(rw[i]) * (1.f + bf16lo(wp[i]))) * rs;
      acc[2 * i + 1] += (bf16hi(rw[i]) * (1.f + bf16hi(wp[i]))) * rs;
    }
  }
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = pack_bf16x2(acc[2 * i], acc[2 * i + 1]);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * kKDim + c0);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
}
void launch_finalize512(const okc::Tensor& y, const okc::Tensor& pnw, const okc::Tensor& topk_w, const okc::Tensor& ids,
                        int local_start, int local_count, okc::Tensor& out) {
  auto stream = okc::current_stream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_finalize512_kernel, (const uint16_t*)y.data_ptr(), (const uint16_t*)pnw.data_ptr(),
                                topk_w.data_ptr<float>(), ids.data_ptr<int>(), local_start, local_count, (uint16_t*)out.data_ptr());
  TORCH_CHECK(err == cudaSuccess, "okc_finalize512 launch failed: ", cudaGetErrorString(err));
}
__device__ __forceinline__ unsigned fpl_ld_relaxed_gpu_u32(const int* p) {
  unsigned v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void fpl_fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__global__ void __launch_bounds__(256, 3)
okc_finalize_poll_kernel(const uint16_t* __restrict__ y, const uint16_t* __restrict__ pnw, const float* __restrict__ topk_w,
                         const int* __restrict__ ids, int local_start, int local_count, int numel, uint16_t* __restrict__ out,
                         int* __restrict__ exp_ctr, int* __restrict__ fin_ctr) {
  __shared__ int s_ecnt[OKC_MAX_GROUPS];
  __shared__ float s_q[2][8];
  __shared__ float s_rs[2];
  __shared__ float s_g[8];
  __shared__ int s_row[8];
  __shared__ int s_nlive;
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c0 = tid * 16;
  if (tid < OKC_MAX_GROUPS) s_ecnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < numel; i += 256) {   
    const int e = __ldg(ids + i) - local_start;
    if ((unsigned)e < (unsigned)local_count) atomicAdd(&s_ecnt[e], 1);
  }
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(pnw + c0)), w1 = __ldg(reinterpret_cast<const uint4*>(pnw + c0 + 8));
  const uint32_t wp[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  __syncthreads();
  int es = -1, fret = 0;
  if (warp == 0) {   
    if (lane < 8) {
      es = __ldg(ids + tok * 8 + lane) - local_start;
      if ((unsigned)es >= (unsigned)local_count) es = -1;
    }
    const unsigned bal = __ballot_sync(0xffffffffu, es >= 0);
    if (es >= 0) {
      const int k = __popc(bal & ((1u << lane) - 1u));
      s_row[k] = tok * 8 + lane;
      s_g[k] = __ldg(topk_w + tok * 8 + lane);
      const int c = s_ecnt[es], r = c & (kWideN - 1);
      const bool all = svc_all(numel);   
      const unsigned tgt_s = all ? 256u * (unsigned)((c + kSmallMaxN - 1) / kSmallMaxN) : ((r > 0 && r <= kSmallMaxN) ? 256u : 0u);   
      const unsigned tgt_w = all ? 0u : 96u * (unsigned)((c / kWideN) + (r > kSmallMaxN ? 1 : 0));      
      const int* ps = exp_ctr + es;
      const int* pw = exp_ctr + OKC_MAX_GROUPS + es;
      unsigned v, w;
      do {   
        v = ld_acquire_gpu(ps);
        w = (tgt_w != 0u) ? ld_acquire_gpu(pw) : 0u;
      } while (v < tgt_s || w < tgt_w);
      fret = atomicAdd(fin_ctr + es, 1);   
    }
    if (lane == 0) s_nlive = __popc(bal);
  }
  __syncthreads();   
  const int nlive = s_nlive;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  for (int g0 = 0; g0 < nlive; g0 += 2) {   
    uint4 r[2][2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (g0 + k < nlive) {
        const uint4* p = reinterpret_cast<const uint4*>(y + (size_t)s_row[g0 + k] * kKDim + c0);
        r[k][0] = __ldcg(p);
        r[k][1] = __ldcg(p + 1);
      } else {
        r[k][0] = make_uint4(0u, 0u, 0u, 0u);
        r[k][1] = r[k][0];
      }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const uint32_t rw[8] = {r[k][0].x, r[k][0].y, r[k][0].z, r[k][0].w, r[k][1].x, r[k][1].y, r[k][1].z, r[k][1].w};
      float q = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float vlo = bf16lo(rw[i]) * (1.f + bf16lo(wp[i])), vhi = bf16hi(rw[i]) * (1.f + bf16hi(wp[i]));
        q += vlo * vlo + vhi * vhi;
      }
      q += __shfl_xor_sync(0xffffffffu, q, 16);
      q += __shfl_xor_sync(0xffffffffu, q, 8);
      q += __shfl_xor_sync(0xffffffffu, q, 4);
      q += __shfl_xor_sync(0xffffffffu, q, 2);
      q += __shfl_xor_sync(0xffffffffu, q, 1);
      if (lane == 0) s_q[k][warp] = q;
    }
    __syncthreads();
    if (tid < 2) {
      float tt = 0.f;
#pragma unroll
      for (int w_ = 0; w_ < 8; ++w_) tt += s_q[tid][w_];
      s_rs[tid] = (g0 + tid < nlive) ? s_g[g0 + tid] * rsqrtf(tt * (1.f / kKDim) + kPostNormEps) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const float rs = s_rs[k];
      const uint32_t rw[8] = {r[k][0].x, r[k][0].y, r[k][0].z, r[k][0].w, r[k][1].x, r[k][1].y, r[k][1].z, r[k][1].w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[2 * i] += (bf16lo(rw[i]) * (1.f + bf16lo(wp[i]))) * rs;
        acc[2 * i + 1] += (bf16hi(rw[i]) * (1.f + bf16hi(wp[i]))) * rs;
      }
    }
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = pack_bf16x2(acc[2 * i], acc[2 * i + 1]);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * kKDim + c0);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
  if (es >= 0 && fret == s_ecnt[es] - 1) { exp_ctr[es] = 0; exp_ctr[OKC_MAX_GROUPS + es] = 0; fin_ctr[es] = 0; }   
  pdl_wait();   
}
void launch_finalize_poll(const okc::Tensor& y, const okc::Tensor& pnw, const okc::Tensor& topk_w, const okc::Tensor& ids,
                          int local_start, int local_count, okc::Tensor& out, okc::Tensor& exp_ctr, okc::Tensor& fin_ctr) {
  auto stream = okc::current_stream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto err = cudaLaunchKernelEx(&cfg, okc_finalize_poll_kernel, (const uint16_t*)y.data_ptr(), (const uint16_t*)pnw.data_ptr(),
                                topk_w.data_ptr<float>(), ids.data_ptr<int>(), local_start, local_count, (int)ids.numel(),
                                (uint16_t*)out.data_ptr(), exp_ctr.data_ptr<int>(), fin_ctr.data_ptr<int>());
  TORCH_CHECK(err == cudaSuccess, "okc_finalize_poll launch failed: ", cudaGetErrorString(err));
}
}  
void okc_finalize_impl(okc::Tensor y, okc::Tensor pnw, okc::Tensor topk_w, okc::Tensor topk_ids, okc::Tensor out,
                  int64_t local_start, int64_t local_count) {
  TORCH_CHECK(out.size(1) == kKDim && y.size(1) == kKDim, "okc_finalize: H must be 4096");
  TORCH_CHECK(topk_ids.numel() == out.size(0) * 8 && topk_w.numel() == topk_ids.numel(), "okc_finalize: ids / weights");
  launch_finalize(y, pnw, topk_w, topk_ids, (int)local_start, (int)local_count, out);
}
void okc_finalize512_impl(okc::Tensor y, okc::Tensor pnw, okc::Tensor topk_w, okc::Tensor topk_ids, okc::Tensor out,
                  int64_t local_start, int64_t local_count) {
  TORCH_CHECK(out.size(1) == kKDim && y.size(1) == kKDim, "okc_finalize512: H must be 4096");
  TORCH_CHECK(topk_ids.numel() == out.size(0) * 8 && topk_w.numel() == topk_ids.numel(), "okc_finalize512: ids / weights");
  launch_finalize512(y, pnw, topk_w, topk_ids, (int)local_start, (int)local_count, out);
}
void okc_finalize_poll_impl(okc::Tensor y, okc::Tensor pnw, okc::Tensor topk_w, okc::Tensor topk_ids, okc::Tensor out,
                       int64_t local_start, int64_t local_count, okc::Tensor exp_ctr, okc::Tensor fin_ctr) {
  TORCH_CHECK(out.size(1) == kKDim && y.size(1) == kKDim, "okc_finalize_poll: H must be 4096");
  TORCH_CHECK(topk_ids.numel() == out.size(0) * 8 && topk_w.numel() == topk_ids.numel(), "okc_finalize_poll: ids / weights");
  TORCH_CHECK(topk_ids.scalar_type() == okc::kInt32 && topk_w.scalar_type() == okc::kFloat32, "okc_finalize_poll: ids int32, weights fp32");
  TORCH_CHECK(exp_ctr.numel() >= 2 * OKC_MAX_GROUPS && fin_ctr.numel() >= OKC_MAX_GROUPS, "okc_finalize_poll: exp_ctr >= 64 ints, fin_ctr >= 32 ints");
  TORCH_CHECK(y.size(0) >= topk_ids.numel(), "okc_finalize_poll: y rows");
  launch_finalize_poll(y, pnw, topk_w, topk_ids, (int)local_start, (int)local_count, out, exp_ctr, fin_ctr);
}
void okc_moe_small_impl(okc::Tensor w, okc::Tensor gs_eff, okc::Tensor xin, okc::Tensor out,
                   okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs,
                   okc::Tensor n_groups, okc::Tensor ctr, int64_t grid, bool is_k1, int64_t wait_entry, int64_t pairs,
                   int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count) {
  TORCH_CHECK(pairs == 1 || pairs == 2, "okc_moe_small: pairs must be 1 or 2");
  TORCH_CHECK(!self_route || topk_ids.numel() <= (self_route == 2 ? kRoute2MaxIds : kRouteMaxIds), "okc_moe_small: self-routing serves <= 2048 route ids (layout a) / <= 2048 (layout b)");
  TORCH_CHECK(self_route != 2 || pairs == 1, "okc_moe_small: layout b serves the paired-wide path (pairs 1)");
  const int sr = (int)self_route, ls = (int)local_start, lc = (int)local_count;
  if (pairs == 1 && sr == 2) {   
    if (is_k1) launch_small<true, 1, false, true>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, (int)wait_entry, sr, topk_ids, ls, lc, w, gs_eff, out, ctr, 0);
    else launch_small<false, 1, false, true>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, (int)wait_entry, sr, topk_ids, ls, lc, w, gs_eff, out, ctr, 0);
  } else if (pairs == 1) {
    if (is_k1) launch_small<true, 1, false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, (int)wait_entry, sr, topk_ids, ls, lc, w, gs_eff, out, ctr, 0);
    else launch_small<false, 1, false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, (int)wait_entry, sr, topk_ids, ls, lc, w, gs_eff, out, ctr, 0);
  } else {
    if (is_k1) launch_small<true, 2, false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, (int)wait_entry, sr, topk_ids, ls, lc, w, gs_eff, out, ctr, 0);
    else launch_small<false, 2, false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, (int)wait_entry, sr, topk_ids, ls, lc, w, gs_eff, out, ctr, 0);
  }
}
void okc_moe_fused_impl(okc::Tensor w13, okc::Tensor gs13, okc::Tensor x, okc::Tensor inter,
                   okc::Tensor w2, okc::Tensor gs2, okc::Tensor y, okc::Tensor grp_expert, okc::Tensor grp_count,
                   okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor topk_ids, okc::Tensor ctr,
                   okc::Tensor exp_ctr, int64_t grid, int64_t pairs, int64_t wait_entry, int64_t self_route,
                   int64_t local_start, int64_t local_count) {
  TORCH_CHECK(pairs == 1 || pairs == 2, "okc_moe_fused: pairs must be 1 or 2");
  TORCH_CHECK(!self_route || topk_ids.numel() <= kRouteMaxIds, "okc_moe_fused: self-routing serves <= 2048 route ids");
  TORCH_CHECK(exp_ctr.numel() >= OKC_MAX_GROUPS, "okc_moe_fused: expert counters");
  const int we = (int)wait_entry, sr = (int)self_route, ls = (int)local_start, lc = (int)local_count;
  if (pairs == 1) {   
    if (topk_ids.numel() <= kSvcAllMaxTokens * 8)   
      launch_svc<1, true, true>(w13, gs13, x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, we, sr, topk_ids, ls, lc, w2, gs2, y, exp_ctr);
    else   
      launch_svc<1, true, false>(w13, gs13, x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, we, sr, topk_ids, ls, lc, w2, gs2, y, exp_ctr);
  } else
    launch_small<true, 2, true>(w13, gs13, x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, we, sr, topk_ids, ls, lc, w2, gs2, y, exp_ctr, 1);
}
void okc_moe_fused_reg_impl(okc::Tensor w13, okc::Tensor gs13, okc::Tensor x, okc::Tensor inter,
                   okc::Tensor w2, okc::Tensor gs2, okc::Tensor y, okc::Tensor grp_expert, okc::Tensor grp_count,
                   okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor topk_ids, okc::Tensor ctr,
                   okc::Tensor exp_ctr, int64_t grid, int64_t pairs, int64_t wait_entry, int64_t self_route,
                   int64_t local_start, int64_t local_count,
                   okc::Tensor topk_w, okc::Tensor pnw, okc::Tensor fout, okc::Tensor fin_ctr) {
  TORCH_CHECK(topk_w.scalar_type() == okc::kFloat32 && topk_w.numel() >= topk_ids.numel(), "c7 fold: topk_weights fp32 [numel]");
  TORCH_CHECK(pnw.scalar_type() == okc::kBFloat16 && pnw.numel() == kKDim, "c7 fold: post_norm_w bf16 [4096]");
  TORCH_CHECK(fout.scalar_type() == okc::kBFloat16 && fout.numel() >= (topk_ids.numel() / 8) * (int64_t)kKDim, "c7 fold: out bf16 [tokens, 4096]");
  TORCH_CHECK(fin_ctr.numel() >= OKC_MAX_GROUPS && topk_ids.numel() <= 64 && self_route && grid >= topk_ids.numel() / 8, "c7 fold: the fold serves <= 8 self-routed tokens (fin_ctr >= 32 ints; grid >= tokens)");
  TORCH_CHECK(pairs == 1 || pairs == 2, "okc_moe_fused_reg: pairs must be 1 or 2");
  TORCH_CHECK(!self_route || topk_ids.numel() <= kRouteMaxIds, "okc_moe_fused_reg: self-routing serves <= 2048 route ids");
  TORCH_CHECK(exp_ctr.numel() >= 8256, "okc_moe_fused_reg: expert counters (the kg8p per-k-split counters (stride 32): 8256 ints)");
  const int we = (int)wait_entry, sr = (int)self_route, ls = (int)local_start, lc = (int)local_count;
  if (pairs == 1)
    launch_small_reg<true, 1, true>(w13, gs13, x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, we, sr, topk_ids, ls, lc, w2, gs2, y, exp_ctr, 1, topk_w, pnw, fout, fin_ctr);
  else
    launch_small_reg<true, 2, true>(w13, gs13, x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, we, sr, topk_ids, ls, lc, w2, gs2, y, exp_ctr, 1, topk_w, pnw, fout, fin_ctr);
}
void okc_moe_fused_reg2_impl(okc::Tensor w13, okc::Tensor gs13, okc::Tensor x, okc::Tensor inter,
                   okc::Tensor w2, okc::Tensor gs2, okc::Tensor y, okc::Tensor grp_expert, okc::Tensor grp_count,
                   okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor topk_ids, okc::Tensor ctr,
                   okc::Tensor exp_ctr, int64_t grid, int64_t pairs, int64_t wait_entry, int64_t self_route,
                   int64_t local_start, int64_t local_count,
                   okc::Tensor topk_w, okc::Tensor pnw, okc::Tensor fout, okc::Tensor fin_ctr) {
  TORCH_CHECK(topk_w.scalar_type() == okc::kFloat32 && topk_w.numel() >= topk_ids.numel(), "c7 fold: topk_weights fp32 [numel]");
  TORCH_CHECK(pnw.scalar_type() == okc::kBFloat16 && pnw.numel() == kKDim, "c7 fold: post_norm_w bf16 [4096]");
  TORCH_CHECK(fout.scalar_type() == okc::kBFloat16 && fout.numel() >= (topk_ids.numel() / 8) * (int64_t)kKDim, "c7 fold: out bf16 [tokens, 4096]");
  TORCH_CHECK(fin_ctr.numel() >= OKC_MAX_GROUPS && topk_ids.numel() <= 64 && self_route && grid >= topk_ids.numel() / 8, "c7 fold: the fold serves <= 8 self-routed tokens (fin_ctr >= 32 ints; grid >= tokens)");
  TORCH_CHECK(pairs == 1 || pairs == 2, "okc_moe_fused_reg2: pairs must be 1 or 2");
  TORCH_CHECK(!self_route || topk_ids.numel() <= kRouteMaxIds, "okc_moe_fused_reg2: self-routing serves <= 2048 route ids");
  TORCH_CHECK(exp_ctr.numel() >= OKC_MAX_GROUPS, "okc_moe_fused_reg2: expert counters");
  const int we = (int)wait_entry, sr = (int)self_route, ls = (int)local_start, lc = (int)local_count;
  if (pairs == 1)
    launch_small_reg2<true, 1, true>(w13, gs13, x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, we, sr, topk_ids, ls, lc, w2, gs2, y, exp_ctr, 1, topk_w, pnw, fout, fin_ctr);
  else
    launch_small_reg2<true, 2, true>(w13, gs13, x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, we, sr, topk_ids, ls, lc, w2, gs2, y, exp_ctr, 1, topk_w, pnw, fout, fin_ctr);
}
void okc_moe_wide_impl(okc::Tensor w, okc::Tensor gs_eff, okc::Tensor xin, okc::Tensor out,
                  okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs,
                  okc::Tensor n_groups, okc::Tensor ctr, int64_t grid, bool is_k1, int64_t halves,
                  int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count) {
  TORCH_CHECK(halves == 1 || halves == 2, "okc_moe_wide: halves must be 1 or 2");
  TORCH_CHECK(!self_route || topk_ids.numel() <= kRouteMaxIds, "okc_moe_wide: self-routing serves <= 2048 route ids");
  const int sr = (int)self_route, ls = (int)local_start, lc = (int)local_count;
  if (halves == 2) {
    if (is_k1) launch_wide<true, 2, false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc, w, gs_eff, out, ctr);
    else launch_wide<false, 2, false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc, w, gs_eff, out, ctr);
  } else {
    if (is_k1) launch_wide<true, 1, false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc, w, gs_eff, out, ctr);
    else launch_wide<false, 1, false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc, w, gs_eff, out, ctr);
  }
}
void okc_moe_wide2_impl(okc::Tensor w, okc::Tensor gs_eff, okc::Tensor xin, okc::Tensor out,
                   okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs,
                   okc::Tensor n_groups, okc::Tensor ctr, int64_t grid, bool is_k1,
                   int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count) {
  TORCH_CHECK(!self_route || topk_ids.numel() <= (self_route == 2 ? kRoute2MaxIds : kRouteMaxIds), "okc_moe_wide2: self-routing serves <= 2048 route ids (layout a) / <= 2048 (layout b)");
  const int sr = (int)self_route, ls = (int)local_start, lc = (int)local_count;
  if (sr == 2) {   
    if (is_k1) launch_wide2<true, true>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc);
    else launch_wide2<false, true>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc);
  } else if (is_k1) launch_wide2<true>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc);
  else launch_wide2<false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc);
}
void okc_moe_wide_fused_impl(okc::Tensor w13, okc::Tensor gs13, okc::Tensor x, okc::Tensor inter,
                        okc::Tensor w2, okc::Tensor gs2, okc::Tensor y, okc::Tensor grp_expert, okc::Tensor grp_count,
                        okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor ctr, okc::Tensor exp_ctr, int64_t grid,
                        int64_t halves, int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count) {
  TORCH_CHECK(halves == 1 || halves == 2, "okc_moe_wide_fused: halves must be 1 or 2");
  TORCH_CHECK(!self_route || topk_ids.numel() <= kRouteMaxIds, "okc_moe_wide_fused: self-routing serves <= 2048 route ids");
  TORCH_CHECK(exp_ctr.numel() >= OKC_MAX_GROUPS, "okc_moe_wide_fused: expert counters");
  const int sr = (int)self_route, ls = (int)local_start, lc = (int)local_count;
  if (halves == 2) launch_wide<true, 2, true>(w13, gs13, x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc, w2, gs2, y, exp_ctr);
  else launch_wide<true, 1, true>(w13, gs13, x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc, w2, gs2, y, exp_ctr);
}
void okc_moe_wide2_pair_impl(okc::Tensor w, okc::Tensor gs_eff, okc::Tensor xin, okc::Tensor out,
                   okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs,
                   okc::Tensor n_groups, okc::Tensor ctr, int64_t grid, bool is_k1,
                   int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count) {
  TORCH_CHECK(is_k1, "rowpair entry serves only K1");
  TORCH_CHECK(!self_route || topk_ids.numel() <= (self_route == 2 ? kRoute2MaxIds : kRouteMaxIds), "rowpair route capacity");
  const int sr = (int)self_route, ls = (int)local_start, lc = (int)local_count;
  if (sr == 2) launch_wide2_pair<true, true>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc);
  else launch_wide2_pair<true, false>(w, gs_eff, xin, out, grp_expert, grp_count, grp_pairs, n_groups, ctr, (int)grid, sr, topk_ids, ls, lc);
}
void okc_moe_xperm_impl(okc::Tensor x, okc::Tensor xp) {
  TORCH_CHECK(x.scalar_type() == okc::kBFloat16 && xp.scalar_type() == okc::kBFloat16, "okc_moe_xperm: bf16 only");
  TORCH_CHECK(x.numel() == xp.numel() && x.numel() % (8 * 64) == 0 && x.numel() > 0, "okc_moe_xperm: rows of whole 64-column blocks");
  launch_xperm(x, xp);
}
void okc_sfu_occupancy_impl(okc::Tensor dst) {
  int out[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  cudaFuncAttributes a; int nb = -1;
  if (cudaFuncGetAttributes(&a, (const void*)okc_moe_small_reg_kernel<true, 1, true>) == cudaSuccess &&
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)okc_moe_small_reg_kernel<true, 1, true>, kThreads, 0) == cudaSuccess) {
    out[0] = nb; out[1] = a.numRegs; out[2] = (int)a.sharedSizeBytes; out[3] = (int)a.localSizeBytes;
  }
  nb = -1;
  if (cudaFuncGetAttributes(&a, (const void*)okc_moe_small_reg2_kernel<true, 1, true>) == cudaSuccess &&
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)okc_moe_small_reg2_kernel<true, 1, true>, kThreads, 0) == cudaSuccess) {
    out[4] = nb; out[5] = a.numRegs; out[6] = (int)a.sharedSizeBytes; out[7] = (int)a.localSizeBytes;
  }
  (void)cudaGetLastError();
  cudaMemcpy(dst.data_ptr(), out, sizeof(out), cudaMemcpyHostToDevice);   
}
"""
_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
namespace okc {
enum ScalarCode : int { kByte = 0, kChar = 1, kShort = 2, kInt32 = 3, kInt64 = 4, kHalf = 5, kFloat32 = 6, kDouble = 7, kBFloat16 = 15 };
struct Tensor {
  void* ptr; int64_t numel_; int64_t size_[2]; int scalar_;
  template <class T> T* data_ptr() const { return reinterpret_cast<T*>(ptr); }
  void* data_ptr() const { return ptr; }
  int64_t numel() const { return numel_; }
  int64_t size(int d) const { return size_[d]; }
  int scalar_type() const { return scalar_; }
};
}  

void okc_set_stream(cudaStream_t s);
static inline okc::Tensor okc_ref(const torch::Tensor& t) {
  okc::Tensor r; r.ptr = t.data_ptr(); r.numel_ = t.numel();
  r.size_[0] = t.dim() > 0 ? t.size(0) : 0; r.size_[1] = t.dim() > 1 ? t.size(1) : 0; r.scalar_ = (int)t.scalar_type(); return r;
}
void okc_align_impl(okc::Tensor topk_ids, int64_t local_start, int64_t local_count, int64_t block_size, okc::Tensor sorted_ids, okc::Tensor expert_ids, okc::Tensor n_padded, okc::Tensor local_ids, okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs, okc::Tensor n_groups);
void okc_finalize_impl(okc::Tensor y, okc::Tensor pnw, okc::Tensor topk_w, okc::Tensor topk_ids, okc::Tensor out, int64_t local_start, int64_t local_count);
void okc_finalize512_impl(okc::Tensor y, okc::Tensor pnw, okc::Tensor topk_w, okc::Tensor topk_ids, okc::Tensor out, int64_t local_start, int64_t local_count);
void okc_finalize_poll_impl(okc::Tensor y, okc::Tensor pnw, okc::Tensor topk_w, okc::Tensor topk_ids, okc::Tensor out, int64_t local_start, int64_t local_count, okc::Tensor exp_ctr, okc::Tensor fin_ctr);
void okc_moe_small_impl(okc::Tensor w, okc::Tensor gs_eff, okc::Tensor xin, okc::Tensor out, okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor ctr, int64_t grid, bool is_k1, int64_t wait_entry, int64_t pairs, int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count);
void okc_moe_fused_impl(okc::Tensor w13, okc::Tensor gs13, okc::Tensor x, okc::Tensor inter, okc::Tensor w2, okc::Tensor gs2, okc::Tensor y, okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor topk_ids, okc::Tensor ctr, okc::Tensor exp_ctr, int64_t grid, int64_t pairs, int64_t wait_entry, int64_t self_route, int64_t local_start, int64_t local_count);
void okc_moe_fused_reg_impl(okc::Tensor w13, okc::Tensor gs13, okc::Tensor x, okc::Tensor inter, okc::Tensor w2, okc::Tensor gs2, okc::Tensor y, okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor topk_ids, okc::Tensor ctr, okc::Tensor exp_ctr, int64_t grid, int64_t pairs, int64_t wait_entry, int64_t self_route, int64_t local_start, int64_t local_count, okc::Tensor topk_w, okc::Tensor pnw, okc::Tensor fout, okc::Tensor fin_ctr);
void okc_moe_fused_reg2_impl(okc::Tensor w13, okc::Tensor gs13, okc::Tensor x, okc::Tensor inter, okc::Tensor w2, okc::Tensor gs2, okc::Tensor y, okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor topk_ids, okc::Tensor ctr, okc::Tensor exp_ctr, int64_t grid, int64_t pairs, int64_t wait_entry, int64_t self_route, int64_t local_start, int64_t local_count, okc::Tensor topk_w, okc::Tensor pnw, okc::Tensor fout, okc::Tensor fin_ctr);
void okc_moe_wide_impl(okc::Tensor w, okc::Tensor gs_eff, okc::Tensor xin, okc::Tensor out, okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor ctr, int64_t grid, bool is_k1, int64_t halves, int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count);
void okc_moe_wide2_impl(okc::Tensor w, okc::Tensor gs_eff, okc::Tensor xin, okc::Tensor out, okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor ctr, int64_t grid, bool is_k1, int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count);
void okc_moe_wide_fused_impl(okc::Tensor w13, okc::Tensor gs13, okc::Tensor x, okc::Tensor inter, okc::Tensor w2, okc::Tensor gs2, okc::Tensor y, okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor ctr, okc::Tensor exp_ctr, int64_t grid, int64_t halves, int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count);
void okc_moe_wide2_pair_impl(okc::Tensor w, okc::Tensor gs_eff, okc::Tensor xin, okc::Tensor out, okc::Tensor grp_expert, okc::Tensor grp_count, okc::Tensor grp_pairs, okc::Tensor n_groups, okc::Tensor ctr, int64_t grid, bool is_k1, int64_t self_route, okc::Tensor topk_ids, int64_t local_start, int64_t local_count);
void okc_moe_xperm_impl(okc::Tensor x, okc::Tensor xp);
void okc_align(torch::Tensor topk_ids, int64_t local_start, int64_t local_count, int64_t block_size, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor n_padded, torch::Tensor local_ids, torch::Tensor grp_expert, torch::Tensor grp_count, torch::Tensor grp_pairs, torch::Tensor n_groups) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_align_impl(okc_ref(topk_ids), local_start, local_count, block_size, okc_ref(sorted_ids), okc_ref(expert_ids), okc_ref(n_padded), okc_ref(local_ids), okc_ref(grp_expert), okc_ref(grp_count), okc_ref(grp_pairs), okc_ref(n_groups)); }
void okc_finalize(torch::Tensor y, torch::Tensor pnw, torch::Tensor topk_w, torch::Tensor topk_ids, torch::Tensor out, int64_t local_start, int64_t local_count) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_finalize_impl(okc_ref(y), okc_ref(pnw), okc_ref(topk_w), okc_ref(topk_ids), okc_ref(out), local_start, local_count); }
void okc_finalize512(torch::Tensor y, torch::Tensor pnw, torch::Tensor topk_w, torch::Tensor topk_ids, torch::Tensor out, int64_t local_start, int64_t local_count) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_finalize512_impl(okc_ref(y), okc_ref(pnw), okc_ref(topk_w), okc_ref(topk_ids), okc_ref(out), local_start, local_count); }
void okc_finalize_poll(torch::Tensor y, torch::Tensor pnw, torch::Tensor topk_w, torch::Tensor topk_ids, torch::Tensor out, int64_t local_start, int64_t local_count, torch::Tensor exp_ctr, torch::Tensor fin_ctr) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_finalize_poll_impl(okc_ref(y), okc_ref(pnw), okc_ref(topk_w), okc_ref(topk_ids), okc_ref(out), local_start, local_count, okc_ref(exp_ctr), okc_ref(fin_ctr)); }
void okc_moe_small(torch::Tensor w, torch::Tensor gs_eff, torch::Tensor xin, torch::Tensor out, torch::Tensor grp_expert, torch::Tensor grp_count, torch::Tensor grp_pairs, torch::Tensor n_groups, torch::Tensor ctr, int64_t grid, bool is_k1, int64_t wait_entry, int64_t pairs, int64_t self_route, torch::Tensor topk_ids, int64_t local_start, int64_t local_count) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_small_impl(okc_ref(w), okc_ref(gs_eff), okc_ref(xin), okc_ref(out), okc_ref(grp_expert), okc_ref(grp_count), okc_ref(grp_pairs), okc_ref(n_groups), okc_ref(ctr), grid, is_k1, wait_entry, pairs, self_route, okc_ref(topk_ids), local_start, local_count); }
void okc_moe_fused(torch::Tensor w13, torch::Tensor gs13, torch::Tensor x, torch::Tensor inter, torch::Tensor w2, torch::Tensor gs2, torch::Tensor y, torch::Tensor grp_expert, torch::Tensor grp_count, torch::Tensor grp_pairs, torch::Tensor n_groups, torch::Tensor topk_ids, torch::Tensor ctr, torch::Tensor exp_ctr, int64_t grid, int64_t pairs, int64_t wait_entry, int64_t self_route, int64_t local_start, int64_t local_count) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_fused_impl(okc_ref(w13), okc_ref(gs13), okc_ref(x), okc_ref(inter), okc_ref(w2), okc_ref(gs2), okc_ref(y), okc_ref(grp_expert), okc_ref(grp_count), okc_ref(grp_pairs), okc_ref(n_groups), okc_ref(topk_ids), okc_ref(ctr), okc_ref(exp_ctr), grid, pairs, wait_entry, self_route, local_start, local_count); }
void okc_moe_fused_reg(torch::Tensor w13, torch::Tensor gs13, torch::Tensor x, torch::Tensor inter, torch::Tensor w2, torch::Tensor gs2, torch::Tensor y, torch::Tensor grp_expert, torch::Tensor grp_count, torch::Tensor grp_pairs, torch::Tensor n_groups, torch::Tensor topk_ids, torch::Tensor ctr, torch::Tensor exp_ctr, int64_t grid, int64_t pairs, int64_t wait_entry, int64_t self_route, int64_t local_start, int64_t local_count, torch::Tensor topk_w, torch::Tensor pnw, torch::Tensor fout, torch::Tensor fin_ctr) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_fused_reg_impl(okc_ref(w13), okc_ref(gs13), okc_ref(x), okc_ref(inter), okc_ref(w2), okc_ref(gs2), okc_ref(y), okc_ref(grp_expert), okc_ref(grp_count), okc_ref(grp_pairs), okc_ref(n_groups), okc_ref(topk_ids), okc_ref(ctr), okc_ref(exp_ctr), grid, pairs, wait_entry, self_route, local_start, local_count, okc_ref(topk_w), okc_ref(pnw), okc_ref(fout), okc_ref(fin_ctr)); }
void okc_moe_fused_reg2(torch::Tensor w13, torch::Tensor gs13, torch::Tensor x, torch::Tensor inter, torch::Tensor w2, torch::Tensor gs2, torch::Tensor y, torch::Tensor grp_expert, torch::Tensor grp_count, torch::Tensor grp_pairs, torch::Tensor n_groups, torch::Tensor topk_ids, torch::Tensor ctr, torch::Tensor exp_ctr, int64_t grid, int64_t pairs, int64_t wait_entry, int64_t self_route, int64_t local_start, int64_t local_count, torch::Tensor topk_w, torch::Tensor pnw, torch::Tensor fout, torch::Tensor fin_ctr) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_fused_reg2_impl(okc_ref(w13), okc_ref(gs13), okc_ref(x), okc_ref(inter), okc_ref(w2), okc_ref(gs2), okc_ref(y), okc_ref(grp_expert), okc_ref(grp_count), okc_ref(grp_pairs), okc_ref(n_groups), okc_ref(topk_ids), okc_ref(ctr), okc_ref(exp_ctr), grid, pairs, wait_entry, self_route, local_start, local_count, okc_ref(topk_w), okc_ref(pnw), okc_ref(fout), okc_ref(fin_ctr)); }
void okc_moe_wide(torch::Tensor w, torch::Tensor gs_eff, torch::Tensor xin, torch::Tensor out, torch::Tensor grp_expert, torch::Tensor grp_count, torch::Tensor grp_pairs, torch::Tensor n_groups, torch::Tensor ctr, int64_t grid, bool is_k1, int64_t halves, int64_t self_route, torch::Tensor topk_ids, int64_t local_start, int64_t local_count) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_wide_impl(okc_ref(w), okc_ref(gs_eff), okc_ref(xin), okc_ref(out), okc_ref(grp_expert), okc_ref(grp_count), okc_ref(grp_pairs), okc_ref(n_groups), okc_ref(ctr), grid, is_k1, halves, self_route, okc_ref(topk_ids), local_start, local_count); }
void okc_moe_wide2(torch::Tensor w, torch::Tensor gs_eff, torch::Tensor xin, torch::Tensor out, torch::Tensor grp_expert, torch::Tensor grp_count, torch::Tensor grp_pairs, torch::Tensor n_groups, torch::Tensor ctr, int64_t grid, bool is_k1, int64_t self_route, torch::Tensor topk_ids, int64_t local_start, int64_t local_count) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_wide2_impl(okc_ref(w), okc_ref(gs_eff), okc_ref(xin), okc_ref(out), okc_ref(grp_expert), okc_ref(grp_count), okc_ref(grp_pairs), okc_ref(n_groups), okc_ref(ctr), grid, is_k1, self_route, okc_ref(topk_ids), local_start, local_count); }
void okc_moe_wide_fused(torch::Tensor w13, torch::Tensor gs13, torch::Tensor x, torch::Tensor inter, torch::Tensor w2, torch::Tensor gs2, torch::Tensor y, torch::Tensor grp_expert, torch::Tensor grp_count, torch::Tensor grp_pairs, torch::Tensor n_groups, torch::Tensor ctr, torch::Tensor exp_ctr, int64_t grid, int64_t halves, int64_t self_route, torch::Tensor topk_ids, int64_t local_start, int64_t local_count) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_wide_fused_impl(okc_ref(w13), okc_ref(gs13), okc_ref(x), okc_ref(inter), okc_ref(w2), okc_ref(gs2), okc_ref(y), okc_ref(grp_expert), okc_ref(grp_count), okc_ref(grp_pairs), okc_ref(n_groups), okc_ref(ctr), okc_ref(exp_ctr), grid, halves, self_route, okc_ref(topk_ids), local_start, local_count); }
void okc_moe_wide2_pair(torch::Tensor w, torch::Tensor gs_eff, torch::Tensor xin, torch::Tensor out, torch::Tensor grp_expert, torch::Tensor grp_count, torch::Tensor grp_pairs, torch::Tensor n_groups, torch::Tensor ctr, int64_t grid, bool is_k1, int64_t self_route, torch::Tensor topk_ids, int64_t local_start, int64_t local_count) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_wide2_pair_impl(okc_ref(w), okc_ref(gs_eff), okc_ref(xin), okc_ref(out), okc_ref(grp_expert), okc_ref(grp_count), okc_ref(grp_pairs), okc_ref(n_groups), okc_ref(ctr), grid, is_k1, self_route, okc_ref(topk_ids), local_start, local_count); }
void okc_moe_xperm(torch::Tensor x, torch::Tensor xp) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_moe_xperm_impl(okc_ref(x), okc_ref(xp)); }
void okc_sfu_occupancy_impl(okc::Tensor dst);
void okc_sfu_occupancy(torch::Tensor dst) { okc_set_stream(at::cuda::getCurrentCUDAStream()); okc_sfu_occupancy_impl(okc_ref(dst)); }
"""
_FUNCTIONS = ["okc_align", "okc_moe_small", "okc_moe_wide", "okc_moe_fused", "okc_moe_fused_reg", "okc_moe_fused_reg2", "okc_moe_wide_fused", "okc_moe_wide2", "okc_moe_wide2_pair", "okc_finalize", "okc_finalize512", "okc_finalize_poll", "okc_moe_xperm", "okc_sfu_occupancy"]
_EXT = None
def _ext():
    global _EXT
    if _EXT is None:
        import hashlib
        from torch.utils.cpp_extension import load
        _prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"   
        t0 = time.time()
        
        
        
        
        
        
        
        
        cpp = "#include <torch/extension.h>\n" + _CPP + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + "".join(
            f'  m.def("{f}", &{f}, "{f}");\n' for f in _FUNCTIONS) + "}\n"
        h = hashlib.sha1((cpp + _CUDA).encode()).hexdigest()[:12]
        name = f"okc_moe_r10r_{h}"
        root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "torch_extensions")
        bdir = os.path.join(root, name)
        os.makedirs(bdir, exist_ok=True)
        for fn, text in (("okc_bind.cpp", cpp), ("okc_moe.cu", _CUDA)):
            p = os.path.join(bdir, fn)
            if not (os.path.exists(p) and open(p).read() == text):
                with open(p, "w") as f:
                    f.write(text)
        _EXT = load(name=name, sources=[os.path.join(bdir, "okc_bind.cpp"), os.path.join(bdir, "okc_moe.cu")],
                    extra_cflags=["-std=c++20", "-O3"], extra_cuda_cflags=["-std=c++20", "-O3", "-Xptxas", "-v"], build_directory=bdir, verbose=True)
        
        if _prev_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = _prev_arch
    return _EXT






@triton.jit
def _okc_post_norm_kernel(y_ptr, w_ptr, s_ptr, ids_ptr, out_ptr, eps, local_start, local_count,
                          TOPK: tl.constexpr, H: tl.constexpr, BLOCK_H: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    tok = tl.program_id(0)
    offs_k = tl.arange(0, TOPK)
    offs_h = tl.arange(0, BLOCK_H)
    hmask = offs_h < H
    rows = tok * TOPK + offs_k
    ids = tl.load(ids_ptr + rows) - local_start
    live = (ids >= 0) & (ids < local_count)
    x = tl.load(y_ptr + rows[:, None] * H + offs_h[None, :],
                mask=live[:, None] & hmask[None, :], other=0.0).to(tl.float32)
    w = 1.0 + tl.load(w_ptr + offs_h, mask=hmask, other=0.0).to(tl.float32)
    yv = x * w[None, :]
    var = tl.sum(yv * yv, axis=1) / H
    s = tl.load(s_ptr + rows).to(tl.float32)
    scale = tl.where(live, s * tl.rsqrt(var + eps), 0.0)
    acc = tl.sum(yv * scale[:, None], axis=0)
    tl.store(out_ptr + tok * H + offs_h, acc.to(out_ptr.dtype.element_ty), mask=hmask)






def _marlin_layer(weights, start, count):
    sl = slice(start, start + count)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(),
        w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(),
        w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(),
        w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return layer


def _scales_ok(sf):
    
    b = sf.view(torch.uint8)
    return bool(((b & 0x80) == 0).all() and ((b & 0x78) != 0).all() and ((b & 0x7F) != 0x7F).all())


def _gs_ok(gs):
    
    g = gs.float()
    return bool(torch.isfinite(g).all() and torch.isfinite(g * float(2 ** 22)).all())


def _repack_expert(w, sf):
    
    N, K2 = w.shape
    K = 2 * K2
    R, C = N // 16, K // 16
    nib = torch.stack((w & 0xF, w >> 4), dim=-1).view(N, K)                 
    
    
    nib = nib.view(R, 2, 8, 64, 4, 4, 4).permute(0, 3, 5, 2, 4, 1, 6)         
    nib = nib.reshape(R, C, 32, 8).to(torch.int64)                            
    sign = (nib >> 3) & 1
    mag = nib & 7
    
    
    
    word = (mag[..., 0] << 6) | (sign[..., 0] << 15) | (mag[..., 1] << 22) | (sign[..., 1] << 31) \
        | (mag[..., 4] << 2) | (sign[..., 4] << 11) | (mag[..., 5] << 18) | (sign[..., 5] << 27) \
        | (mag[..., 2] & 3) | (sign[..., 2] << 9) | ((mag[..., 2] >> 2) << 10) \
        | ((mag[..., 3] & 3) << 16) | (sign[..., 3] << 25) | ((mag[..., 3] >> 2) << 26) \
        | (mag[..., 6] << 12) | (sign[..., 6] << 21) | (mag[..., 7] << 28)
    word = word.view(R, 64, 4, 32)                                            
    word = word | (torch.roll(sign[..., 7].view(R, 64, 4, 32), shifts=1, dims=2) << 5)   
    ok = _fw5_check(word, nib.view(R, 64, 4, 32, 8))                          
    word = _x18_code(word)                                                    
    ok = ok and _x18_check(word, nib.view(R, 64, 4, 32, 8))                   
    word = word.reshape(R, C, 32)                                             
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    words = word.view(R, 64, 4, 32).permute(0, 1, 3, 2).reshape(R, 64, 128)   
    wbytes = words.contiguous().view(torch.uint8).view(R, 64, 512)
    sb = (sf.view(torch.uint8) & 0x7F).view(R, 2, 8, 64, 4).permute(0, 3, 2, 4, 1).reshape(R, 64, 64)
    return torch.cat((wbytes, sb.contiguous()), dim=-1).contiguous(), ok

def _fw5_check(word, nib):
    M = 0x81C081C0
    wn = torch.roll(word, shifts=-1, dims=2)
    regs = (word & M, (word << 4) & M, ((word << 6) & 0x80C080C0) | ((word >> 2) & 0x01000100),
            ((word >> 6) | ((wn & 0x3F) << 26)) & M)
    s = (nib >> 3) & 1
    m = nib & 7
    ok = True
    for r, (lo, hi) in zip(regs, ((0, 1), (4, 5), (2, 3), (6, 7))):
        e = (s[..., lo] << 15) | (m[..., lo] << 6) | (s[..., hi] << 31) | (m[..., hi] << 22)
        ok = ok and bool(torch.equal(r, e))
    return ok

_FW5X_CODE = ((17, 25), (9, 17), (1, 9), (0, 8), (16, 24), (10, 2), (26, 18))   


def _fw5x_code(word):
    
    for c, k in _FW5X_CODE:
        word = word ^ (((word >> k) & 1) << c)
    return word

def _fw5x_check(word, nib):
    
    M = 0x81C081C0
    wn = torch.roll(word, shifts=-1, dims=2)
    regs = (word & M, (word << 4) & M, ((word << 6) ^ (word >> 2)) & M, ((word >> 6) | ((wn & 0x3F) << 26)) & M)
    s = (nib >> 3) & 1
    m = nib & 7
    ok = True
    for r, (lo, hi) in zip(regs, ((0, 1), (4, 5), (2, 3), (6, 7))):
        e = (s[..., lo] << 15) | (m[..., lo] << 6) | (s[..., hi] << 31) | (m[..., hi] << 22)
        ok = ok and bool(torch.equal(r, e))
    return ok

_X18_T = (   
    (0x00000000, 0x00000000, 0x00000040, 0x00000000),
    (0x00000000, 0x00002000, 0x00000082, 0x00000000),
    (0x00000000, 0x00000040, 0x00000001, 0x04000000),
    (0x00000000, 0x00000080, 0x00000000, 0x00000000),
    (0x00000000, 0x00000100, 0x00000000, 0x00000000),
    (0x00000000, 0x20000000, 0x00020000, 0x00000000),
    (0x00000040, 0x00000000, 0x04000000, 0x00000001),
    (0x00000080, 0x00000000, 0x00000000, 0x00000000),
    (0x00000100, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00008000, 0x00000000),
    (0x00000000, 0x40100000, 0x00000100, 0x00000000),
    (0x00000000, 0x00008020, 0x00000000, 0x02000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00000040),
    (0x00002000, 0x00000000, 0x00000000, 0x00000082),
    (0x00104000, 0x00000000, 0x00000000, 0x00000100),
    (0x00208000, 0x00000000, 0x00000000, 0x00000200),
    (0x00000000, 0x00000000, 0x00400000, 0x00000000),
    (0x00000000, 0x20000000, 0x00820000, 0x00000000),
    (0x00000000, 0x00400000, 0x00010400, 0x00000000),
    (0x00000000, 0x00800000, 0x00000000, 0x00000000),
    (0x00000000, 0x01000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00008000),
    (0x00400000, 0x00000000, 0x00000000, 0x00010400),
    (0x00800000, 0x00000000, 0x00000000, 0x00000000),
    (0x01000000, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x80000000, 0x00000000),
    (0x40000010, 0x00000000, 0x01000000, 0x00000000),
    (0x00000000, 0x80200000, 0x00000200, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00400000),
    (0x20000000, 0x00000000, 0x00000000, 0x00820000),
    (0x00000000, 0x00004010, 0x00000000, 0x01000000),
    (0x80000020, 0x00000000, 0x02000000, 0x00000000),
    (0x00000000, 0x00000000, 0x10000000, 0x00000000),
    (0x00000000, 0x00000000, 0x20000000, 0x00000000),
    (0x00000000, 0x04000000, 0x00000000, 0x00000000),
    (0x00000000, 0x08000000, 0x00000000, 0x00000000),
    (0x00000000, 0x10000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x80000000),
    (0x04000000, 0x00000000, 0x00000000, 0x00000000),
    (0x08000000, 0x00000000, 0x00000000, 0x00000000),
    (0x10000000, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00000020),
    (0x00000000, 0x00000000, 0x40000000, 0x00000000),
    (0x00000008, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x10000000),
    (0x00000000, 0x00000000, 0x00000000, 0x20000000),
    (0x00000000, 0x00000000, 0x00000000, 0x40000000),
    (0x00000000, 0x00000008, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00001000),
    (0x00000000, 0x00000000, 0x00000000, 0x00002000),
    (0x00000400, 0x00000000, 0x00000000, 0x00000000),
    (0x00000800, 0x00000000, 0x00000000, 0x00000000),
    (0x00001000, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000020, 0x00000000),
    (0x00000000, 0x00000400, 0x00000000, 0x00000000),
    (0x00000000, 0x00000800, 0x00000000, 0x00000000),
    (0x00000000, 0x00001000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00200000),
    (0x00000000, 0x00000000, 0x00000000, 0x00004000),
    (0x00080000, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00001000, 0x00000000),
    (0x00000000, 0x00000000, 0x00002000, 0x00000000),
    (0x00000000, 0x00000000, 0x00004000, 0x00000000),
    (0x00000000, 0x00080000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000004, 0x00000000),
    (0x00000000, 0x00000000, 0x00000008, 0x00000000),
    (0x00000000, 0x00000001, 0x00000000, 0x00000000),
    (0x00000000, 0x00000002, 0x00000000, 0x00000000),
    (0x00000000, 0x00000004, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00200000, 0x00000000),
    (0x00000001, 0x00000000, 0x00000000, 0x00000000),
    (0x00000002, 0x00000000, 0x00000000, 0x00000000),
    (0x00000004, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000800, 0x00000000),
    (0x00000000, 0x00000000, 0x00000010, 0x00000000),
    (0x00000000, 0x00000200, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00000004),
    (0x00000000, 0x00000000, 0x00000000, 0x00000008),
    (0x00000000, 0x00000000, 0x00000000, 0x00000010),
    (0x00000200, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00040000, 0x00000000),
    (0x00000000, 0x00000000, 0x00080000, 0x00000000),
    (0x00000000, 0x00010000, 0x00000000, 0x00000000),
    (0x00000000, 0x00020000, 0x00000000, 0x00000000),
    (0x00000000, 0x00040000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00000800),
    (0x00010000, 0x00000000, 0x00000000, 0x00000000),
    (0x00020000, 0x00000000, 0x00000000, 0x00000000),
    (0x00040000, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x08000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00100000, 0x00000000),
    (0x00000000, 0x02000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00040000),
    (0x00000000, 0x00000000, 0x00000000, 0x00080000),
    (0x00000000, 0x00000000, 0x00000000, 0x00100000),
    (0x02000000, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000010, 0x00000000, 0x00000000),
    (0x00000000, 0x00000020, 0x00000000, 0x00000000),
    (0x40000000, 0x00000000, 0x00000000, 0x00000000),
    (0x00000020, 0x00000000, 0x02000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00000001),
    (0x00000000, 0x00000000, 0x00000000, 0x08000000),
    (0x00000010, 0x00000000, 0x00000000, 0x00000000),
    (0x00000020, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x04000000, 0x00000001),
    (0x00000000, 0x00002000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000001, 0x04000000),
    (0x00002000, 0x00000000, 0x00000000, 0x00000002),
    (0x00000000, 0x00004000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000020, 0x00000000, 0x02000000),
    (0x00000000, 0x00000000, 0x00000001, 0x00000000),
    (0x00002000, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00100000, 0x00000000, 0x00000000),
    (0x00000000, 0x00200000, 0x00000000, 0x00000000),
    (0x00004000, 0x00000000, 0x00000000, 0x00000000),
    (0x00200000, 0x00000000, 0x00000000, 0x00000200),
    (0x00000000, 0x00000000, 0x00000000, 0x00010000),
    (0x00000000, 0x00002000, 0x00000002, 0x00000000),
    (0x00100000, 0x00000000, 0x00000000, 0x00000000),
    (0x00200000, 0x00000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00000000, 0x00010400),
    (0x00000000, 0x20000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00000000, 0x00010400, 0x00000000),
    (0x20000000, 0x00000000, 0x00000000, 0x00020000),
    (0x00000000, 0x40000000, 0x00000000, 0x00000000),
    (0x00000000, 0x00200000, 0x00000200, 0x00000000),
    (0x00000000, 0x00000000, 0x00010000, 0x00000000),
    (0x20000000, 0x00000000, 0x00000000, 0x00000000),
)
_X18_LUTS = {}   


def _x18_lut(device):
    
    key = str(device)
    if key not in _X18_LUTS:
        T = torch.tensor(_X18_T, dtype=torch.int64, device=device)                 
        v = torch.arange(256, dtype=torch.int64, device=device)
        lut = torch.zeros((16, 256, 4), dtype=torch.int64, device=device)
        for b in range(16):
            for i in range(8):
                lut[b] ^= ((v >> i) & 1).view(256, 1) * T[8 * b + i]
        _X18_LUTS[key] = lut
    return _X18_LUTS[key]


def _x18_code(word):
    
    lut = _x18_lut(word.device)
    v = word.permute(0, 1, 3, 2)                                            
    s = torch.zeros_like(v)
    for b in range(16):
        s ^= lut[b][(v[..., b // 4] >> (8 * (b % 4))) & 0xFF]
    return s.permute(0, 1, 3, 2)


def _x18_check(word, nib):
    
    M = 0x81C081C0
    FULL = 0xFFFFFFFF
    w = [word[:, :, t, :] for t in range(4)]

    def fsr(lo, hi, k):
        return ((lo >> k) | ((hi << (32 - k)) & FULL)) & FULL

    def prmt(x, y, sel):
        b = [(x >> (8 * i)) & 0xFF for i in range(4)] + [(y >> (8 * i)) & 0xFF for i in range(4)]
        r = b[sel & 7]
        for i in range(1, 4):
            r = r | (b[(sel >> (4 * i)) & 7] << (8 * i))
        return r

    f23, f32 = fsr(w[2], w[3], 18), fsr(w[3], w[2], 18)
    regs = (w[0] & M, w[1] & M, w[2] & M, w[3] & M,
            fsr(w[0], w[1], 20) & M, fsr(w[1], w[0], 20) & M, fsr(w[2], w[3], 22) & M, fsr(w[3], w[2], 22) & M,
            (w[0] << 6) & M, (w[1] << 6) & M, (w[2] << 4) & M, (w[3] << 4) & M,
            (f23 ^ (w[0] << 2)) & M, (f23 ^ prmt(w[0], w[3], 0x6143)) & M,
            (f32 ^ (w[1] << 2)) & M, (f32 ^ prmt(w[1], w[2], 0x6341)) & M)
    s = (nib >> 3) & 1
    m = nib & 7
    ok = True
    for k, r in enumerate(regs):
        t, (lo, hi) = k // 4, ((0, 1), (4, 5), (2, 3), (6, 7))[k % 4]
        e = (s[:, :, t, :, lo] << 15) | (m[:, :, t, :, lo] << 6) | (s[:, :, t, :, hi] << 31) | (m[:, :, t, :, hi] << 22)
        ok = ok and bool(torch.equal(r, e))
    return ok


def _repack_bank(w, sf):
    E = w.shape[0]
    out = torch.empty((E, w.shape[1] // 16, 64, STEP_BYTES), dtype=torch.uint8, device=w.device)
    ok = True
    for e in range(E):
        out[e], ok_e = _repack_expert(w[e], sf[e])
        ok = ok and ok_e
    return out, ok


def _pair_bank(pk):
    
    E, R = pk.shape[0], pk.shape[1]
    v = pk.view(E, R, 16, 4, STEP_BYTES)
    nib = v[..., :512].reshape(E, R, 16, 2048)
    sc = v[..., 512:].reshape(E, R, 16, 4, 32, 2).permute(0, 1, 2, 4, 3, 5).reshape(E, R, 16, 256)
    return torch.cat((nib, sc), dim=-1).contiguous()


def _unpair_bank(pp):
    
    E, R = pp.shape[0], pp.shape[1]
    nib = pp[..., :2048].reshape(E, R, 16, 4, 512)
    sc = pp[..., 2048:].reshape(E, R, 16, 32, 4, 2).permute(0, 1, 2, 4, 3, 5).reshape(E, R, 16, 4, 64)
    return torch.cat((nib, sc), dim=-1).reshape(E, R, 64, STEP_BYTES)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequant_torch(w, sf, gs):
    
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).view(w.shape[0], -1).long()
    grid = torch.tensor(_E2M1, dtype=torch.float32, device=w.device)
    mag = grid[codes & 7]
    vals = torch.where((codes & 8) != 0, -mag, mag)
    return vals * (sf.float() * gs.float()).repeat_interleave(16, dim=-1)



_XPERM64 = [2 * (4 * ((e >> 1) & 7) + 2 * ((e >> 1) >> 4) + (((e >> 1) >> 3) & 1)) + (e & 1) for e in range(64)]
assert sorted(_XPERM64) == list(range(64))


def _xperm64_inverse(rows):
    
    idx = torch.tensor(_XPERM64, dtype=torch.int64, device=rows.device)
    return rows.view(rows.shape[0], K_DIM // 64, 64)[:, :, idx].reshape(rows.shape[0], K_DIM)
def _xperm_x(ext, x):
    xp = torch.empty_like(x)
    ext.okc_moe_xperm(x, xp)
    return xp


def _rel_l2(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _selftest_small(bank, weights, sl, grid, device):
    
    e = 0
    gen = torch.Generator(device=device).manual_seed(1)
    x = torch.randn((32, K_DIM), generator=gen, device=device).to(torch.bfloat16)
    grp_expert = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_count = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_pairs = torch.zeros((MAX_GROUPS * MAX_PAIRS,), dtype=torch.int32, device=device)
    rows = torch.arange(32, dtype=torch.int32, device=device) * TOP_K
    grp_pairs[:32] = rows
    n_groups = torch.ones((1,), dtype=torch.int32, device=device)
    ctr = torch.zeros((6,), dtype=torch.int32, device=device)   
    ectr = torch.zeros((8256,), dtype=torch.int32, device=device)   
    fctr = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)   
    tw8 = torch.ones((8, TOP_K), dtype=torch.float32, device=device)
    fout8 = torch.full((8, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
    pnw_t = weights["post_norm_w"].contiguous()
    ext = _ext()
    w13 = _dequant_torch(weights["w13"][sl][e], weights["w13_sf"][sl][e], weights["w13_gs"][sl][e])
    h = x.float() @ w13.T
    inter_ref = torch.nn.functional.silu(h[:, :K_DIM]) * h[:, K_DIM:]
    del w13, h
    w2 = _dequant_torch(weights["w2"][sl][e], weights["w2_sf"][sl][e], weights["w2_gs"][sl][e])
    msgs = []
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    
    
    ids_sr = torch.full((32, TOP_K), 200, dtype=torch.int32, device=device)
    ids_sr[:, 0] = 0
    for name, n_tok, wide, pairs, sr in (("small", 8, 0, 1, 0), ("small2", 8, 0, 2, 0), ("selfroute", 8, 3, 1, 1),
                                         ("wide8w", 12, 2, 1, 0), ("wide4w", 12, 1, 1, 0),
                                         ("wide2_n12", 12, 8, 1, 0), ("wide2_n20", 20, 8, 1, 0), ("wide2_n32", 32, 8, 1, 0), ("wide2_sr", 12, 8, 1, 1),
                                         ("wide8w_sr", 12, 2, 1, 1), ("wide4w_sr", 12, 1, 1, 1), ("fused", 8, 4, 1, 1), ("fusedring", 8, 8, 1, 1), ("fused2u", 8, 9, 1, 1),
                                         ("fused2", 8, 5, 2, 1), ("wfused8w", 12, 6, 1, 0), ("wfused4w", 12, 7, 1, 0),
                                         ("wfused8w_sr", 12, 6, 1, 1), ("wfused4w_sr", 12, 7, 1, 1)):
        grp_count[0] = n_tok
        if wide >= 3 and wide != 8:
            inter = torch.full((32 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
            y = torch.full((32 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
            ids8 = ids_sr[:8].contiguous()
            if wide == 4:
                ext.okc_moe_fused_reg(bank["w13_pp"], bank["gs13_eff"], x, inter, bank["w2_pp"], bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs, n_groups, ids8, ctr, ectr, grid, 1, 0, 1, 0, 32, tw8, pnw_t, fout8, fctr)
            elif wide == 8:
                ext.okc_moe_fused(bank["w13_pk"], bank["gs13_eff"], x, inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs, n_groups, ids8, ctr, ectr[:32], grid, 1, 0, 1, 0, 32)
            elif wide == 9:
                ext.okc_moe_fused_reg2(bank["w13_pp"], bank["gs13_eff"], x, inter, bank["w2_pp"], bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs, n_groups, ids8, ctr, ectr, grid, 1, 0, 1, 0, 32, tw8, pnw_t, fout8, fctr)
            elif wide == 5:
                ext.okc_moe_fused(bank["w13_pk"], bank["gs13_eff"], x, inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs, n_groups, ids8, ctr, ectr[:32], 3 * sms, 2, 0, 1, 0, 32)
            elif wide in (6, 7):
                hv = 2 if wide == 6 else 1
                ext.okc_moe_wide_fused(bank["w13_pk"], bank["gs13_eff"], x, inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs, n_groups, ctr, ectr[32:], (4 // hv) * sms, hv, sr, ids_sr, 0, 32)
            else:
                ext.okc_moe_small(bank["w13_pk"], bank["gs13_eff"], x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, grid, True, 0, 1, 1, ids_sr[:8].contiguous(), 0, 32)
                ext.okc_moe_small(bank["w2_pk"], bank["gs2_eff"], inter, y, grp_expert, grp_count, grp_pairs, n_groups, ctr, grid, False, 1, 1, 1, ids_sr[:8].contiguous(), 0, 32)
            torch.cuda.synchronize()
            if wide in (6, 7):   
                nng = n_tok // 32 + (1 if n_tok % 32 > 8 else 0)
                if int(ectr[32].item()) != 96 * nng or not bool((ectr[:32] == 0).all()) or not bool((ectr[33:] == 0).all()):
                    return False, f"{name}: wide released count {ectr[32].item()} != {96 * nng}"
                ectr.zero_()
            if not bool((ctr == 0).all()) or not bool((ectr == 0).all()) or not bool((fctr == 0).all()):
                return False, f"{name}: unit / expert / finalizer counters did not self-reset"
            r = rows[:n_tok].long()
            inter_got, y_got = inter[r], y[r]
            y_ref = inter_got.float() @ w2.T
            e1, e2 = _rel_l2(inter_got, inter_ref[:n_tok]), _rel_l2(y_got, y_ref)
            ok = bool(torch.isfinite(inter_got).all() and torch.isfinite(y_got).all() and e1 < 1e-2 and e2 < 1e-2)
            msgs.append(f"{name} inter rel L2 {e1:.2e}, y rel L2 {e2:.2e}")
            if not ok:
                return False, "; ".join(msgs)
            continue
        inter = torch.full((32 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        y = torch.full((32 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        if wide == 8:   
            xp = _xperm_x(ext, x)   
            torch.cuda.synchronize()
            if not torch.equal(_xperm64_inverse(xp), x):
                return False, f"{name}: xperm node output differs from the x-stage word order"
            ext.okc_moe_wide2(bank["w13_pk"], bank["gs13_eff"], xp, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, 2 * sms, True, sr, ids_sr, 0, 32)
            ext.okc_moe_wide2(bank["w2_pk"], bank["gs2_eff"], inter, y, grp_expert, grp_count, grp_pairs, n_groups, ctr, 2 * sms, False, sr, ids_sr, 0, 32)
        elif wide:
            gw = (4 // wide) * sms
            ext.okc_moe_wide(bank["w13_pk"], bank["gs13_eff"], x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, gw, True, wide, sr, ids_sr, 0, 32)
            ext.okc_moe_wide(bank["w2_pk"], bank["gs2_eff"], inter, y, grp_expert, grp_count, grp_pairs, n_groups, ctr, gw, False, wide, sr, ids_sr, 0, 32)
        else:
            gs_ = grid if pairs == 1 else (3 * sms)
            ext.okc_moe_small(bank["w13_pk"], bank["gs13_eff"], x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, gs_, True, 1, pairs, 0, n_groups, 0, 32)
            ext.okc_moe_small(bank["w2_pk"], bank["gs2_eff"], inter, y, grp_expert, grp_count, grp_pairs, n_groups, ctr, gs_, False, 1, pairs, 0, n_groups, 0, 32)
        torch.cuda.synchronize()
        if not bool((ctr == 0).all()):
            return False, f"{name}: unit counters did not self-reset"
        r = rows[:n_tok].long()
        inter_got, y_got = inter[r], y[r]
        if wide == 8:   
            inter_got = _xperm64_inverse(inter_got)
        y_ref = inter_got.float() @ w2.T
        e1, e2 = _rel_l2(inter_got, inter_ref[:n_tok]), _rel_l2(y_got, y_ref)
        ok = bool(torch.isfinite(inter_got).all() and torch.isfinite(y_got).all() and e1 < 1e-2 and e2 < 1e-2)
        msgs.append(f"{name} inter rel L2 {e1:.2e}, y rel L2 {e2:.2e}")
        if not ok:
            return False, "; ".join(msgs)
    del w2
    return True, "; ".join(msgs)


def _selftest_twin(bank, weights, sl, grid, device):
    
    e = 0
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    gen = torch.Generator(device=device).manual_seed(11)
    x = torch.randn((17, K_DIM), generator=gen, device=device).to(torch.bfloat16)
    grp_expert = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_count = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_pairs = torch.zeros((MAX_GROUPS * MAX_PAIRS,), dtype=torch.int32, device=device)
    n_groups = torch.ones((1,), dtype=torch.int32, device=device)
    ctr = torch.zeros((6,), dtype=torch.int32, device=device)
    ectr = torch.zeros((8256,), dtype=torch.int32, device=device)
    ext = _ext()
    w13 = _dequant_torch(weights["w13"][sl][e], weights["w13_sf"][sl][e], weights["w13_gs"][sl][e])
    h = x.float() @ w13.T
    inter_ref = torch.nn.functional.silu(h[:, :K_DIM]) * h[:, K_DIM:]
    del w13, h
    w2 = _dequant_torch(weights["w2"][sl][e], weights["w2_sf"][sl][e], weights["w2_gs"][sl][e])
    msgs = []
    for tag, n_tok, hot, slots in (("twin12", 12, 12, 1), ("twin15", 15, 15, 1), ("twin17off", 17, 12, 1), ("dup48", 16, 16, 3)):
        root = n_tok <= SVC_ALL_MAX_TOKENS
        ids = torch.full((n_tok, TOP_K), 200, dtype=torch.int32, device=device)
        ids[:hot, :slots] = 0
        npairs = hot * slots
        grp_count[0] = npairs
        inter = torch.full((n_tok * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        y = torch.full((n_tok * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        if root:   
            ext.okc_moe_fused(bank["w13_pk"], bank["gs13_eff"], x[:n_tok], inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs,
                              n_groups, ids, ctr, ectr[:MAX_GROUPS], grid, 1, 1, 1, 0, 32)
        else:      
            ext.okc_moe_wide_fused(bank["w13_pk"], bank["gs13_eff"], x[:n_tok], inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert, grp_count,
                                   grp_pairs, n_groups, ctr, ectr[MAX_GROUPS:], 1 * sms, 2, 1, ids, 0, 32)
            ext.okc_moe_fused(bank["w13_pk"], bank["gs13_eff"], x[:n_tok], inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs,
                              n_groups, ids, ctr, ectr[:MAX_GROUPS], grid, 1, 0, 1, 0, 32)
        torch.cuda.synchronize()
        rel_s, rel_w = int(ectr[0].item()), int(ectr[MAX_GROUPS].item())
        want_s, want_w = (256 * ((npairs + 7) // 8), 0) if root else (0, 96)
        others = bool((ectr[1:MAX_GROUPS] == 0).all() and (ectr[MAX_GROUPS + 1:] == 0).all() and (ctr == 0).all())
        if rel_s != want_s or rel_w != want_w or not others:
            return False, f"{tag}: released counts service {rel_s} / wide {rel_w} != {want_s} / {want_w}, or other counters not zero ({ctr.tolist()})"
        ectr.zero_()
        tok = torch.arange(hot, device=device).repeat_interleave(slots)
        slot = torch.arange(slots, device=device).repeat(hot)
        r = tok * TOP_K + slot
        inter_got, y_got = inter[r], y[r]
        y_ref = inter_got.float() @ w2.T
        e1, e2 = _rel_l2(inter_got, inter_ref[tok]), _rel_l2(y_got, y_ref)
        other = torch.ones((n_tok * TOP_K,), dtype=torch.bool, device=device)
        other[r] = False
        untouched = bool(torch.isnan(inter[other]).all() and torch.isnan(y[other]).all())
        ok = bool(torch.isfinite(inter_got).all() and torch.isfinite(y_got).all() and e1 < 1e-2 and e2 < 1e-2 and untouched)
        msgs.append(f"{tag} inter rel L2 {e1:.2e}, y rel L2 {e2:.2e}, releases {rel_s} / {rel_w}, other rows untouched {untouched}")
        if not ok:
            return False, "; ".join(msgs)
    del w2
    return True, "; ".join(msgs)


def _selftest_sr2t(bank, weights, sl, grid, device):
    
    e = 0
    n_tok = 164
    gen = torch.Generator(device=device).manual_seed(3)
    x = torch.randn((n_tok, K_DIM), generator=gen, device=device).to(torch.bfloat16)
    grp_expert = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_count = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_pairs = torch.zeros((MAX_GROUPS * MAX_PAIRS,), dtype=torch.int32, device=device)
    n_groups = torch.ones((1,), dtype=torch.int32, device=device)
    ctr = torch.zeros((6,), dtype=torch.int32, device=device)   
    ext = _ext()
    ids = torch.full((n_tok, TOP_K), 200, dtype=torch.int32, device=device)
    ids[:, 0] = 0
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    inter = torch.full((n_tok * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
    y = torch.full((n_tok * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
    ext.okc_moe_wide2(bank["w13_pk"], bank["gs13_eff"], _xperm_x(ext, x), inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, 2 * sms, True, 2, ids, 0, 32)   
    ext.okc_moe_small(bank["w13_pk"], bank["gs13_eff"], x, inter, grp_expert, grp_count, grp_pairs, n_groups, ctr, grid, True, 0, 1, 2, ids, 0, 32)
    ext.okc_moe_wide2(bank["w2_pk"], bank["gs2_eff"], inter, y, grp_expert, grp_count, grp_pairs, n_groups, ctr, 2 * sms, False, 2, ids, 0, 32)
    ext.okc_moe_small(bank["w2_pk"], bank["gs2_eff"], inter, y, grp_expert, grp_count, grp_pairs, n_groups, ctr, grid, False, 2, 1, 2, ids, 0, 32)   
    torch.cuda.synchronize()
    if not bool((ctr == 0).all()):
        return False, "sr2t: unit counters did not self-reset"
    w13 = _dequant_torch(weights["w13"][sl][e], weights["w13_sf"][sl][e], weights["w13_gs"][sl][e])
    h = x.float() @ w13.T
    inter_ref = torch.nn.functional.silu(h[:, :K_DIM]) * h[:, K_DIM:]
    del w13, h
    w2 = _dequant_torch(weights["w2"][sl][e], weights["w2_sf"][sl][e], weights["w2_gs"][sl][e])
    r = (torch.arange(n_tok, dtype=torch.int64, device=device) * TOP_K)
    inter_got, y_got = inter[r], y[r]
    
    
    inter_got = torch.cat((_xperm64_inverse(inter_got[:160]), inter_got[160:]), 0)
    y_ref = inter_got.float() @ w2.T
    del w2
    e1, e2 = _rel_l2(inter_got, inter_ref), _rel_l2(y_got, y_ref)
    ok = bool(torch.isfinite(inter_got).all() and torch.isfinite(y_got).all() and e1 < 1e-2 and e2 < 1e-2)
    return ok, f"sr2t(1312 ids) inter rel L2 {e1:.2e}, y rel L2 {e2:.2e}"


def _selftest_fold(bank, weights, sl, grid, device, grids=None):
    
    e = 0
    gen = torch.Generator(device=device).manual_seed(3)
    x = torch.randn((8, K_DIM), generator=gen, device=device).to(torch.bfloat16)
    ids = torch.full((8, TOP_K), 200, dtype=torch.int32, device=device)
    ids[:7, 0] = 0
    ids[6, 1] = 0
    tw = torch.rand((8, TOP_K), generator=gen, device=device).softmax(-1).float().contiguous()
    pnw = weights["post_norm_w"].contiguous()
    grp_expert = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_count = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_pairs = torch.zeros((MAX_GROUPS * MAX_PAIRS,), dtype=torch.int32, device=device)
    n_groups = torch.ones((1,), dtype=torch.int32, device=device)
    ctr = torch.zeros((6,), dtype=torch.int32, device=device)
    ectr = torch.zeros((8256,), dtype=torch.int32, device=device)
    fctr = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    ext = _ext()
    w13 = _dequant_torch(weights["w13"][sl][e], weights["w13_sf"][sl][e], weights["w13_gs"][sl][e])
    h = x.float() @ w13.T
    inter_ref = torch.nn.functional.silu(h[:, :K_DIM]) * h[:, K_DIM:]
    del w13, h
    w2 = _dequant_torch(weights["w2"][sl][e], weights["w2_sf"][sl][e], weights["w2_gs"][sl][e])
    pr = torch.tensor([0, 8, 16, 24, 32, 40, 48, 49], device=device)   
    live = (ids >= 0) & (ids < 32)
    msgs = []
    for (name, fn, w13b, w2b), g in zip((("fold_reg", ext.okc_moe_fused_reg, bank["w13_pp"], bank["w2_pp"]), ("fold_reg2", ext.okc_moe_fused_reg2, bank["w13_pp"], bank["w2_pp"])),
                                       grids or (grid, grid)):   
        inter = torch.full((8 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        y = torch.full((8 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        out = torch.full((8, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        fn(w13b, bank["gs13_eff"], x, inter, w2b, bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs,
           n_groups, ids, ctr, ectr, g, 1, 0, 1, 0, 32, tw, pnw, out, fctr)
        torch.cuda.synchronize()
        if not bool((ctr == 0).all() and (ectr == 0).all() and (fctr == 0).all()):
            return False, f"{name}: unit / expert / finalizer counters did not self-reset ({ctr.tolist()}, {ectr[:4].tolist()}, {fctr[:4].tolist()})"
        inter_got, y_got = inter[pr], y[pr]
        y_ref = inter_got.float() @ w2.T
        e1, e2 = _rel_l2(inter_got, inter_ref[pr // TOP_K]), _rel_l2(y_got, y_ref)
        yv = y.float().view(8, TOP_K, K_DIM) * (1.0 + pnw.float())
        yv = torch.where(live.unsqueeze(-1), yv, torch.zeros_like(yv))
        sc = torch.where(live, tw * torch.rsqrt(yv.pow(2).mean(-1) + POST_NORM_EPS), torch.zeros_like(tw))
        out_ref = (yv * sc.unsqueeze(-1)).sum(1).to(torch.bfloat16)
        e3 = _rel_l2(out[:7], out_ref[:7])
        out_node = torch.full((8, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        ext.okc_finalize(y, pnw, tw, ids, out_node, 0, 32)
        torch.cuda.synchronize()
        diff = int((out.view(torch.int16) != out_node.view(torch.int16)).sum())
        zero_ok = bool((out[7] == 0).all())
        ok = bool(torch.isfinite(inter_got).all() and torch.isfinite(y_got).all() and torch.isfinite(out.float()).all()
                  and e1 < 1e-2 and e2 < 1e-2 and e3 < 2e-3 and zero_ok)
        msgs.append(f"{name} inter rel L2 {e1:.2e}, y rel L2 {e2:.2e}, out vs node math rel L2 {e3:.2e}, {diff} of {8 * K_DIM} bf16 differ from the finalize node, no-route token zeros {zero_ok}")
        if not ok:
            return False, "; ".join(msgs)
    del w2
    return True, "; ".join(msgs)
def _selftest_fold_poll(bank, weights, sl, grid, device):
    
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    gen = torch.Generator(device=device).manual_seed(5)
    x = torch.randn((16, K_DIM), generator=gen, device=device).to(torch.bfloat16)
    ids = torch.full((16, TOP_K), 200, dtype=torch.int32, device=device)
    ids[:12, 0] = 0
    ids[:6, 1] = 1
    ids[12:15, 0] = 2
    tw = torch.rand((16, TOP_K), generator=gen, device=device).softmax(-1).float().contiguous()
    pnw = weights["post_norm_w"].contiguous()
    grp_expert = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_count = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_pairs = torch.zeros((MAX_GROUPS * MAX_PAIRS,), dtype=torch.int32, device=device)
    n_groups = torch.ones((1,), dtype=torch.int32, device=device)
    ctr = torch.zeros((6,), dtype=torch.int32, device=device)
    ectr = torch.zeros((8256,), dtype=torch.int32, device=device)
    fctr = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    ext = _ext()
    live = (ids >= 0) & (ids < 32)
    msgs = []
    for rep in range(2):
        inter = torch.full((16 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        y = torch.full((16 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        out = torch.full((16, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        ext.okc_moe_fused(bank["w13_pk"], bank["gs13_eff"], x, inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs,
                          n_groups, ids, ctr, ectr[:MAX_GROUPS], grid, 1, 1, 1, 0, 32)   
        ext.okc_finalize_poll(y, pnw, tw, ids, out, 0, 32, ectr, fctr)
        torch.cuda.synchronize()
        if not bool((ctr == 0).all() and (ectr == 0).all() and (fctr == 0).all()):
            return False, f"fold_poll rep {rep}: unit / expert / finalizer counters did not self-reset ({ctr.tolist()}, small {ectr[:4].tolist()}, wide {ectr[32:36].tolist()}, fin {fctr[:4].tolist()})"
        rows = live.flatten().nonzero(as_tuple=True)[0]
        y_live = y[rows]
        yv = y.float().view(16, TOP_K, K_DIM) * (1.0 + pnw.float())
        yv = torch.where(live.unsqueeze(-1), yv, torch.zeros_like(yv))
        sc = torch.where(live, tw * torch.rsqrt(yv.pow(2).mean(-1) + POST_NORM_EPS), torch.zeros_like(tw))
        out_ref = (yv * sc.unsqueeze(-1)).sum(1).to(torch.bfloat16)
        e3 = _rel_l2(out[:15], out_ref[:15])
        out_node = torch.full((16, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        ext.okc_finalize(y, pnw, tw, ids, out_node, 0, 32)
        torch.cuda.synchronize()
        diff = int((out.view(torch.int16) != out_node.view(torch.int16)).sum())
        zero_ok = bool((out[15] == 0).all())
        ok = bool(torch.isfinite(y_live).all() and torch.isfinite(out.float()).all() and e3 < 2e-3 and zero_ok and diff == 0)
        msgs.append(f"fold_poll rep {rep}: y rows finite {bool(torch.isfinite(y_live).all())}, out vs node math rel L2 {e3:.2e}, {diff} of {16 * K_DIM} bf16 differ from the finalize node, no-route token zeros {zero_ok}")
        if not ok:
            return False, "; ".join(msgs)
    return True, "; ".join(msgs)


def _selftest_fold_poll24(bank, weights, sl, grid, device):
    
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    gen = torch.Generator(device=device).manual_seed(5)
    x = torch.randn((24, K_DIM), generator=gen, device=device).to(torch.bfloat16)   
    ids = torch.full((24, TOP_K), 200, dtype=torch.int32, device=device)
    ids[:20, 0] = 0      
    ids[:12, 1] = 1      
    ids[20:23, 0] = 2    
    ids[8:23, 2] = 3     
    tw = torch.rand((24, TOP_K), generator=gen, device=device).softmax(-1).float().contiguous()
    pnw = weights["post_norm_w"].contiguous()
    grp_expert = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_count = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_pairs = torch.zeros((MAX_GROUPS * MAX_PAIRS,), dtype=torch.int32, device=device)
    n_groups = torch.ones((1,), dtype=torch.int32, device=device)
    ctr = torch.zeros((6,), dtype=torch.int32, device=device)
    ectr = torch.zeros((8256,), dtype=torch.int32, device=device)
    fctr = torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device)
    ext = _ext()
    live = (ids >= 0) & (ids < 32)
    msgs = []
    for rep in range(2):
        inter = torch.full((24 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        y = torch.full((24 * TOP_K, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        out = torch.full((24, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        ext.okc_moe_wide_fused(bank["w13_pk"], bank["gs13_eff"], x, inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert, grp_count,
                               grp_pairs, n_groups, ctr, ectr[MAX_GROUPS:], 1 * sms, 2, 1, ids, 0, 32)
        ext.okc_moe_fused(bank["w13_pk"], bank["gs13_eff"], x, inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert, grp_count, grp_pairs,
                          n_groups, ids, ctr, ectr[:MAX_GROUPS], grid, 1, 0, 1, 0, 32)
        ext.okc_finalize_poll(y, pnw, tw, ids, out, 0, 32, ectr, fctr)
        torch.cuda.synchronize()
        if not bool((ctr == 0).all() and (ectr == 0).all() and (fctr == 0).all()):
            return False, f"fold_poll24 rep {rep}: unit / expert / finalizer counters did not self-reset ({ctr.tolist()}, small {ectr[:4].tolist()}, wide {ectr[32:36].tolist()}, fin {fctr[:4].tolist()})"
        rows = live.flatten().nonzero(as_tuple=True)[0]
        y_live = y[rows]
        yv = y.float().view(24, TOP_K, K_DIM) * (1.0 + pnw.float())
        yv = torch.where(live.unsqueeze(-1), yv, torch.zeros_like(yv))
        sc = torch.where(live, tw * torch.rsqrt(yv.pow(2).mean(-1) + POST_NORM_EPS), torch.zeros_like(tw))
        out_ref = (yv * sc.unsqueeze(-1)).sum(1).to(torch.bfloat16)
        e3 = _rel_l2(out[:23], out_ref[:23])
        out_node = torch.full((24, K_DIM), float("nan"), dtype=torch.bfloat16, device=device)
        ext.okc_finalize(y, pnw, tw, ids, out_node, 0, 32)
        torch.cuda.synchronize()
        diff = int((out.view(torch.int16) != out_node.view(torch.int16)).sum())
        zero_ok = bool((out[23] == 0).all())
        ok = bool(torch.isfinite(y_live).all() and torch.isfinite(out.float()).all() and e3 < 2e-3 and zero_ok and diff == 0)
        msgs.append(f"fold_poll24 rep {rep}: y rows finite {bool(torch.isfinite(y_live).all())}, out vs node math rel L2 {e3:.2e}, {diff} of {24 * K_DIM} bf16 differ from the finalize node, no-route token zeros {zero_ok}")
        if not ok:
            return False, "; ".join(msgs)
    return True, "; ".join(msgs)


def _post_norm_ref(y_rows, post_norm_w):
    
    v = y_rows.float() * (1.0 + post_norm_w.float())
    return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)


def _selftest_finalize(post_norm_w, device):
    
    ext = _ext()
    H = post_norm_w.numel()
    gen = torch.Generator(device=device).manual_seed(3)
    bs = 16
    y = torch.randn((bs * TOP_K, H), generator=gen, device=device).to(torch.bfloat16)
    w = torch.rand((bs, TOP_K), generator=gen, device=device).float().contiguous()
    ids = torch.full((bs, TOP_K), 200, dtype=torch.int32, device=device)
    for tk in range(bs):   
        for s_ in range(tk % 9):
            ids[tk, (s_ * 3 + tk) % TOP_K] = (tk * 5 + s_) % 32
    ids = ids.contiguous()
    out = torch.full((bs, H), float("nan"), dtype=torch.bfloat16, device=device)
    ext.okc_finalize(y, post_norm_w, w, ids, out, 0, 32)
    out5 = torch.full((bs, H), float("nan"), dtype=torch.bfloat16, device=device)
    ext.okc_finalize512(y, post_norm_w, w, ids, out5, 0, 32)
    out_t = torch.full((bs, H), float("nan"), dtype=torch.bfloat16, device=device)
    _okc_post_norm_kernel[(bs,)](y, post_norm_w, w, ids, out_t, POST_NORM_EPS, 0, 32, TOPK=TOP_K, H=H,
                                 BLOCK_H=triton.next_power_of_2(H), num_warps=16, launch_pdl=False)
    torch.cuda.synchronize()
    ref = torch.zeros((bs, H), dtype=torch.float32, device=device)
    for tk in range(bs):
        for s_ in range(TOP_K):
            if 0 <= int(ids[tk, s_]) < 32:
                ref[tk] += w[tk, s_] * _post_norm_ref(y[tk * TOP_K + s_][None, :], post_norm_w)[0]
    err = _rel_l2(out, ref)
    diff = int((out.view(torch.int16) != out_t.view(torch.int16)).sum())
    err5 = _rel_l2(out5, ref)
    diff5 = int((out5.view(torch.int16) != out.view(torch.int16)).sum())
    ok = bool(torch.isfinite(out.float()).all() and err < 1e-2 and (out[0] == 0).all()
              and torch.isfinite(out5.float()).all() and err5 < 1e-2 and (out5[0] == 0).all())   
    return ok, f"finalize node rel L2 {err:.2e} vs fp32, {diff} of {bs * H} bf16 outputs differ from the Triton node; fin512 node rel L2 {err5:.2e}, {diff5} differ from the 256-thread node"


def _warm_post_norm(post_norm_w, device):
    
    t0 = time.time()
    H = post_norm_w.numel()
    gen = torch.Generator(device=device).manual_seed(2)
    y = torch.randn((2 * TOP_K, H), generator=gen, device=device).to(torch.bfloat16)
    w = torch.randn((2, TOP_K), generator=gen, device=device).softmax(-1).contiguous()
    ids = torch.arange(2 * TOP_K, dtype=torch.int32, device=device).view(2, TOP_K) * 7   
    out = torch.empty((2, H), dtype=torch.bfloat16, device=device)
    for nw in (8, 16):   
        _okc_post_norm_kernel[(2,)](y, post_norm_w, w, ids, out, POST_NORM_EPS, 0, 32, TOPK=TOP_K, H=H,
                                    BLOCK_H=triton.next_power_of_2(H), num_warps=nw, launch_pdl=True)
    torch.cuda.synchronize()
    


def prepare(weights):
    device = weights["w13"].device
    
    
    
    
    
    _side = {}
    _t_side = time.time()

    def _side_work():
        try:
            torch.cuda.set_device(device)
            t = time.time()
            layers = {(s, c): _marlin_layer(weights, s, c) for s, c in ((0, 32),)}
            torch.cuda.synchronize()
            _side["marlin_s"] = time.time() - t
            _side["layers"] = layers
            t = time.time()
            pnw = weights["post_norm_w"].contiguous()
            H = pnw.numel()
            y = torch.zeros((2 * TOP_K, H), dtype=torch.bfloat16, device=device)
            w = torch.zeros((2, TOP_K), dtype=torch.float32, device=device)
            ids = torch.zeros((2, TOP_K), dtype=torch.int32, device=device)
            o = torch.empty((2, H), dtype=torch.bfloat16, device=device)
            for nw, pdl in ((16, True), (16, False), (8, True)):   
                _okc_post_norm_kernel[(2,)](y, pnw, w, ids, o, POST_NORM_EPS, 0, 32, TOPK=TOP_K, H=H,
                                            BLOCK_H=triton.next_power_of_2(H), num_warps=nw, launch_pdl=pdl)
            torch.cuda.synchronize()
            _side["triton_s"] = time.time() - t
        except Exception as e:  
            _side["error"] = f"{type(e).__name__}: {e}"

    _th = threading.Thread(target=_side_work, name="okc-prepare-side", daemon=True)
    _th.start()
    _ext()
    _th.join()
    
    t0 = time.time()
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    grid = 3 * sms   
    
    
    
    
    _occ = torch.full((8,), -1, dtype=torch.int32, device=device)
    _ext().okc_sfu_occupancy(_occ)
    torch.cuda.synchronize()
    _occ = _occ.tolist()
    if _occ[0] < 1 or _occ[4] < 1:
        raise RuntimeError(f"okc: the register-ring fused kernels cannot be resident on this GPU (occupancy {_occ[0]} / {_occ[4]} CTAs per SM)")
    grid_sfu4 = min(4, _occ[0]) * sms
    grid_sfu8 = min(3, _occ[4]) * sms
    
    banks = {}
    for start, count in ((0, 32),):
        layer = _side["layers"][(start, count)] if "layers" in _side else _marlin_layer(weights, start, count)
        sl = slice(start, start + count)
        small_ok = (_scales_ok(weights["w13_sf"][sl]) and _scales_ok(weights["w2_sf"][sl])
                    and _gs_ok(weights["w13_gs"][sl]) and _gs_ok(weights["w2_gs"][sl]))   
        bank = {
            "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
            "count": count, "size_n": layer.intermediate_size_per_partition, "small_ok": small_ok,
        }
        why = "scale codes outside the non-negative normal range, or a non-finite tensor scale"
        if small_ok and weights["w13"].shape[2] * 2 == K_DIM and weights["w2"].shape[2] * 2 == K_DIM:
            t1 = time.time()
            bank["w13_pk"], ok13 = _repack_bank(weights["w13"][sl], weights["w13_sf"][sl])
            bank["w2_pk"], ok2 = _repack_bank(weights["w2"][sl], weights["w2_sf"][sl])
            bank["w13_pp"] = _pair_bank(bank["w13_pk"])   
            bank["w2_pp"] = _pair_bank(bank["w2_pk"])
            pp_ok = bool(torch.equal(_unpair_bank(bank["w13_pp"]), bank["w13_pk"]) and torch.equal(_unpair_bank(bank["w2_pp"]), bank["w2_pk"]))   
            fw5_ok = ok13 and ok2 and pp_ok   
            bank["gs13_eff"] = (weights["w13_gs"][sl].float() * float(2 ** 22)).contiguous()
            bank["gs2_eff"] = (weights["w2_gs"][sl].float() * float(2 ** 22)).contiguous()
            torch.cuda.synchronize()
            
            small_ok, why = _selftest_small(bank, weights, sl, grid, device) if fw5_ok else (False, "fw5 repack self-check failed")
            if small_ok:   
                ok2, why2 = _selftest_sr2t(bank, weights, sl, grid, device)
                small_ok, why = ok2, why + "; " + why2
            if small_ok:   
                ok3, why3 = _selftest_fold(bank, weights, sl, grid, device, (grid_sfu4, grid_sfu8))   
                small_ok, why = ok3, why + "; " + why3
            if small_ok:   
                ok4, why4 = _selftest_fold_poll(bank, weights, sl, grid, device)
                small_ok, why = ok4, why + "; " + why4
            if small_ok:   
                ok5, why5 = _selftest_twin(bank, weights, sl, grid, device)
                small_ok, why = ok5, why + "; " + why5
            if small_ok:   
                ok6, why6 = _selftest_fold_poll24(bank, weights, sl, grid, device)
                small_ok, why = ok6, why + "; " + why6
            bank["small_ok"] = small_ok
        else:
            bank["small_ok"] = small_ok = False
        
        banks[(start, count)] = bank
    post_norm_w = weights["post_norm_w"].contiguous()
    fin_ok, fin_msg = _selftest_finalize(post_norm_w, device)   
    for bank in banks.values():
        bank["fin_ok"] = fin_ok
    _warm_post_norm(post_norm_w, device)
    torch.cuda.synchronize()
    return {
        "banks": banks,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        "post_norm_w": post_norm_w,
        "grid": grid,
        "grid2": 3 * sms,   
        "grid_sfu4": grid_sfu4,   
        "grid_sfu8": grid_sfu8,   
        "sms": sms,
        
        "unit_ctr": torch.zeros((6,), dtype=torch.int32, device=device),   
        "exp_ctr": torch.zeros((8256,), dtype=torch.int32, device=device),   
        "fin_ctr": torch.zeros((MAX_GROUPS,), dtype=torch.int32, device=device),
    }






BLOCK_SIZE_M_SMALL = 8
BLOCK_SIZE_M_LARGE = 16
BLOCK_SIZE_M_SWITCH = 64  
def _block_size_m(num_tokens, local_count):
    return BLOCK_SIZE_M_SMALL if num_tokens < BLOCK_SIZE_M_SWITCH else BLOCK_SIZE_M_LARGE


MARLIN_BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)   

def _marlin_block_size_m(num_tokens, local_count):
    
    for block_size_m in MARLIN_BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / local_count / block_size_m < 0.9:
            break
    return block_size_m


def kernel_fn(data, state):
    cfg = data["config"]
    local_start, local_count = cfg["local_start"], cfg["local_count"]
    bank = state["banks"][(local_start, local_count)]
    x = data["hidden_states"]
    if not x.is_contiguous():
        x = x.contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    device = x.device

    topk_ids = data["topk_ids"]
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    topk_weights = data["topk_weights"]
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()
    ext = _ext()
    numel = num_tokens * TOP_K
    custom = bank["small_ok"] and size_k == K_DIM and size_n == K_DIM and num_tokens <= CUSTOM_MAX_TOKENS
    
    
    
    
    if custom:
        block_size_m = _block_size_m(num_tokens, local_count)
    else:
        block_size_m = _marlin_block_size_m(num_tokens, local_count)
    sorted_len = -(-(numel + local_count * (block_size_m - 1)) // block_size_m) * block_size_m
    sorted_ids = torch.empty((sorted_len,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((sorted_len // block_size_m,), dtype=torch.int32, device=device)
    n_padded = torch.empty((1,), dtype=torch.int32, device=device)
    local_ids = torch.empty((numel,), dtype=torch.int32, device=device)
    grp_expert = torch.empty((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_count = torch.empty((MAX_GROUPS,), dtype=torch.int32, device=device)
    grp_pairs = torch.empty((MAX_GROUPS * MAX_PAIRS,), dtype=torch.int32, device=device)
    n_groups = torch.empty((1,), dtype=torch.int32, device=device)
    self_route = custom and numel <= SELF_ROUTE_MAX_IDS   
    if not self_route:
        ext.okc_align(topk_ids, local_start, local_count, block_size_m, sorted_ids, expert_ids, n_padded, local_ids,
                      grp_expert, grp_count, grp_pairs, n_groups)
    if custom:
        inter = torch.empty((numel, size_n), dtype=torch.bfloat16, device=device)
        y = torch.empty((numel, size_k), dtype=torch.bfloat16, device=device)   
        grid, ctr = state["grid"], state["unit_ctr"]
        halves = 2 if num_tokens < WIDE_HALVES_SWITCH else 1   
        grid_wide = (4 // halves) * state["sms"]
        if num_tokens <= SMALL_MAX_TOKENS:
            
            
            fused_reg = ext.okc_moe_fused_reg if num_tokens <= 4 else ext.okc_moe_fused_reg2
            w13b, w2b = (bank["w13_pp"], bank["w2_pp"])   
            
            
            out = torch.empty((num_tokens, size_k), dtype=x.dtype, device=device)
            fused_reg(w13b, bank["gs13_eff"], x, inter, w2b, bank["gs2_eff"], y, grp_expert,
                      grp_count, grp_pairs, n_groups, topk_ids, ctr, state["exp_ctr"], (state["grid_sfu4"] if num_tokens <= 4 else state["grid_sfu8"]), 1, 1, 1,   
                      local_start, local_count, topk_weights, state["post_norm_w"], out, state["fin_ctr"])
            return out
        else:
            
            
            
            
            
            
            sr = (2 if numel > 1024 else 1) if self_route else 0   
            ectr = state["exp_ctr"]
            if num_tokens <= FUSE_MAX_TOKENS:
                if num_tokens <= SVC_ALL_MAX_TOKENS:
                    
                    
                    
                    
                    ext.okc_moe_fused(bank["w13_pk"], bank["gs13_eff"], x, inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert,
                                      grp_count, grp_pairs, n_groups, topk_ids, ctr, ectr[:MAX_GROUPS], state["grid"], 1, 1, sr,
                                      local_start, local_count)
                else:
                    ext.okc_moe_wide_fused(bank["w13_pk"], bank["gs13_eff"], x, inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert,
                                           grp_count, grp_pairs, n_groups, ctr, ectr[MAX_GROUPS:], (1 if num_tokens < 48 else 2) * state["sms"], halves, sr, topk_ids,   
                                           local_start, local_count)
                    ext.okc_moe_fused(bank["w13_pk"], bank["gs13_eff"], x, inter, bank["w2_pk"], bank["gs2_eff"], y, grp_expert,
                                      grp_count, grp_pairs, n_groups, topk_ids, ctr, ectr[:MAX_GROUPS], state["grid"], 1, 0, sr,
                                      local_start, local_count)
                
                
                out = torch.empty((num_tokens, size_k), dtype=x.dtype, device=device)
                ext.okc_finalize_poll(y, state["post_norm_w"], topk_weights, topk_ids, out, local_start, local_count, ectr, state["fin_ctr"])
                return out
            else:
                
                
                
                
                if num_tokens <= 256:
                    rowpair = bank.get("rowpair_ok", False)
                    tf1 = rowpair and bank.get("tf1_ok", False)   
                    wide_k1 = ext.okc_moe_wide2_pair if rowpair else ext.okc_moe_wide2
                    
                    wide_k1(bank["w13_pair_pk"] if rowpair else bank["w13_pk"], bank["gs13_eff"], _xperm_x(ext, x), inter, grp_expert, grp_count, grp_pairs, n_groups,
                                      ctr, 2 * state["sms"], True, sr, topk_ids, local_start, local_count)
                else:
                    tf1 = False
                    ext.okc_moe_wide(bank["w13_pk"], bank["gs13_eff"], x, inter, grp_expert, grp_count, grp_pairs, n_groups,
                                     ctr, grid_wide, True, halves, sr, topk_ids, local_start, local_count)
                ext.okc_moe_small(bank["w13_pk"], bank["gs13_eff"], x, inter, grp_expert, grp_count, grp_pairs, n_groups,
                                  ctr, state["grid"], True, 3 if tf1 else 0, 1, sr, topk_ids, local_start, local_count)
                if num_tokens <= 256:
                    ext.okc_moe_wide2(bank["w2_pk"], bank["gs2_eff"], inter, y, grp_expert, grp_count, grp_pairs, n_groups,
                                      ctr, 2 * state["sms"], False, sr, topk_ids, local_start, local_count)
                else:
                    ext.okc_moe_wide(bank["w2_pk"], bank["gs2_eff"], inter, y, grp_expert, grp_count, grp_pairs, n_groups,
                                     ctr, grid_wide, False, halves, sr, topk_ids, local_start, local_count)
                ext.okc_moe_small(bank["w2_pk"], bank["gs2_eff"], inter, y, grp_expert, grp_count, grp_pairs, n_groups,
                                  ctr, state["grid"], False, 2, 1, sr, topk_ids, local_start, local_count)   
    else:
        cache1 = torch.empty((numel, gemm1_n), dtype=x.dtype, device=device)
        cache2 = torch.empty((numel, size_n), dtype=x.dtype, device=device)
        y = torch.empty((numel, size_k), dtype=x.dtype, device=device)
        common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=MARLIN_IS_EP,
                      b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                      use_fp32_reduce=True, is_zp_float=False)
        ws = state["workspace"]
        moe_wna16_marlin_gemm(
            x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
            sorted_ids, expert_ids, n_padded, topk_weights, top_k=TOP_K,
            size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
        silu_and_mul(cache1, cache2, expert_ids=local_ids, expert_step=1)
        moe_wna16_marlin_gemm(
            cache2, y, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
            sorted_ids, expert_ids, n_padded, topk_weights, top_k=1,
            size_m=numel, size_n=size_k, size_k=size_n, **common)

    out = torch.empty((num_tokens, size_k), dtype=x.dtype, device=device)
    if custom and bank["fin_ok"] and 63 < num_tokens <= 132:   
        ext.okc_finalize512(y, state["post_norm_w"], topk_weights, topk_ids, out, local_start, local_count)
    elif custom and bank["fin_ok"] and (num_tokens <= SMALL_MAX_TOKENS or num_tokens > 132):   
        
        ext.okc_finalize(y, state["post_norm_w"], topk_weights, topk_ids, out, local_start, local_count)
    else:
        _okc_post_norm_kernel[(num_tokens,)](
            y, state["post_norm_w"], topk_weights, topk_ids, out, POST_NORM_EPS, local_start, local_count,
            TOPK=TOP_K, H=size_k, BLOCK_H=triton.next_power_of_2(size_k), num_warps=(8 if num_tokens > 132 else 16), launch_pdl=(not 5 <= num_tokens <= 8))
    return out



def _rowpair_raw_rows(w, sf):
    n, k2 = w.shape
    assert n == 8192 and k2 == 2048
    wp = w.view(2, 512, 8, k2).permute(1, 0, 2, 3).reshape(n, k2).contiguous()
    sb = sf.view(torch.uint8)
    sp = sb.view(2, 512, 8, 256).permute(1, 0, 2, 3).reshape(n, 256).contiguous()
    
    wi = wp.view(512, 2, 8, k2).permute(1, 0, 2, 3).reshape(n, k2)
    si = sp.view(512, 2, 8, 256).permute(1, 0, 2, 3).reshape(n, 256)
    assert torch.equal(wi, w) and torch.equal(si, sb), "rowpair raw byte roundtrip"
    return wp, sp

def _rowpair_bank(w, sf):
    out = torch.empty((w.shape[0], 512, 64, STEP_BYTES), dtype=torch.uint8, device=w.device)
    ok = True
    for e in range(w.shape[0]):
        wp, sp = _rowpair_raw_rows(w[e], sf[e])
        out[e], ok_e = _repack_expert(wp, sp)
        ok = ok and ok_e
    return out, ok
def _rowpair_selftest(bank, sms, grid, device):
    
    ext = _ext()
    gen = torch.Generator(device=device).manual_seed(923017)
    checked = 0
    tf_ok, tf_msg, tf_checked = True, "", 0
    for sr, bs in ((1, 128), (2, 256)):
        x = _xperm_x(ext, torch.randn((bs, K_DIM), device=device, generator=gen).to(torch.bfloat16))   
        old = torch.empty((bs * TOP_K, K_DIM), dtype=torch.bfloat16, device=device)
        new = torch.empty_like(old)
        ids = torch.arange(100, 108, device=device, dtype=torch.int32).repeat(bs, 1)
        ge = torch.empty((MAX_GROUPS,), device=device, dtype=torch.int32)
        gc = torch.empty_like(ge)
        gp = torch.empty((MAX_GROUPS * MAX_PAIRS,), device=device, dtype=torch.int32)
        ng = torch.empty((1,), device=device, dtype=torch.int32)
        ctr = torch.zeros((6,), device=device, dtype=torch.int32)
        ns = (0, 1, 8, 9, 16, 17, 24, 31, 32, 33, 40, 41, 63, 64, 65, 96, 127, 128)
        if sr == 2:
            ns += (129, 255, 256)
        for n in ns:
            ids[:, 0] = 100
            ids[:n, 0] = 0
            old.fill_(1.25)
            new.fill_(1.25)
            for packed, output, fn in ((bank["w13_pk"], old, ext.okc_moe_wide2),
                                       (bank["w13_pair_pk"], new, ext.okc_moe_wide2_pair)):
                ctr.zero_()
                fn(packed, bank["gs13_eff"], x, output, ge, gc, gp, ng, ctr,
                   2 * sms, True, sr, ids, 0, 32)
                torch.cuda.synchronize()
                assert ctr.tolist() == [0, 0, 0, 0, 2 * sms, 0], "rowpair K1 completion counters"
            if not torch.equal(old, new):
                return False, f"rowpair bit mismatch sr={sr} count={n}", checked, (False, "tf1 not run: rowpair mismatch", tf_checked)
            checked += 1
            if tf_ok:   
                old.fill_(1.25)
                new.fill_(1.25)
                for we, output in ((0, old), (3, new)):
                    ctr.zero_()
                    ext.okc_moe_wide2_pair(bank["w13_pair_pk"], bank["gs13_eff"], x, output, ge, gc, gp, ng, ctr, 2 * sms, True, sr, ids, 0, 32)
                    ext.okc_moe_small(bank["w13_pk"], bank["gs13_eff"], x, output, ge, gc, gp, ng, ctr, grid, True, we, 1, sr, ids, 0, 32)
                    torch.cuda.synchronize()
                    assert ctr.tolist() == [0, 0, 0, 0, 2 * sms, grid], "tf1 K1 completion counters"
                if torch.equal(old, new):
                    tf_checked += 1
                else:
                    tf_ok, tf_msg = False, f"tf1 bit mismatch sr={sr} count={n}"
    if tf_ok:
        tf_msg = f"tf1 small K1 fetched-tables bitwise pass {tf_checked} cases"
    return True, f"rowpair complete K1 bitwise pass {checked} cases", checked, (tf_ok, tf_msg, tf_checked)


_rowpair_original_prepare = prepare
def prepare(weights):
    state = _rowpair_original_prepare(weights)
    start_time = time.time()
    for (start, count), bank in state["banks"].items():
        bank["rowpair_ok"] = False
        bank["rowpair_selftests"] = 0
        
        if bank["small_ok"]:
            sl = slice(start, start + count)
            bank["w13_pair_pk"], rp_ok = _rowpair_bank(weights["w13"][sl], weights["w13_sf"][sl])
            ok, msg, n, tfr = (_rowpair_selftest(bank, state["sms"], state["grid"], weights["w13"].device) if rp_ok
                               else (False, "fw5 repack self-check failed on the rowpair bank", 0, (False, "tf1 not run", 0)))
            bank["rowpair_ok"] = ok
            bank["rowpair_selftests"] = n
            
            bank["tf1_ok"] = False
            if ok:   
                tok, tmsg, tn = tfr
                bank["tf1_ok"] = tok
                
    torch.cuda.synchronize()
    
    return state
