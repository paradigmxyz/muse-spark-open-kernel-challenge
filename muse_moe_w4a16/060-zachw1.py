# okc: problem=muse_moe_w4a16
"""Routed experts, NVFP4 W4A16. At bs >= 64 (verify 16/32): our own grouped GEMM. Weights are the M side of
RS-wgmma m64nNk16 (A dequantized in registers from a prepacked fragment-order layout, 9 integer ops per 8 codes,
k permuted so each thread owns whole scale blocks), tokens are the N side (B from 128B-swizzled smem, N = tokens
rounded up to 8, so no padding to 16/64-row blocks). A route kernel builds per-expert token lists and work units
(hot experts first), a gather kernel lays the tokens out in the permuted k order, GEMM1 fuses SwiGLU, GEMM2 writes
per-route rows, and a finalize kernel does the post-expert RMSNorm and weighted sum.

Below bs 64: glue rebuild on SGLang's NVFP4 expert path for Muse Spark Open on H200 (Marlin MoE runner), at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f: MuseSpark1xFp4Experts._forward_marlin, starting after the pre-expert norm.

prepare() repacks the experts into Marlin's layout with prepare_moe_nvfp4_layer_for_marlin,
as SGLang does at load. kernel_fn runs moe_align_block_size, two moe_wna16_marlin_gemm
(W4A16, FP32 reduce), silu_and_mul and the Triton post-expert-norm weighted sum.

Differs from SGLang: the expert all-reduce is not run."""

from typing import TypedDict

import types

import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from torch.utils.cpp_extension import load_inline
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


N_EXPERTS = 256
TOP_K = 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
POST_NORM_EPS = 1e-8
LOCAL = 32
NT_MAX = 64      # tokens per work unit of our grouped GEMM
# Our grouped GEMM runs at bs >= this (measured: it loses to the glue at bs 1-4, wins from bs 8 up).
OWN_MIN_BS = 8
THREADS_GEMM = 256  # consumer threads per CTA of the fused kernel (THREADS in CUDA_SRC)
MAX_UNITS = 128  # the route kernel's unit table (MAX_UNITS in CUDA_SRC)
SCHED_INTS = 3 + MAX_UNITS  # queue head, gathered, exit, per-unit GEMM1 done (SCHED_INTS in CUDA_SRC)

_CUDA = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>

// One CTA: global ids -> local ids (-1 when not local), then Marlin's aligned layout over the local
// experts only: experts ascending, each expert's routes padded to a multiple of block_m with numel.
// Each thread keeps its ITEMS routes in registers; the smem atomic that counts a route also ranks it.
template <int ITEMS>
__global__ void route_kernel(const int* __restrict__ topk_ids, int numel, int local_start, int count, int block_m,
                             int* __restrict__ local_ids, int* __restrict__ sorted_ids,
                             int* __restrict__ expert_ids, int* __restrict__ num_post) {
  __shared__ int cnt[32], off[33];
  const int tid = threadIdx.x;
  int e[ITEMS], rank[ITEMS];
  #pragma unroll
  for (int it = 0; it < ITEMS; ++it) {
    int i = tid + it * blockDim.x;
    e[it] = i < numel ? topk_ids[i] - local_start : -1;
  }
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  #pragma unroll
  for (int it = 0; it < ITEMS; ++it) {
    int i = tid + it * blockDim.x;
    if (e[it] < 0 || e[it] >= count) e[it] = -1;
    if (i < numel) local_ids[i] = e[it];
    if (e[it] >= 0) rank[it] = atomicAdd(&cnt[e[it]], 1);
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < count ? cnt[tid] : 0;
    int padded = (c + block_m - 1) / block_m * block_m;
    int incl = padded;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v = __shfl_up_sync(0xffffffff, incl, d);
      if (tid >= d) incl += v;
    }
    off[tid + 1] = incl;
    if (tid == 0) off[0] = 0;
    if (tid == 31) num_post[0] = incl;
  }
  __syncthreads();
  #pragma unroll
  for (int it = 0; it < ITEMS; ++it)
    if (e[it] >= 0) sorted_ids[off[e[it]] + rank[it]] = tid + it * blockDim.x;
  const int total = off[32];
  for (int j = tid; j < total; j += blockDim.x) {
    int lo = 0;  // the expert whose padded range holds j: largest lo with off[lo] <= j
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1)
      if (off[lo + step] <= j) lo += step;
    if (j - off[lo] >= cnt[lo]) sorted_ids[j] = numel;
    if (j % block_m == 0) expert_ids[j / block_m] = lo;
  }
}

// One CTA per token, 512 threads x 8 values (H = 4096): post-expert RMSNorm of each local slot
// (scale by 1 + w first), weighted by its router weight, summed.
template <int TOPK, bool PREFETCH>
__global__ void finalize_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ local_ids,
                                const float* __restrict__ topk_w, const float* __restrict__ nw,
                                __nv_bfloat16* __restrict__ out, int H, float eps) {
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][TOPK];
  const int c0 = tid * 8;
  float w[8];
  {
    float4 a = *reinterpret_cast<const float4*>(nw + c0), b = *reinterpret_cast<const float4*>(nw + c0 + 4);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
  }
  // Every slot's row is in bounds (unrouted ones hold garbage). At small M, load all of them without waiting
  // for the ids (latency); at large M, only the routed ones (bytes).
  bool live[TOPK];
  uint4 raw[TOPK];
  #pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    if (!PREFETCH) live[k] = local_ids[t * TOPK + k] >= 0;
    raw[k] = make_uint4(0, 0, 0, 0);
    if (PREFETCH || live[k]) raw[k] = *reinterpret_cast<const uint4*>(y + (size_t)(t * TOPK + k) * H + c0);
  }
  float v[TOPK][8];
  float ss[TOPK];
  #pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    if (PREFETCH) live[k] = local_ids[t * TOPK + k] >= 0;
    ss[k] = 0.f;
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw[k]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(p[j]);
      v[k][2 * j] = f.x * w[2 * j];
      v[k][2 * j + 1] = f.y * w[2 * j + 1];
    }
    if (live[k]) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) ss[k] += v[k][j] * v[k][j];
    }
  }
  #pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    float s = ss[k];
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffff, s, d);
    if (lane == 0) red[warp][k] = s;
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    if (!live[k]) continue;
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) s += red[i][k];
    float scale = rsqrtf(s / H + eps) * topk_w[t * TOPK + k];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] += v[k][j] * scale;
  }
  uint4 o;
  __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&o);
  #pragma unroll
  for (int j = 0; j < 4; ++j) po[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
  *reinterpret_cast<uint4*>(out + (size_t)t * H + c0) = o;
}

void route(torch::Tensor topk_ids, int64_t local_start, int64_t count, int64_t block_m, torch::Tensor local_ids,
           torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor num_post) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int numel = topk_ids.numel();
  TORCH_CHECK(count <= 32 && numel <= 8 * 1024);
  auto args = std::make_tuple(topk_ids.data_ptr<int>(), numel, (int)local_start, (int)count, (int)block_m,
      local_ids.data_ptr<int>(), sorted_ids.data_ptr<int>(), expert_ids.data_ptr<int>(), num_post.data_ptr<int>());
  auto launch = [&](auto kernel, int threads) {
    std::apply([&](auto... a) { kernel<<<1, threads, 0, stream>>>(a...); }, args);
  };
  if (numel <= 256) launch(route_kernel<1>, 256);
  else if (numel <= 1024) launch(route_kernel<1>, 1024);
  else if (numel <= 2048) launch(route_kernel<2>, 1024);
  else launch(route_kernel<8>, 1024);
}

void finalize(torch::Tensor y, torch::Tensor local_ids, torch::Tensor topk_w, torch::Tensor nw, torch::Tensor out,
              double eps) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int M = out.size(0), H = out.size(1);
  TORCH_CHECK(H == 4096 && local_ids.size(1) == 8);
  auto kernel = M <= 64 ? finalize_kernel<8, true> : finalize_kernel<8, false>;
  kernel<<<M, 512, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
      local_ids.data_ptr<int>(), topk_w.data_ptr<float>(), nw.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, (float)eps);
}
"""
_CPP = """
void route(torch::Tensor topk_ids, int64_t local_start, int64_t count, int64_t block_m, torch::Tensor local_ids,
           torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor num_post);
void finalize(torch::Tensor y, torch::Tensor local_ids, torch::Tensor topk_w, torch::Tensor nw, torch::Tensor out,
              double eps);
"""
_ext = load_inline("muse_moe_glue_v3", _CPP, cuda_sources=_CUDA, functions=["route", "finalize"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _wgmma_fns():
    out = []
    for n in range(8, 65, 8):
        nr = n // 2
        dregs = ",".join(f"%{i}" for i in range(nr))
        a0 = nr
        args_d = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        out.append(f"""
__device__ __forceinline__ void wgmma_n{n}(float* d, const uint32_t* a, uint64_t desc) {{
  asm volatile(
      "{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dregs}}}, {{%{a0},%{a0+1},%{a0+2},%{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n}}\\n"
      : {args_d}
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}}""")
    return "\n".join(out)


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>

#define NT_MAX 64
#define THREADS 256
#define KSTEP 64
#define STAGES 8
#define LOCAL 32
#define MAX_UNITS 128

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// 8 E2M1 codes -> 4 bf16x2 A-fragment registers, times 2^-126 (folded into the scale). Each register takes
// its two codes' sign / e1 / e0 / m bits to bf16 bits 15 / 8 / 7 / 6 (and +16); the prepack places the bits
// so that this costs 9 integer ops per 8 codes (layout in _DQ_SRC).
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* r) {
  const uint32_t T = 0x81C081C0u;
  r[0] = q & T;
  r[1] = (q << 4) & T;
  r[2] = __funnelshift_r(q, q, 6) & T;
  r[3] = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
}

// E4M3 byte (positive, normal) -> bf16 scale * 2^112, as a bf16x2 splat
__device__ __forceinline__ uint32_t scale_splat(uint32_t w, uint32_t sel) {
  uint32_t x = __byte_perm(w, 0, sel);
  return x * 16u + ((232u << 7) | (232u << 23));
}

WGMMA_FNS

struct Units {
  int n;
  int total;
  int e[MAX_UNITS];
  int start[MAX_UNITS];
  int len[MAX_UNITS];
};

template <int N>
__device__ __forceinline__ void wgmma_n(float* d, const uint32_t* a, uint64_t desc);
#define WG_SPEC(n) template <> __device__ __forceinline__ void wgmma_n<n>(float* d, const uint32_t* a, uint64_t desc) { wgmma_n##n(d, a, desc); }
WG_SPEC(8) WG_SPEC(16) WG_SPEC(24) WG_SPEC(32) WG_SPEC(40) WG_SPEC(48) WG_SPEC(56) WG_SPEC(64)

__device__ __forceinline__ void dequant_step(uint4 wv, uint32_t sv, uint32_t (*a)[4]) {
  uint32_t sg = scale_splat(sv, 0x4040), sh = scale_splat(sv, 0x4141);
  const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int kt = 0; kt < 4; kt++) {
    dequant8(wa[kt], a[kt]);
    a[kt][0] = hmul2(a[kt][0], sg);
    a[kt][2] = hmul2(a[kt][2], sg);
    a[kt][1] = hmul2(a[kt][1], sh);
    a[kt][3] = hmul2(a[kt][3], sh);
  }
}

__device__ __forceinline__ void keep(uint32_t (*a)[4]) {
#pragma unroll
  for (int kt = 0; kt < 4; kt++)
    asm volatile("" : "+r"(a[kt][0]), "+r"(a[kt][1]), "+r"(a[kt][2]), "+r"(a[kt][3]));
}

// mbarriers and bulk copies. A producer warp fills a ring of stages; the consumer warps wait on a stage's full
// barrier and release it on its empty barrier once their wgmmas are done reading it.
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
// Weight codes and scales are read once per call: evict them first, so the activation tiles (re-read by every
// row block's tile of a unit), inter and y stay in L2 (a6-s32's measurement).
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(THREADS) : "memory"); }

// Shared memory (dynamic, 1024-aligned): a ring of STAGES stages; stage s holds the activation tile [64 rows][128 B]
// at s * XB (128B swizzle, written by TMA) and the codes [THREADS] uint4 + scales [THREADS] uint16 at
// OFF_W + s * WS_BYTES (one bulk copy, prepacked contiguous per (expert, row block, k step)). Then the barriers.
// A tile's k steps are a multiple of STAGES, so the ring is at stage 0 at every tile start (its phase is carried
// across tiles), and the producer runs ahead into the next tile while the consumers finish the current one.
#define NKS 64
#define XB (NT_MAX * KSTEP * 2)
#define WS_BYTES (THREADS * 18)
#define OFF_W (STAGES * XB)
#define OFF_BAR (OFF_W + STAGES * WS_BYTES)
#define BAR_FULL 0
#define BAR_EMPTY (STAGES * 8)
#define BAR_TFULL (2 * STAGES * 8)
#define BAR_TEMPTY (2 * STAGES * 8 + 16)
#define OFF_TINFO (OFF_BAR + 2 * STAGES * 8 + 32)
#define SMEM_BYTES (OFF_TINFO + 32 + 1024)

// One TMA descriptor per token-tile height (8, 16, ..., 64 rows).
struct ActMaps {
  CUtensorMap m[8];
};

// What a tile is: GEMM1 (mode 1) or GEMM2 (mode 2) row block rb of unit u, k steps [ks0, ks0 + nks). Mode 0 ends
// the consumers' loop.
struct TileDesc {
  int mode, u, rb, ks0, nks;
};
__device__ __forceinline__ TileDesc decode_tile(int tile, int n1, int ntiles, int nrb1, int nrb2) {
  TileDesc d;
  d.ks0 = 0;
  d.nks = NKS;
  if (tile >= ntiles) { d.mode = 0; d.u = d.rb = 0; }
  else if (tile < n1) { d.mode = 1; d.u = tile / nrb1; d.rb = tile - d.u * nrb1; }
  else { const int t2 = tile - n1; d.mode = 2; d.u = t2 / nrb2; d.rb = t2 - d.u * nrb2; }
  return d;
}

// Consumers: nks k steps of one tile (weights as the wgmma A operand, dequantized in registers; tokens as N).
// ph0: the full barriers' phase parity at the tile start.
template <int N>
__device__ __forceinline__ void mainloop(uint32_t sb, const unsigned char* smem, float* acc, int nks, uint32_t ph0) {
  const int tid = threadIdx.x;
  const uint4* wsm = reinterpret_cast<const uint4*>(smem + OFF_W) + tid;
  const uint16_t* ssm = reinterpret_cast<const uint16_t*>(smem + OFF_W + THREADS * 16) + tid;
  const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
  uint32_t aA[4][4], aB[4][4];
  mbar_wait(full0, ph0);
  dequant_step(wsm[0], ssm[0], aA);
  const uint64_t desc0 = ((uint64_t)(1024 >> 4) << 32) | (1ull << 62) | (uint64_t)((sb & 0x3FFFF) >> 4);
#pragma unroll 1
  for (int ks0 = 0; ks0 < nks; ks0 += STAGES) {
    const uint32_t ph = ph0 ^ ((ks0 / STAGES) & 1);
#pragma unroll
    for (int u = 0; u < STAGES; u++) {
      uint32_t (*cur)[4] = (u & 1) ? aB : aA;
      uint32_t (*nxt)[4] = (u & 1) ? aA : aB;
      wg_fence();
#pragma unroll
      for (int kt = 0; kt < 4; kt++) wgmma_n<N>(acc, cur[kt], desc0 + (uint64_t)((u * XB + kt * 32) >> 4));
      wg_commit();
      if (u + 1 < STAGES || ks0 + STAGES < nks) {
        const int un = (u + 1) & (STAGES - 1);
        mbar_wait(full0 + un * 8, (u + 1 < STAGES) ? ph : ph ^ 1);
        dequant_step(wsm[un * (WS_BYTES / 16)], ssm[un * (WS_BYTES / 2)], nxt);
      }
      wg_wait<0>();
      keep(cur);
      mbar_arrive(empty0 + u * 8);
    }
  }
}

// MODE 1: B rows xs[start + n], epilogue SwiGLU -> inter[start+n][logical(col)].
// MODE 2: B rows inter[start + n], epilogue -> y[start+n][col].
template <int MODE>
__device__ __forceinline__ void gemm_tile(uint32_t sb, const unsigned char* smem, const float* __restrict__ gs,
                                          const Units* __restrict__ U, int u, int rb, int nks, uint32_t ph0,
                                          __nv_bfloat16* __restrict__ out, int out_ld) {
  int e = U->e[u], start = U->start[u], T = U->len[u];
  int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; i++) acc[i] = 0.f;
  int nt = (T + 7) >> 3;
  switch (nt) {
    case 1: mainloop<8>(sb, smem, acc, nks, ph0); break;
    case 2: mainloop<16>(sb, smem, acc, nks, ph0); break;
    case 3: mainloop<24>(sb, smem, acc, nks, ph0); break;
    case 4: mainloop<32>(sb, smem, acc, nks, ph0); break;
    case 5: mainloop<40>(sb, smem, acc, nks, ph0); break;
    case 6: mainloop<48>(sb, smem, acc, nks, ph0); break;
    case 7: mainloop<56>(sb, smem, acc, nks, ph0); break;
    default: mainloop<64>(sb, smem, acc, nks, ph0); break;
  }
  float scale = gs[e] * 16384.0f;
  int g = lane >> 2, t2 = (lane & 3) * 2;
  if (MODE == 1) {
    int col = rb * 64 + wi * 8 + g;  // gate row g, up row g+8
    int o = col & 63;
    int lcol = (col & ~63) + ((o >> 2) & 3) * 16 + ((o >> 1) & 1) * 8 + (o >> 4) * 2 + (o & 1);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      if (j < nt) {
#pragma unroll
        for (int q = 0; q < 2; q++) {
          int tok = j * 8 + t2 + q;
          if (tok < T) {
            float gt = acc[j * 4 + q] * scale, up = acc[j * 4 + 2 + q] * scale;
            float h = gt / (1.f + __expf(-gt)) * up;
            out[(size_t)(start + tok) * out_ld + lcol] = __float2bfloat16(h);
          }
        }
      }
    }
  } else {
    int col = rb * 128 + wi * 16 + g;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      if (j < nt) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
          int tok = j * 8 + t2 + (q & 1);
          int cc = col + (q >> 1) * 8;
          if (tok < T) out[(size_t)(start + tok) * out_ld + cc] = __float2bfloat16(acc[j * 4 + q] * scale);
        }
      }
    }
  }
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

#define Q_HEAD 0
#define Q_GATHER 1
#define Q_EXIT 2
#define Q_DONE 3
#define SCHED_INTS (Q_DONE + MAX_UNITS)
#define MAX_GP 32

struct RouteSmem {
  int wc[8][LOCAL];    // per warp, per expert: routes in the warp's slice (then the running position)
  int off[LOCAL + 1];  // expert segment starts in position order
  Units u;
  int my_tok[MAX_GP];  // tokens of the positions this CTA gathers
  int last;
};

__device__ __forceinline__ void spin_until_geq(const int* p, int v) {
  int n = 0;
  while (ld_acquire(p) < v) {
    __nanosleep(64);
    if (++n > (1 << 25)) __trap();  // a co-residency or counter bug fails loudly instead of hanging
  }
}

// The producer (one thread of warp 8): takes tiles from the queue, hands each to the consumers through a 2-slot
// tile ring, and streams its 64 stages through the stage ring without stopping between tiles. A tile's first 8
// weight copies go out before its dependency wait (they depend on nothing), its activation copies after it:
// GEMM1 tiles wait once for every CTA's gather, GEMM2 tiles for their unit's GEMM1 tiles.
__device__ __forceinline__ void producer_loop(uint32_t sb, int* __restrict__ sched, const Units* __restrict__ U,
                                              int n1, int ntiles, int nrb1, int nrb2, int total,
                                              const unsigned char* __restrict__ w13, const unsigned char* __restrict__ w2,
                                              const ActMaps* maps1, const ActMaps* maps2, volatile int* tinfo) {
  const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
  const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
  const uint64_t pol = evict_first_policy();
  int slot = 0;
  uint32_t tpar = 1;
  uint32_t par0 = 1;  // the empty barriers' wait parity for the first round of stages of the next tile
  bool gathered = false;
  for (;;) {
    const TileDesc d = decode_tile(atomicAdd(&sched[Q_HEAD], 1), n1, ntiles, nrb1, nrb2);
    mbar_wait(tempty0 + slot * 8, tpar);
    tinfo[slot * 4 + 0] = d.mode;
    tinfo[slot * 4 + 1] = d.u;
    tinfo[slot * 4 + 2] = d.rb;
    tinfo[slot * 4 + 3] = d.nks;
    mbar_arrive(tfull0 + slot * 8);
    if (++slot == 2) { slot = 0; tpar ^= 1; }
    if (d.mode == 0) break;
    const bool g1 = d.mode == 1;
    const int u = d.u, rb = d.rb;
    const int e = U->e[u], start = U->start[u], T = U->len[u];
    const int nt = min((T + 7) >> 3, 8);
    const unsigned char* wsrc = (g1 ? w13 + (size_t)(e * nrb1 + rb) * NKS * WS_BYTES
                                    : w2 + (size_t)(e * nrb2 + rb) * NKS * WS_BYTES) + (size_t)d.ks0 * WS_BYTES;
    const int kx0 = d.ks0 * KSTEP;
    const CUtensorMap* map = g1 ? &maps1->m[nt - 1] : &maps2->m[nt - 1];
    const uint32_t bytes = WS_BYTES + nt * 1024;
#pragma unroll 1
    for (int s = 0; s < STAGES; s++) {
      mbar_wait(empty0 + s * 8, par0);
      mbar_expect_tx(full0 + s * 8, bytes);
      bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)s * WS_BYTES, WS_BYTES, full0 + s * 8, pol);
    }
    if (g1) {
      if (!gathered) {
        spin_until_geq(&sched[Q_GATHER], total);
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        gathered = true;
      }
    } else {
      spin_until_geq(&sched[Q_DONE + u], nrb1);
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
#pragma unroll 1
    for (int s = 0; s < STAGES; s++) tma_2d(sb + s * XB, map, kx0 + s * KSTEP, start, full0 + s * 8);
    uint32_t par = par0 ^ 1;
#pragma unroll 1
    for (int ks = STAGES; ks < d.nks; ks++) {
      const int s = ks & (STAGES - 1);
      mbar_wait(empty0 + s * 8, par);
      mbar_expect_tx(full0 + s * 8, bytes);
      bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)ks * WS_BYTES, WS_BYTES, full0 + s * 8, pol);
      tma_2d(sb + s * XB, map, kx0 + ks * KSTEP, start, full0 + s * 8);
      if (s == STAGES - 1) par ^= 1;
    }
    par0 ^= (d.nks / STAGES) & 1;
  }
}

// One persistent kernel for routing, gather, GEMM1 (+SwiGLU) and GEMM2. Grid = the CTAs that fit at once
// (cooperative launch). 8 consumer warps + 1 producer warp. Every CTA routes redundantly (deterministic: a route's
// position is its expert's offset plus the count of same-expert routes before it in (warp slice, round, lane)
// order), CTA 0 writes pos_of_route, each CTA gathers its static slice of positions, then the producer takes tiles
// from one dynamic queue: GEMM1 tiles (unit-major, hot units first), then GEMM2 tiles. sched[] is zero at launch
// and the last CTA to exit zeroes it again.
__global__ void __launch_bounds__(THREADS + 32, 2)
moe_fused(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, int R, int local_start,
          const unsigned char* __restrict__ w13q, const float* __restrict__ gs13,
          const unsigned char* __restrict__ w2q, const float* __restrict__ gs2,
          const __grid_constant__ ActMaps maps1, const __grid_constant__ ActMaps maps2,
          __nv_bfloat16* __restrict__ xs, __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y,
          int* __restrict__ pos_of_route, int* __restrict__ sched, int H, int I) {
  extern __shared__ unsigned char smem_dyn[];
  __shared__ RouteSmem rs;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const uint32_t sb0 = (uint32_t)__cvta_generic_to_shared(smem_dyn);
  const uint32_t pad = (1024 - (sb0 & 1023)) & 1023;
  unsigned char* smem = smem_dyn + pad;
  const uint32_t sb = sb0 + pad;
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(sb + OFF_BAR + BAR_FULL + s * 8, 1);
      mbar_init(sb + OFF_BAR + BAR_EMPTY + s * 8, THREADS);
    }
    for (int s = 0; s < 2; s++) {
      mbar_init(sb + OFF_BAR + BAR_TFULL + s * 8, 1);
      mbar_init(sb + OFF_BAR + BAR_TEMPTY + s * 8, THREADS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }

  // ---- routing: per-warp counts (warps 0-7)
  const int nrounds = (R + 31) >> 5, rpw = (nrounds + 7) >> 3;
  const int j0 = w * rpw, j1 = w < 8 ? min(nrounds, j0 + rpw) : 0;
  const unsigned lt = (1u << lane) - 1;
  if (w < 8) rs.wc[w][lane] = 0;
  __syncwarp();
  for (int j = j0; j < j1; j++) {
    int r = j * 32 + lane;
    int e = r < R ? __ldg(ids + r) - local_start : -1;
    if ((unsigned)e >= LOCAL) e = -1;
    unsigned m = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
    __syncwarp();
  }
  __syncthreads();
  int pre = 0, c = 0;
  if (w < 8) {
#pragma unroll
    for (int w2 = 0; w2 < 8; w2++) {
      int v = rs.wc[w2][lane];
      pre += w2 < w ? v : 0;
      c += v;
    }
  }
  if (w == 0) {  // lane = expert: offsets, rank by count (desc, ties by id), units
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    rs.off[lane] = incl - c;
    int total = __shfl_sync(0xffffffffu, incl, 31);
    if (lane == 31) rs.off[32] = incl;
    int rank = 0;
    for (int j = 0; j < 32; j++) {
      int cj = __shfl_sync(0xffffffffu, c, j);
      rank += (cj > c) || (cj == c && j < lane);
    }
    int nch = (c + NT_MAX - 1) / NT_MAX;
    int ubase = 0, nu = 0;
    for (int j = 0; j < 32; j++) {
      int rj = __shfl_sync(0xffffffffu, rank, j), nj = __shfl_sync(0xffffffffu, nch, j);
      ubase += rj < rank ? nj : 0;
      nu += nj;
    }
    int per = nch ? (((c + nch - 1) / nch + 7) & ~7) : 0;
    for (int q = 0; q < nch; q++) {
      rs.u.e[ubase + q] = lane;
      rs.u.start[ubase + q] = incl - c + q * per;
      rs.u.len[ubase + q] = min(per, c - q * per);
    }
    if (lane == 0) { rs.u.n = nu; rs.u.total = total; }
  }
  __syncthreads();
  // ---- routing: positions (same traversal as the count)
  const int total = rs.u.total;
  const int gp = (total + gridDim.x - 1) / gridDim.x;
  const int g0 = blockIdx.x * gp, g1 = min(total, g0 + gp);
  if (w < 8) rs.wc[w][lane] = rs.off[lane] + pre;
  __syncwarp();
  for (int j = j0; j < j1; j++) {
    int r = j * 32 + lane;
    int e = r < R ? __ldg(ids + r) - local_start : -1;
    if ((unsigned)e >= LOCAL) e = -1;
    unsigned m = __match_any_sync(0xffffffffu, e);
    int p = -1;
    if (e >= 0) p = rs.wc[w][e] + __popc(m & lt);
    __syncwarp();
    if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
    __syncwarp();
    if (blockIdx.x == 0 && r < R) pos_of_route[r] = p;
    if (p >= g0 && p < g1) rs.my_tok[p - g0] = r >> 3;
  }
  __syncthreads();
  // ---- gather this CTA's positions: xs[p][c*64 + l] = x[tok][c*64 + phys(l)],
  // l = kt*16 + 8h + 2t + b, phys = 16t + 4kt + 2h + b
  if (tid < THREADS) {
    for (int p = g0; p < g1; p++) {
      const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)rs.my_tok[p - g0] * H);
      uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)p * H);
      for (int i = tid; i < H / 8; i += THREADS) {
        int c8 = i >> 3, kt = (i >> 1) & 3, h = i & 1;
        int base = (c8 * 64 + 4 * kt + 2 * h) >> 1;  // in bf16 pairs
        uint4 v;
        v.x = __ldg(src + base);
        v.y = __ldg(src + base + 8);
        v.z = __ldg(src + base + 16);
        v.w = __ldg(src + base + 24);
        dst[i] = v;
      }
    }
  }
  __syncthreads();
  if (tid == 0 && g1 > g0)
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(&sched[Q_GATHER]), "r"(g1 - g0) : "memory");

  // ---- tiles
  const Units* U = &rs.u;
  const int nrb1 = 2 * I / 128, nrb2 = H / 128;
  const int nu = U->n, n1 = nu * nrb1, ntiles = n1 + nu * nrb2;
  volatile int* tinfo = reinterpret_cast<volatile int*>(smem + OFF_TINFO);
  if (w == 8) {
    if (lane == 0)
      producer_loop(sb, sched, U, n1, ntiles, nrb1, nrb2, total, w13q, w2q, &maps1, &maps2, tinfo);
  } else {
    const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
    int slot = 0;
    uint32_t tpar = 0, ph0 = 0;
    for (;;) {
      mbar_wait(tfull0 + slot * 8, tpar);
      const int mode = tinfo[slot * 4 + 0], u = tinfo[slot * 4 + 1], rb = tinfo[slot * 4 + 2];
      const int nks = tinfo[slot * 4 + 3];
      mbar_arrive(tempty0 + slot * 8);
      if (++slot == 2) { slot = 0; tpar ^= 1; }
      if (mode == 0) break;
      if (mode == 1) {
        gemm_tile<1>(sb, smem, gs13, U, u, rb, nks, ph0, inter, I);
        consumer_sync();  // every consumer's inter stores precede the release below
        if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_DONE + u]) : "memory");
      } else {
        gemm_tile<2>(sb, smem, gs2, U, u, rb, nks, ph0, y, H);
      }
      ph0 ^= (nks / STAGES) & 1;
    }
  }
  // ---- exit: the last CTA out zeroes the counters for the next call
  __syncthreads();
  if (tid == 0) {
    int v;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(v) : "l"(&sched[Q_EXIT]) : "memory");
    rs.last = v == (int)gridDim.x - 1;
  }
  __syncthreads();
  if (rs.last)
    for (int i = tid; i < SCHED_INTS; i += THREADS + 32) sched[i] = 0;
}

__global__ void finalize_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ pos_of_route,
                                const float* __restrict__ topk_w, const float* __restrict__ nw,
                                __nv_bfloat16* __restrict__ out, int H, float eps) {
  int t = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[16][8];
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = 0.f;
  float wn[8];
  {
    float4 a = reinterpret_cast<const float4*>(nw)[tid * 2], b = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
    wn[0] = a.x; wn[1] = a.y; wn[2] = a.z; wn[3] = a.w; wn[4] = b.x; wn[5] = b.y; wn[6] = b.z; wn[7] = b.w;
  }
  float v[8][8];
  float ss[8];
  int any = 0;
#pragma unroll
  for (int s = 0; s < 8; s++) {
    int p = pos_of_route[t * 8 + s];
    ss[s] = 0.f;
    if (p >= 0) {
      uint4 raw = reinterpret_cast<const uint4*>(y + (size_t)p * H)[tid];
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        v[s][i] = __bfloat162float(h[i]) * wn[i];
        ss[s] += v[s][i] * v[s][i];
      }
      any |= 1 << s;
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) v[s][i] = 0.f;
    }
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
    float x = ss[s];
    for (int o2 = 16; o2 > 0; o2 >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o2);
    if ((tid & 31) == 0) red[tid >> 5][s] = x;
  }
  __syncthreads();
  float inv[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    float x = 0.f;
    for (int i = 0; i < 16; i++) x += red[i][s];
    inv[s] = ((any >> s) & 1) ? topk_w[t * 8 + s] * rsqrtf(x / H + eps) : 0.f;
  }
#pragma unroll
  for (int s = 0; s < 8; s++)
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] += v[s][i] * inv[s];
  uint4 res;
  __nv_bfloat16* rh = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
  for (int i = 0; i < 8; i++) rh[i] = __float2bfloat16(o[i]);
  reinterpret_cast<uint4*>(out + (size_t)t * H)[tid] = res;
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// [rows, K] bf16 row-major, boxes of 8 * (j + 1) rows x 64 k, 128B swizzle (the layout the wgmma B descriptor reads)
static ActMaps act_maps(void* base, int rows, int K) {
  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) ==
                    cudaSuccess && fn && q == cudaDriverEntryPointSuccess);
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
  ActMaps maps;
  for (int j = 0; j < 8; j++) {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {KSTEP, (cuuint32_t)(8 * (j + 1))};
    cuuint32_t es[2] = {1, 1};
    CUresult r = encode(&maps.m[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  }
  return maps;
}

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
                 torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, int64_t local_start) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int M = x.size(0), H = x.size(1);
  int I = inter.size(1);
  int R = M * 8;
  TORCH_CHECK(H == NKS * KSTEP && I == NKS * KSTEP);
  size_t smem = SMEM_BYTES;
  static int grid = 0;
  if (!grid) {
    cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int per_sm = 0, sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_fused, THREADS + 32, smem);
    grid = sms * (per_sm > 0 ? per_sm : 1);
  }
  TORCH_CHECK(R <= MAX_GP * grid, "too many routes for the gather slices");
  ActMaps maps1 = act_maps(xs.data_ptr(), R, H), maps2 = act_maps(inter.data_ptr(), R, I);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(THREADS + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;  // all CTAs co-resident: the gather wait is a grid-wide dependency
  attr[0].val.cooperative = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_fused, (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(),
      R, (int)local_start, (const unsigned char*)w13q.data_ptr(), (const float*)gs13.data_ptr<float>(),
      (const unsigned char*)w2q.data_ptr(), (const float*)gs2.data_ptr<float>(), maps1, maps2,
      (__nv_bfloat16*)xs.data_ptr(), (__nv_bfloat16*)inter.data_ptr(),
      (__nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(), sched.data_ptr<int>(), H, I));
  finalize_kernel<<<M, H / 8, 0, stream>>>((const __nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(),
                                           topk_w.data_ptr<float>(), nw.data_ptr<float>(),
                                           (__nv_bfloat16*)out.data_ptr(), H, 1e-8f);
}
""".replace("WGMMA_FNS", _wgmma_fns())

CPP_SRC = r"""
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
                 torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, int64_t local_start);
"""


_own_ext = None


def _module():
    global _own_ext
    if _own_ext is None:
        _own_ext = load_inline(
            name="moe_w4a16_own_v7", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["moe_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"],
            verbose=False)
    return _own_ext


# ---------------------------------------------------------------------------------------------
# Prepack: fragment-order NVFP4 for wgmma's register A operand (one m16k16 tile per warp).
# k is permuted within each 64-chunk so that thread (g, t) of a warp holds, over the chunk's four k16 tiles,
# exactly the 16 values of scale block t: logical l = kt*16 + 8h + 2t + b holds original k = 16t + 4kt + 2h + b.
# Activations are stored in the same logical order (gather kernel, GEMM1 epilogue).
# Codes, per (expert, row block, k step of 64): [thread (256)][4 words], word kt = 8 codes, nibble j = element NIB[j].
# Scales, same blocking: [thread] uint16, low byte row g, high byte row g + 8, of block t; raw E4M3 bytes.

# The 8 codes of a word: (row offset, k offset from 16t + 4kt) of register r's low and high element,
# r0=(g, +0 +1) r1=(g+8, +0 +1) r2=(g, +2 +3) r3=(g+8, +2 +3).
_ELEM = [(0, 0), (0, 1), (8, 0), (8, 1), (0, 2), (0, 3), (8, 2), (8, 3)]
# bit position in the word of code bit cb (0 m, 1 e0, 2 e1, 3 sign) of element i (dequant8's layout)
_DQ_TARGET = {0: (6, 22), 1: (7, 23), 2: (8, 24), 3: (15, 31)}  # code bit -> bf16x2 bit (low, high element)
_DQ_SRC_OF_TARGET = [
    {t: t for t in (6, 7, 8, 15, 22, 23, 24, 31)},                                   # q & T
    {t: t - 4 for t in (6, 7, 8, 15, 22, 23, 24, 31)},                               # (q << 4) & T
    {t: (t + 6) % 32 for t in (6, 7, 8, 15, 22, 23, 24, 31)},                        # rotr(q, 6) & T
    {6: 0, 7: 1, 15: 9, 22: 16, 23: 17, 31: 25, 8: 10, 24: 26},                      # (q<<6)&.. | (q>>2)&..
]
_DQ_SRC = [[_DQ_SRC_OF_TARGET[i // 2][_DQ_TARGET[cb][i % 2]] for cb in range(4)] for i in range(8)]
assert sorted(b for e in _DQ_SRC for b in e) == list(range(32))


def _tile_rows(mode, n_rows, device):
    """[n_rb, warp (8), 16] global weight row of each tile row."""
    r16 = torch.arange(16, device=device)
    w = torch.arange(8, device=device).view(1, -1, 1)
    if mode == 1:  # tile rows 0-7 gate, 8-15 up, for 8 intermediate columns per warp
        half = n_rows // 2
        nrb = half // 64
        rb = torch.arange(nrb, device=device).view(-1, 1, 1)
        return rb * 64 + w * 8 + (r16 % 8).view(1, 1, -1) + (r16 // 8).view(1, 1, -1) * half
    nrb = n_rows // 128
    rb = torch.arange(nrb, device=device).view(-1, 1, 1)
    return rb * 128 + w * 16 + r16.view(1, 1, -1)


def _index_maps(mode, n_rows, K, device):
    rows = _tile_rows(mode, n_rows, device)  # [nrb, 8, 16]
    nrb = rows.shape[0]
    nks = K // 64
    lane = torch.arange(32, device=device)
    g, t = lane // 4, lane % 4
    nib_r = torch.tensor([_ELEM[j][0] for j in range(8)], device=device)
    nib_k = torch.tensor([_ELEM[j][1] for j in range(8)], device=device)
    # codes: [nrb, nks, warp, lane, kt, nib]
    i_rb = torch.arange(nrb, device=device).view(-1, 1, 1, 1, 1, 1)
    i_w = torch.arange(8, device=device).view(1, 1, -1, 1, 1, 1)
    i_r = g.view(1, 1, 1, -1, 1, 1) + nib_r.view(1, 1, 1, 1, 1, -1)
    row = rows[i_rb, i_w, i_r]
    k = (torch.arange(nks, device=device).view(1, -1, 1, 1, 1, 1) * 64
         + 16 * t.view(1, 1, 1, -1, 1, 1)
         + 4 * torch.arange(4, device=device).view(1, 1, 1, 1, -1, 1) + nib_k.view(1, 1, 1, 1, 1, -1))
    code_map = (row * K + k).reshape(-1)
    # scales: [nrb, nks, warp, lane, h]
    j_rb = torch.arange(nrb, device=device).view(-1, 1, 1, 1, 1)
    j_w = torch.arange(8, device=device).view(1, 1, -1, 1, 1)
    j_r = g.view(1, 1, 1, -1, 1) + 8 * torch.arange(2, device=device).view(1, 1, 1, 1, -1)
    srow = rows[j_rb, j_w, j_r]
    kb = torch.arange(nks, device=device).view(1, -1, 1, 1, 1) * 4 + t.view(1, 1, 1, -1, 1)
    scale_map = (srow * (K // 16) + kb).reshape(-1)
    return code_map, scale_map


def _prepack(wq, wsf, maps):
    """wq uint8 [E, R, K/2], wsf e4m3 [E, R, K/16] -> int32 codes [E, *], uint8 scales [E, *]."""
    E = wq.shape[0]
    code_map, scale_map = maps
    src = torch.tensor(_DQ_SRC, device=wq.device, dtype=torch.int64)  # [8 elements, 4 code bits]
    cbit = torch.arange(4, device=wq.device, dtype=torch.int64)
    outq, outs = [], []
    for e in range(E):
        p = wq[e].reshape(-1)
        codes = torch.stack((p & 0xF, p >> 4), dim=-1).reshape(-1)
        c = codes[code_map].view(-1, 8, 1).to(torch.int64)
        word = (((c >> cbit) & 1) << src).sum((1, 2))
        word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
        outq.append(word)
        outs.append(wsf[e].view(torch.uint8).reshape(-1)[scale_map])
        del codes, c
    return torch.stack(outq), torch.stack(outs)


def _merge(q, s):
    """codes [E, n*256*4] int32 + scales [E, n*256] uint8 pairs -> [E, n, 256*16 + 256*2] bytes: per (row block,
    k step) the 4 KB of codes then the 512 B of scales, which the producer warp loads with one bulk copy."""
    E = q.shape[0]
    qb = q.view(torch.uint8).view(E, -1, THREADS_GEMM * 16)
    sb = s.view(E, -1, THREADS_GEMM * 2)
    return torch.cat((qb, sb), dim=2).contiguous()


def _scales_fast_ok(sf):
    b = sf.view(torch.uint8)
    # positive, normal E4M3: exponent field != 0 and sign clear
    return bool(((b & 0x80) == 0).all()) and bool(((b & 0x78) != 0).all())


def _marlin_layer(weights, start, count):
    """The parameters prepare_moe_nvfp4_layer_for_marlin reads, for experts [start, start+count)."""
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


def prepare(weights):
    device = weights["w13"].device
    start, count = 0, 32
    layer = _marlin_layer(weights, start, count)
    bank = {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "start": start, "count": count, "size_n": layer.intermediate_size_per_partition,
    }
    del layer
    own = None
    sl = slice(start, start + count)
    w13, w13_sf, w2, w2_sf = weights["w13"][sl], weights["w13_sf"][sl], weights["w2"][sl], weights["w2_sf"][sl]
    if count == LOCAL and _scales_fast_ok(w13_sf) and _scales_fast_ok(w2_sf):
        I2, H2 = w13.shape[1], w13.shape[2] * 2
        H, I = w2.shape[1], w2.shape[2] * 2
        maps1 = _index_maps(1, I2, H2, device)
        q13, s13 = _prepack(w13, w13_sf, maps1)
        del maps1
        maps2 = _index_maps(2, H, I, device)
        q2, s2 = _prepack(w2, w2_sf, maps2)
        del maps2
        q13, q2 = _merge(q13, s13), _merge(q2, s2)
        del s13, s2
        own = {
            "w13q": q13, "gs13": weights["w13_gs"][sl].float().contiguous(),
            "w2q": q2, "gs2": weights["w2_gs"][sl].float().contiguous(),
            "nw": (weights["post_norm_w"].float() + 1.0).contiguous(), "I": I, "H": H,
            # the fused kernel's tile queue and dependency counters: zero between calls (its last CTA re-zeroes)
            "sched": torch.zeros(SCHED_INTS, dtype=torch.int32, device=device),
        }
        _module()
    torch.cuda.synchronize()
    return {
        "bank": bank,
        "own": own,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        "norm_w": weights["post_norm_w"].float() + 1.0,
    }


# Per-M knobs: (moe_block_size, GEMM1 use_atomic_add, GEMM1 use_fp32_reduce, GEMM2 atomic, GEMM2 fp32 reduce).
_TUNED = {}
_OVERRIDE = None


def _knobs(num_tokens, count):
    if _OVERRIDE is not None:
        return _OVERRIDE
    if num_tokens in _TUNED:
        return _TUNED[num_tokens]
    # Measured under graphs with a cold L2 (work/knobs.py): moe_block_size 8 while experts average < ~6 routes,
    # else 16 (SGLang's 48/64 at bs 128/256 is 1.45-1.55x slower: bigger M tiles drop Marlin to 2 CTAs/SM).
    # Atomic-add reduce on GEMM1 always, on GEMM2 at the small block (avoids the fp32 global-reduce barrier).
    small = num_tokens * TOP_K / count < 6
    return (8 if small else 16, True, True, small, True)


def _block_size_m(num_tokens, count):
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / count / block_size_m < 0.9:
            break
    return block_size_m


def _glue_forward(data, state):
    cfg = data["config"]
    bank = state["bank"]
    assert (cfg["local_start"], cfg["local_count"]) == (bank["start"], bank["count"])
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    count = bank["count"]
    dev = x.device
    topk_ids = data["topk_ids"].to(torch.int32).contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    numel = num_tokens * TOP_K

    block_size_m, atomic1, fp32_1, atomic2, fp32_2 = _knobs(num_tokens, count)
    max_padded = (min(numel * block_size_m, numel + count * (block_size_m - 1)) + 3) // 4 * 4
    local_ids = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=dev)
    sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=dev)
    block_experts = torch.empty(((max_padded + block_size_m - 1) // block_size_m,), dtype=torch.int32, device=dev)
    n_padded = torch.empty((1,), dtype=torch.int32, device=dev)
    _ext.route(topk_ids, bank["start"], count, block_size_m, local_ids, sorted_ids, block_experts, n_padded)

    cache2 = torch.empty((numel, size_n), device=dev, dtype=x.dtype)
    cache13 = torch.empty((numel * max(gemm1_n, size_k),), device=dev, dtype=x.dtype)
    cache1 = cache13[: numel * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: numel * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=False,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, is_zp_float=False)
    ws = state["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k,
        use_atomic_add=atomic1, use_fp32_reduce=fp32_1, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=numel, size_n=size_k, size_k=size_n,
        use_atomic_add=atomic2, use_fp32_reduce=fp32_2, **common)
    out = torch.empty((num_tokens, size_k), dtype=x.dtype, device=dev)
    _ext.finalize(y, local_ids, topk_weights, state["norm_w"], out, POST_NORM_EPS)
    return out


def _own_forward(data, state):
    own = state["own"]
    x = data["hidden_states"].contiguous()
    M, H = x.shape
    I = own["I"]
    R = M * TOP_K
    dev = x.device
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    pos_of_route = torch.empty(R, dtype=torch.int32, device=dev)
    xs = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((R, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((R, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    _module().moe_forward(x, ids, tw, own["w13q"], own["gs13"], own["w2q"], own["gs2"],
                          own["nw"], pos_of_route, xs, inter, y, out, own["sched"], data["config"]["local_start"])
    return out


def kernel_fn(data, state):
    cfg = data["config"]
    if (state["own"] is not None and cfg["local_start"] == state["bank"]["start"]
            and cfg["local_count"] == LOCAL and cfg["bs"] >= OWN_MIN_BS
            and min(LOCAL, cfg["bs"] * TOP_K) + (cfg["bs"] * TOP_K + NT_MAX - 1) // NT_MAX <= MAX_UNITS):
        return _own_forward(data, state)
    return _glue_forward(data, state)
