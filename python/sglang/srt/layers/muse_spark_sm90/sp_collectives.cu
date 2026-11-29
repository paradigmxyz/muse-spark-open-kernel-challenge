// Copy-free multimem collectives and a fused all-reduce + Muse Spark boundary norm for SM90 + NVSwitch (SP prefill).
// The signal-pad barrier and multimem PTX forms follow PyTorch's CUDASymmetricMemoryOps.cu; the token-sharded
// reduce -> norm -> multicast layout follows TokenWeave's fused RS + LN + AG kernel. The boundary math is SGLang's
// muse_spark/norm_residual.cuh single-CTA path with the same thread map, fmaf order and reduction tree, so the
// result is bitwise equal to it for the same bf16 branch.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace tw {

// ------------------------------------------------------------------ signal pads
__device__ __forceinline__ uint32_t cas_release(uint32_t* a, uint32_t c, uint32_t v) {
  uint32_t o;
  asm volatile("atom.global.release.sys.cas.b32 %0, [%1], %2, %3;" : "=r"(o) : "l"(a), "r"(c), "r"(v) : "memory");
  return o;
}
__device__ __forceinline__ uint32_t cas_acquire(uint32_t* a, uint32_t c, uint32_t v) {
  uint32_t o;
  asm volatile("atom.global.acquire.sys.cas.b32 %0, [%1], %2, %3;" : "=r"(o) : "l"(a), "r"(c), "r"(v) : "memory");
  return o;
}

// Every CTA b pairs with CTA b of every peer: every peer's kernel has started (its stream-earlier writes are done), and
// this CTA's prior stores are ordered before the peers' later loads (acquire/release).
// slot_base offsets the slot block (a concurrent comm stream must use a disjoint range).
__device__ __forceinline__ void block_barrier(uint32_t** pads, int rank, int world, int slot_base) {
  if (threadIdx.x < world) {
    const int peer = threadIdx.x;
    const int blk = slot_base + blockIdx.x;
    uint32_t* put = pads[peer] + blk * world + rank;
    uint32_t* wait = pads[rank] + blk * world + peer;
    while (cas_release(put, 0, 1) != 0) {}
    while (cas_acquire(wait, 1, 0) != 1) {}
  }
}

__device__ __forceinline__ uint64_t gtimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void spin_ns(uint64_t ns) {
  const uint64_t t0 = gtimer();
  while (gtimer() - t0 < ns) {}
}

// ------------------------------------------------------------------ multimem PTX (16 B = 8 bf16 per thread)
__device__ __forceinline__ uint4 mm_ld_reduce_bf16(const void* mc) {
  uint4 v;
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(mc)
               : "memory");
  return v;
}
__device__ __forceinline__ void mm_st(void* mc, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(mc), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// ------------------------------------------------------------------ plain collectives over a 16 B vector range
// mode 0 = all-reduce in place (ld_reduce + multimem.st), 1 = reduce-scatter (ld_reduce -> local dst),
// mode 2 = all-gather (local src -> multimem.st). [vbeg, vend) is this rank's vector range in the symmetric buffer.
template <int kMode, int kU>
__global__ void __launch_bounds__(1024) mm_coll_kernel(char* mc, const uint4* src, uint4* dst, int64_t vbeg, int64_t vend,
                                                       uint32_t** pads, int rank, int world, int slot_base,
                                                       int delay_rank, int64_t delay_ns) {
  block_barrier(pads, rank, world, slot_base);
  __syncthreads();
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  int64_t i = vbeg + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  bool first = true;
  for (; i + (kU - 1) * stride < vend; i += kU * stride) {
    uint4 v[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if constexpr (kMode == 2) v[u] = src[i + u * stride - vbeg];
      else v[u] = mm_ld_reduce_bf16(mc + (i + u * stride) * 16);
    }
    if (first && delay_ns > 0 && rank == delay_rank && blockIdx.x == 0) spin_ns(delay_ns);
    first = false;
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if constexpr (kMode == 1) dst[i + u * stride - vbeg] = v[u];
      else mm_st(mc + (i + u * stride) * 16, v[u]);
    }
  }
  for (; i < vend; i += stride) {
    uint4 v;
    if constexpr (kMode == 2) v = src[i - vbeg];
    else v = mm_ld_reduce_bf16(mc + i * 16);
    if constexpr (kMode == 1) dst[i - vbeg] = v;
    else mm_st(mc + i * 16, v);
  }
  __syncthreads();
  block_barrier(pads, rank, world, slot_base);
}

// ------------------------------------------------------------------ fused AR + boundary norm
struct FusedParams {
  char* mc;               // multicast address of buffer row 0 (kLoadMM / kStoreMM)
  const __nv_bfloat16* branch;  // !kLoadMM: local bf16 branch [rows, H] (row lr)
  __nv_bfloat16* out;     // !kStoreMM: local bf16 output [rows, H] (row lr)
  const float* stream;    // [rows_local, H] fp32 (this rank's shard when kMM)
  float* new_stream;      // [rows_local, H] fp32 (may alias stream)
  float* router;          // [rows_local, H] fp32 or null
  const __nv_bfloat16* post_w;
  const __nv_bfloat16* pre_w;
  const float* alpha;
  const float* beta;
  float post_eps, pre_eps;
  int row_begin;          // first global row of this rank's shard (kMM); 0 otherwise
  int rows;               // rows to process
  int gate_cw, has_pre_w;
  uint32_t** pads;
  int rank, world, slot_base, delay_rank;
  int64_t delay_ns;
};

__device__ __forceinline__ float2 bf2_to_f2(uint32_t u) {
  __nv_bfloat162 b = *reinterpret_cast<__nv_bfloat162*>(&u);
  return __bfloat1622float2(b);
}
__device__ __forceinline__ uint32_t f2_to_bf2(float2 f) {
  __nv_bfloat162 b = __float22bfloat162_rn(f);
  return *reinterpret_cast<uint32_t*>(&b);
}
__device__ __forceinline__ float2 round_bf16(float2 v) { return bf2_to_f2(f2_to_bf2(v)); }

template <int kThreads>
__device__ __forceinline__ float cta_sum(float v, float* smem) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v = v + __shfl_xor_sync(0xffffffffu, v, m, 32);
  constexpr int kWarps = kThreads / 32;
  static_assert(kWarps > 1);
  const int lane = threadIdx.x % 32;
  if (lane == 0) smem[threadIdx.x / 32] = v;
  __syncthreads();
  float w = lane < kWarps ? smem[lane] : 0.0f;
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) w = w + __shfl_xor_sync(0xffffffffu, w, m, 32);
  return w;
}

// One CTA per row (grid-stride over this rank's rows); the row stays in registers between the reduce and the store.
// kLoadMM: branch = multimem.ld_reduce of global row (row_begin + lr); else local branch row lr.
// kStoreMM: normed row multicast-stored to global row (row_begin + lr) on every rank; else local out row lr.
template <int kH, int kThreads, bool kLoadMM, bool kStoreMM, bool kPostIsInputScale, bool kPostWeight, bool kGate, bool kRouter>
__global__ void __launch_bounds__(kThreads) fused_kernel(const __grid_constant__ FusedParams p) {
  constexpr int kPacks = kH / (kThreads * 8);
  constexpr int kWarps = kThreads / 32;
  static_assert(kH % (kThreads * 8) == 0);
  __shared__ float smem[2 * kWarps];
  constexpr bool kMM = kLoadMM || kStoreMM;
  if constexpr (kMM) {
    // acq_rel at the start too (TokenWeave uses relaxed here): orders the peers' producer writes before our loads.
    block_barrier(p.pads, p.rank, p.world, p.slot_base);
    __syncthreads();
  }
  const bool cw = kGate && p.gate_cw;
  float2 ga = {1.f, 1.f}, gb = {1.f, 1.f};
  if constexpr (kGate) {
    if (!cw) { ga.x = ga.y = *p.alpha; gb.x = gb.y = *p.beta; }
  }
  bool first = true;
  for (int lr = blockIdx.x; lr < p.rows; lr += gridDim.x) {
    const int64_t grow = (int64_t)(p.row_begin + lr);
    const int64_t lbase = (int64_t)lr * kH;
    float2 vals[kPacks][4];
    float2 pw[kPostWeight ? kPacks : 1][4];
    float4 sv[kPacks][2];
    uint4 br[kPacks];
#pragma unroll
    for (int k = 0; k < kPacks; ++k) {
      const int idx = threadIdx.x + k * kThreads;
      if constexpr (kLoadMM) br[k] = mm_ld_reduce_bf16(p.mc + (grow * kH + idx * 8) * 2);
      else br[k] = reinterpret_cast<const uint4*>(p.branch + lbase)[idx];
      const float4* s4 = reinterpret_cast<const float4*>(p.stream + lbase) + idx * 2;
      sv[k][0] = s4[0];
      sv[k][1] = s4[1];
    }
    float sum_sq = 0.f;
#pragma unroll
    for (int k = 0; k < kPacks; ++k) {
      const int idx = threadIdx.x + k * kThreads;
      if constexpr (kPostWeight) {
        const uint4 w = reinterpret_cast<const uint4*>(p.post_w)[idx];
        pw[k][0] = bf2_to_f2(w.x); pw[k][1] = bf2_to_f2(w.y); pw[k][2] = bf2_to_f2(w.z); pw[k][3] = bf2_to_f2(w.w);
      }
      const uint32_t bu[4] = {br[k].x, br[k].y, br[k].z, br[k].w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float2 v = bf2_to_f2(bu[q]);
        if constexpr (kPostIsInputScale && kPostWeight) {
          v.x *= pw[k][q].x;
          v.y *= pw[k][q].y;
          v = round_bf16(v);
        }
        vals[k][q] = v;
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
      }
    }
    sum_sq = cta_sum<kThreads>(sum_sq, smem);
    const float post_rstd = rsqrtf(sum_sq / kH + p.post_eps);
    float pre_sum_sq = 0.f;
#pragma unroll
    for (int k = 0; k < kPacks; ++k) {
      const int idx = threadIdx.x + k * kThreads;
      float4 al[2], be[2];
      if constexpr (kGate) {
        if (cw) {
          al[0] = reinterpret_cast<const float4*>(p.alpha)[idx * 2];
          al[1] = reinterpret_cast<const float4*>(p.alpha)[idx * 2 + 1];
          be[0] = reinterpret_cast<const float4*>(p.beta)[idx * 2];
          be[1] = reinterpret_cast<const float4*>(p.beta)[idx * 2 + 1];
        }
      }
      float4 ns[2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int h = q / 2, l = q % 2;
        float2 nb = vals[k][q];
        nb.x *= post_rstd;
        nb.y *= post_rstd;
        if constexpr (!kPostIsInputScale && kPostWeight) {
          nb.x *= pw[k][q].x;
          nb.y *= pw[k][q].y;
        }
        nb = round_bf16(nb);
        const float2 s = l == 0 ? make_float2(sv[k][h].x, sv[k][h].y) : make_float2(sv[k][h].z, sv[k][h].w);
        float2 n;
        if constexpr (kGate) {
          float2 a = ga, b = gb;
          if (cw) {
            a = l == 0 ? make_float2(al[h].x, al[h].y) : make_float2(al[h].z, al[h].w);
            b = l == 0 ? make_float2(be[h].x, be[h].y) : make_float2(be[h].z, be[h].w);
          }
          n.x = a.x * s.x + b.x * nb.x;
          n.y = a.y * s.y + b.y * nb.y;
        } else {
          n.x = s.x + nb.x;
          n.y = s.y + nb.y;
        }
        if (l == 0) { ns[h].x = n.x; ns[h].y = n.y; } else { ns[h].z = n.x; ns[h].w = n.y; }
        vals[k][q] = n;
        pre_sum_sq = fmaf(n.x, n.x, pre_sum_sq);
        pre_sum_sq = fmaf(n.y, n.y, pre_sum_sq);
      }
      float4* o4 = reinterpret_cast<float4*>(p.new_stream + lbase) + idx * 2;
      o4[0] = ns[0];
      o4[1] = ns[1];
    }
    pre_sum_sq = cta_sum<kThreads>(pre_sum_sq, smem + kWarps);
    const float pre_rstd = rsqrtf(pre_sum_sq / kH + p.pre_eps);
    uint4 outv[kPacks];
#pragma unroll
    for (int k = 0; k < kPacks; ++k) {
      const int idx = threadIdx.x + k * kThreads;
      uint4 w = make_uint4(0, 0, 0, 0);
      if (p.has_pre_w) w = reinterpret_cast<const uint4*>(p.pre_w)[idx];
      const uint32_t wu[4] = {w.x, w.y, w.z, w.w};
      uint32_t ou[4];
      float4 rt[2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float2 v = vals[k][q];
        v.x *= pre_rstd;
        v.y *= pre_rstd;
        if (p.has_pre_w) {
          const float2 wf = bf2_to_f2(wu[q]);
          v.x *= wf.x;
          v.y *= wf.y;
        }
        ou[q] = f2_to_bf2(v);
        if (q % 2 == 0) { rt[q / 2].x = v.x; rt[q / 2].y = v.y; } else { rt[q / 2].z = v.x; rt[q / 2].w = v.y; }
      }
      outv[k] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
      if constexpr (kRouter) {
        float4* r4 = reinterpret_cast<float4*>(p.router + lbase) + idx * 2;
        r4[0] = rt[0];
        r4[1] = rt[1];
      }
    }
    if (kMM && first && p.delay_ns > 0 && p.rank == p.delay_rank && blockIdx.x == 0) spin_ns(p.delay_ns);
    first = false;
#pragma unroll
    for (int k = 0; k < kPacks; ++k) {
      const int idx = threadIdx.x + k * kThreads;
      if constexpr (kStoreMM) mm_st(p.mc + (grow * kH + idx * 8) * 2, outv[k]);
      else reinterpret_cast<uint4*>(p.out + lbase)[idx] = outv[k];
    }
  }
  if constexpr (kMM) {
    __syncthreads();
    block_barrier(p.pads, p.rank, p.world, p.slot_base);
  }
}

}  // namespace tw

// ------------------------------------------------------------------ host side
static void check_cuda(cudaError_t e, const char* what) { TORCH_CHECK(e == cudaSuccess, what, ": ", cudaGetErrorString(e)); }

// op: 1 = reduce-scatter (dst = local [vend - vbeg] vectors), 2 = all-gather (src = local)
void mm_coll(int64_t op, int64_t mc_ptr, int64_t vbeg, int64_t vend, torch::Tensor local, int64_t pads, int64_t rank,
             int64_t world, int64_t ctas, int64_t unroll, int64_t slot_base, int64_t delay_rank, int64_t delay_ns) {
  TORCH_CHECK((op == 1 || op == 2) && unroll == 4, "mm_coll: unsupported op / unroll");
  auto stream = at::cuda::getCurrentCUDAStream();
  char* mc = reinterpret_cast<char*>(mc_ptr);
  uint4* lp = local.numel() ? reinterpret_cast<uint4*>(local.data_ptr()) : nullptr;
  uint32_t** pp = reinterpret_cast<uint32_t**>(pads);
  dim3 g(ctas), b(1024);
  if (op == 1) tw::mm_coll_kernel<1, 4><<<g, b, 0, stream>>>(mc, lp, lp, vbeg, vend, pp, rank, world, slot_base, delay_rank, delay_ns);
  else tw::mm_coll_kernel<2, 4><<<g, b, 0, stream>>>(mc, lp, lp, vbeg, vend, pp, rank, world, slot_base, delay_rank, delay_ns);
  check_cuda(cudaGetLastError(), "mm_coll");
}

// kind: 0 = attention boundary with the fp32 router copy, 2 = without it (mm 2: SP o_proj reduce-scatter + attention
// boundary); 1 = FFN boundary (mm 3: SP FFN boundary + all-gather of the next attention input).
// stream/new_stream/router are local [rows, H].
void fused(int64_t kind, int64_t mm, int64_t threads, int64_t mc_ptr, torch::Tensor branch, torch::Tensor out, torch::Tensor stream_in,
           torch::Tensor new_stream, torch::Tensor router, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha,
           torch::Tensor beta, double post_eps, double pre_eps, int64_t row_begin, int64_t rows, int64_t pads, int64_t rank,
           int64_t world, int64_t ctas, int64_t slot_base, int64_t delay_rank, int64_t delay_ns) {
  auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(stream_in.size(-1) == 8192, "H must be 8192");
  tw::FusedParams p{};
  p.mc = reinterpret_cast<char*>(mc_ptr);
  p.branch = branch.numel() ? reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()) : nullptr;
  p.out = out.numel() ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) : nullptr;
  p.stream = stream_in.data_ptr<float>();
  p.new_stream = new_stream.data_ptr<float>();
  p.router = router.numel() ? router.data_ptr<float>() : nullptr;
  p.post_w = post_w.numel() ? reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr()) : nullptr;
  p.pre_w = pre_w.numel() ? reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr()) : nullptr;
  p.alpha = alpha.data_ptr<float>();
  p.beta = beta.data_ptr<float>();
  p.post_eps = (float)post_eps;
  p.pre_eps = (float)pre_eps;
  p.row_begin = (int)row_begin;
  p.rows = (int)rows;
  p.gate_cw = alpha.numel() == 8192;
  p.has_pre_w = pre_w.numel() > 0;
  p.pads = reinterpret_cast<uint32_t**>(pads);
  p.rank = (int)rank;
  p.world = (int)world;
  p.slot_base = (int)slot_base;
  p.delay_rank = (int)delay_rank;
  p.delay_ns = delay_ns;
  TORCH_CHECK(threads == 512 && ((mm == 2 && (kind == 0 || kind == 2)) || (mm == 3 && kind == 1)), "fused: unsupported mode");
  dim3 g(ctas);
  if (mm == 3) tw::fused_kernel<8192, 512, false, true, true, true, true, false><<<g, 512, 0, stream>>>(p);
  else if (kind == 0) tw::fused_kernel<8192, 512, true, false, false, false, true, true><<<g, 512, 0, stream>>>(p);
  else tw::fused_kernel<8192, 512, true, false, false, false, true, false><<<g, 512, 0, stream>>>(p);
  check_cuda(cudaGetLastError(), "fused");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mm_coll", &mm_coll);
  m.def("fused", &fused);
}
