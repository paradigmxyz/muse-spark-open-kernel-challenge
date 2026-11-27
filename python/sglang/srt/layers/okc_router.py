"""FP32 router GEMV for <= 8 tokens (one request's decode / verify step).

Stock runs these steps as F.linear(x_fp32, w_fp32): 7.3 / 14.1 / 22.9 us device time at 1 / 2 / 8 tokens on H200
(cold L2) for a [256, 8192] router. Here one kernel reads the FP32 weights once: 256 blocks = (8 experts, one warp
each) x (an eighth of K, staged with the tokens' slice in shared memory while every weight load is already in flight).
The 8 K-slices of an expert group form one thread-block cluster: rank 0 sums them from its peers' shared memory in a
fixed order (deterministic; no workspace, no counters, no global round trip for the merge).
Accumulation is FP32 throughout, so logits equal the FP32 GEMM up to summation order.
API: ok(x, w) -> bool, run(x, w) -> [T, E] FP32 or None (not ready inside a capture: caller runs stock)."""
import torch

KS = 8  # K splits (of 1024) = cluster size
EB = 8  # experts per block

CPP_SRC = "#include <torch/extension.h>\nvoid run(torch::Tensor x, torch::Tensor w, torch::Tensor out);"

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int KS = 8, EB = 8, UNR = 8, KL = 1024;  // K = KS * KL; one W row slice = 32 lanes x UNR float4

__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

template <int T>
__global__ void __cluster_dims__(1, KS, 1) __launch_bounds__(256)
router_k(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int K, int E) {
  __shared__ float4 xs[T * KL / 4];
  __shared__ float red[T * EB];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = blockIdx.x * EB + warp, ks = blockIdx.y;
  const float4* wr = reinterpret_cast<const float4*>(w + (size_t)e * K + (size_t)ks * KL);
  float4 wv[UNR];  // all of this warp's weights in flight before anything else
#pragma unroll
  for (int u = 0; u < UNR; u++) wv[u] = __ldcs(wr + u * 32 + lane);
  for (int j = threadIdx.x; j < T * KL / 4; j += 256) {
    const int t = j / (KL / 4), i = j % (KL / 4);
    xs[j] = __ldg(reinterpret_cast<const float4*>(x + (size_t)t * K + (size_t)ks * KL) + i);
  }
  __syncthreads();
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; t++) acc[t] = 0.f;
#pragma unroll
  for (int u = 0; u < UNR; u++) {
#pragma unroll
    for (int t = 0; t < T; t++) acc[t] += dot4(wv[u], xs[t * (KL / 4) + u * 32 + lane]);
  }
#pragma unroll
  for (int t = 0; t < T; t++) {
    float v = acc[t];
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[t * EB + warp] = v;
  }
  // the KS blocks of this expert group are one cluster: rank 0 sums the slices from the peers' shared memory
  // (fixed order: deterministic), then a second barrier keeps every peer resident until those reads are done
  cg::cluster_group cl = cg::this_cluster();
  cl.sync();
  if (cl.block_rank() == 0) {
    for (int j = threadIdx.x; j < EB * T; j += blockDim.x) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < KS; k++) s += cl.map_shared_rank(red, k)[j];
      out[(size_t)(j / EB) * E + blockIdx.x * EB + j % EB] = s;
    }
  }
  cl.sync();
}

void run(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  const int T = x.size(0), K = x.size(1), E = w.size(0);
  dim3 g(E / EB, KS);
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = x.data_ptr<float>(); auto* wp = w.data_ptr<float>(); auto* op = out.data_ptr<float>();
  switch (T) {
#define OKC_RT(N) case N: router_k<N><<<g, 256, 0, st>>>(xp, wp, op, K, E); break;
    OKC_RT(1) OKC_RT(2) OKC_RT(3) OKC_RT(4) OKC_RT(5) OKC_RT(6) OKC_RT(7) OKC_RT(8)
#undef OKC_RT
    default: TORCH_CHECK(false, "okc_router: T must be 1..8");
  }
}
"""

_MOD = None
_OK = {}  # device -> self-test passed


def _module():
    global _MOD
    if _MOD is None:
        from torch.utils.cpp_extension import load_inline

        _MOD = load_inline(name="okc_router_v3_90a", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _MOD


def prepare():
    """Compile ahead (model init), never inside a CUDA-graph capture."""
    _module()


def ok(x, w):
    return (x.is_cuda and x.dim() == 2 and x.dtype == torch.float32 and w.dtype == torch.float32
            and 0 < x.shape[0] <= 8 and x.shape[1] == w.shape[1] == KS * 1024
            and w.shape[0] % EB == 0 and w.is_contiguous())


def _launch(x, w):
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    _module().run(x.contiguous(), w, out)
    return out


def run(x, w):
    good = _OK.get(x.device)
    if good is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        g = torch.Generator(device=x.device).manual_seed(0)
        worst = 0.0
        for t in range(1, 9):  # self-test against the FP32 GEMM before first use
            xt = torch.randn(t, w.shape[1], generator=g, device=x.device)
            ref = torch.nn.functional.linear(xt, w)
            worst = max(worst, ((_launch(xt, w) - ref).norm() / ref.norm()).item())
        good = _OK[x.device] = worst < 1e-5
    if not good:
        return None
    return _launch(x, w)
