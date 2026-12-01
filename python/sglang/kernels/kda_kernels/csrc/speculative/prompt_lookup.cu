// Prompt-lookup drafts: the longest suffix of a request's tokens that occurred earlier in the same request,
// and the tokens that followed it.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <cstdint>

namespace {
constexpr int NMAX = 8;
constexpr int THREADS = 256;
constexpr int PER = 8;
constexpr int TILE = THREADS * PER;

__device__ __forceinline__ int warp_max(int v) {
  for (int o = 16; o > 0; o >>= 1)
    v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Longest suffix match of at least nmin tokens in each row's history; the latest occurrence wins.
__global__ void __launch_bounds__(THREADS) lookup_kernel(
    const int* __restrict__ hist,
    const int64_t rows,
    const int64_t W,
    const int64_t* __restrict__ rpi,
    const int64_t* __restrict__ seq_lens,
    int64_t* __restrict__ draft,
    const int64_t dstride,
    const int K,
    int* __restrict__ key,
    int* __restrict__ cnt,
    int* __restrict__ hit,
    const int nmin,
    const int vocab) {
  __shared__ int tile[TILE + NMAX];
  __shared__ int red[THREADS / 32];
  __shared__ int last;
  const int b = blockIdx.y;
  const int64_t slot = rpi[b];
  const bool ok = slot >= 0 && slot < rows;
  const int* H = hist + (ok ? slot : 0) * W;
  const int64_t L64 = ok ? seq_lens[b] + 1 : 0;
  const int L = (int)(L64 < 0 ? 0 : (L64 < W ? L64 : W));
  int s[NMAX];
#pragma unroll
  for (int k = 0; k < NMAX; ++k)
    s[k] = (L - 1 - k >= 0) ? __ldg(H + L - 1 - k) : -1;
  int best = 0;
  for (int base = blockIdx.x * TILE; base < L; base += gridDim.x * TILE) {
    __syncthreads();
    for (int t = threadIdx.x; t < TILE + NMAX; t += THREADS) {
      const int p = base - NMAX + t;
      tile[t] = (p >= 0 && p < L) ? __ldg(H + p) : -2;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < PER; ++q) {
      const int off = threadIdx.x + q * THREADS;
      const int i = base + off;
      if (i < L) {
        int m = 0;
#pragma unroll
        for (int k = 0; k < NMAX; ++k)
          if (m == k && tile[off + NMAX - 1 - k] == s[k]) m = k + 1;
        if (m >= nmin) best = max(best, (m << 24) | i);
      }
    }
  }
  best = warp_max(best);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    int v = 0;
#pragma unroll
    for (int w = 0; w < THREADS / 32; ++w)
      v = max(v, red[w]);
    if (v > 0) atomicMax(key + b, v);
    __threadfence();
    last = (atomicAdd(cnt + b, 1) == (int)gridDim.x - 1);
  }
  __syncthreads();
  if (!last) return;
  if (threadIdx.x == 0) {
    __threadfence();
    red[0] = atomicExch(key + b, 0);
    cnt[b] = 0;
  }
  __syncthreads();
  const int v = red[0];
  if (threadIdx.x == 0) hit[b] = v >> 24;
  if (v == 0) return;
  const int i = v & 0xFFFFFF;
  const int P = L - i;
  if (threadIdx.x < K) {
    const int tok = __ldg(H + i + threadIdx.x % P);
    if (tok >= 0 && tok < vocab) draft[b * dstride + 1 + threadIdx.x] = (int64_t)tok;
  }
}

__global__ void append_kernel(
    int* __restrict__ hist,
    const int64_t rows,
    const int64_t W,
    const int64_t* __restrict__ rpi,
    const int64_t* __restrict__ seq_lens,
    const int64_t* __restrict__ out,
    const int64_t ostride,
    const int* __restrict__ commit) {
  const int b = blockIdx.x;
  const int64_t slot = rpi[b];
  if (slot < 0 || slot >= rows) return;
  int* H = hist + slot * W;
  const int64_t s = seq_lens[b];
  const int c = commit[b];
  for (int t = threadIdx.x; t < c; t += blockDim.x) {
    const int64_t p = s + 1 + t;
    if (p >= 0 && p < W) H[p] = (int)out[b * ostride + t];
  }
}

__global__ void fill_kernel(
    int* __restrict__ hist,
    const int64_t rows,
    const int64_t W,
    const int* __restrict__ buf,
    const int64_t ntok,
    const int nreq,
    const int64_t* __restrict__ next_ids) {
  const int r = blockIdx.y;
  const int slot = buf[ntok + r], off = buf[ntok + nreq + r], n = buf[ntok + 2 * nreq + r];
  const int end = buf[ntok + 3 * nreq + r];
  if (slot < 0 || (int64_t)slot >= rows) return;
  int* H = hist + (int64_t)slot * W;
  const int lim = (int64_t)n < W ? n : (int)W;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < lim; t += gridDim.x * blockDim.x)
    H[t] = buf[off + t];
  if (blockIdx.x == 0 && threadIdx.x == 0 && end >= 0 && (int64_t)end < W) H[end] = (int)next_ids[r];
}
}  // namespace

void prompt_lookup(
    torch::Tensor hist,
    torch::Tensor rpi,
    torch::Tensor seq_lens,
    torch::Tensor draft,
    torch::Tensor key,
    torch::Tensor cnt,
    torch::Tensor hit,
    int64_t grid,
    int64_t nmin,
    int64_t vocab) {
  const int bs = (int)rpi.size(0);
  if (bs == 0) return;
  dim3 g((unsigned)grid, (unsigned)bs);
  lookup_kernel<<<g, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      hist.data_ptr<int>(),
      hist.size(0),
      hist.size(1),
      rpi.data_ptr<int64_t>(),
      seq_lens.data_ptr<int64_t>(),
      draft.data_ptr<int64_t>(),
      draft.stride(0),
      (int)draft.size(1) - 1,
      key.data_ptr<int>(),
      cnt.data_ptr<int>(),
      hit.data_ptr<int>(),
      (int)nmin,
      (int)vocab);
}

void hist_append(
    torch::Tensor hist, torch::Tensor rpi, torch::Tensor seq_lens, torch::Tensor out, torch::Tensor commit) {
  const int bs = (int)rpi.size(0);
  if (bs == 0) return;
  append_kernel<<<bs, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      hist.data_ptr<int>(),
      hist.size(0),
      hist.size(1),
      rpi.data_ptr<int64_t>(),
      seq_lens.data_ptr<int64_t>(),
      out.data_ptr<int64_t>(),
      out.stride(0),
      commit.data_ptr<int>());
}

void hist_fill(torch::Tensor hist, torch::Tensor buf, int64_t ntok, int64_t nreq, torch::Tensor next_ids) {
  if (nreq == 0) return;
  dim3 g(32, (unsigned)nreq);
  fill_kernel<<<g, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      hist.data_ptr<int>(),
      hist.size(0),
      hist.size(1),
      buf.data_ptr<int>(),
      ntok,
      (int)nreq,
      next_ids.data_ptr<int64_t>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prompt_lookup", &prompt_lookup);
  m.def("hist_append", &hist_append);
  m.def("hist_fill", &hist_fill);
}
