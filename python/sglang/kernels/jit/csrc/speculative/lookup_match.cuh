// Prompt-lookup draft for DFlash's verify block from each request's own id row.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int N = 5;                 // suffix length
constexpr int BLOCK = LOOKUP_BLOCK;  // DFlash's verify block, a build argument (lookup_match.py)
constexpr int K = BLOCK - 1;         // drafted ids a block: the block less the bonus id
constexpr int R = LOOKUP_ROWS - 1;   // verify rows a request may add past its own block (dflash_worker_v2.py)
constexpr int C = K + R * BLOCK;     // ids a pick returns: the block's drafted ids and R whole blocks
static_assert(K >= 1 && K < 8, "a block drafts an id, and the key's agreement field holds K in 3 bits");
static_assert(R >= 1, "a lookup row adds at least a second block");
// Cap on the backward match; the key's 4-bit field needs M - N <= 15.
constexpr int M = 16;
constexpr int T = 256;
constexpr int SPAN = 4096;  // start positions a CTA
// A key is, from the top, the agreement with DFlash's block (3 bits), the match length less N (4 bits) and the start
// (SB bits), so rows hold under 2^SB - 1 ids.
constexpr int SB = 25;
constexpr unsigned SMASK = (1u << SB) - 1;
constexpr unsigned TOP = (unsigned)K << 29 | (unsigned)(M - N) << SB;

// grid (chunks, B). The pick is the start whose continuation agrees longest with DFlash's drafted ids.
__global__ void __launch_bounds__(T) lookup_match_kernel(
    const int* __restrict__ ids,
    const int64_t* __restrict__ slot,
    const int* __restrict__ count,
    const int* __restrict__ last,
    const int* __restrict__ enable,
    int64_t* __restrict__ draft,
    int64_t* __restrict__ wide_ids,
    int* __restrict__ wide,
    int* __restrict__ scratch,
    int64_t cap,
    int stride) {
  const int b = blockIdx.y;
  const int64_t r = slot[b];
  const int* row = ids + r * cap;
  const int n = r == 0 ? 0 : count[r];  // row 0 is the graph's padding row: never a draft
  const int L = n > 0 && row[n - 1] == (int)draft[(int64_t)b * stride] ? n : 0;
  unsigned* best = (unsigned*)(scratch + 2 * b);
  int* arrived = scratch + 2 * b + 1;
  const int hi = L - N - 1 - (int)blockIdx.x * SPAN;  // latest start of this CTA
  const int lo = max(hi - SPAN + 1, 0);
  __shared__ unsigned bmax;
  __shared__ int drafted[K];
  if (threadIdx.x == 0) bmax = 0;
  if (threadIdx.x < K) drafted[threadIdx.x] = (int)draft[(int64_t)b * stride + 1 + threadIdx.x];
  __syncthreads();
  const unsigned seen = *(volatile unsigned*)best;
  if (*enable && hi >= 0 && !(seen > TOP && ((seen - 1) & SMASK) > (unsigned)hi)) {
    int suf[N];
#pragma unroll
    for (int i = 0; i < N; ++i)
      suf[i] = row[L - N + i];
    unsigned key = 0;
    for (int s = hi - (int)threadIdx.x; s >= lo; s -= T) {
      if (row[s + N - 1] != suf[N - 1]) continue;
      bool eq = true;
#pragma unroll
      for (int i = 0; i < N - 1; ++i)
        eq &= row[s + i] == suf[i];
      if (!eq) continue;
      int m = N;
      while (m < M && s > m - N && row[s - 1 - (m - N)] >= 0 && row[s - 1 - (m - N)] == row[L - N - 1 - (m - N)])
        ++m;
      const int per = L - s - N;
      int a = 0;
      while (a < K && row[s + N + a % per] == drafted[a])
        ++a;
      key = max(key, ((unsigned)a << 29 | (unsigned)(m - N) << SB | (unsigned)s) + 1);
      if (a == K && m == M) break;
    }
    if (key) atomicMax(&bmax, key);
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  if (bmax) atomicMax(best, bmax);
  __threadfence();
  if (atomicAdd(arrived, 1) != (int)gridDim.x - 1) return;
  const unsigned s1 = atomicExch(best, 0u);
  *arrived = 0;
  const int s = (int)((s1 - 1) & SMASK);
  const int m = (int)(((s1 - 1) >> SB) & 15) + N;
  int out[C];
  bool ok = s1 > (1u << SB);  // a key above SMASK: agreement or a backward match past N
  int held = 0;               // leading ids with no pad
#pragma unroll 1
  for (int j = 0; j < C; ++j) {
    const int p = s + N + j;
    out[j] = ok && p < L ? row[p] : (ok ? out[p - L] : 0);
    ok &= out[j] >= 0;  // -1 stands for a multimodal pad: never drafted
    held += ok;
  }
  const int run = min(held, L - s - N);
  int e = run >= K + BLOCK && m >= BLOCK;
  if (e && m == M && last[r] >= 2 * BLOCK) e = min(R, (run - K) / BLOCK);
  wide[b] = e << 3 | (e ? (int)((s1 - 1) >> 29) : 0);
  if (held < K + BLOCK) return;
#pragma unroll
  for (int j = 0; j < K; ++j)
    draft[(int64_t)b * stride + 1 + j] = out[j];
  for (int j = 0; j < e * BLOCK; ++j)
    wide_ids[(int64_t)b * R * BLOCK + j] = out[K + j];
}
}  // namespace

void lookup_match(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView slot,
    tvm::ffi::TensorView count,
    tvm::ffi::TensorView last,
    tvm::ffi::TensorView enable,
    tvm::ffi::TensorView draft,
    tvm::ffi::TensorView wide_ids,
    tvm::ffi::TensorView wide,
    tvm::ffi::TensorView scratch) {
  const int64_t cap = ids.size(1);
  const unsigned chunks = (unsigned)((cap + SPAN - 1) / SPAN);
  lookup_match_kernel<<<
      dim3(chunks, (unsigned)slot.size(0)),
      T,
      0,
      sglang::host::LaunchKernel::resolve_device(ids.device())>>>(
      (const int*)ids.data_ptr(),
      (const int64_t*)slot.data_ptr(),
      (const int*)count.data_ptr(),
      (const int*)last.data_ptr(),
      (const int*)enable.data_ptr(),
      (int64_t*)draft.data_ptr(),
      (int64_t*)wide_ids.data_ptr(),
      (int*)wide.data_ptr(),
      (int*)scratch.data_ptr(),
      cap,
      (int)draft.size(1));
}
