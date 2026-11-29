// SPDX-License-Identifier: Apache-2.0
// Request-local lookup drafting for DFLASH (Muse Spark). hist[row, 0..n) is the committed text, n = seq_len, the
// anchor draft[0] sits at n; rows with expect != n are left alone. Verify and accept are unchanged.
//   scan:   best = max(ladder(suffix match ending at e, <= 64) << 32 | e) over e < n with hist[e] == anchor
//   apply:  writes the anchor; if len >= min_match, draft[1 + j] = hist[e + 1 + j] for j < min(7, n - e)
//   finish: appends the commit, counts how the replaced DFLASH drafts would have fared
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::msp_lk {

inline constexpr int kThreads = 256, kStride = 16, kChunk = kThreads * kStride;
inline constexpr int kBlock = 8, kGamma = 7, kMaxMatch = 64, kMeta = 3, kCounters = 12;

using u64 = unsigned long long;

struct Params {
  int32_t* hist;
  const int64_t* rows;
  const int64_t* seq_lens;
  int64_t* draft;
  const int64_t* out;
  const int32_t* commit;
  u64* best;
  int64_t* alt;
  int32_t* meta;  // per row: cont, len, ok
  int64_t* expect;
  u64* counters;
  int64_t width;
  int bs, min_match, on;
};

__device__ __forceinline__ int ladder(int x) {
  return x <= 8 ? x : x < 12 ? 8 : x < 16 ? 12 : x < 24 ? 16 : x < 32 ? 24 : x < 48 ? 32 : x < 64 ? 48 : 64;
}

__global__ void __launch_bounds__(kThreads) scan(const Params __grid_constant__ p) {
  const int r = blockIdx.y;
  const int64_t n = p.seq_lens[r], row = p.rows[r];
  const int base = blockIdx.x * kChunk;
  if (base >= n || n + kBlock >= p.width || p.expect[row] != n) return;  // uniform per CTA
  const int32_t* __restrict__ h = p.hist + row * p.width;
  const int32_t anchor = static_cast<int32_t>(p.draft[r * kBlock]);
  __shared__ int32_t suf[kMaxMatch];  // suf[k] = h[n - k]
  if (threadIdx.x < kMaxMatch) suf[threadIdx.x] = threadIdx.x && threadIdx.x <= n ? h[n - threadIdx.x] : 0;
  __syncthreads();
  int32_t v[kStride];
#pragma unroll
  for (int s = 0; s < kStride; ++s) {
    const int e = base + s * kThreads + threadIdx.x;
    v[s] = e < n ? h[e] : ~anchor;
  }
  u64 best = 0;
#pragma unroll
  for (int s = 0; s < kStride; ++s) {
    if (v[s] != anchor) continue;
    const int e = base + s * kThreads + threadIdx.x, lim = e + 1 < kMaxMatch ? e + 1 : kMaxMatch;
    int len = 1;
    while (len < lim && h[e - len] == suf[len]) ++len;
    const u64 key = static_cast<u64>(ladder(len)) << 32 | static_cast<u64>(e);
    best = key > best ? key : best;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const u64 other = __shfl_xor_sync(0xffffffffu, best, o);
    best = other > best ? other : best;
  }
  if ((threadIdx.x & 31) == 0 && (best >> 32) >= static_cast<u64>(p.min_match)) atomicMax(p.best + r, best);
}

__global__ void apply(const Params __grid_constant__ p) {
  const int r = blockIdx.x * kThreads + threadIdx.x;
  if (r >= p.bs) return;
  const u64 key = p.best[r];
  p.best[r] = 0;
  const int64_t n = p.seq_lens[r], row = p.rows[r], e = static_cast<int64_t>(key & 0xffffffffull);
  const bool ok = n > 0 && n + kBlock < p.width && p.expect[row] == n;
  const int64_t cont = ok && p.on && key ? (n - e < kGamma ? n - e : kGamma) : 0;
  int32_t* meta = p.meta + r * kMeta;
  meta[0] = static_cast<int32_t>(cont);
  meta[1] = static_cast<int32_t>(key >> 32);
  meta[2] = ok;
  if (!ok) return;
  int32_t* __restrict__ h = p.hist + row * p.width;
  int64_t* __restrict__ d = p.draft + r * kBlock;
  h[n] = static_cast<int32_t>(d[0]);
  for (int j = 0; j < kGamma; ++j) {
    p.alt[r * kGamma + j] = d[1 + j];
    if (j < cont) d[1 + j] = h[e + 1 + j];
  }
}

// counters: rows, commit, bad, fired, fired_commit, dflash_lo, dflash_hi, lookup_better, dflash_better, len_sum
__global__ void finish(const Params __grid_constant__ p) {
  const int r = blockIdx.x * kThreads + threadIdx.x;
  if (r >= p.bs) return;
  const int32_t* meta = p.meta + r * kMeta;
  const int64_t n = p.seq_lens[r], row = p.rows[r];
  const int c = p.commit[r];
  const int64_t* o = p.out + r * kBlock;
  u64* k = p.counters;
  atomicAdd(k + 0, 1ull);
  atomicAdd(k + 1, static_cast<u64>(c));
  if (!meta[2]) {
    p.expect[row] = -1;
    atomicAdd(k + 2, 1ull);
    return;
  }
  int32_t* __restrict__ h = p.hist + row * p.width;
  for (int j = 0; j < c; ++j)
    h[n + 1 + j] = static_cast<int32_t>(o[j]);
  p.expect[row] = n + c;
  if (!meta[0]) return;
  // a = leading DFLASH drafts equal to the commit: DFLASH's L = a + 1 if a < c, else in [c + 1, 8]
  const int lim = c < kGamma ? c : kGamma;
  int a = 0;
  while (a < lim && p.alt[r * kGamma + a] == o[a]) ++a;
  atomicAdd(k + 3, 1ull);
  atomicAdd(k + 4, static_cast<u64>(c));
  atomicAdd(k + 5, static_cast<u64>(a < c ? a + 1 : c + 1));
  atomicAdd(k + 6, static_cast<u64>(a < c ? a + 1 : kBlock));
  if (a + 1 < c) atomicAdd(k + 7, 1ull);
  if (a == c) atomicAdd(k + 8, 1ull);
  atomicAdd(k + 9, static_cast<u64>(meta[1]));
}

using tvm::ffi::TensorView;

// phase 0: record anchors (before verify), 1: also search and replace drafts, 2: after accept (out, commit set).
void run(
    TensorView hist,
    TensorView rows,
    TensorView seq_lens,
    TensorView draft,
    TensorView out,
    TensorView commit,
    TensorView best,
    TensorView alt,
    TensorView meta,
    TensorView expect,
    TensorView counters,
    int64_t min_match,
    int64_t phase) {
  using namespace host;
  auto R = SymbolicSize{"rows"}, W = SymbolicSize{"width"}, B = SymbolicSize{"bs"}, C = SymbolicSize{"cap"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({R, W}).with_dtype<int32_t>().with_device(dev).verify(hist);
  TensorMatcher({B}).with_dtype<int64_t>().with_device(dev).verify(rows).verify(seq_lens);
  TensorMatcher({B, kBlock}).with_dtype<int64_t>().with_device(dev).verify(draft).verify(out);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(dev).verify(commit);
  TensorMatcher({C}).with_dtype<int64_t>().with_device(dev).verify(best);
  TensorMatcher({C, kGamma}).with_dtype<int64_t>().with_device(dev).verify(alt);
  TensorMatcher({C, kMeta}).with_dtype<int32_t>().with_device(dev).verify(meta);
  TensorMatcher({R}).with_dtype<int64_t>().with_device(dev).verify(expect);
  TensorMatcher({kCounters}).with_dtype<int64_t>().with_device(dev).verify(counters);
  const int bs = static_cast<int>(B.unwrap());
  RuntimeCheck(bs <= C.unwrap() && W.unwrap() < (int64_t{1} << 31), "lookup: batch or width out of range");
  if (bs == 0) return;
  const Params p{
      .hist = static_cast<int32_t*>(hist.data_ptr()),
      .rows = static_cast<const int64_t*>(rows.data_ptr()),
      .seq_lens = static_cast<const int64_t*>(seq_lens.data_ptr()),
      .draft = static_cast<int64_t*>(draft.data_ptr()),
      .out = static_cast<const int64_t*>(out.data_ptr()),
      .commit = static_cast<const int32_t*>(commit.data_ptr()),
      .best = static_cast<u64*>(best.data_ptr()),
      .alt = static_cast<int64_t*>(alt.data_ptr()),
      .meta = static_cast<int32_t*>(meta.data_ptr()),
      .expect = static_cast<int64_t*>(expect.data_ptr()),
      .counters = static_cast<u64*>(counters.data_ptr()),
      .width = W.unwrap(),
      .bs = bs,
      .min_match = static_cast<int>(min_match),
      .on = phase == 1,
  };
  const auto device = dev.unwrap();
  const unsigned rows_grid = static_cast<unsigned>(div_ceil(bs, kThreads));
  if (phase == 2) return LaunchKernel(rows_grid, kThreads, device)(finish, p);
  if (phase == 1) LaunchKernel(dim3(static_cast<unsigned>(div_ceil(p.width, kChunk)), bs), kThreads, device)(scan, p);
  LaunchKernel(rows_grid, kThreads, device)(apply, p);
}

}  // namespace sglang::msp_lk
