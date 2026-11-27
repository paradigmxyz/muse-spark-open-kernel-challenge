// Prompt lookup for the DFLASH verify block.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cstdint>

#define SGL_PL_FN __device__ __forceinline__

namespace sglang {

namespace prompt_lookup {

inline constexpr int32_t kPlMaxBlock = 16;
inline constexpr int32_t kPlBins = 8;  // match-length bins of the weight and floor tables
inline constexpr uint32_t kPlThreads = 1024;

// s[p] is hist[row[p]] for p < prefix_len, then block[p - prefix_len] (slot 0 the anchor).
struct PlRequest {
  const int32_t* hist;
  int64_t hist_size;
  const int32_t* row;
  int64_t prefix_len;
  const int64_t* block;
  int32_t max_match;
};

// -1 (never recorded, or outside `hist`) matches nothing.
SGL_PL_FN int32_t pl_token(const PlRequest& r, int64_t pos) {
  if (pos >= r.prefix_len) return static_cast<int32_t>(r.block[pos - r.prefix_len]);
  const int64_t slot = r.row[pos];
  return (slot >= 0 && slot < r.hist_size) ? r.hist[slot] : -1;
}

SGL_PL_FN int32_t pl_match_bin(int32_t m) {
  return m < 2 ? 0 : m == 2 ? 1 : m == 3 ? 2 : m < 6 ? 3 : m < 8 ? 4 : m < 16 ? 5 : m < 32 ? 6 : 7;
}

// One end position j against every slot: best[i - 1] = max(len << 32 | j) over the j whose token equals the
// one before slot i, len the tokens shared by the suffixes ending at j and at slot i - 1 (capped at max_match).
SGL_PL_FN void pl_scan_one(const PlRequest& r, int64_t j, int32_t block, int64_t* best) {
  const int32_t a = pl_token(r, j);
  if (a < 0) return;
  for (int32_t i = 1; i < block; ++i) {
    const int64_t end = r.prefix_len + i - 1;
    if (j >= end || a != static_cast<int32_t>(r.block[i - 1])) continue;
    int32_t len = 1;
    while (len < r.max_match && j - len >= 0) {
      const int32_t x = pl_token(r, j - len);
      if (x < 0 || x != pl_token(r, end - len)) break;
      ++len;
    }
    const int64_t key = (static_cast<int64_t>(len) << 32) | j;
    if (key > best[i - 1]) best[i - 1] = key;
  }
}

// One thread's share of the end positions.
SGL_PL_FN void pl_scan(const PlRequest& r, int32_t thread, int32_t num_threads, int32_t block, int64_t* best) {
  for (int32_t i = 0; i < block - 1; ++i) best[i] = 0;
  for (int64_t j = r.prefix_len + block - 3 - thread; j >= 0; j -= num_threads) pl_scan_one(r, j, block, best);
}

// The rule. tables: [0..8) weight and [8..16) floor per match bin.
SGL_PL_FN void pl_merge(const PlRequest& r, const int64_t* best, const float* tables, int32_t min_match,
    int32_t block, int64_t* draft, const int64_t* cand, const float* probs, int32_t top_k) {
  for (int32_t i = 1; i < block; ++i) {
    const int32_t m = static_cast<int32_t>(best[i - 1] >> 32);
    const int64_t j = best[i - 1] & 0xffffffffll;
    if (m == 0 || m < min_match) continue;
    const int32_t d = static_cast<int32_t>(draft[i]);
    const int32_t c = pl_token(r, j + 1);
    if (c < 0 || c == d) continue;
    float pd = 1.f, pl = 0.f;
    bool listed = false;
    if (cand != nullptr) {
      for (int32_t q = 0; q < top_k; ++q) {
        const int64_t id = cand[static_cast<int64_t>(i - 1) * top_k + q];
        const float p = probs[static_cast<int64_t>(i - 1) * top_k + q];
        if (id == d) pd = p;
        if (id == c && !listed) pl = p, listed = true;
      }
    }
    const int32_t mb = pl_match_bin(m);
    if (!(listed ? pl * tables[mb] >= pd : pd <= tables[kPlBins + mb])) continue;
    // Sources lie before the slot being written, so the span may run into the block.
    for (int32_t k = i; k < block; ++k) {
      const int32_t t = pl_token(r, j + 1 + (k - i));
      if (t < 0) break;
      draft[k] = t;
    }
    break;
  }
}

// One block per request. min_match 0 records only.
__global__ void dflash_prompt_lookup_kernel(int32_t* hist, int64_t hist_size, const int32_t* req_to_token,
    int64_t row_stride, const int64_t* req_pool_indices, const int64_t* prefix_lens, int64_t* draft,
    const int64_t* cache_loc, const int64_t* cand, const float* probs, const float* tables, int32_t min_match,
    int32_t block, int32_t top_k, int32_t max_match) {
  __shared__ long long warp_best[kPlThreads / 32][kPlMaxBlock - 1];
  const int64_t b = blockIdx.x;
  int64_t* row_draft = draft + b * block;
  const PlRequest r{hist, hist_size, req_to_token + req_pool_indices[b] * row_stride, prefix_lens[b], row_draft,
      max_match};
  if (min_match > 0) {
    int64_t best[kPlMaxBlock - 1];
    pl_scan(r, static_cast<int32_t>(threadIdx.x), static_cast<int32_t>(blockDim.x), block, best);
    for (int32_t i = 0; i < block - 1; ++i) {
      long long v = best[i];
      for (int offset = 16; offset > 0; offset >>= 1) {
        const long long other = __shfl_xor_sync(0xffffffffu, v, offset);
        v = other > v ? other : v;
      }
      if ((threadIdx.x & 31) == 0) warp_best[threadIdx.x >> 5][i] = v;
    }
    __syncthreads();
  }
  if (threadIdx.x != 0) return;
  if (min_match > 0) {
    int64_t best[kPlMaxBlock - 1];
    for (int32_t i = 0; i < block - 1; ++i) {
      long long v = 0;
      for (uint32_t w = 0; w < blockDim.x / 32; ++w) v = warp_best[w][i] > v ? warp_best[w][i] : v;
      best[i] = v;
    }
    pl_merge(r, best, tables, min_match, block, row_draft, cand == nullptr ? nullptr : cand + b * (block - 1) * top_k,
        probs == nullptr ? nullptr : probs + b * (block - 1) * top_k, top_k);
  }
  // Record the block's tokens at their KV slots; the next round rewrites rows past the accept point.
  for (int32_t i = 0; i < block; ++i) {
    const int64_t slot = cache_loc[b * block + i];
    if (slot >= 0 && slot < hist_size) hist[slot] = static_cast<int32_t>(row_draft[i]);
  }
}

// One thread per token: hist[slots[i]] = ids[i].
__global__ void dflash_prompt_record_kernel(int32_t* hist, int64_t hist_size, const int64_t* slots,
    const int64_t* ids, int64_t count) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int64_t slot = slots[i];
  if (slot >= 0 && slot < hist_size) hist[slot] = static_cast<int32_t>(ids[i]);
}

}  // namespace prompt_lookup

/// \brief Merge the prompt-lookup continuation into each request's draft block, then record its tokens.
/// \param hist [slots] int32 token id per KV slot, -1 if unrecorded.
/// \param req_to_token [reqs, context] int32.
/// \param prefix_lens [bs] int64 committed lengths, where the block starts.
/// \param draft [bs, block] int64, column 0 the anchor; rewritten in place.
/// \param cache_loc [bs, block] int64 KV slots of the block.
/// \param cand [>= bs, block - 1, top_k] int64 candidates, read only if use_cand.
/// \param probs [>= bs, block - 1, top_k] float32 probabilities along the drafted path, likewise.
/// \param tables [16] float32: 8 weights then 8 floors per match-length bin.
/// \param min_match shortest match that may switch the chain; 0 records only.
inline void dflash_prompt_lookup(tvm::ffi::TensorView hist, tvm::ffi::TensorView req_to_token,
    tvm::ffi::TensorView req_pool_indices, tvm::ffi::TensorView prefix_lens, tvm::ffi::TensorView draft,
    tvm::ffi::TensorView cache_loc, tvm::ffi::TensorView cand, tvm::ffi::TensorView probs,
    tvm::ffi::TensorView tables, int64_t min_match, int64_t max_match, int64_t use_cand) {
  using namespace host;
  SymbolicSize slots{"slots"}, reqs{"reqs"}, context{"context"}, bs{"bs"}, block{"block"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({slots}).with_dtype<int32_t>().with_device(device).verify(hist);
  TensorMatcher({reqs, context}).with_dtype<int32_t>().with_device(device).verify(req_to_token);
  TensorMatcher({bs}).with_dtype<int64_t>().with_device(device).verify(req_pool_indices).verify(prefix_lens);
  TensorMatcher({bs, block}).with_dtype<int64_t>().with_device(device).verify(draft).verify(cache_loc);
  TensorMatcher({2 * prompt_lookup::kPlBins}).with_dtype<float>().with_device(device).verify(tables);
  CHECK_HOST(block.unwrap() >= 2 && block.unwrap() <= prompt_lookup::kPlMaxBlock && max_match >= 1);
  int64_t top_k = 0;
  if (use_cand != 0) {
    SymbolicSize cand_bs{"cand_bs"}, gamma{"gamma"}, k{"top_k"};
    TensorMatcher({cand_bs, gamma, k}).with_dtype<int64_t>().with_device(device).verify(cand);
    TensorMatcher({cand_bs, gamma, k}).with_dtype<float>().with_device(device).verify(probs);
    CHECK_HOST(cand_bs.unwrap() >= bs.unwrap() && gamma.unwrap() == block.unwrap() - 1);
    top_k = k.unwrap();
  }
  if (bs.unwrap() == 0) return;
  LaunchKernel(static_cast<uint32_t>(bs.unwrap()), prompt_lookup::kPlThreads, device.unwrap())(
      prompt_lookup::dflash_prompt_lookup_kernel, static_cast<int32_t*>(hist.data_ptr()), slots.unwrap(),
      static_cast<const int32_t*>(req_to_token.data_ptr()), context.unwrap(),
      static_cast<const int64_t*>(req_pool_indices.data_ptr()), static_cast<const int64_t*>(prefix_lens.data_ptr()),
      static_cast<int64_t*>(draft.data_ptr()), static_cast<const int64_t*>(cache_loc.data_ptr()),
      use_cand != 0 ? static_cast<const int64_t*>(cand.data_ptr()) : nullptr,
      use_cand != 0 ? static_cast<const float*>(probs.data_ptr()) : nullptr,
      static_cast<const float*>(tables.data_ptr()), static_cast<int32_t>(min_match),
      static_cast<int32_t>(block.unwrap()), static_cast<int32_t>(top_k), static_cast<int32_t>(max_match));
}

/// \brief hist[slots[i]] = ids[i]; slots outside hist are skipped.
inline void dflash_prompt_record(tvm::ffi::TensorView hist, tvm::ffi::TensorView slots, tvm::ffi::TensorView ids) {
  using namespace host;
  SymbolicSize size{"slots"}, n{"n"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({size}).with_dtype<int32_t>().with_device(device).verify(hist);
  TensorMatcher({n}).with_dtype<int64_t>().with_device(device).verify(slots).verify(ids);
  if (n.unwrap() == 0) return;
  constexpr uint32_t threads = 256;
  LaunchKernel(static_cast<uint32_t>((n.unwrap() + threads - 1) / threads), threads, device.unwrap())(
      prompt_lookup::dflash_prompt_record_kernel, static_cast<int32_t*>(hist.data_ptr()), size.unwrap(),
      static_cast<const int64_t*>(slots.data_ptr()), static_cast<const int64_t*>(ids.data_ptr()), n.unwrap());
}

}  // namespace sglang
