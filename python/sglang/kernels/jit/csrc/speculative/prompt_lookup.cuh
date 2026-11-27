#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

/**
 * \brief Swap a DFlash verify row's drafts for its prompt-lookup block when the block lines up, then record the row.
 *
 * One thread per row. A proposal row is `[continuation(2 * kBlock - 1), base, match_len]`: the continuation of the
 * request's longest suffix match for positions base, base + 1, ..., where base is the host's stream length when the
 * row was packed, and match_len is that match's length (0: no proposal). The host may be one verify step behind the
 * device, so the bonus token sits at position prefix = base + lag with -1 <= lag < kBlock. The first lag + 1
 * continuation tokens must then be the tokens committed since base: positions base .. prefix - 1 are the drafts this
 * kernel recorded for the row at its previous step (a committed draft equals the verified one), and position prefix
 * is the bonus token. When they agree and match_len + lag + 1 >= min_match, the row verifies continuation[lag + 1,
 * lag + kBlock) as its drafts. Either way the row's final block is recorded at positions prefix .. prefix + kBlock - 1
 * of its request slot in `history`, which keeps the last 2 * kBlock positions per slot.
 *
 * The rule only chooses which tokens are verified; it never decides what is committed. A stale or reused slot can
 * only cost the substitution.
 *
 * \tparam kBlock           Draft block size: the bonus token plus kBlock - 1 drafts.
 * \param draft_tokens      [batch_size, kBlock] verify block per row (bonus token first); drafts updated in place.
 * \param proposals         [batch_size, 2 * kBlock + 1] proposal rows, layout above.
 * \param req_pool_indices  [batch_size] request slot of each row.
 * \param prefix_lens       [batch_size] position of each row's bonus token.
 * \param history           [num_slots, 2 * kBlock] the last recorded blocks, by position modulo 2 * kBlock.
 * \param min_match         Substitution threshold on the effective match length.
 * \param batch_size        Number of rows.
 */
template <int64_t kBlock>
__global__ void prompt_lookup_draft_kernel(
    int64_t* __restrict__ draft_tokens,
    const int64_t* __restrict__ proposals,
    const int64_t* __restrict__ req_pool_indices,
    const int64_t* __restrict__ prefix_lens,
    int64_t* __restrict__ history,
    const int64_t min_match,
    const uint32_t batch_size) {
  constexpr int64_t kLook = 2 * kBlock - 1;
  constexpr int64_t kHistory = 2 * kBlock;
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= batch_size) return;

  int64_t* tokens = draft_tokens + static_cast<int64_t>(row) * kBlock;
  const int64_t* proposal = proposals + static_cast<int64_t>(row) * (kLook + 2);
  int64_t* slot = history + req_pool_indices[row] * kHistory;
  const int64_t prefix = prefix_lens[row];
  const int64_t base = proposal[kLook];
  const int64_t match_len = proposal[kLook + 1];
  const int64_t lag = prefix - base;

  bool use = match_len > 0 && base >= 0 && lag >= -1 && lag < kBlock && match_len + lag + 1 >= min_match;
  if (use) {
    // History reads cover positions prefix - lag .. prefix - 1, the record below prefix .. prefix + kBlock - 1; with
    // lag < kBlock they never share an entry, so the record never overwrites an entry a later step may compare again.
#pragma unroll
    for (int64_t j = 0; j < kBlock - 1; ++j) {
      if (j < lag) use &= proposal[j] == slot[(base + j) % kHistory];
    }
    if (lag >= 0) use &= proposal[lag] == tokens[0];
  }
  if (use) {
#pragma unroll
    for (int64_t j = 1; j < kBlock; ++j) {
      tokens[j] = proposal[lag + j];
    }
  }
#pragma unroll
  for (int64_t j = 0; j < kBlock; ++j) {
    slot[(prefix + j) % kHistory] = tokens[j];
  }
}

/**
 * \brief Validate the tensors and launch `prompt_lookup_draft_kernel`.
 *
 * \tparam kBlock  Draft block size (bonus token plus drafts).
 */
template <int64_t kBlock>
void prompt_lookup_draft(
    tvm::ffi::TensorView draft_tokens,
    tvm::ffi::TensorView proposals,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView prefix_lens,
    tvm::ffi::TensorView history,
    int64_t min_match) {
  using namespace host;
  static_assert(kBlock >= 2 && kBlock <= 64, "draft block size out of range");
  SymbolicSize batch_size{"batch_size"}, num_slots{"num_slots"};
  SymbolicDevice device;
  device.set_options<kDLCUDA>();
  TensorMatcher({batch_size, kBlock}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(draft_tokens);
  TensorMatcher({batch_size, 2 * kBlock + 1}).with_dtype<int64_t>().with_device(device).verify(proposals);
  TensorMatcher({batch_size}).with_dtype<int64_t>().with_device(device).verify(req_pool_indices).verify(prefix_lens);
  TensorMatcher({num_slots, 2 * kBlock}).with_dtype<int64_t>().with_device(device).verify(history);
  CHECK_HOST(min_match > 0) << "prompt_lookup_draft: min_match must be positive, got " << min_match;
  const auto rows = static_cast<uint32_t>(batch_size.unwrap());
  if (rows == 0) return;
  constexpr uint32_t kThreads = 128;
  LaunchKernel(div_ceil(rows, kThreads), kThreads, device.unwrap())(
      prompt_lookup_draft_kernel<kBlock>,
      static_cast<int64_t*>(draft_tokens.data_ptr()),
      static_cast<const int64_t*>(proposals.data_ptr()),
      static_cast<const int64_t*>(req_pool_indices.data_ptr()),
      static_cast<const int64_t*>(prefix_lens.data_ptr()),
      static_cast<int64_t*>(history.data_ptr()),
      min_match,
      rows);
}

}  // namespace sglang
