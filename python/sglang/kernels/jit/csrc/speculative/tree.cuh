/*
 * Copyright (c) 2025 by SGLang team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <sgl_kernel/tensor.h>

#include <cuda_bf16.h>
#include <math.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/speculative/eagle.cuh>
#include <sgl_kernel/speculative/ngram.cuh>

namespace sglang {

/// \brief Build the EAGLE tree and its retrieval links in preallocated buffers.
inline void build_tree_kernel_efficient(
    tvm::ffi::TensorView parent_list,
    tvm::ffi::TensorView selected_index,
    tvm::ffi::TensorView verified_seq_len,
    tvm::ffi::TensorView tree_mask,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView retrive_index,
    tvm::ffi::TensorView retrive_next_token,
    tvm::ffi::TensorView retrive_next_sibling,
    int64_t topk,
    int64_t depth,
    int64_t draft_token_num,
    int64_t tree_mask_mode) {
  using namespace host;
  SymbolicSize batch_size{"batch_size"}, parent_width{"parent_width"};
  SymbolicDevice device;
  CHECK_HOST(topk > 0 && depth > 0);
  CHECK_HOST(draft_token_num > 0 && draft_token_num <= 1024);
  CHECK_HOST(tree_mask_mode >= 0 && tree_mask_mode <= 2);
  TensorMatcher({batch_size, parent_width})
      .with_strides({parent_list.size(1) == 0 ? -1 : parent_list.size(1), 1})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device)
      .verify(parent_list);
  CHECK_HOST(depth == 1 || parent_width.unwrap() == topk * (depth - 1) + 1);
  TensorMatcher({batch_size, draft_token_num - 1})
      .with_strides({draft_token_num == 1 ? -1 : draft_token_num - 1, 1})
      .with_dtype<int64_t>()
      .with_device(device)
      .verify(selected_index);
  TensorMatcher({batch_size}).with_dtype<int64_t>().with_device(device).verify(verified_seq_len);
  TensorMatcher({batch_size, draft_token_num})
      .with_dtype<int64_t>()
      .with_device(device)
      .verify(retrive_index)
      .verify(retrive_next_token)
      .verify(retrive_next_sibling);
  const int64_t bs = batch_size.unwrap();
  TensorMatcher({bs * draft_token_num}).with_dtype<int64_t>().with_device(device).verify(positions);
  // The mask is raw bytes to these kernels, and callers disagree on how they
  // spell that: bool for an inline allocation or the default preallocated
  // buffer, uint8 for the triton backend's, uint{8,16,32} for a bit-packed one.
  // So constrain its BYTES, never its element type. The bound is a lower one --
  // a buffer preallocated for the captured max batch is larger than what this
  // batch writes, and FULL_MASK spans each request's context length so it has
  // no host-side bound at all.
  size_t num_bytes_per_item = 1;
  int64_t min_mask_bytes = 0;
  if (tree_mask_mode == speculative::QLEN_ONLY_BITPACKING) {
    CHECK_HOST(draft_token_num <= 32);
    // Width comes from draft_token_num alone, exactly as the AOT launcher does.
    num_bytes_per_item = draft_token_num > 16 ? 4 : (draft_token_num > 8 ? 2 : 1);
    min_mask_bytes = bs * draft_token_num * static_cast<int64_t>(num_bytes_per_item);
  } else if (tree_mask_mode == speculative::QLEN_ONLY) {
    min_mask_bytes = bs * draft_token_num * draft_token_num;
  }
  // -1 leaves the extent unconstrained; the byte bound below is the real guard.
  TensorMatcher({-1}).with_device(device).verify(tree_mask);
  const int64_t mask_elem_bytes = tree_mask.dtype().bits / 8;
  CHECK_HOST(tree_mask.dtype().bits % 8 == 0 && mask_elem_bytes > 0);
  CHECK_HOST(tree_mask.numel() * mask_elem_bytes >= min_mask_bytes);
  if (bs == 0) return;

  auto launch = LaunchKernel(static_cast<uint32_t>(bs), static_cast<uint32_t>(draft_token_num), device.unwrap());
  if (tree_mask_mode == speculative::QLEN_ONLY_BITPACKING) {
    launch(
        speculative::build_tree_efficient_partial_packed,
        static_cast<int64_t*>(parent_list.data_ptr()),
        static_cast<int64_t*>(selected_index.data_ptr()),
        static_cast<int64_t*>(verified_seq_len.data_ptr()),
        static_cast<uint8_t*>(tree_mask.data_ptr()),
        static_cast<int64_t*>(positions.data_ptr()),
        static_cast<int64_t*>(retrive_index.data_ptr()),
        static_cast<int64_t*>(retrive_next_token.data_ptr()),
        static_cast<int64_t*>(retrive_next_sibling.data_ptr()),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(depth),
        static_cast<int32_t>(draft_token_num),
        num_bytes_per_item);
  } else {
    launch(
        speculative::build_tree_efficient,
        static_cast<int64_t*>(parent_list.data_ptr()),
        static_cast<int64_t*>(selected_index.data_ptr()),
        static_cast<int64_t*>(verified_seq_len.data_ptr()),
        static_cast<bool*>(tree_mask.data_ptr()),
        static_cast<int64_t*>(positions.data_ptr()),
        static_cast<int64_t*>(retrive_index.data_ptr()),
        static_cast<int64_t*>(retrive_next_token.data_ptr()),
        static_cast<int64_t*>(retrive_next_sibling.data_ptr()),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(depth),
        static_cast<int32_t>(draft_token_num),
        static_cast<int32_t>(tree_mask_mode));
  }
}

/// \brief Verify a draft tree against greedy target predictions.
inline void verify_tree_greedy(
    tvm::ffi::TensorView predicts,
    tvm::ffi::TensorView accept_index,
    tvm::ffi::TensorView accept_token_num,
    tvm::ffi::TensorView candidates,
    tvm::ffi::TensorView retrive_index,
    tvm::ffi::TensorView retrive_next_token,
    tvm::ffi::TensorView retrive_next_sibling,
    tvm::ffi::TensorView target_predict) {
  using namespace host;
  SymbolicSize batch_size{"batch_size"}, draft_tokens{"draft_tokens"}, spec_tokens{"spec_tokens"};
  SymbolicDevice device;
  TensorMatcher({batch_size, draft_tokens})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device)
      .verify(candidates)
      .verify(retrive_index)
      .verify(retrive_next_token)
      .verify(retrive_next_sibling)
      .verify(target_predict);
  TensorMatcher({batch_size, spec_tokens}).with_dtype<int32_t>().with_device(device).verify(accept_index);
  TensorMatcher({batch_size}).with_dtype<int32_t>().with_device(device).verify(accept_token_num);
  TensorMatcher({batch_size.unwrap() * draft_tokens.unwrap()})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(predicts);
  CHECK_HOST(draft_tokens.unwrap() > 0 && spec_tokens.unwrap() > 0);
  if (batch_size.unwrap() == 0) return;
  LaunchKernel(static_cast<uint32_t>(batch_size.unwrap()), 1, device.unwrap())(
      speculative::VerifyTreeGreedy<int32_t, int64_t>,
      static_cast<int32_t*>(predicts.data_ptr()),
      static_cast<int32_t*>(accept_index.data_ptr()),
      static_cast<int32_t*>(accept_token_num.data_ptr()),
      static_cast<int64_t*>(candidates.data_ptr()),
      static_cast<int64_t*>(retrive_index.data_ptr()),
      static_cast<int64_t*>(retrive_next_token.data_ptr()),
      static_cast<int64_t*>(retrive_next_sibling.data_ptr()),
      static_cast<int64_t*>(target_predict.data_ptr()),
      static_cast<uint32_t>(batch_size.unwrap()),
      static_cast<uint32_t>(spec_tokens.unwrap()),
      static_cast<uint32_t>(draft_tokens.unwrap()));
}

/// \brief Reconstruct retrieval links and positions from an ngram tree mask.
inline void reconstruct_indices_from_tree_mask(
    tvm::ffi::TensorView tree_mask,
    tvm::ffi::TensorView verified_seq_len,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView retrive_index,
    tvm::ffi::TensorView retrive_next_token,
    tvm::ffi::TensorView retrive_next_sibling,
    int64_t batch_size,
    int64_t draft_token_num) {
  using namespace host;
  SymbolicDevice device;
  CHECK_HOST(batch_size >= 0 && draft_token_num > 0 && draft_token_num <= 1024);
  // Bytes, not element type -- same reasoning as build_tree_kernel_efficient:
  // the kernel casts straight to bool* and callers are free to spell a 1-byte
  // mask as bool or uint8.
  TensorMatcher({-1}).with_device<kDLGPU>(device).verify(tree_mask);
  CHECK_HOST(tree_mask.dtype().bits == 8);
  CHECK_HOST(tree_mask.numel() >= batch_size * draft_token_num * draft_token_num);
  TensorMatcher({batch_size}).with_dtype<int64_t>().with_device(device).verify(verified_seq_len);
  TensorMatcher({batch_size * draft_token_num}).with_dtype<int64_t>().with_device(device).verify(positions);
  TensorMatcher({batch_size, draft_token_num})
      .with_dtype<int64_t>()
      .with_device(device)
      .verify(retrive_index)
      .verify(retrive_next_token)
      .verify(retrive_next_sibling);
  if (batch_size == 0) return;
  LaunchKernel(static_cast<uint32_t>(batch_size), static_cast<uint32_t>(draft_token_num), device.unwrap())(
      speculative::reconstructIndicesFromTreeMask,
      static_cast<bool*>(tree_mask.data_ptr()),
      static_cast<int64_t*>(verified_seq_len.data_ptr()),
      static_cast<int64_t*>(positions.data_ptr()),
      static_cast<int64_t*>(retrive_index.data_ptr()),
      static_cast<int64_t*>(retrive_next_token.data_ptr()),
      static_cast<int64_t*>(retrive_next_sibling.data_ptr()),
      static_cast<int32_t>(batch_size),
      static_cast<int32_t>(draft_token_num));
}


namespace dflash2 {

__global__ void __launch_bounds__(256) score_edges_bf16_kernel(
    const __nv_bfloat16* __restrict__ pred_tbl,
    const __nv_bfloat16* __restrict__ succ_tbl,
    const int64_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ hidden,
    const int64_t* __restrict__ anchor_ids,
    float* __restrict__ out_scores) {
  const int b = blockIdx.x;
  const int slot = blockIdx.y;
  const int slots = gridDim.y;
  const int tid = threadIdx.x;
  const int bs_slot = b * slots + slot;

  __shared__ __nv_bfloat162 sh_hid2[64];
  __shared__ __nv_bfloat162 sh_pred[16][64];
  __shared__ __nv_bfloat162 sh_key[16][64];
  __shared__ float sh_unary[16];
  __shared__ int64_t sh_cids[16];
  __shared__ int64_t sh_pids[16];

  if (tid < 16) {
    sh_cids[tid] = cand_ids[bs_slot * 16 + tid];
    sh_pids[tid] = (slot == 0) ? anchor_ids[b] : cand_ids[(bs_slot - 1) * 16 + tid];
    sh_unary[tid] = unary_logits[bs_slot * 16 + tid];
  }
  if (tid < 64) {
    sh_hid2[tid] = *reinterpret_cast<const __nv_bfloat162*>(hidden + bs_slot * 128 + tid * 2);
  }
  __syncthreads();

  const int row = tid >> 4;
  const int chunk = tid & 15;
  *reinterpret_cast<int4*>(&sh_pred[row][chunk * 4]) =
      *(reinterpret_cast<const int4*>(pred_tbl + sh_pids[row] * 128) + chunk);
  *reinterpret_cast<int4*>(&sh_key[row][chunk * 4]) =
      *(reinterpret_cast<const int4*>(succ_tbl + sh_cids[row] * 128) + chunk);
  __syncthreads();

  const int p = tid >> 4;
  const int c = tid & 15;
  float acc = 0.0f;
#pragma unroll
  for (int r = 0; r < 64; ++r) {
    const __nv_bfloat162 ph = __hmul2(sh_pred[p][r], sh_hid2[r]);
    const float2 pf = __bfloat1622float2(ph);
    const float2 kf = __bfloat1622float2(sh_key[c][r]);
    acc = fmaf(pf.x, kf.x, acc);
    acc = fmaf(pf.y, kf.y, acc);
  }
  out_scores[bs_slot * 256 + tid] = sh_unary[c] + acc;
}

__global__ void __launch_bounds__(32) walk_k16_kernel(
    const float* __restrict__ scores,
    const int64_t* __restrict__ cids,
    const float* __restrict__ uniforms,
    const float* __restrict__ temps,
    const uint8_t* __restrict__ greedy,
    int64_t* __restrict__ out_tokens,
    float* __restrict__ out_q,
    int slots) {
  const int b = blockIdx.x;
  const int lane = threadIdx.x;
  const bool is_greedy = greedy[b] != 0;
  const float temp = temps[b];
  int prev = 0;
  for (int s = 0; s < slots; ++s) {
    const int base = (b * slots + s) * 16;
    const float sc = (lane < 16) ? scores[(base + prev) * 16 + lane] : -INFINITY;
    const unsigned nan_mask = __ballot_sync(0xffffffffu, (lane < 16) && isnan(sc));
    float prob = 0.0f;
    int idx = 0;
    if (is_greedy) {
      if (nan_mask != 0u) {
        idx = __ffs(nan_mask) - 1;
      } else {
        float mx = sc;
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const unsigned hit = __ballot_sync(0xffffffffu, (lane < 16) && (sc == mx));
        idx = __ffs(hit) - 1;
      }
      if (lane < 16) prob = (lane == idx) ? 1.0f : 0.0f;
    } else {
      const float scaled = (lane < 16) ? (sc / temp) : -INFINITY;
      float mx = scaled;
#pragma unroll
      for (int off = 8; off >= 1; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      }
      const float e = (lane < 16) ? expf(scaled - mx) : 0.0f;
      float sum = e;
#pragma unroll
      for (int off = 8; off >= 1; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
      }
      prob = (lane < 16) ? (e / sum) : 0.0f;
      float incl = prob;
#pragma unroll
      for (int off = 1; off <= 8; off <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off && lane < 16) incl += up;
      }
      const float u = uniforms[b * slots + s];
      const unsigned ge_mask = __ballot_sync(0xffffffffu, (lane < 16) && (u >= incl));
      idx = min(__popc(ge_mask), 15);
    }
    if (lane < 16) out_q[base + lane] = prob;
    if (lane == 0) out_tokens[b * slots + s] = cids[base + idx];
    prev = idx;
  }
}

}  // namespace dflash2

inline void dflash2_score_edges_bf16(
    tvm::ffi::TensorView pred_tbl,
    tvm::ffi::TensorView succ_tbl,
    tvm::ffi::TensorView cand_ids,
    tvm::ffi::TensorView unary_logits,
    tvm::ffi::TensorView hidden,
    tvm::ffi::TensorView anchor_ids,
    tvm::ffi::TensorView out_scores) {
  using namespace host;
  SymbolicSize bs{"batch"}, slots{"slots"}, vocab{"vocab"};
  SymbolicDevice device;
  TensorMatcher({vocab, 128}).with_dtype<bf16_t>().with_device<kDLGPU>(device).verify(pred_tbl).verify(succ_tbl);
  TensorMatcher({bs, slots, 16}).with_dtype<int64_t>().with_device(device).verify(cand_ids);
  TensorMatcher({bs, slots, 16}).with_dtype<fp32_t>().with_device(device).verify(unary_logits);
  TensorMatcher({bs, slots, 128}).with_dtype<bf16_t>().with_device(device).verify(hidden);
  TensorMatcher({bs}).with_dtype<int64_t>().with_device(device).verify(anchor_ids);
  TensorMatcher({bs, slots, 16, 16}).with_dtype<fp32_t>().with_device(device).verify(out_scores);
  const int b = static_cast<int>(bs.unwrap());
  const int sl = static_cast<int>(slots.unwrap());
  if (b == 0 || sl == 0) return;
  LaunchKernel(dim3(b, sl), 256, device.unwrap())(
      dflash2::score_edges_bf16_kernel,
      reinterpret_cast<const __nv_bfloat16*>(pred_tbl.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(succ_tbl.data_ptr()),
      static_cast<const int64_t*>(cand_ids.data_ptr()),
      static_cast<const float*>(unary_logits.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr()),
      static_cast<const int64_t*>(anchor_ids.data_ptr()),
      static_cast<float*>(out_scores.data_ptr()));
}

inline void dflash2_walk(
    tvm::ffi::TensorView scores,
    tvm::ffi::TensorView cand_ids,
    tvm::ffi::TensorView uniforms,
    tvm::ffi::TensorView temps,
    tvm::ffi::TensorView greedy_u8,
    tvm::ffi::TensorView out_tokens,
    tvm::ffi::TensorView out_q) {
  using namespace host;
  SymbolicSize bs{"batch"}, slots{"slots"};
  SymbolicDevice device;
  TensorMatcher({bs, slots, 16, 16}).with_dtype<fp32_t>().with_device<kDLGPU>(device).verify(scores);
  TensorMatcher({bs, slots, 16}).with_dtype<int64_t>().with_device(device).verify(cand_ids);
  TensorMatcher({bs, slots}).with_dtype<fp32_t>().with_device(device).verify(uniforms);
  TensorMatcher({bs}).with_dtype<fp32_t>().with_device(device).verify(temps);
  TensorMatcher({bs}).with_dtype<uint8_t>().with_device(device).verify(greedy_u8);
  TensorMatcher({bs, slots}).with_dtype<int64_t>().with_device(device).verify(out_tokens);
  TensorMatcher({bs, slots, 16}).with_dtype<fp32_t>().with_device(device).verify(out_q);
  const int b = static_cast<int>(bs.unwrap());
  const int sl = static_cast<int>(slots.unwrap());
  if (b == 0 || sl == 0) return;
  LaunchKernel(b, 32, device.unwrap())(
      dflash2::walk_k16_kernel,
      static_cast<const float*>(scores.data_ptr()),
      static_cast<const int64_t*>(cand_ids.data_ptr()),
      static_cast<const float*>(uniforms.data_ptr()),
      static_cast<const float*>(temps.data_ptr()),
      static_cast<const uint8_t*>(greedy_u8.data_ptr()),
      static_cast<int64_t*>(out_tokens.data_ptr()),
      static_cast<float*>(out_q.data_ptr()),
      sl);
}

}  // namespace sglang

