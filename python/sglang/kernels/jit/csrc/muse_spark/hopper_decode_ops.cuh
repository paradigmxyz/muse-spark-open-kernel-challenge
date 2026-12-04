#pragma once

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace muse_hopper {

using namespace device;

SGL_DEVICE fp32x2_t round_bf16_pair(fp32x2_t v) {
  return __bfloat1622float2(__float22bfloat162_rn(v));
}

SGL_DEVICE uint2 pack_fp8x8(const float (&vals)[8]) {
  __nv_fp8x4_e4m3 lo(make_float4(vals[0], vals[1], vals[2], vals[3]));
  __nv_fp8x4_e4m3 hi(make_float4(vals[4], vals[5], vals[6], vals[7]));
  uint2 out;
  out.x = *reinterpret_cast<const uint32_t*>(&lo);
  out.y = *reinterpret_cast<const uint32_t*>(&hi);
  return out;
}

// ============================================================================
// 1. Fused QKNorm + Interleaved RoPE + FP8 KV Cache Store + FP8 Query Output
// ============================================================================
struct QkNormKvStoreParams {
  const bf16_t* __restrict__ qkv;
  uint8_t* __restrict__ q_fp8;
  uint8_t* __restrict__ k_cache;
  uint8_t* __restrict__ v_cache;
  const int64_t* __restrict__ positions;
  const float* __restrict__ cos_sin;
  const int64_t* __restrict__ cache_loc;
  const float* __restrict__ k_scale;
  const float* __restrict__ v_scale;
  int64_t stride_qkv;
  int64_t skip_loc;
  int num_tokens;
  int num_q_heads;
  int num_kv_heads;
  float eps;
};

template <bool kHasRope, bool kHasKvScale, bool kUsePDL>
__global__ void __launch_bounds__(128)
    fused_qknorm_rope_kvstore_fp8_kernel(const __grid_constant__ QkNormKvStoreParams p) {
  const int sub_lane = threadIdx.x & 7;
  const int head_in_cta = threadIdx.x >> 3;
  const int total_heads = p.num_q_heads + 2 * p.num_kv_heads;
  const int total_rows = p.num_tokens * total_heads;
  const int row_idx = static_cast<int>(blockIdx.x) * 16 + head_in_cta;
  const bool valid = row_idx < total_rows;
  const int safe_row = valid ? row_idx : (total_rows - 1);

  const int token = safe_row / total_heads;
  const int head = safe_row - token * total_heads;
  const bool is_q = head < p.num_q_heads;
  const bool is_k = (!is_q) && (head < p.num_q_heads + p.num_kv_heads);
  const bool is_v = head >= p.num_q_heads + p.num_kv_heads;

  float4 cs_cos = make_float4(1.f, 1.f, 1.f, 1.f);
  float4 cs_sin = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (kHasRope) {
    if (!is_v) {
      const int64_t pos = __ldg(p.positions + token);
      const float* cs_row = p.cos_sin + pos * 64;
      cs_cos = __ldg(reinterpret_cast<const float4*>(cs_row + sub_lane * 4));
      cs_sin = __ldg(reinterpret_cast<const float4*>(cs_row + 32 + sub_lane * 4));
    }
  }
  const int64_t loc = is_q ? -1 : __ldg(p.cache_loc + token);
  float inv_kv_scale = 1.0f;
  if constexpr (kHasKvScale) {
    if (is_k) inv_kv_scale = 1.0f / __ldg(p.k_scale);
    if (is_v) inv_kv_scale = 1.0f / __ldg(p.v_scale);
  }

  PDLWaitPrimary<kUsePDL>();

  const bf16_t* src_ptr = p.qkv + static_cast<int64_t>(token) * p.stride_qkv + head * 64 + sub_lane * 8;
  const uint4 raw = *reinterpret_cast<const uint4*>(src_ptr);
  const bf16x2_t* raw_pairs = reinterpret_cast<const bf16x2_t*>(&raw);

  fp32x2_t pairs[4];
  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    pairs[i] = __bfloat1622float2(raw_pairs[i]);
    sum_sq = fmaf(pairs[i].x, pairs[i].x, sum_sq);
    sum_sq = fmaf(pairs[i].y, pairs[i].y, sum_sq);
  }

#pragma unroll
  for (int mask = 4; mask >= 1; mask >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, mask);
  }

  if (!is_v) {
    const float rstd = rsqrtf(sum_sq * (1.0f / 64.0f) + p.eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      pairs[i].x *= rstd;
      pairs[i].y *= rstd;
      pairs[i] = round_bf16_pair(pairs[i]);
    }
    if constexpr (kHasRope) {
      const float c[4] = {cs_cos.x, cs_cos.y, cs_cos.z, cs_cos.w};
      const float s[4] = {cs_sin.x, cs_sin.y, cs_sin.z, cs_sin.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float x0 = pairs[i].x;
        const float x1 = pairs[i].y;
        pairs[i].x = x0 * c[i] - x1 * s[i];
        pairs[i].y = x0 * s[i] + x1 * c[i];
        pairs[i] = round_bf16_pair(pairs[i]);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();

  if (!valid) return;

  float vals[8] = {
      pairs[0].x, pairs[0].y, pairs[1].x, pairs[1].y, pairs[2].x, pairs[2].y, pairs[3].x, pairs[3].y};

  if (is_q) {
    const uint2 packed = pack_fp8x8(vals);
    const int64_t q_off = (static_cast<int64_t>(token) * p.num_q_heads + head) * 64 + sub_lane * 8;
    *reinterpret_cast<uint2*>(p.q_fp8 + q_off) = packed;
  } else if (loc != p.skip_loc) {
    if constexpr (kHasKvScale) {
#pragma unroll
      for (int i = 0; i < 8; ++i) vals[i] *= inv_kv_scale;
    }
    const uint2 packed = pack_fp8x8(vals);
    const int kv_head = is_v ? (head - p.num_q_heads - p.num_kv_heads) : (head - p.num_q_heads);
    const int64_t kv_off = (loc * p.num_kv_heads + kv_head) * 64 + sub_lane * 8;
    uint8_t* dst = is_v ? p.v_cache : p.k_cache;
    *reinterpret_cast<uint2*>(dst + kv_off) = packed;
  }
}

// ============================================================================
// 2. Fast RMSNorm with pre-computed effective BF16 weight (e.g. pre_expert_norm)
// ============================================================================
template <int kHidden, int kThreads, bool kUsePDL>
__global__ void __launch_bounds__(kThreads) rmsnorm_bf16_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ w,
    bf16_t* __restrict__ out,
    int num_tokens,
    float eps) {
  static_assert(kHidden % (kThreads * 8) == 0);
  constexpr int kPacks = kHidden / (kThreads * 8);
  constexpr int kNumWarps = kThreads / 32;
  __shared__ float smem[kNumWarps];

  const int row = blockIdx.x;
  if (row >= num_tokens) return;
  const bf16_t* x_row = x + static_cast<int64_t>(row) * kHidden;
  bf16_t* out_row = out + static_cast<int64_t>(row) * kHidden;

  uint4 w_vec[kPacks];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    w_vec[p] = __ldg(reinterpret_cast<const uint4*>(w + (p * kThreads + threadIdx.x) * 8));
  }

  PDLWaitPrimary<kUsePDL>();

  fp32x2_t xv[kPacks][4];
  float sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const uint4 raw = *reinterpret_cast<const uint4*>(x_row + (p * kThreads + threadIdx.x) * 8);
    const bf16x2_t* bp = reinterpret_cast<const bf16x2_t*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      xv[p][i] = __bfloat1622float2(bp[i]);
      sum_sq = fmaf(xv[p][i].x, xv[p][i].x, sum_sq);
      sum_sq = fmaf(xv[p][i].y, xv[p][i].y, sum_sq);
    }
  }

  PDLTriggerSecondary<kUsePDL>();

  sum_sq = cta::reduce_sum<kThreads>(sum_sq, smem);
  const float rstd = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHidden)) + eps);

#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const bf16x2_t* wp = reinterpret_cast<const bf16x2_t*>(&w_vec[p]);
    uint4 out_u4;
    bf16x2_t* op = reinterpret_cast<bf16x2_t*>(&out_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const fp32x2_t wf = __bfloat1622float2(wp[i]);
      fp32x2_t res;
      res.x = (xv[p][i].x * rstd) * wf.x;
      res.y = (xv[p][i].y * rstd) * wf.y;
      op[i] = __float22bfloat162_rn(res);
    }
    *reinterpret_cast<uint4*>(out_row + (p * kThreads + threadIdx.x) * 8) = out_u4;
  }
}

// ============================================================================
// 3. Shared-Memory-Staged Contiguous-Row FP32 Router GEMV/GEMM (T <= 8)
//    Zero register spill: 1 warp computes kRows consecutive expert rows,
//    streaming W[N, 8192] once at peak HBM bandwidth (~3.2 - 4.2 us).
// ============================================================================
template <int kMaxT, int kHidden, int kRowsPerWarp, int kNumWarps, bool kUsePDL>
__global__ void __launch_bounds__(kNumWarps * 32) router_fp32_gemv_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int num_tokens,
    int num_experts) {
  constexpr int kThreads = kNumWarps * 32;
  constexpr int kChunkK = (kMaxT == 1) ? kHidden : 1024;
  static_assert(kHidden % kChunkK == 0);
  __shared__ float sx[kMaxT][kChunkK];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int r0 = (static_cast<int>(blockIdx.x) * kNumWarps + warp_id) * kRowsPerWarp;

  float acc[kMaxT][kRowsPerWarp];
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[t][r] = 0.0f;
  }

  PDLWaitPrimary<kUsePDL>();

  for (int k_base = 0; k_base < kHidden; k_base += kChunkK) {
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
      if (t < num_tokens) {
        const float* x_src = x + static_cast<int64_t>(t) * kHidden + k_base;
        for (int i = tid * 4; i < kChunkK; i += kThreads * 4) {
          *reinterpret_cast<float4*>(&sx[t][i]) = *reinterpret_cast<const float4*>(x_src + i);
        }
      }
    }
    __syncthreads();

    if (r0 < num_experts) {
      for (int k = lane * 4; k < kChunkK; k += 128) {
        float4 xv[kMaxT];
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
          if (t < num_tokens) xv[t] = *reinterpret_cast<const float4*>(&sx[t][k]);
        }
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
          if (r0 + r < num_experts) {
            const float4 wv = __ldcs(
                reinterpret_cast<const float4*>(w + static_cast<int64_t>(r0 + r) * kHidden + k_base + k));
#pragma unroll
            for (int t = 0; t < kMaxT; ++t) {
              if (t < num_tokens) {
                acc[t][r] = fmaf(wv.x, xv[t].x, acc[t][r]);
                acc[t][r] = fmaf(wv.y, xv[t].y, acc[t][r]);
                acc[t][r] = fmaf(wv.z, xv[t].z, acc[t][r]);
                acc[t][r] = fmaf(wv.w, xv[t].w, acc[t][r]);
              }
            }
          }
        }
      }
    }
    if constexpr (kChunkK < kHidden) {
      __syncthreads();
    }
  }

  PDLTriggerSecondary<kUsePDL>();

  if (r0 >= num_experts) return;
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (t < num_tokens) {
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        float v = warp::reduce_sum(acc[t][r]);
        if (lane == 0 && r0 + r < num_experts) {
          out[static_cast<int64_t>(t) * num_experts + r0 + r] = v;
        }
      }
    }
  }
}

// ============================================================================
// 4. Fused Hi+Lo Sum + Triton-Exact MuseSpark Top-8 Routing (256 experts)
//    When kSumHiLo=true, reads [T, 512] FP32 logits from a single W_hilo GEMM
//    and sums row[e] + row[256 + e] in registers before sigmoid + top-8!
// ============================================================================
SGL_DEVICE float routing_ex2_approx(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

SGL_DEVICE float routing_div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

SGL_DEVICE float routing_triton_sigmoid(float x) {
  constexpr float kLog2e = 1.4426950408889634f;
  return routing_div_full(1.0f, routing_ex2_approx((0.0f - x) * kLog2e) + 1.0f);
}

template <bool kSumHiLo, int kWarpsPerBlock, bool kUsePDL>
__global__ void __launch_bounds__(kWarpsPerBlock * 32) routing_top8_256_kernel(
    const float* __restrict__ gating_output,  // [T, 256] or [T, 512]
    const float* __restrict__ bias,           // [256]
    float* __restrict__ topk_weights,         // [T, 8]
    int32_t* __restrict__ topk_ids,           // [T, 8]
    int num_tokens,
    int64_t stride_gm,
    float router_output_multiplier,
    float route_scale,
    float division_eps) {
  constexpr int kEPL = 8;      // 256 / 32 = 8 experts per lane
  constexpr int kVecs = 2;     // 2 float4s per lane
  constexpr int kTopK = 8;
  constexpr float kNegInf = -__builtin_huge_valf();

  const int lane = threadIdx.x & 31;
  const int token = static_cast<int>(blockIdx.x) * kWarpsPerBlock + (threadIdx.x >> 5);
  if (token >= num_tokens) return;

  PDLWaitPrimary<kUsePDL>();

  const float* row = gating_output + static_cast<int64_t>(token) * stride_gm;
  float score[kEPL];
  int expert[kEPL];

#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    const int base = v * 128 + lane * 4;
    float4 g = *reinterpret_cast<const float4*>(row + base);
    if constexpr (kSumHiLo) {
      const float4 glo = *reinterpret_cast<const float4*>(row + 256 + base);
      g.x += glo.x;
      g.y += glo.y;
      g.z += glo.z;
      g.w += glo.w;
    }
    score[v * 4 + 0] = routing_triton_sigmoid(g.x * router_output_multiplier);
    score[v * 4 + 1] = routing_triton_sigmoid(g.y * router_output_multiplier);
    score[v * 4 + 2] = routing_triton_sigmoid(g.z * router_output_multiplier);
    score[v * 4 + 3] = routing_triton_sigmoid(g.w * router_output_multiplier);
#pragma unroll
    for (int j = 0; j < 4; ++j) expert[v * 4 + j] = base + j;
  }

  float key[kEPL];
#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    const int base = v * 128 + lane * 4;
    const float4 b = __ldg(reinterpret_cast<const float4*>(bias + base));
    key[v * 4 + 0] = b.x + score[v * 4 + 0];
    key[v * 4 + 1] = b.y + score[v * 4 + 1];
    key[v * 4 + 2] = b.z + score[v * 4 + 2];
    key[v * 4 + 3] = b.w + score[v * 4 + 3];
  }

  PDLTriggerSecondary<kUsePDL>();

  // Stable odd-even transposition sort preserving lowest-expert-id tie-break
#pragma unroll
  for (int r = 0; r < kEPL; ++r) {
#pragma unroll
    for (int i = r % 2; i + 1 < kEPL; i += 2) {
      const bool swap = key[i + 1] > key[i];
      const float k0 = swap ? key[i + 1] : key[i];
      const float k1 = swap ? key[i] : key[i + 1];
      const int e0 = swap ? expert[i + 1] : expert[i];
      const int e1 = swap ? expert[i] : expert[i + 1];
      const float s0 = swap ? score[i + 1] : score[i];
      const float s1 = swap ? score[i] : score[i + 1];
      key[i] = k0;
      key[i + 1] = k1;
      expert[i] = e0;
      expert[i + 1] = e1;
      score[i] = s0;
      score[i + 1] = s1;
    }
  }

  float score_sum = 0.0f;
  int out_id = 0;
  float out_score = 0.0f;

#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const float round_max = warp::reduce_max(key[0]);
    const bool is_head = key[0] == round_max;
    unsigned owners = 0;
#pragma unroll
    for (int g = kVecs - 1; g >= 0; --g) {
      const unsigned m = __ballot_sync(0xffffffffu, is_head && (expert[0] >> 7) == g);
      owners = (m != 0u) ? m : owners;
    }
    const int owner = __ffs(owners) - 1;
    const int winner = __shfl_sync(0xffffffffu, expert[0], owner);
    const float selected = __shfl_sync(0xffffffffu, score[0], owner);

    const bool pop = expert[0] == winner;
#pragma unroll
    for (int s = 0; s + 1 < kEPL; ++s) {
      if (s + k <= kTopK - 2) {
        key[s] = pop ? key[s + 1] : key[s];
        expert[s] = pop ? expert[s + 1] : expert[s];
        score[s] = pop ? score[s + 1] : score[s];
      }
    }
    if (kEPL - 1 + k <= kTopK - 2) key[kEPL - 1] = pop ? kNegInf : key[kEPL - 1];

    score_sum += selected;
    if (lane == k) {
      out_id = winner;
      out_score = selected;
    }
  }

  score_sum += division_eps;
  const float inv_sum_scaled = routing_div_full(route_scale, score_sum);
  if (lane < kTopK) {
    topk_ids[token * kTopK + lane] = out_id;
    topk_weights[token * kTopK + lane] = out_score * inv_sum_scaled;
  }
}

// ============================================================================
// 5. Fused 1-CTA Local32 MoE Route Map + Block Align + Inactive Prefix Count
// ============================================================================
template <int kLocalExperts = 32>
__global__ void __launch_bounds__(256) moe_route_align_local32_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ local_start_ptr,
    int32_t* __restrict__ local_ids_out,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_pad,  // int32[2]: [padded_tokens, inactive_blocks]
    int32_t* __restrict__ active_routes,
    int32_t* __restrict__ num_active_out,
    int numel,
    int block_size,
    int max_padded) {
  constexpr int kBuckets = kLocalExperts + 1;
  __shared__ int counts[kBuckets];
  __shared__ int offsets[kBuckets + 1];
  __shared__ int cursors[kBuckets];
  __shared__ int active_cursor;

  const int tid = threadIdx.x;
  if (tid < kBuckets) counts[tid] = 0;
  if (tid == 0) active_cursor = 0;

  const int4 fill4 = make_int4(numel, numel, numel, numel);
  int4* sorted4 = reinterpret_cast<int4*>(sorted_token_ids);
  const int n_vec4 = max_padded / 4;
  for (int i = tid; i < n_vec4; i += 256) {
    sorted4[i] = fill4;
  }
  for (int i = n_vec4 * 4 + tid; i < max_padded; i += 256) {
    sorted_token_ids[i] = numel;
  }
  __syncthreads();

  const int local_start = __ldg(local_start_ptr);

  if (numel <= 4096) {
    int item_bucket[16];
    int item_rank[16];
    int item_act[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int idx = tid + r * 256;
      if (idx < numel) {
        const int gid = topk_ids[idx];
        const uint32_t rel = static_cast<uint32_t>(gid - local_start);
        const int lid = (rel < static_cast<uint32_t>(kLocalExperts)) ? static_cast<int>(rel) : -1;
        local_ids_out[idx] = lid;
        const int b = lid + 1;
        item_bucket[r] = b;
        item_rank[r] = atomicAdd(&counts[b], 1);
        item_act[r] = (lid >= 0) ? atomicAdd(&active_cursor, 1) : -1;
      }
    }
    __syncthreads();

    if (tid == 0) {
      int sum = 0;
      offsets[0] = 0;
#pragma unroll
      for (int b = 0; b < kBuckets; ++b) {
        const int c = counts[b];
        const int pad_c = ((c + block_size - 1) / block_size) * block_size;
        sum += pad_c;
        offsets[b + 1] = sum;
      }
      *reinterpret_cast<int2*>(num_tokens_post_pad) =
          make_int2(sum, offsets[1] / block_size);
      *num_active_out = active_cursor;
    }
    __syncthreads();

    if (tid < kBuckets) {
      const int b_start = offsets[tid] / block_size;
      const int b_end = offsets[tid + 1] / block_size;
      for (int blk = b_start; blk < b_end; ++blk) {
        expert_ids[blk] = tid - 1;
      }
    }

#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int idx = tid + r * 256;
      if (idx < numel) {
        const int pos = offsets[item_bucket[r]] + item_rank[r];
        sorted_token_ids[pos] = idx;
        if (item_act[r] >= 0) {
          active_routes[item_act[r]] = idx;
        }
      }
    }
  } else {
    for (int idx = tid; idx < numel; idx += 256) {
      const int gid = topk_ids[idx];
      const uint32_t rel = static_cast<uint32_t>(gid - local_start);
      const int lid = (rel < static_cast<uint32_t>(kLocalExperts)) ? static_cast<int>(rel) : -1;
      local_ids_out[idx] = lid;
      atomicAdd(&counts[lid + 1], 1);
    }
    __syncthreads();
    if (tid == 0) {
      int sum = 0;
      offsets[0] = 0;
      for (int b = 0; b < kBuckets; ++b) {
        cursors[b] = sum;
        const int pad_c = ((counts[b] + block_size - 1) / block_size) * block_size;
        sum += pad_c;
        offsets[b + 1] = sum;
      }
      *reinterpret_cast<int2*>(num_tokens_post_pad) =
          make_int2(sum, offsets[1] / block_size);
      *num_active_out = numel - counts[0];
    }
    __syncthreads();
    if (tid < kBuckets) {
      for (int blk = offsets[tid] / block_size; blk < offsets[tid + 1] / block_size; ++blk) {
        expert_ids[blk] = tid - 1;
      }
    }
    for (int idx = tid; idx < numel; idx += 256) {
      const int lid = local_ids_out[idx];
      const int pos = atomicAdd(&cursors[lid + 1], 1);
      sorted_token_ids[pos] = idx;
      if (lid >= 0) {
        const int act_idx = atomicAdd(&active_cursor, 1);
        active_routes[act_idx] = idx;
      }
    }
  }
}

// ============================================================================
// 6. Indexed SiLU-and-Mul over ONLY active local routes!
// ============================================================================
template <int kHidden, bool kUsePDL>
__global__ void __launch_bounds__(256) silu_and_mul_indexed_kernel(
    const bf16_t* __restrict__ cache1,
    bf16_t* __restrict__ cache2,
    const int32_t* __restrict__ active_routes,
    const int32_t* __restrict__ num_active_ptr) {
  static_assert(kHidden % (256 * 8) == 0);
  constexpr int kPacks = kHidden / (256 * 8);
  const int num_active = *num_active_ptr;
  if (blockIdx.x >= static_cast<uint32_t>(num_active)) return;

  const int route = active_routes[blockIdx.x];
  PDLWaitPrimary<kUsePDL>();

  const bf16_t* in_row = cache1 + static_cast<int64_t>(route) * (2 * kHidden);
  bf16_t* out_row = cache2 + static_cast<int64_t>(route) * kHidden;

#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int col = (p * 256 + threadIdx.x) * 8;
    const uint4 g_raw = *reinterpret_cast<const uint4*>(in_row + col);
    const uint4 u_raw = *reinterpret_cast<const uint4*>(in_row + kHidden + col);
    const bf16x2_t* gp = reinterpret_cast<const bf16x2_t*>(&g_raw);
    const bf16x2_t* up = reinterpret_cast<const bf16x2_t*>(&u_raw);
    uint4 res_u4;
    bf16x2_t* rp = reinterpret_cast<bf16x2_t*>(&res_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const fp32x2_t gf = __bfloat1622float2(gp[i]);
      const fp32x2_t uf = __bfloat1622float2(up[i]);
      fp32x2_t out_f;
      out_f.x = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
      out_f.y = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
      rp[i] = __float22bfloat162_rn(out_f);
    }
    *reinterpret_cast<uint4*>(out_row + col) = res_u4;
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// 7. Fast CUDA Post-Expert Weight-First RMSNorm + TopK Weighted Sum
// ============================================================================
template <int kHidden, int kTopK, bool kUsePDL>
__global__ void __launch_bounds__(512) post_expert_norm_weighted_sum_kernel(
    const bf16_t* __restrict__ expert_out,
    const float* __restrict__ topk_weights,
    const bf16_t* __restrict__ norm_weight,
    const int32_t* __restrict__ local_ids,
    bf16_t* __restrict__ out,
    int num_tokens,
    float eps) {
  static_assert(kHidden == 4096 && kTopK == 8);
  constexpr int kWarps = 512 / 32;
  __shared__ float smem[kTopK * kWarps];

  const int tok = blockIdx.x;
  if (tok >= num_tokens) return;

  PDLWaitPrimary<kUsePDL>();
  uint32_t active_mask = 0;
  float slot_w[kTopK];
  const int base_slot = tok * kTopK;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int lid = __ldg(local_ids + base_slot + k);
    slot_w[k] = __ldg(topk_weights + base_slot + k);
    if (lid >= 0) active_mask |= (1u << k);
  }

  bf16_t* out_row = out + static_cast<int64_t>(tok) * kHidden;
  const int col = threadIdx.x * 8;

  if (active_mask == 0u) {
    PDLTriggerSecondary<kUsePDL>();
    *reinterpret_cast<uint4*>(out_row + col) = make_uint4(0, 0, 0, 0);
    return;
  }

  const uint4 w_u4 = __ldg(reinterpret_cast<const uint4*>(norm_weight + col));
  const bf16x2_t* wp = reinterpret_cast<const bf16x2_t*>(&w_u4);
  fp32x2_t wf[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(wp[i]);


  fp32x2_t acc[4] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  while (active_mask != 0u) {
    const int k = __ffs(active_mask) - 1;
    active_mask &= (active_mask - 1u);

    const bf16_t* y_row = expert_out + static_cast<int64_t>(base_slot + k) * kHidden;
    const uint4 y_u4 = *reinterpret_cast<const uint4*>(y_row + col);
    const bf16x2_t* yp = reinterpret_cast<const bf16x2_t*>(&y_u4);

    fp32x2_t scaled[4];
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const fp32x2_t yf = __bfloat1622float2(yp[i]);
      scaled[i].x = yf.x * wf[i].x;
      scaled[i].y = yf.y * wf[i].y;
      sum_sq = fmaf(scaled[i].x, scaled[i].x, sum_sq);
      sum_sq = fmaf(scaled[i].y, scaled[i].y, sum_sq);
    }
    // Other warps may still be reading the previous routing slot.
    sum_sq = cta::reduce_sum<512>(sum_sq, smem + k * kWarps);
    const float scale = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHidden)) + eps) * slot_w[k];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[i].x = fmaf(scaled[i].x, scale, acc[i].x);
      acc[i].y = fmaf(scaled[i].y, scale, acc[i].y);
    }
    if (active_mask != 0u) __syncthreads();
  }

  PDLTriggerSecondary<kUsePDL>();

  uint4 out_u4;
  bf16x2_t* op = reinterpret_cast<bf16x2_t*>(&out_u4);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    op[i] = __float22bfloat162_rn(acc[i]);
  }
  *reinterpret_cast<uint4*>(out_row + col) = out_u4;
}

}  // namespace muse_hopper

// ============================================================================
// TVM-FFI Host Wrappers
// ============================================================================
template <bool kUsePDL>
struct MuseHopperDecodeOps {
  using TensorView = tvm::ffi::TensorView;

  static void qknorm_rope_kvstore_fp8(
      TensorView qkv,
      TensorView q_fp8,
      TensorView k_cache,
      TensorView v_cache,
      tvm::ffi::Optional<TensorView> positions,
      tvm::ffi::Optional<TensorView> cos_sin,
      TensorView cache_loc,
      tvm::ffi::Optional<TensorView> k_scale,
      tvm::ffi::Optional<TensorView> v_scale,
      int64_t skip_loc,
      int64_t num_q_heads,
      int64_t num_kv_heads,
      double eps) {
    using namespace host;
    const int num_tokens = static_cast<int>(qkv.size(0));
    if (num_tokens == 0) return;
    const bool has_rope = positions.has_value() && cos_sin.has_value();
    const bool has_scale = k_scale.has_value() && v_scale.has_value();

    muse_hopper::QkNormKvStoreParams p{
        .qkv = static_cast<const bf16_t*>(qkv.data_ptr()),
        .q_fp8 = static_cast<uint8_t*>(q_fp8.data_ptr()),
        .k_cache = static_cast<uint8_t*>(k_cache.data_ptr()),
        .v_cache = static_cast<uint8_t*>(v_cache.data_ptr()),
        .positions = has_rope ? static_cast<const int64_t*>(positions.value().data_ptr()) : nullptr,
        .cos_sin = has_rope ? static_cast<const float*>(cos_sin.value().data_ptr()) : nullptr,
        .cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr()),
        .k_scale = has_scale ? static_cast<const float*>(k_scale.value().data_ptr()) : nullptr,
        .v_scale = has_scale ? static_cast<const float*>(v_scale.value().data_ptr()) : nullptr,
        .stride_qkv = qkv.stride(0),
        .skip_loc = skip_loc,
        .num_tokens = num_tokens,
        .num_q_heads = static_cast<int>(num_q_heads),
        .num_kv_heads = static_cast<int>(num_kv_heads),
        .eps = static_cast<float>(eps),
    };
    const int total_rows = num_tokens * static_cast<int>(num_q_heads + 2 * num_kv_heads);
    const uint32_t blocks = div_ceil(total_rows, 16);
    auto dev = qkv.device();
    if (has_rope) {
      if (has_scale) {
        LaunchKernel(blocks, 128, dev).enable_pdl(kUsePDL)(
            muse_hopper::fused_qknorm_rope_kvstore_fp8_kernel<true, true, kUsePDL>, p);
      } else {
        LaunchKernel(blocks, 128, dev).enable_pdl(kUsePDL)(
            muse_hopper::fused_qknorm_rope_kvstore_fp8_kernel<true, false, kUsePDL>, p);
      }
    } else {
      if (has_scale) {
        LaunchKernel(blocks, 128, dev).enable_pdl(kUsePDL)(
            muse_hopper::fused_qknorm_rope_kvstore_fp8_kernel<false, true, kUsePDL>, p);
      } else {
        LaunchKernel(blocks, 128, dev).enable_pdl(kUsePDL)(
            muse_hopper::fused_qknorm_rope_kvstore_fp8_kernel<false, false, kUsePDL>, p);
      }
    }
  }

  static void rmsnorm_4096_bf16(TensorView x, TensorView w, TensorView out, double eps) {
    using namespace host;
    const int num_tokens = static_cast<int>(x.size(0));
    if (num_tokens == 0) return;
    LaunchKernel(num_tokens, 512, x.device()).enable_pdl(kUsePDL)(
        muse_hopper::rmsnorm_bf16_kernel<4096, 512, kUsePDL>,
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(w.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()),
        num_tokens,
        static_cast<float>(eps));
  }

  static void router_fp32_gemv_8192(TensorView x, TensorView w, TensorView out) {
    using namespace host;
    const int num_tokens = static_cast<int>(x.size(0));
    const int num_experts = static_cast<int>(w.size(0));
    if (num_tokens == 0) return;
    auto dev = x.device();
    constexpr int kRowsPerWarp = 2;
    constexpr int kNumWarps = 4;
    const uint32_t grid = div_ceil(num_experts, kRowsPerWarp * kNumWarps);
    if (num_tokens == 1) {
      LaunchKernel(grid, kNumWarps * 32, dev).enable_pdl(kUsePDL)(
          muse_hopper::router_fp32_gemv_kernel<1, 8192, kRowsPerWarp, kNumWarps, kUsePDL>,
          static_cast<const float*>(x.data_ptr()),
          static_cast<const float*>(w.data_ptr()),
          static_cast<float*>(out.data_ptr()),
          num_tokens,
          num_experts);
    } else {
      LaunchKernel(grid, kNumWarps * 32, dev).enable_pdl(kUsePDL)(
          muse_hopper::router_fp32_gemv_kernel<8, 8192, kRowsPerWarp, kNumWarps, kUsePDL>,
          static_cast<const float*>(x.data_ptr()),
          static_cast<const float*>(w.data_ptr()),
          static_cast<float*>(out.data_ptr()),
          num_tokens,
          num_experts);
    }
  }

  static void routing_top8_256(
      TensorView gating_output,
      TensorView bias,
      TensorView topk_weights,
      TensorView topk_ids,
      bool sum_hilo,
      double router_output_multiplier,
      double route_scale,
      double division_eps) {
    using namespace host;
    const int num_tokens = static_cast<int>(gating_output.size(0));
    if (num_tokens == 0) return;
    constexpr int kWarps = 4;
    const uint32_t grid = div_ceil(num_tokens, kWarps);
    auto dev = gating_output.device();
    if (sum_hilo) {
      LaunchKernel(grid, kWarps * 32, dev).enable_pdl(kUsePDL)(
          muse_hopper::routing_top8_256_kernel<true, kWarps, kUsePDL>,
          static_cast<const float*>(gating_output.data_ptr()),
          static_cast<const float*>(bias.data_ptr()),
          static_cast<float*>(topk_weights.data_ptr()),
          static_cast<int32_t*>(topk_ids.data_ptr()),
          num_tokens,
          gating_output.stride(0),
          static_cast<float>(router_output_multiplier),
          static_cast<float>(route_scale),
          static_cast<float>(division_eps));
    } else {
      LaunchKernel(grid, kWarps * 32, dev).enable_pdl(kUsePDL)(
          muse_hopper::routing_top8_256_kernel<false, kWarps, kUsePDL>,
          static_cast<const float*>(gating_output.data_ptr()),
          static_cast<const float*>(bias.data_ptr()),
          static_cast<float*>(topk_weights.data_ptr()),
          static_cast<int32_t*>(topk_ids.data_ptr()),
          num_tokens,
          gating_output.stride(0),
          static_cast<float>(router_output_multiplier),
          static_cast<float>(route_scale),
          static_cast<float>(division_eps));
    }
  }

  static void moe_route_align_local32(
      TensorView topk_ids,
      TensorView local_start,
      TensorView local_ids_out,
      TensorView sorted_token_ids,
      TensorView expert_ids,
      TensorView num_tokens_post_pad,
      TensorView active_routes,
      TensorView num_active_out,
      int64_t block_size) {
    using namespace host;
    const int numel = static_cast<int>(topk_ids.numel());
    const int max_padded = static_cast<int>(sorted_token_ids.size(0));
    LaunchKernel(1, 256, topk_ids.device())(
        muse_hopper::moe_route_align_local32_kernel<32>,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        static_cast<const int32_t*>(local_start.data_ptr()),
        static_cast<int32_t*>(local_ids_out.data_ptr()),
        static_cast<int32_t*>(sorted_token_ids.data_ptr()),
        static_cast<int32_t*>(expert_ids.data_ptr()),
        static_cast<int32_t*>(num_tokens_post_pad.data_ptr()),
        static_cast<int32_t*>(active_routes.data_ptr()),
        static_cast<int32_t*>(num_active_out.data_ptr()),
        numel,
        static_cast<int>(block_size),
        max_padded);
  }

  static void silu_and_mul_indexed_4096(
      TensorView cache1, TensorView cache2, TensorView active_routes, TensorView num_active) {
    using namespace host;
    const int max_routes = static_cast<int>(cache1.size(0));
    if (max_routes == 0) return;
    LaunchKernel(max_routes, 256, cache1.device()).enable_pdl(kUsePDL)(
        muse_hopper::silu_and_mul_indexed_kernel<4096, kUsePDL>,
        static_cast<const bf16_t*>(cache1.data_ptr()),
        static_cast<bf16_t*>(cache2.data_ptr()),
        static_cast<const int32_t*>(active_routes.data_ptr()),
        static_cast<const int32_t*>(num_active.data_ptr()));
  }

  static void post_expert_norm_sum_4096(
      TensorView expert_out,
      TensorView topk_weights,
      TensorView norm_weight,
      TensorView local_ids,
      TensorView out,
      double eps) {
    using namespace host;
    const int num_tokens = static_cast<int>(expert_out.size(0));
    if (num_tokens == 0) return;
    LaunchKernel(num_tokens, 512, expert_out.device()).enable_pdl(kUsePDL)(
        muse_hopper::post_expert_norm_weighted_sum_kernel<4096, 8, kUsePDL>,
        static_cast<const bf16_t*>(expert_out.data_ptr()),
        static_cast<const float*>(topk_weights.data_ptr()),
        static_cast<const bf16_t*>(norm_weight.data_ptr()),
        static_cast<const int32_t*>(local_ids.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()),
        num_tokens,
        static_cast<float>(eps));
  }
};

}  // namespace sglang
