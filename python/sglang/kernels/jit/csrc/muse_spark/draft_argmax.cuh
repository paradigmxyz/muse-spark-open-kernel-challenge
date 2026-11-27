#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace sglang {
namespace muse_draft_argmax {
__device__ __forceinline__ float neg_inf_f32() { return __int_as_float(0xff800000); }
__device__ __forceinline__ float pos_inf_f32() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ bool better_cand(float av, int ap, float bv, int bp) {
  if (ap == 0x7fffffff) return false;
  if (bp == 0x7fffffff) return true;
  const bool an = isnan(av), bn = isnan(bv);
  if (an != bn) return bn;
  return (av > bv) || ((av == bv || (an && bn)) && ap < bp);
}
struct DraftSelectGlobalParams {
  const void* __restrict__ src_ptr;
  int64_t* __restrict__ out_ids;
  int tp_size;
  int num_rows;
};
template <typename T>
__device__ __forceinline__ float to_f32_scalar(T v);
template <>
__device__ __forceinline__ float to_f32_scalar<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float to_f32_scalar<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float to_f32_scalar<float>(float v) {
  return v;
}
__device__ __forceinline__ void write_argmax_result(
    void* out_ptr, int row, int num_rows, int tp_size, int rank, int lane,
    float best_val, int best_idx, int64_t offset) {
  best_val = __shfl_sync(0xffffffffu, best_val, 0);
  best_idx = __shfl_sync(0xffffffffu, best_idx, 0);
  float* ar_out = static_cast<float*>(out_ptr);
  for (int idx = lane; idx < tp_size * 2; idx += 32) {
    const int r = idx >> 1, c = idx & 1;
    float out_v = (r == rank) ? ((c == 0) ? best_val : static_cast<float>((static_cast<int32_t>(best_idx + offset)) + 1)) : 0.0f;
    ar_out[(static_cast<int64_t>(r) * num_rows + row) * 2 + c] = out_v;
  }
}
template <typename T, int kThreads, typename Fn>
__device__ __forceinline__ void scan_row_f32(
    const T* row_ptr, int valid_cols, int tid, Fn&& fn) {
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  if constexpr (sizeof(T) == 2) {
    const int vec_cols = aligned16 ? (valid_cols & ~7) : 0;
    for (int c = tid * 8; c < vec_cols; c += kThreads * 8) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + c);
      const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint16_t lo = static_cast<uint16_t>(words[w] & 0xffffu);
        const uint16_t hi = static_cast<uint16_t>(words[w] >> 16);
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
          fn(__bfloat162float(__ushort_as_bfloat16(lo)), c + 2 * w);
          fn(__bfloat162float(__ushort_as_bfloat16(hi)), c + 2 * w + 1);
        } else {
          fn(__half2float(__ushort_as_half(lo)), c + 2 * w);
          fn(__half2float(__ushort_as_half(hi)), c + 2 * w + 1);
        }
      }
    }
    for (int c = vec_cols + tid; c < valid_cols; c += kThreads) {
      fn(to_f32_scalar<T>(row_ptr[c]), c);
    }
  } else {
    const int vec_cols = aligned16 ? (valid_cols & ~3) : 0;
    for (int c = tid * 4; c < vec_cols; c += kThreads * 4) {
      const float4 v4 = *reinterpret_cast<const float4*>(row_ptr + c);
      fn(v4.x, c + 0);
      fn(v4.y, c + 1);
      fn(v4.z, c + 2);
      fn(v4.w, c + 3);
    }
    for (int c = vec_cols + tid; c < valid_cols; c += kThreads) {
      fn(to_f32_scalar<T>(row_ptr[c]), c);
    }
  }
}
__device__ __forceinline__ void block_reduce_argmax_and_write(
    int tid, float best_val, int best_idx, void* out_ptr,
    int row, int num_rows, int tp_size, int rank, int64_t offset) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_val, off);
    const int oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
    if (ov > best_val || (ov == best_val && oi < best_idx)) {
      best_val = ov;
      best_idx = oi;
    }
  }
  __shared__ float s_val[16];
  __shared__ int s_idx[16];
  const int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) {
    s_val[wid] = best_val;
    s_idx[wid] = best_idx;
  }
  __syncthreads();
  if (wid == 0) {
    best_val = (lane < 16) ? s_val[lane] : (-1.0f / 0.0f);
    best_idx = (lane < 16) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_val, off);
      const int oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
      if (ov > best_val || (ov == best_val && oi < best_idx)) {
        best_val = ov;
        best_idx = oi;
      }
    }
    if (best_idx == 0x7fffffff) best_idx = 0;
    write_argmax_result(out_ptr, row, num_rows, tp_size, rank, lane, best_val, best_idx, offset);
  }
}
__global__ void __launch_bounds__(256)
    draft_select_global_argmax_kernel(const __grid_constant__ DraftSelectGlobalParams p) {
  device::PDLWaitPrimary<true>();
  const int r = blockIdx.x * 256 + threadIdx.x;
  if (r >= p.num_rows) { device::PDLTriggerSecondary<true>(); return; }
  float best_val = -1.0f / 0.0f;
  int64_t best_id = 0;
  for (int rank = 0; rank < p.tp_size; ++rank) {
    const int64_t base = (static_cast<int64_t>(rank) * p.num_rows + r) * 2;
    float val;
    int64_t gid;
    const float* reduced = static_cast<const float*>(p.src_ptr);
    val = reduced[base + 0];
    gid = static_cast<int64_t>(__float2int_rn(reduced[base + 1])) - 1;
    if (rank == 0 || val > best_val) {
      best_val = val;
      best_id = gid;
    }
  }
  p.out_ids[r] = best_id;
  device::PDLTriggerSecondary<true>();
}
struct TargetSoftcapArgmaxParams {
  const float* __restrict__ logits;
  void* __restrict__ out_ptr;
  int64_t row_stride;
  int64_t col_offset;
  int num_rows;
  int valid_cols;
  int tp_size;
  int rank;
  float logit_scale;
  float softcap;
  bool has_scale;
  bool has_softcap;
};
__device__ __forceinline__ float div_full_f32(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__global__ void __launch_bounds__(512) target_softcap_row_argmax_pack_kernel(
    const __grid_constant__ TargetSoftcapArgmaxParams p) {
  device::PDLWaitPrimary<true>();
  const int row = blockIdx.x;
  if (row >= p.num_rows) { device::PDLTriggerSecondary<true>(); return; }
  const int tid = threadIdx.x;
  const float* row_ptr = p.logits + static_cast<int64_t>(row) * p.row_stride;
  float best_val = -1.0f / 0.0f;
  int best_idx = 0x7fffffff;
  float prev_best_x = -1.0f / 0.0f;
  float reject_x = -1.0f / 0.0f;
  bool has_reject = false;
  const bool monotone_pos =
      (!p.has_scale || p.logit_scale > 0.0f) && (!p.has_softcap || p.softcap > 0.0f);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  const int vec_cols = (p.valid_cols > 0 && aligned16) ? (p.valid_cols & ~3) : 0;
  auto eval_val = [&](float x) -> float {
    if (p.has_scale) x *= p.logit_scale;
    if (p.has_softcap) x = tanhf(div_full_f32(x, p.softcap)) * p.softcap;
    return x;
  };
  auto consider_x = [&](float x, int idx) {
    if (monotone_pos && has_reject && x <= reject_x) return;
    const float v = eval_val(x);
    if (v > best_val) {
      if (best_idx != 0x7fffffff) {
        reject_x = prev_best_x;
        has_reject = true;
      }
      best_val = v;
      best_idx = idx;
      prev_best_x = x;
    } else if (v == best_val) {
      if (idx < best_idx) best_idx = idx;
      if (x < prev_best_x) prev_best_x = x;
    } else if (v < best_val) {
      if (!has_reject || x > reject_x) {
        reject_x = x;
        has_reject = true;
      }
    }
  };
  for (int c = tid * 4; c < vec_cols; c += 512 * 4) {
    const float4 v4 = *reinterpret_cast<const float4*>(row_ptr + c);
    consider_x(v4.x, c + 0);
    consider_x(v4.y, c + 1);
    consider_x(v4.z, c + 2);
    consider_x(v4.w, c + 3);
  }
  for (int c = vec_cols + tid; c < p.valid_cols; c += 512) {
    consider_x(row_ptr[c], c);
  }
  if (best_idx == 0x7fffffff) best_idx = 0;
  block_reduce_argmax_and_write(
      tid, best_val, best_idx, p.out_ptr, row, p.num_rows, p.tp_size, p.rank, p.col_offset);
  device::PDLTriggerSecondary<true>();
}
struct LogitsTopk16PackArParams {
  const void* __restrict__ logits;
  float* __restrict__ dst_ptr;  // [tp_size, num_rows, row_width] (ar_mode) or [num_rows, row_width]
  int64_t row_stride;
  int num_rows;
  int valid_cols;
  int k;
  int32_t start_idx;
  int tp_size;
  int rank;
  int row_width;
  bool has_lse;
  bool ar_mode;
};
template <typename T>
__global__ void __launch_bounds__(128)
    logits_topk16_pack_ar_kernel(const __grid_constant__ LogitsTopk16PackArParams p) {
  device::PDLWaitPrimary<true>();
  const int row = static_cast<int>(blockIdx.x);
  if (row >= p.num_rows) { device::PDLTriggerSecondary<true>(); return; }
  const int tid = static_cast<int>(threadIdx.x);
  const int k = p.k;
  __shared__ float s_val[16][129];
  __shared__ int s_idx[16][129];
  __shared__ float s_red_v[4];
  __shared__ int s_red_i[4];
  __shared__ int s_red_t[4];
  __shared__ float s_lse_m[4];
  __shared__ float s_lse_s[4];
  for (int s = 0; s < k; ++s) {
    s_val[s][tid] = -1.0f / 0.0f;
    s_idx[s][tid] = 0x7fffffff;
  }
  float kth_v = -1.0f / 0.0f;
  int kth_i = 0x7fffffff;
  int kth_s = 0;
  float lse_max = -1.0f / 0.0f;
  float lse_sum = 0.0f;
  const T* row_ptr = static_cast<const T*>(p.logits) + static_cast<int64_t>(row) * p.row_stride;
  auto push_elem = [&](float v, int col) {
    if (p.has_lse) {
      if (v == lse_max && isinf(v)) {
        if (v > 0.0f) lse_sum = pos_inf_f32();
      } else if (v > lse_max) {
        lse_sum = lse_sum * expf(lse_max - v) + 1.0f;
        lse_max = v;
      } else {
        lse_sum += expf(v - lse_max);
      }
    }
    if (v > kth_v || (v == kth_v && col < kth_i)) {
      s_val[kth_s][tid] = v;
      s_idx[kth_s][tid] = col;
      float worst_v = s_val[0][tid];
      int worst_i = s_idx[0][tid];
      int worst_s = 0;
      for (int s = 1; s < k; ++s) {
        const float sv = s_val[s][tid];
        const int si = s_idx[s][tid];
        if (sv < worst_v || (sv == worst_v && si > worst_i)) {
          worst_v = sv;
          worst_i = si;
          worst_s = s;
        }
      }
      kth_v = worst_v;
      kth_i = worst_i;
      kth_s = worst_s;
    }
  };
  scan_row_f32<T, 128>(row_ptr, p.valid_cols, tid, push_elem);
  if (p.ar_mode) {
    const int total_slots = p.tp_size * p.row_width;
    for (int idx = tid; idx < total_slots; idx += 128) {
      const int r = idx / p.row_width;
      if (r != p.rank) {
        const int col = idx - r * p.row_width;
        p.dst_ptr[(static_cast<int64_t>(r) * p.num_rows + row) * p.row_width + col] = 0.0f;
      }
    }
  }
  float* my_dst = p.ar_mode
                      ? (p.dst_ptr + (static_cast<int64_t>(p.rank) * p.num_rows + row) * p.row_width)
                      : (p.dst_ptr + static_cast<int64_t>(row) * p.row_width);
  auto load_thread_best = [&](float& bv, int& bi, int& bs) {
    bv = -1.0f / 0.0f;
    bi = 0x7fffffff;
    bs = 0;
    for (int s = 0; s < k; ++s) {
      const int si = s_idx[s][tid];
      if (si < 0x7fffffff) {
        const float sv = s_val[s][tid];
        if (sv > bv || (sv == bv && si < bi)) {
          bv = sv;
          bi = si;
          bs = s;
        }
      }
    }
  };
  float cur_v;
  int cur_i, cur_s;
  load_thread_best(cur_v, cur_i, cur_s);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  for (int step = 0; step < k; ++step) {
    float wv = cur_v;
    int wi = cur_i;
    int wt = tid;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, mask);
      const int oi = __shfl_xor_sync(0xffffffffu, wi, mask);
      const int ot = __shfl_xor_sync(0xffffffffu, wt, mask);
      if (better_cand(ov, oi, wv, wi)) {
        wv = ov;
        wi = oi;
        wt = ot;
      }
    }
    if (lane == 0) {
      s_red_v[warp_id] = wv;
      s_red_i[warp_id] = wi;
      s_red_t[warp_id] = wt;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = s_red_v[0];
      int gi = s_red_i[0];
      int gt = s_red_t[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        const float ov = s_red_v[w];
        const int oi = s_red_i[w];
        if (better_cand(ov, oi, gv, gi)) {
          gv = ov;
          gi = oi;
          gt = s_red_t[w];
        }
      }
      if (gi == 0x7fffffff) {
        gi = 0;
        gt = -1;
      }
      s_red_t[0] = gt;
      const int32_t gid = static_cast<int32_t>(gi) + p.start_idx;
      my_dst[step] = gv;
      my_dst[k + step] = (p.ar_mode || p.tp_size < 0) ? static_cast<float>(gid + 1) : __int_as_float(gid);
    }
    __syncthreads();
    if (tid == s_red_t[0]) {
      s_idx[cur_s][tid] = 0x7fffffff;
      load_thread_best(cur_v, cur_i, cur_s);
    }
    __syncthreads();
  }
  if (p.has_lse) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, lse_max, mask);
      const float os = __shfl_xor_sync(0xffffffffu, lse_sum, mask);
      if (isinf(lse_max) && lse_max > 0.0f) {
        lse_sum = pos_inf_f32();
      } else if (isinf(om) && om > 0.0f) {
        lse_max = om;
        lse_sum = pos_inf_f32();
      } else if (om > lse_max) {
        lse_sum = lse_sum * expf(lse_max - om) + os;
        lse_max = om;
      } else if (!(isinf(om) && om < 0.0f)) {
        lse_sum += os * expf(om - lse_max);
      }
    }
    if (lane == 0) {
      s_lse_m[warp_id] = lse_max;
      s_lse_s[warp_id] = lse_sum;
    }
    __syncthreads();
    if (tid == 0) {
      float gm = s_lse_m[0];
      for (int w = 1; w < 4; ++w) {
        if (s_lse_m[w] > gm) gm = s_lse_m[w];
      }
      if (isinf(gm) && gm > 0.0f) {
        my_dst[2 * k] = gm;
      } else {
        float gs = 0.0f;
        for (int w = 0; w < 4; ++w) {
          if (!(isinf(s_lse_m[w]) && s_lse_m[w] < 0.0f)) {
            gs += s_lse_s[w] * expf(s_lse_m[w] - gm);
          }
        }
        my_dst[2 * k] = (gs > 0.0f) ? (gm + logf(gs)) : neg_inf_f32();
      }
    }
  }
  device::PDLTriggerSecondary<true>();
}
struct CandidateTopkSelectParams {
  const float* __restrict__ recv_ptr;  // [tp_size, num_rows, row_width]
  float* __restrict__ out_vals;        // [num_rows, k]
  int64_t* __restrict__ out_ids;       // [num_rows, k]
  float* __restrict__ out_lse;         // [num_rows] or nullptr
  int tp_size;
  int num_rows;
  int k;
  int row_width;
  float logit_scale;
  float softcap;
  bool has_lse;
  bool id_plus_one;
  bool has_scale;
  bool has_softcap;
};
__global__ void __launch_bounds__(128) candidate_topk_select_global_kernel(
    const __grid_constant__ CandidateTopkSelectParams p) {
  device::PDLWaitPrimary<true>();
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (row >= p.num_rows) { device::PDLTriggerSecondary<true>(); return; }
  const int total_cand = p.tp_size * p.k;  // <= 128 (up to 4 items/lane)
  float c_val[4];
  int32_t c_id[4];
  int c_pos[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = lane + i * 32;
    if (idx < total_cand) {
      const int r = idx / p.k;
      const int j = idx - r * p.k;
      const float* base =
          p.recv_ptr + (static_cast<int64_t>(r) * p.num_rows + row) * p.row_width;
      c_val[i] = base[j];
      c_id[i] = p.id_plus_one ? (static_cast<int32_t>(__float2int_rn(base[p.k + j])) - 1)
                              : __float_as_int(base[p.k + j]);
      c_pos[i] = idx;
    } else {
      c_val[i] = -1.0f / 0.0f;
      c_id[i] = 0;
      c_pos[i] = 0x7fffffff;
    }
  }
  for (int step = 0; step < p.k; ++step) {
    float best_v = -1.0f / 0.0f;
    int best_p = 0x7fffffff;
    int32_t best_id = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (better_cand(c_val[i], c_pos[i], best_v, best_p)) {
        best_v = c_val[i];
        best_p = c_pos[i];
        best_id = c_id[i];
      }
    }
    float w_v = best_v;
    int w_p = best_p;
    int32_t w_id = best_id;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w_v, mask);
      const int op = __shfl_xor_sync(0xffffffffu, w_p, mask);
      const int32_t oid = __shfl_xor_sync(0xffffffffu, w_id, mask);
      if (better_cand(ov, op, w_v, w_p)) {
        w_v = ov;
        w_p = op;
        w_id = oid;
      }
    }
    w_p = __shfl_sync(0xffffffffu, w_p, 0);
    if (lane == 0) {
      float out_v = (w_v == 0.0f) ? 0.0f : w_v;
      if (p.has_scale) out_v *= p.logit_scale;
      if (p.has_softcap) out_v = tanhf(div_full_f32(out_v, p.softcap)) * p.softcap;
      p.out_vals[static_cast<int64_t>(row) * p.k + step] = out_v;
      p.out_ids[static_cast<int64_t>(row) * p.k + step] = static_cast<int64_t>(w_id);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (c_pos[i] == w_p) {
        c_pos[i] = 0x7fffffff;
        c_val[i] = neg_inf_f32();
      }
    }
  }
  if (p.has_lse && lane == 0) {
    float max_l = -1.0f / 0.0f;
    for (int r = 0; r < p.tp_size; ++r) {
      const float lv =
          p.recv_ptr[(static_cast<int64_t>(r) * p.num_rows + row) * p.row_width + 2 * p.k];
      if (lv > max_l) max_l = lv;
    }
    if (isinf(max_l) && max_l > 0.0f) {
      p.out_lse[row] = max_l;
    } else if (max_l > -1.0e38f) {
      float sum_e = 0.0f;
      for (int r = 0; r < p.tp_size; ++r) {
        const float lv =
            p.recv_ptr[(static_cast<int64_t>(r) * p.num_rows + row) * p.row_width + 2 * p.k];
        sum_e += expf(lv - max_l);
      }
      p.out_lse[row] = max_l + logf(sum_e);
    } else {
      p.out_lse[row] = neg_inf_f32();
    }
  }
  device::PDLTriggerSecondary<true>();
}
}  // namespace muse_draft_argmax
struct MuseSparkDraftArgmax {
  static void pack_target_softcap_ar(
      tvm::ffi::TensorView logits,
      tvm::ffi::TensorView ar_out,
      int valid_cols,
      int64_t col_offset,
      int tp_size,
      int rank,
      double logit_scale,
      double softcap,
      bool has_scale,
      bool has_softcap) {
    using namespace host;
    const int num_rows = static_cast<int>(logits.size(0));
    if (num_rows <= 0) return;
    muse_draft_argmax::TargetSoftcapArgmaxParams p{
        static_cast<const float*>(logits.data_ptr()),
        ar_out.data_ptr(),
        logits.stride(0),
        col_offset,
        num_rows,
        valid_cols,
        tp_size,
        rank,
        static_cast<float>(logit_scale),
        static_cast<float>(softcap),
        has_scale,
        has_softcap,
    };
    cudaStream_t stream = LaunchKernel::resolve_device(logits.device());
    LaunchKernel(dim3(num_rows), dim3(512), stream).enable_pdl(true)(
        muse_draft_argmax::target_softcap_row_argmax_pack_kernel, p);
  }
  static void select_global_ar(tvm::ffi::TensorView r, tvm::ffi::TensorView o, int tp, int nr) {
    using namespace host;
    if (nr <= 0) return;
    muse_draft_argmax::DraftSelectGlobalParams p{
        r.data_ptr(), static_cast<int64_t*>(o.data_ptr()), tp, nr};
    LaunchKernel(dim3((nr + 255) / 256), dim3(256), LaunchKernel::resolve_device(r.device())).enable_pdl(true)(
        muse_draft_argmax::draft_select_global_argmax_kernel, p);
  }
  static void select_topk_global_fused(
      tvm::ffi::TensorView recv,
      tvm::ffi::TensorView out_vals,
      tvm::ffi::TensorView out_ids,
      tvm::ffi::Optional<tvm::ffi::TensorView> out_lse,
      int k,
      bool id_plus_one,
      double logit_scale,
      double softcap,
      bool has_scale,
      bool has_softcap) {
    using namespace host;
    const int tp_size = static_cast<int>(recv.size(0));
    const int num_rows = static_cast<int>(recv.size(1));
    const int row_width = static_cast<int>(recv.size(2));
    if (num_rows <= 0 || k <= 0) return;
    RuntimeCheck(k <= 16 && tp_size * k <= 128, "candidate_topk requires k<=16 and tp_size*k<=128");
    const bool has_lse = out_lse.has_value();
    muse_draft_argmax::CandidateTopkSelectParams p{
        .recv_ptr = static_cast<const float*>(recv.data_ptr()),
        .out_vals = static_cast<float*>(out_vals.data_ptr()),
        .out_ids = static_cast<int64_t*>(out_ids.data_ptr()),
        .out_lse = has_lse ? static_cast<float*>(out_lse.value().data_ptr()) : nullptr,
        .tp_size = tp_size,
        .num_rows = num_rows,
        .k = k,
        .row_width = row_width,
        .logit_scale = static_cast<float>(logit_scale),
        .softcap = static_cast<float>(softcap),
        .has_lse = has_lse,
        .id_plus_one = id_plus_one,
        .has_scale = has_scale,
        .has_softcap = has_softcap,
    };
    cudaStream_t stream = LaunchKernel::resolve_device(recv.device());
    LaunchKernel(dim3((num_rows + 3) / 4), dim3(128), stream).enable_pdl(true)(
        muse_draft_argmax::candidate_topk_select_global_kernel, p);
  }
  static void logits_topk16_pack_ar(
      tvm::ffi::TensorView logits,
      tvm::ffi::TensorView out_buf,
      int valid_cols,
      int k,
      int64_t start_idx,
      int tp_size,
      int rank,
      bool has_lse,
      bool ar_mode) {
    using namespace host;
    const int num_rows = static_cast<int>(logits.size(0));
    if (num_rows <= 0 || k <= 0) return;
    RuntimeCheck(k <= 16, "logits_topk16_pack_ar requires k <= 16");
    const int row_width = static_cast<int>(out_buf.size(out_buf.ndim() - 1));
    muse_draft_argmax::LogitsTopk16PackArParams lp{
        .logits = logits.data_ptr(),
        .dst_ptr = static_cast<float*>(out_buf.data_ptr()),
        .row_stride = logits.stride(0),
        .num_rows = num_rows,
        .valid_cols = valid_cols,
        .k = k,
        .start_idx = static_cast<int32_t>(start_idx),
        .tp_size = tp_size,
        .rank = rank,
        .row_width = row_width,
        .has_lse = has_lse,
        .ar_mode = ar_mode,
    };
    cudaStream_t stream = LaunchKernel::resolve_device(logits.device());
    const DLDataType dt = logits.dtype();
    if (dt.code == kDLBfloat && dt.bits == 16) {
      LaunchKernel(dim3(num_rows), dim3(128), stream).enable_pdl(true)(
          muse_draft_argmax::logits_topk16_pack_ar_kernel<__nv_bfloat16>, lp);
    } else if (dt.code == kDLFloat && dt.bits == 16) {
      LaunchKernel(dim3(num_rows), dim3(128), stream).enable_pdl(true)(
          muse_draft_argmax::logits_topk16_pack_ar_kernel<__half>, lp);
    } else if (dt.code == kDLFloat && dt.bits == 32) {
      LaunchKernel(dim3(num_rows), dim3(128), stream).enable_pdl(true)(
          muse_draft_argmax::logits_topk16_pack_ar_kernel<float>, lp);
    } else {
      RuntimeCheck(false, "Unsupported dtype in MuseSparkDraftArgmax::logits_topk16_pack_ar");
    }
  }
};
}  // namespace sglang
