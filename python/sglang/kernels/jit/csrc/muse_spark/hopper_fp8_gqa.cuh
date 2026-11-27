#pragma once

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/warp.cuh>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace muse_hopper_gqa {

using namespace device;

inline constexpr float kLog2e = 1.4426950408889634f;
inline constexpr float kNegInf = -1e30f;

SGL_DEVICE float fast_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE uint32_t smem_u32addr(const void* smem_ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

SGL_DEVICE void cp_async_cg_16B_pred(uint32_t smem_dst, const void* gmem_src, bool pred) {
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_dst), "l"(gmem_src), "r"(src_bytes));
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kRemain>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kRemain));
}

SGL_DEVICE void ldmatrix_m8n8x4_trans_b16(uint32_t (&r)[4], uint32_t smem_src) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_src));
}

SGL_DEVICE void mma_m16n8k32_e4m3_f32(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

SGL_DEVICE uint64_t make_smem_desc_swizzle64(const void* ptr) {
  const uint32_t addr = smem_u32addr(ptr);
  uint64_t desc = 0;
  desc |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
  desc |= (static_cast<uint64_t>(1) << 16);
  desc |= (static_cast<uint64_t>(32) << 32);
  desc |= (static_cast<uint64_t>(2) << 62);
  return desc;
}

SGL_DEVICE void wgmma_rs_m64n64k64_e4m3_issue(
    float (&d)[32],
    const uint32_t (&a0)[4],
    uint64_t desc_b0,
    const uint32_t (&a1)[4],
    uint64_t desc_b1) {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%37,%38,%39,%40}, %41, p, 1, 1;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "l"(desc_b0),
        "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]), "l"(desc_b1));
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

SGL_DEVICE void wgmma_wait_0() {
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

struct __align__(1024) VerifyGqaSmem4 {
  uint4 k[4][2][64][4];
  uint4 v[4][2][64][4];
  uint4 vt[2][64][4];
};

SGL_DEVICE void warpgroup_barrier(int wg_id) {
  if (wg_id == 0) {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
  }
}

SGL_DEVICE uint32_t cvt_f32x4_to_e4m3x4_u32(float p0, float p1, float p2, float p3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(p0), "f"(p1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(p2), "f"(p3));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

struct Fp8GqaParams {
  const uint8_t* __restrict__ q_fp8;
  const uint8_t* __restrict__ k_cache;
  const uint8_t* __restrict__ v_cache;
  const int32_t* __restrict__ page_table;
  const int32_t* __restrict__ cache_seqlens;
  const float* __restrict__ k_scale_ptr;
  const float* __restrict__ v_scale_ptr;
  const bf16_t* __restrict__ gate;
  float* __restrict__ partial_o;
  float* __restrict__ partial_lse;
  bf16_t* __restrict__ out;
  int64_t pt_stride;
  int64_t gate_stride;
  int batch;
  int q_len;
  int page_size;
  int window;
  int num_splits;
  float softmax_scale;
  float norm_eps;
};

template <bool kIsDecode1, bool kPageSize1, bool kUsePDL>
__global__ void __launch_bounds__(kIsDecode1 ? 128 : 256, 2)
    fp8_gqa_splitk_kernel(const __grid_constant__ Fp8GqaParams p) {
  constexpr int kBlockN = 64;
  constexpr int kThreads = kIsDecode1 ? 128 : 256;
  const int split_id = blockIdx.x;
  const int req_id = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int total_kv = __ldg(p.cache_seqlens + req_id);
  const int L = kIsDecode1 ? 1 : p.q_len;
  const int kv_start_req = (p.window > 0) ? max(0, (total_kv - L) - (p.window - 1)) : 0;
  const int n_kv_req = max(0, total_kv - kv_start_req);
  const int total_blocks = (n_kv_req + kBlockN - 1) / kBlockN;
  const int blks_per_split = (total_blocks + p.num_splits - 1) / p.num_splits;
  const int blk_start = split_id * blks_per_split;
  const int blk_end = min(total_blocks, blk_start + blks_per_split);

  const int64_t T_total = static_cast<int64_t>(p.batch) * L;
  float* split_lse_base = p.partial_lse + static_cast<int64_t>(split_id) * T_total * 16;
  float* split_o_base = p.partial_o + static_cast<int64_t>(split_id) * T_total * (16 * 64);

  PDLWaitPrimary<kUsePDL>();

  if (blk_start >= blk_end) {
    for (int idx = tid; idx < L * 16; idx += kThreads) {
      const int qi = idx >> 4;
      const int qh = idx & 15;
      split_lse_base[(static_cast<int64_t>(req_id) * L + qi) * 16 + qh] = kNegInf;
    }
    return;
  }

  const int split_kv_end = min(total_kv, kv_start_req + blk_end * kBlockN);
  const float eff_scale_log2e =
      p.softmax_scale * ((p.k_scale_ptr != nullptr) ? __ldg(p.k_scale_ptr) : 1.0f) * kLog2e;
  const int32_t* req_pt = p.page_table + static_cast<int64_t>(req_id) * p.pt_stride;
  const int n_tiles = blk_end - blk_start;

  if constexpr (kIsDecode1) {
    __shared__ __align__(128) uint4 smem_k[2][kBlockN][8];
    __shared__ __align__(128) uint4 smem_v[2][kBlockN][8];

    auto issue_kv_decode = [&](int stage, int kv_tile_base) {
      const int r_in_wave = tid >> 3;
      const int u4_col = tid & 7;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int r_tile = w * 16 + r_in_wave;
        const int kv_pos = kv_tile_base + r_tile;
        const bool valid = (kv_pos < split_kv_end);
        int64_t slot = 0;
        if (valid) {
          if constexpr (kPageSize1) {
            slot = static_cast<int64_t>(__ldg(req_pt + kv_pos));
          } else {
            const int pg = kv_pos / p.page_size;
            const int off = kv_pos - pg * p.page_size;
            slot = static_cast<int64_t>(__ldg(req_pt + pg)) * p.page_size + off;
          }
        }
        const int u4_phys = u4_col ^ (r_tile & 7);
        const int64_t byte_off = slot * 128 + u4_col * 16;
        cp_async_cg_16B_pred(smem_u32addr(&smem_k[stage][r_tile][u4_phys]), p.k_cache + byte_off, valid);
        cp_async_cg_16B_pred(smem_u32addr(&smem_v[stage][r_tile][u4_phys]), p.v_cache + byte_off, valid);
      }
      cp_async_commit();
    };

    const int hkv = warp_id & 1;
    const int kv_half = warp_id >> 1;
    const int ldm_r32 = lane;
    const int ldm_r_mod8 = lane & 7;

    const uint8_t* q_ptr = p.q_fp8 + (static_cast<int64_t>(req_id) * 16 + hkv * 8 + g) * 64;
    uint32_t qa[2][4];
    qa[0][0] = *reinterpret_cast<const uint32_t*>(q_ptr + t * 4);
    qa[0][1] = 0u;
    qa[0][2] = *reinterpret_cast<const uint32_t*>(q_ptr + 16 + t * 4);
    qa[0][3] = 0u;
    qa[1][0] = *reinterpret_cast<const uint32_t*>(q_ptr + 32 + t * 4);
    qa[1][1] = 0u;
    qa[1][2] = *reinterpret_cast<const uint32_t*>(q_ptr + 48 + t * 4);
    qa[1][3] = 0u;

    float row_max = kNegInf;
    float row_sum = 0.0f;
    float acc_e[4][2], acc_o[4][2];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      acc_e[u][0] = 0.f; acc_e[u][1] = 0.f;
      acc_o[u][0] = 0.f; acc_o[u][1] = 0.f;
    }

    issue_kv_decode(0, kv_start_req + blk_start * kBlockN);
    if (n_tiles > 1) issue_kv_decode(1, kv_start_req + (blk_start + 1) * kBlockN);

    for (int ti = 0; ti < n_tiles; ++ti) {
      const int cur_stage = ti & 1;
      if (ti + 1 < n_tiles) cp_async_wait<1>();
      else cp_async_wait<0>();
      __syncthreads();

      const int tile_kv_pos = kv_start_req + (blk_start + ti) * kBlockN;
      const int r_base = kv_half * 32;
      const int step_kp = tile_kv_pos + r_base;
      const int u4_b = hkv * 4;

      if (step_kp < split_kv_end) {
        float sc[4][4];
#pragma unroll
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
          sc[s_idx][0] = 0.f; sc[s_idx][1] = 0.f; sc[s_idx][2] = 0.f; sc[s_idx][3] = 0.f;
          const int tok = r_base + s_idx * 8 + g;
          const uint32_t b00 = reinterpret_cast<const uint32_t*>(&smem_k[cur_stage][tok][(u4_b + 0) ^ g])[t];
          const uint32_t b01 = reinterpret_cast<const uint32_t*>(&smem_k[cur_stage][tok][(u4_b + 1) ^ g])[t];
          const uint32_t b10 = reinterpret_cast<const uint32_t*>(&smem_k[cur_stage][tok][(u4_b + 2) ^ g])[t];
          const uint32_t b11 = reinterpret_cast<const uint32_t*>(&smem_k[cur_stage][tok][(u4_b + 3) ^ g])[t];
          mma_m16n8k32_e4m3_f32(sc[s_idx], qa[0], b00, b01);
          mma_m16n8k32_e4m3_f32(sc[s_idx], qa[1], b10, b11);
        }

        float v[8];
        const bool full32_valid = (step_kp + 32 <= split_kv_end);
#pragma unroll
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
          v[s_idx * 2 + 0] = sc[s_idx][0] * eff_scale_log2e;
          v[s_idx * 2 + 1] = sc[s_idx][1] * eff_scale_log2e;
          if (!full32_valid) {
            if (step_kp + s_idx * 8 + 2 * t + 0 >= split_kv_end) v[s_idx * 2 + 0] = kNegInf;
            if (step_kp + s_idx * 8 + 2 * t + 1 >= split_kv_end) v[s_idx * 2 + 1] = kNegInf;
          }
        }

        float t_max = fmaxf(
            fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
            fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
        t_max = fmaxf(t_max, __shfl_xor_sync(0xffffffffu, t_max, 1));
        t_max = fmaxf(t_max, __shfl_xor_sync(0xffffffffu, t_max, 2));

        if (t_max > -1e20f) {
          const float new_max = fmaxf(row_max, t_max);
          const float rescale = (row_max > -1e20f) ? exp2f(row_max - new_max) : 0.0f;
          row_sum *= rescale;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            acc_e[u][0] *= rescale; acc_e[u][1] *= rescale;
            acc_o[u][0] *= rescale; acc_o[u][1] *= rescale;
          }
          const float shift = new_max - 8.0f;
          float pr[8];
          float p_sum = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            pr[i] = (v[i] > -1e20f) ? exp2f(v[i] - shift) : 0.0f;
            p_sum += pr[i];
          }
          p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 1);
          p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 2);
          row_sum += p_sum;
          row_max = new_max;

          uint32_t pa[4] = {
              cvt_f32x4_to_e4m3x4_u32(pr[0], pr[1], pr[2], pr[3]),
              0u,
              cvt_f32x4_to_e4m3x4_u32(pr[4], pr[5], pr[6], pr[7]),
              0u};

#pragma unroll
          for (int u = 0; u < 4; ++u) {
            uint32_t m[4];
            const uint32_t addr = smem_u32addr(&smem_v[cur_stage][r_base + ldm_r32][(u4_b + u) ^ ldm_r_mod8]);
            ldmatrix_m8n8x4_trans_b16(m, addr);
            const uint32_t vbe0 = __byte_perm(m[0], m[1], 0x6420u);
            const uint32_t vbe1 = __byte_perm(m[2], m[3], 0x6420u);
            const uint32_t vbo0 = __byte_perm(m[0], m[1], 0x7531u);
            const uint32_t vbo1 = __byte_perm(m[2], m[3], 0x7531u);
            float ce[4] = {acc_e[u][0], acc_e[u][1], 0.f, 0.f};
            float co[4] = {acc_o[u][0], acc_o[u][1], 0.f, 0.f};
            mma_m16n8k32_e4m3_f32(ce, pa, vbe0, vbe1);
            mma_m16n8k32_e4m3_f32(co, pa, vbo0, vbo1);
            acc_e[u][0] = ce[0]; acc_e[u][1] = ce[1];
            acc_o[u][0] = co[0]; acc_o[u][1] = co[1];
          }
        }
      }
      __syncthreads();
      if (ti + 2 < n_tiles) issue_kv_decode(cur_stage, kv_start_req + (blk_start + ti + 2) * kBlockN);
    }

    float* merge_smem = reinterpret_cast<float*>(&smem_k[0][0][0]);
    if (kv_half == 1) {
      float* dst = merge_smem + hkv * (32 * 18) + lane * 18;
      dst[0] = row_max;
      dst[1] = row_sum;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        dst[2 + u * 4 + 0] = acc_e[u][0];
        dst[2 + u * 4 + 1] = acc_o[u][0];
        dst[2 + u * 4 + 2] = acc_e[u][1];
        dst[2 + u * 4 + 3] = acc_o[u][1];
      }
    }
    __syncthreads();

    PDLTriggerSecondary<kUsePDL>();

    if (kv_half == 0) {
      const float* src = merge_smem + hkv * (32 * 18) + lane * 18;
      const float o_max = src[0];
      const float o_sum = src[1];
      float out_v[4][4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        out_v[u][0] = acc_e[u][0];
        out_v[u][1] = acc_o[u][0];
        out_v[u][2] = acc_e[u][1];
        out_v[u][3] = acc_o[u][1];
      }
      if (o_sum > 0.0f) {
        if (row_sum == 0.0f) {
          row_max = o_max;
          row_sum = o_sum;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int j = 0; j < 4; ++j) out_v[u][j] = src[2 + u * 4 + j];
          }
        } else {
          const float m_new = fmaxf(row_max, o_max);
          const float s0 = exp2f(row_max - m_new);
          const float s1 = exp2f(o_max - m_new);
          row_sum = row_sum * s0 + o_sum * s1;
          row_max = m_new;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int j = 0; j < 4; ++j) out_v[u][j] = out_v[u][j] * s0 + src[2 + u * 4 + j] * s1;
          }
        }
      }

      const int qh = hkv * 8 + g;
      if (row_sum > 0.0f) {
        const float inv_sum = 1.0f / row_sum;
        if (t == 0) {
          split_lse_base[static_cast<int64_t>(req_id) * 16 + qh] = (row_max - 8.0f) + log2f(row_sum);
        }
        float* o_dst = split_o_base + (static_cast<int64_t>(req_id) * 16 + qh) * 64;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          *reinterpret_cast<float4*>(o_dst + u * 16 + 4 * t) = make_float4(
              out_v[u][0] * inv_sum, out_v[u][1] * inv_sum, out_v[u][2] * inv_sum, out_v[u][3] * inv_sum);
        }
      } else if (t == 0) {
        split_lse_base[static_cast<int64_t>(req_id) * 16 + qh] = kNegInf;
      }
    }
  } else {
    // 2-Stage 32 KB Static Smem + Overlapped V-Load + Zero-F2FP E4M3 + SM90 WGMMA Verify!
    __shared__ __align__(1024) uint4 smem_k[2][2][kBlockN][4];
    __shared__ __align__(1024) uint4 smem_v[2][2][kBlockN][4];

    auto issue_kv_verify = [&](int stage, int kv_tile_base) {
      const int r_in_wave = tid >> 3;
      const int u4_col = tid & 7;
      const int hkv_ld = u4_col >> 2;
      const int c_ld = u4_col & 3;
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        const int r_tile = w * 32 + r_in_wave;
        const int kv_pos = kv_tile_base + r_tile;
        const bool valid = (kv_pos < split_kv_end);
        int64_t slot = 0;
        if (valid) {
          if constexpr (kPageSize1) {
            slot = static_cast<int64_t>(__ldg(req_pt + kv_pos));
          } else {
            const int pg = kv_pos / p.page_size;
            const int off = kv_pos - pg * p.page_size;
            slot = static_cast<int64_t>(__ldg(req_pt + pg)) * p.page_size + off;
          }
        }
        const int c_phys = c_ld ^ ((r_tile >> 1) & 3);
        const int64_t byte_off = slot * 128 + u4_col * 16;
        cp_async_cg_16B_pred(smem_u32addr(&smem_k[stage][hkv_ld][r_tile][c_phys]), p.k_cache + byte_off, valid);
        cp_async_cg_16B_pred(smem_u32addr(&smem_v[stage][hkv_ld][r_tile][c_phys]), p.v_cache + byte_off, valid);
      }
      cp_async_commit();
    };

    const int hkv = tid >> 7;
    const int w_in_wg = warp_id & 3;
    const int d_e = 16 * w_in_wg + 2 * g;
    const int d_o = d_e + 1;
    const int swz_vt = (d_e >> 1) & 3;

    uint32_t qa0[4], qa1[4];
    int row_qi[2];
    int row_qkv[2];
    int row_min_kv[2];
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int qi = w_in_wg * 2 + hr;
      row_qi[hr] = qi;
      if (qi < L) {
        const int qkv = (total_kv - L) + qi;
        row_qkv[hr] = qkv;
        row_min_kv[hr] = (p.window > 0) ? max(0, qkv - (p.window - 1)) : 0;
        const uint8_t* qp =
            p.q_fp8 + ((static_cast<int64_t>(req_id) * L + qi) * 16 + hkv * 8 + g) * 64;
        qa0[hr] = *reinterpret_cast<const uint32_t*>(qp + t * 4);
        qa0[hr + 2] = *reinterpret_cast<const uint32_t*>(qp + 16 + t * 4);
        qa1[hr] = *reinterpret_cast<const uint32_t*>(qp + 32 + t * 4);
        qa1[hr + 2] = *reinterpret_cast<const uint32_t*>(qp + 48 + t * 4);
      } else {
        row_qkv[hr] = -1;
        row_min_kv[hr] = 0x7fffffff;
        qa0[hr] = 0u; qa0[hr + 2] = 0u;
        qa1[hr] = 0u; qa1[hr + 2] = 0u;
      }
    }

    float row_max[2] = {kNegInf, kNegInf};
    float row_sum[2] = {0.f, 0.f};
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    issue_kv_verify(0, kv_start_req + blk_start * kBlockN);
    if (n_tiles > 1) issue_kv_verify(1, kv_start_req + (blk_start + 1) * kBlockN);

    const int unmasked_lo = (p.window > 0) ? max(0, (total_kv - 1) - (p.window - 1)) : 0;
    const int unmasked_hi = total_kv - L;
    const bool full_q8 = (L == 8);

#pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
      const int cur_stage = ti & 1;
      if (ti + 1 < n_tiles) cp_async_wait<1>();
      else cp_async_wait<0>();
      __syncthreads();

      const int tile_kv_pos = kv_start_req + (blk_start + ti) * kBlockN;
      const bool fast_unmasked =
          full_q8 && (tile_kv_pos >= unmasked_lo) && (tile_kv_pos + 63 <= unmasked_hi) && (tile_kv_pos + 64 <= split_kv_end);

      // Launch Q @ K^T WGMMA asynchronously and overlap V ldmatrix + permute behind it!
      float s[32] = {0.f};
      const uint64_t desc_k0 = make_smem_desc_swizzle64(&smem_k[cur_stage][hkv][0][0]);
      const uint64_t desc_k1 = make_smem_desc_swizzle64(&smem_k[cur_stage][hkv][0][2]);
      wgmma_rs_m64n64k64_e4m3_issue(s, qa0, desc_k0, qa1, desc_k1);

      uint32_t vbe0[2], vbe1[2], vbo0[2], vbo1[2];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int r_v = half * 32 + lane;
        uint32_t m[4];
        ldmatrix_m8n8x4_trans_b16(m, smem_u32addr(&smem_v[cur_stage][hkv][r_v][w_in_wg ^ ((r_v >> 1) & 3)]));
        vbe0[half] = __byte_perm(m[0], m[1], 0x6420u);
        vbe1[half] = __byte_perm(m[2], m[3], 0x6420u);
        vbo0[half] = __byte_perm(m[0], m[1], 0x7531u);
        vbo1[half] = __byte_perm(m[2], m[3], 0x7531u);
      }

      wgmma_wait_0();
      warpgroup_barrier(hkv);

      auto smem_vt = smem_k[cur_stage][hkv];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        reinterpret_cast<uint32_t*>(&smem_vt[d_e][(half * 2 + 0) ^ swz_vt])[t] = vbe0[half];
        reinterpret_cast<uint32_t*>(&smem_vt[d_e][(half * 2 + 1) ^ swz_vt])[t] = vbe1[half];
        reinterpret_cast<uint32_t*>(&smem_vt[d_o][(half * 2 + 0) ^ swz_vt])[t] = vbo0[half];
        reinterpret_cast<uint32_t*>(&smem_vt[d_o][(half * 2 + 1) ^ swz_vt])[t] = vbo1[half];
      }
      warpgroup_barrier(hkv);

      uint32_t pa0[4] = {0u, 0u, 0u, 0u};
      uint32_t pa1[4] = {0u, 0u, 0u, 0u};

      if (fast_unmasked) {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          float t_max = kNegInf;
#pragma unroll
          for (int blk = 0; blk < 8; ++blk) {
            const float v0 = s[blk * 4 + hr * 2 + 0] * eff_scale_log2e;
            const float v1 = s[blk * 4 + hr * 2 + 1] * eff_scale_log2e;
            s[blk * 4 + hr * 2 + 0] = v0;
            s[blk * 4 + hr * 2 + 1] = v1;
            t_max = fmaxf(t_max, fmaxf(v0, v1));
          }
          t_max = fmaxf(t_max, __shfl_xor_sync(0xffffffffu, t_max, 1));
          t_max = fmaxf(t_max, __shfl_xor_sync(0xffffffffu, t_max, 2));

          float cur_max = row_max[hr];
          if (t_max > cur_max) {
            const float rescale = (cur_max > -1e20f) ? fast_exp2f(cur_max - t_max) : 0.0f;
            row_sum[hr] *= rescale;
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
              acc[blk * 4 + hr * 2 + 0] *= rescale;
              acc[blk * 4 + hr * 2 + 1] *= rescale;
            }
            cur_max = t_max;
            row_max[hr] = t_max;
          }
          const float shift = cur_max - 8.0f;
          float p_sum = 0.0f;
#pragma unroll
          for (int blk = 0; blk < 8; ++blk) {
            const float p0 = fast_exp2f(s[blk * 4 + hr * 2 + 0] - shift);
            const float p1 = fast_exp2f(s[blk * 4 + hr * 2 + 1] - shift);
            s[blk * 4 + hr * 2 + 0] = p0;
            s[blk * 4 + hr * 2 + 1] = p1;
            p_sum += p0 + p1;
          }
          p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 1);
          p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 2);
          row_sum[hr] += p_sum;

          pa0[hr] = cvt_f32x4_to_e4m3x4_u32(
              s[0 * 4 + hr * 2 + 0], s[0 * 4 + hr * 2 + 1], s[1 * 4 + hr * 2 + 0], s[1 * 4 + hr * 2 + 1]);
          pa0[hr + 2] = cvt_f32x4_to_e4m3x4_u32(
              s[2 * 4 + hr * 2 + 0], s[2 * 4 + hr * 2 + 1], s[3 * 4 + hr * 2 + 0], s[3 * 4 + hr * 2 + 1]);
          pa1[hr] = cvt_f32x4_to_e4m3x4_u32(
              s[4 * 4 + hr * 2 + 0], s[4 * 4 + hr * 2 + 1], s[5 * 4 + hr * 2 + 0], s[5 * 4 + hr * 2 + 1]);
          pa1[hr + 2] = cvt_f32x4_to_e4m3x4_u32(
              s[6 * 4 + hr * 2 + 0], s[6 * 4 + hr * 2 + 1], s[7 * 4 + hr * 2 + 0], s[7 * 4 + hr * 2 + 1]);
        }
      } else {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          float t_max = kNegInf;
          const int min_kv = row_min_kv[hr];
          const int max_kv = min(row_qkv[hr], split_kv_end - 1);
#pragma unroll
          for (int blk = 0; blk < 8; ++blk) {
            float v0 = s[blk * 4 + hr * 2 + 0] * eff_scale_log2e;
            float v1 = s[blk * 4 + hr * 2 + 1] * eff_scale_log2e;
            if (row_qi[hr] >= L) {
              v0 = kNegInf;
              v1 = kNegInf;
            } else {
              const int kp0 = tile_kv_pos + blk * 8 + 2 * t + 0;
              const int kp1 = tile_kv_pos + blk * 8 + 2 * t + 1;
              if (kp0 < min_kv || kp0 > max_kv) v0 = kNegInf;
              if (kp1 < min_kv || kp1 > max_kv) v1 = kNegInf;
            }
            s[blk * 4 + hr * 2 + 0] = v0;
            s[blk * 4 + hr * 2 + 1] = v1;
            t_max = fmaxf(t_max, fmaxf(v0, v1));
          }
          t_max = fmaxf(t_max, __shfl_xor_sync(0xffffffffu, t_max, 1));
          t_max = fmaxf(t_max, __shfl_xor_sync(0xffffffffu, t_max, 2));

          if (t_max > -1e20f) {
            const float new_max = fmaxf(row_max[hr], t_max);
            if (new_max > row_max[hr]) {
              const float rescale = (row_max[hr] > -1e20f) ? fast_exp2f(row_max[hr] - new_max) : 0.0f;
              row_sum[hr] *= rescale;
#pragma unroll
              for (int blk = 0; blk < 8; ++blk) {
                acc[blk * 4 + hr * 2 + 0] *= rescale;
                acc[blk * 4 + hr * 2 + 1] *= rescale;
              }
              row_max[hr] = new_max;
            }
            const float shift = new_max - 8.0f;
            float p_sum = 0.0f;
#pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
              const float v0 = s[blk * 4 + hr * 2 + 0];
              const float v1 = s[blk * 4 + hr * 2 + 1];
              const float p0 = (v0 > -1e20f) ? fast_exp2f(v0 - shift) : 0.0f;
              const float p1 = (v1 > -1e20f) ? fast_exp2f(v1 - shift) : 0.0f;
              s[blk * 4 + hr * 2 + 0] = p0;
              s[blk * 4 + hr * 2 + 1] = p1;
              p_sum += p0 + p1;
            }
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 1);
            p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 2);
            row_sum[hr] += p_sum;

            pa0[hr] = cvt_f32x4_to_e4m3x4_u32(
                s[0 * 4 + hr * 2 + 0], s[0 * 4 + hr * 2 + 1], s[1 * 4 + hr * 2 + 0], s[1 * 4 + hr * 2 + 1]);
            pa0[hr + 2] = cvt_f32x4_to_e4m3x4_u32(
                s[2 * 4 + hr * 2 + 0], s[2 * 4 + hr * 2 + 1], s[3 * 4 + hr * 2 + 0], s[3 * 4 + hr * 2 + 1]);
            pa1[hr] = cvt_f32x4_to_e4m3x4_u32(
                s[4 * 4 + hr * 2 + 0], s[4 * 4 + hr * 2 + 1], s[5 * 4 + hr * 2 + 0], s[5 * 4 + hr * 2 + 1]);
            pa1[hr + 2] = cvt_f32x4_to_e4m3x4_u32(
                s[6 * 4 + hr * 2 + 0], s[6 * 4 + hr * 2 + 1], s[7 * 4 + hr * 2 + 0], s[7 * 4 + hr * 2 + 1]);
          }
        }
      }

      wgmma_rs_m64n64k64_e4m3_issue(acc, pa0, desc_k0, pa1, desc_k1);
      wgmma_wait_0();

      __syncthreads();
      if (ti + 2 < n_tiles) issue_kv_verify(cur_stage, kv_start_req + (blk_start + ti + 2) * kBlockN);
    }
    cp_async_wait<0>();

    PDLTriggerSecondary<kUsePDL>();

#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int qi = row_qi[hr];
      if (qi < L) {
        const int qh = hkv * 8 + g;
        const int64_t out_row_idx = (static_cast<int64_t>(req_id) * L + qi) * 16 + qh;
        if (row_sum[hr] > 0.0f) {
          const float inv_sum = 1.0f / row_sum[hr];
          if (t == 0) {
            split_lse_base[out_row_idx] = (row_max[hr] - 8.0f) + log2f(row_sum[hr]);
          }
          float* o_dst = split_o_base + out_row_idx * 64;
#pragma unroll
          for (int blk = 0; blk < 8; ++blk) {
            *reinterpret_cast<float2*>(o_dst + blk * 8 + 2 * t) = make_float2(
                acc[blk * 4 + hr * 2 + 0] * inv_sum,
                acc[blk * 4 + hr * 2 + 1] * inv_sum);
          }
        } else if (t == 0) {
          split_lse_base[out_row_idx] = kNegInf;
        }
      }
    }
  }
}

template <bool kUsePDL>
__global__ void __launch_bounds__(128)
    fp8_gqa_combine_norm_gate_kernel(const __grid_constant__ Fp8GqaParams p) {
  const int qh_group = blockIdx.x;
  const int tok = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qh = qh_group * 4 + warp_id;
  const int d_lane = lane & 7;
  const int s_lane = lane >> 3;
  const int d_off = d_lane * 8;

  const int64_t total_tokens = static_cast<int64_t>(p.batch) * p.q_len;
  const int64_t head_linear = static_cast<int64_t>(tok) * 16 + qh;
  const int64_t lse_split_stride = total_tokens * 16;
  const int64_t o_split_stride = lse_split_stride * 64;

  uint4 gate_u4 = make_uint4(0, 0, 0, 0);
  if (s_lane == 0) {
    gate_u4 = *reinterpret_cast<const uint4*>(
        p.gate + static_cast<int64_t>(tok) * p.gate_stride + qh * 64 + d_off);
  }
  const float v_scale = (p.v_scale_ptr != nullptr) ? __ldg(p.v_scale_ptr) : 1.0f;

  PDLWaitPrimary<kUsePDL>();

  float max_lse = kNegInf;
  for (int s = s_lane; s < p.num_splits; s += 4) {
    max_lse = fmaxf(max_lse, p.partial_lse[s * lse_split_stride + head_linear]);
  }
  max_lse = fmaxf(max_lse, __shfl_xor_sync(0xffffffffu, max_lse, 8));
  max_lse = fmaxf(max_lse, __shfl_xor_sync(0xffffffffu, max_lse, 16));

  float vals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (max_lse > -1e20f) {
    float sum_exp = 0.0f;
    for (int s = s_lane; s < p.num_splits; s += 4) {
      const float lse = p.partial_lse[s * lse_split_stride + head_linear];
      if (lse > -1e20f) {
        const float w = exp2f(lse - max_lse);
        sum_exp += w;
        const float* o_src = p.partial_o + s * o_split_stride + head_linear * 64 + d_off;
        const float4 f0 = *reinterpret_cast<const float4*>(o_src);
        const float4 f1 = *reinterpret_cast<const float4*>(o_src + 4);
        vals[0] = fmaf(f0.x, w, vals[0]);
        vals[1] = fmaf(f0.y, w, vals[1]);
        vals[2] = fmaf(f0.z, w, vals[2]);
        vals[3] = fmaf(f0.w, w, vals[3]);
        vals[4] = fmaf(f1.x, w, vals[4]);
        vals[5] = fmaf(f1.y, w, vals[5]);
        vals[6] = fmaf(f1.z, w, vals[6]);
        vals[7] = fmaf(f1.w, w, vals[7]);
      }
    }
    sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, 8);
    sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vals[i] += __shfl_xor_sync(0xffffffffu, vals[i], 8);
      vals[i] += __shfl_xor_sync(0xffffffffu, vals[i], 16);
    }
    const float scale = v_scale / sum_exp;
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= scale;
  }

  PDLTriggerSecondary<kUsePDL>();

  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    vals[i] = __bfloat162float(__float2bfloat16_rn(vals[i]));
    sum_sq = fmaf(vals[i], vals[i], sum_sq);
  }
#pragma unroll
  for (int mask = 4; mask >= 1; mask >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, mask);
  }
  if (s_lane == 0) {
    const float rstd = rsqrtf(sum_sq * (1.0f / 64.0f) + p.norm_eps);
    const bf16x2_t* gp = reinterpret_cast<const bf16x2_t*>(&gate_u4);
    uint4 out_u4;
    bf16x2_t* op = reinterpret_cast<bf16x2_t*>(&out_u4);
#pragma unroll
    for (int p_idx = 0; p_idx < 4; ++p_idx) {
      const fp32x2_t gf = __bfloat1622float2(gp[p_idx]);
      const float sig0 = __fdividef(1.0f, 1.0f + __expf(-gf.x));
      const float sig1 = __fdividef(1.0f, 1.0f + __expf(-gf.y));
      op[p_idx] = __float22bfloat162_rn(
          make_float2((vals[2 * p_idx + 0] * rstd) * sig0, (vals[2 * p_idx + 1] * rstd) * sig1));
    }
    *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(tok) * 1024 + qh * 64 + d_off) = out_u4;
  }
}

}  // namespace muse_hopper_gqa

template <bool kUsePDL>
struct MuseHopperFp8GqaOps {
  using TensorView = tvm::ffi::TensorView;

  static void fp8_gqa_norm_gate(
      TensorView q_fp8,
      TensorView k_cache,
      TensorView v_cache,
      TensorView page_table,
      TensorView cache_seqlens,
      tvm::ffi::Optional<TensorView> k_scale,
      tvm::ffi::Optional<TensorView> v_scale,
      TensorView gate,
      TensorView partial_o,
      TensorView partial_lse,
      TensorView out,
      int64_t batch,
      int64_t q_len,
      int64_t page_size,
      int64_t window,
      int64_t num_splits,
      double softmax_scale,
      double norm_eps) {
    using namespace host;
    if (batch == 0 || q_len == 0) return;
    muse_hopper_gqa::Fp8GqaParams p{
        .q_fp8 = static_cast<const uint8_t*>(q_fp8.data_ptr()),
        .k_cache = static_cast<const uint8_t*>(k_cache.data_ptr()),
        .v_cache = static_cast<const uint8_t*>(v_cache.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .cache_seqlens = static_cast<const int32_t*>(cache_seqlens.data_ptr()),
        .k_scale_ptr = k_scale.has_value() ? static_cast<const float*>(k_scale.value().data_ptr()) : nullptr,
        .v_scale_ptr = v_scale.has_value() ? static_cast<const float*>(v_scale.value().data_ptr()) : nullptr,
        .gate = static_cast<const bf16_t*>(gate.data_ptr()),
        .partial_o = static_cast<float*>(partial_o.data_ptr()),
        .partial_lse = static_cast<float*>(partial_lse.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .pt_stride = page_table.stride(0),
        .gate_stride = gate.stride(0),
        .batch = static_cast<int>(batch),
        .q_len = static_cast<int>(q_len),
        .page_size = static_cast<int>(page_size),
        .window = static_cast<int>(window),
        .num_splits = static_cast<int>(num_splits),
        .softmax_scale = static_cast<float>(softmax_scale),
        .norm_eps = static_cast<float>(norm_eps),
    };

    auto dev = q_fp8.device();
    const dim3 grid1(static_cast<uint32_t>(num_splits), static_cast<uint32_t>(batch));
    if (q_len == 1) {
      if (page_size == 1) {
        LaunchKernel(grid1, 128, dev).enable_pdl(kUsePDL)(
            muse_hopper_gqa::fp8_gqa_splitk_kernel<true, true, kUsePDL>, p);
      } else {
        LaunchKernel(grid1, 128, dev).enable_pdl(kUsePDL)(
            muse_hopper_gqa::fp8_gqa_splitk_kernel<true, false, kUsePDL>, p);
      }
    } else {
      if (page_size == 1) {
        LaunchKernel(grid1, 256, dev).enable_pdl(kUsePDL)(
            muse_hopper_gqa::fp8_gqa_splitk_kernel<false, true, kUsePDL>, p);
      } else {
        LaunchKernel(grid1, 256, dev).enable_pdl(kUsePDL)(
            muse_hopper_gqa::fp8_gqa_splitk_kernel<false, false, kUsePDL>, p);
      }
    }

    const uint32_t total_tokens = static_cast<uint32_t>(batch * q_len);
    LaunchKernel(dim3(4, total_tokens), 128, dev).enable_pdl(kUsePDL)(
        muse_hopper_gqa::fp8_gqa_combine_norm_gate_kernel<kUsePDL>, p);
  }
};

}  // namespace sglang
