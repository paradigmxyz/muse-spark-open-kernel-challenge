# okc: problem=muse_attention_decode
"""Gated GQA decode / verify attention over a paged FP8 KV cache, assembled from the attention routes of our decode-layer file (tools/make_attn_standalone.py).

Kernels and their provenance:
  * our own: the QK-norm / RoPE / cache-write prologue folded into the attention kernels (attn8f, attn_wgf, attn_wg2f: split-KV, E4M3 operands, wgmma for verify blocks), the Triton prologue /
    combine kernels and the CUDA chunk merge; they serve the shapes that the classes of VA_CLASSES (set at the end of this file) leave to them, and every shape vjeux's kernels do not support;
  * team vjeux's fused attention kernels (muse_attention_decode.py v298, https://github.com/vjeux/okc-2026, Apache License 2.0; the attribution comment sits above va_CUDA_SRC): the
    full-attention layers and the sliding-window decode layers of several requests;
  * ZhimaoL's vp2 kernel (ZhimaoL/sglang okc_patch/_cuda_src_vfg.py, Apache-2.0, as published in keell0renz/muse-open-kernel-challenge, Apache-2.0; the notice sits in ZH_VP2_SRC) for the
    verify block of one request on a sliding-window layer.
The dispatch below is ours.
"""
import math
import os
import torch
import triton
import triton.language as tl

import math
import os
import torch
import triton
import triton.language as tl
import math
import os
import torch
import triton
import triton.language as tl
att_LOG2E = 1.4426950408889634
att_RMS_EPS = 1e-5
att_NUM_STAGES = 3
att_PREFETCH = False
att_CUDA_SRC = r'''// Split-KV decode / verify attention, paged FP8 KV cache, one KV head (8 query heads x L tokens) per CTA.
//
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <torch/extension.h>

#ifndef NSTAGE_CFG
#define NSTAGE_CFG 4
#endif
#ifndef MINB8_CFG
#define MINB8_CFG 4
#endif
#ifndef NSTAGE_WG_CFG
#define NSTAGE_WG_CFG 2
#endif
#ifndef NSTAGE8_CFG
#define NSTAGE8_CFG 3
#endif
#ifndef MINB_CFG
#define MINB_CFG 4
#endif
#ifndef MINB1_CFG
#define MINB1_CFG 3
#endif
#ifndef MINB2_CFG
#define MINB2_CFG 1
#endif
#ifndef PDL_CFG
#define PDL_CFG 1
#endif

namespace {

struct FusedArgs {
  const __nv_bfloat16* qkv;
  const long long* cache_loc;
  const float* k_scale;
  const float* v_scale;
  uint8_t* kc_w;
  uint8_t* vc_w;
  __nv_bfloat16* out;
  int* counters;
  float q_mul;
  float log2_theta;
  int rope;
  int merge_ok;
};

constexpr int BN = 64;
constexpr int TILE_BYTES = BN * 64;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
#ifndef CP_L2_PF
#define CP_L2_PF 128
#endif
#ifndef CP_EVICT
#define CP_EVICT 0
#endif
#if CP_L2_PF == 64
#define CP_PF_QUAL ".L2::64B"
#elif CP_L2_PF == 128
#define CP_PF_QUAL ".L2::128B"
#elif CP_L2_PF == 256
#define CP_PF_QUAL ".L2::256B"
#else
#define CP_PF_QUAL ""
#endif
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  int sz = pred ? 16 : 0;
#if CP_EVICT
  asm volatile("cp.async.cg.shared.global.L2::cache_hint" CP_PF_QUAL " [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src), "r"(sz), "l"(evict_first_policy()));
#else
  asm volatile("cp.async.cg.shared.global" CP_PF_QUAL " [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
#endif
}
#ifndef PT_EVICT_LAST
#define PT_EVICT_LAST 0
#endif
__device__ __forceinline__ int ldg_pt(const int* p) {
#if PT_EVICT_LAST
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  int v;
  asm volatile("ld.global.nc.L2::cache_hint.b32 %0, [%1], %2;\n" : "=r"(v) : "l"(p), "l"(pol));
  return v;
#else
  return __ldg(p);
#endif
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void gdc_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
#if PDL_CFG
#define PDL_WAIT() gdc_wait()
#define PDL_TRIGGER() gdc_trigger()
#else
#define PDL_WAIT()
#ifdef PDL_TRIGGER_ONLY
#define PDL_TRIGGER() gdc_trigger()
#else
#define PDL_TRIGGER()
#endif
#endif
#ifdef PDL_MUT_NOWAIT
#undef PDL_WAIT
#define PDL_WAIT()
#endif
#ifdef PDL_MUT_NOGATE
#define PDL_GATE(cond) (false)
#else
#define PDL_GATE(cond) (cond)
#endif

__device__ __forceinline__ uint2 ld_after_wait_v2(const void* p) {
  uint2 r;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ uint32_t ld_after_wait_u32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ uint4 ld_after_wait_v4(const void* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}

static int g_pdl = PDL_CFG;

template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kfn)(KArgs...), dim3 grid, dim3 block, size_t smem, Args&&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = g_pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kfn, std::forward<Args>(args)...);
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t x) {
  uint32_t d;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.f16x2.e4m3x2 %0, lo; }\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ int swz(int key, int ch) { return key * 64 + ((ch ^ ((key >> 1) & 3)) << 4); }

template <int NSTAGE, int MTW, int MG, bool FUSED>
__global__ void __launch_bounds__(128 * MG, (MG == 2 ? MINB2_CFG : (MTW == 2 ? MINB1_CFG : MINB_CFG)))
attn_kernel(const __half* __restrict__ q16, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
            const int* __restrict__ pt, const int* __restrict__ seqlens, float* __restrict__ pacc,
            float* __restrict__ pm, float* __restrict__ pl, int stride_pt, int L, int HQ, int HKV, int P, int W,
            int NC, int BLOCK_M, FusedArgs fa) {
  constexpr int NTHREADS = 128 * MG;
  constexpr int CPT = 256 / NTHREADS;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mg = warp >> 2, kp = warp & 3;
  const int c = blockIdx.x, b = blockIdx.y, h = blockIdx.z;
  const int seq = seqlens[b];
  const int last = seq + L;
  const int first = W > 0 ? max(seq - W + 1, 0) : 0;
  const int chunk = ((last - first + NC - 1) / NC + BN - 1) / BN * BN;
  const int lo = first + c * chunk;
  const int hi = min(lo + chunk, last);
  const int ntiles = lo < hi ? (hi - lo + BN - 1) / BN : 0;
  const int rows_out = L * 8;
  float* pacc_blk = pacc + (size_t)(((b * HKV + h) * NC + c) * BLOCK_M) * 64;
  float* pm_blk = pm + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  float* pl_blk = pl + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;

  if (!FUSED && ntiles == 0) {
    for (int i = tid; i < rows_out * 64; i += NTHREADS) pacc_blk[i] = 0.f;
    if (tid < rows_out) { pm_blk[tid] = -1e30f; pl_blk[tid] = 0.f; }
    return;
  }

  const uint32_t sK0 = smem_u32(smem), sV0 = sK0 + NSTAGE * TILE_BYTES;


  const int ch_p = tid & 3;
  const size_t head_off = (size_t)h * 64 + ch_p * 16;
  auto load_idx = [&](int tile, int (&idx)[CPT]) {
    const int tb = lo + tile * BN;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const int pos = tb + ((tid + NTHREADS * u) >> 2);
      idx[u] = (tile < ntiles && pos < hi) ? __ldg(pt + (size_t)b * stride_pt + (P == 1 ? pos : pos / P)) : -1;
    }
  };
  auto issue = [&](int tile, int stage, const int (&idx)[CPT]) {
    const int tb = lo + tile * BN;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const int key = (tid + NTHREADS * u) >> 2;
      const bool ok = idx[u] >= 0;
      const size_t row = ok ? ((size_t)idx[u] * P + (P == 1 ? 0 : (tb + key) % P)) : 0;
      const size_t off = row * (size_t)(HKV * 64) + head_off;
      const uint32_t so = swz(key, ch_p);
      cp_async16(sK0 + stage * TILE_BYTES + so, kc + off, ok);
      cp_async16(sV0 + stage * TILE_BYTES + so, vc + off, ok);
    }
  };

  int pro[NSTAGE - 1][CPT];
  int nxt[CPT];
  auto start_loads = [&]() {
#pragma unroll
    for (int s = 0; s < NSTAGE - 1; ++s) load_idx(s, pro[s]);
    load_idx(NSTAGE - 1, nxt);
#pragma unroll
    for (int s = 0; s < NSTAGE - 1; ++s) {
      issue(s, s, pro[s]);
      cp_commit();
    }
  };
  if (!FUSED || !(lo < hi && hi > seq)) start_loads();

  __shared__ float sm_rope[2][32][2];
  __shared__ int s_last;
  if (FUSED) {
    const int row_len = (2 * HQ + 2 * HKV) * 64;
    const bool owner = lo < hi && hi > seq;
    if (warp < L) {
      float cs = 1.f, sn = 0.f;
      if (fa.rope) {
        const double turns = (double)(seq + warp) * exp2((double)(-(float)lane / 32.f) * (double)fa.log2_theta) *
                             0.15915494309189535;
        const float fr = (float)(turns - rint(turns));
        __sincosf(fr * 6.283185307179586f, &sn, &cs);
      }
      sm_rope[warp][lane][0] = cs;
      sm_rope[warp][lane][1] = sn;
      if (owner) {
        const __nv_bfloat16* row = fa.qkv + (size_t)(b * L + warp) * row_len;
        const __nv_bfloat162 kk = *reinterpret_cast<const __nv_bfloat162*>(row + HQ * 64 + h * 64 + 2 * lane);
        float k0 = __bfloat162float(kk.x), k1 = __bfloat162float(kk.y);
        float ss = k0 * k0 + k1 * k1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rr = rsqrtf(ss / 64.f + 1e-5f);
        k0 *= rr;
        k1 *= rr;
        if (fa.rope) {
          const float r0 = k0 * cs - k1 * sn, r1 = k0 * sn + k1 * cs;
          k0 = r0;
          k1 = r1;
        }
        const float ks = fa.k_scale[0], vs = fa.v_scale[0];
        const __nv_bfloat162 vv = *reinterpret_cast<const __nv_bfloat162*>(row + (HQ + HKV) * 64 + h * 64 + 2 * lane);
        const size_t dst = (size_t)fa.cache_loc[b * L + warp] * (size_t)(HKV * 64) + h * 64 + 2 * lane;
        const __nv_fp8x2_storage_t kq = __nv_cvt_float2_to_fp8x2(make_float2(k0 / ks, k1 / ks), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t vq = __nv_cvt_float2_to_fp8x2(
            make_float2(__bfloat162float(vv.x) / vs, __bfloat162float(vv.y) / vs), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<__nv_fp8x2_storage_t*>(fa.kc_w + dst) = kq;
        *reinterpret_cast<__nv_fp8x2_storage_t*>(fa.vc_w + dst) = vq;
      }
    }
    __threadfence();
    __syncthreads();
  }
  if (FUSED && lo < hi && hi > seq) start_loads();

  uint32_t qa[MTW][4][4];
  int qpos[MTW][2];
  bool rv[MTW][2];
#pragma unroll
  for (int i = 0; i < MTW; ++i) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok = 2 * (MTW * mg + i) + half;
      rv[i][half] = tok < L;
      qpos[i][half] = seq + tok;
      if (FUSED) {
        const int row_len = (2 * HQ + 2 * HKV) * 64;
        const __nv_bfloat16* qp = fa.qkv + (size_t)(b * L + (rv[i][half] ? tok : 0)) * row_len + (h * 8 + g) * 64 + 4 * t;
        float v[16];
        float ss = 0.f;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          const uint2 raw = *reinterpret_cast<const uint2*>(qp + 16 * cc);
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
          const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
          v[4 * cc] = __bfloat162float(p0.x);
          v[4 * cc + 1] = __bfloat162float(p0.y);
          v[4 * cc + 2] = __bfloat162float(p1.x);
          v[4 * cc + 3] = __bfloat162float(p1.y);
          ss += v[4 * cc] * v[4 * cc] + v[4 * cc + 1] * v[4 * cc + 1] + v[4 * cc + 2] * v[4 * cc + 2] +
                v[4 * cc + 3] * v[4 * cc + 3];
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float rinv = rsqrtf(ss / 64.f + 1e-5f);
        const float qm = fa.q_mul * fa.k_scale[0];
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          float o[4];
#pragma unroll
          for (int pp = 0; pp < 2; ++pp) {
            float x0 = v[4 * cc + 2 * pp] * rinv, x1 = v[4 * cc + 2 * pp + 1] * rinv;
            if (fa.rope) {
              const float c_ = sm_rope[rv[i][half] ? tok : 0][8 * cc + 2 * t + pp][0];
              const float s_ = sm_rope[rv[i][half] ? tok : 0][8 * cc + 2 * t + pp][1];
              const float y0 = x0 * c_ - x1 * s_, y1 = x0 * s_ + x1 * c_;
              x0 = y0;
              x1 = y1;
            }
            o[2 * pp] = x0 * qm;
            o[2 * pp + 1] = x1 * qm;
          }
          qa[i][cc][half] = rv[i][half] ? pack_half2(o[0], o[1]) : 0u;
          qa[i][cc][2 + half] = rv[i][half] ? pack_half2(o[2], o[3]) : 0u;
        }
      } else {
        const __half* qp = q16 + ((size_t)(b * L + (rv[i][half] ? tok : 0)) * HQ + h * 8 + g) * 64 + 4 * t;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
          const uint2 a = *reinterpret_cast<const uint2*>(qp + 16 * cc);
          qa[i][cc][half] = rv[i][half] ? a.x : 0u;
          qa[i][cc][2 + half] = rv[i][half] ? a.y : 0u;
        }
      }
    }
  }

  float acc[MTW][8][4];
#pragma unroll
  for (int i = 0; i < MTW; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  float m_r[MTW][2], l_r[MTW][2];
#pragma unroll
  for (int i = 0; i < MTW; ++i) m_r[i][0] = m_r[i][1] = -1e30f, l_r[i][0] = l_r[i][1] = 0.f;

  const int kw = kp * 16;
  const int lk = lane & 7;

  for (int it = 0; it < ntiles; ++it) {
    cp_wait<NSTAGE - 2>();
    __syncthreads();
    {
      const int nt_issue = it + NSTAGE - 1;
      issue(nt_issue, nt_issue % NSTAGE, nxt);
      cp_commit();
      load_idx(it + NSTAGE, nxt);
    }
#ifdef NOCOMPUTE
    continue;
#endif
    const int stage = it % NSTAGE;
    const uint32_t kS = sK0 + stage * TILE_BYTES, vS = sV0 + stage * TILE_BYTES;
    const int tb = lo + it * BN;

    uint32_t kb0[2][4], kb1[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t kr[4];
      ldsm_x4(kr, kS + swz(kw + 8 * nt + lk, lane >> 3));
#pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        kb0[nt][cc] = e4m3x2_to_f16x2(kr[cc]);
        kb1[nt][cc] = e4m3x2_to_f16x2(kr[cc] >> 16);
      }
    }
    uint32_t vb0[8], vb1[8];
#pragma unroll
    for (int cp = 0; cp < 2; ++cp) {
      uint32_t vr[4];
      ldsm_x4_t(vr, vS + swz(kw + lk + 8 * ((lane >> 3) & 1), 2 * cp + (lane >> 4)));
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int cc = 2 * cp + j;
        vb0[2 * cc] = e4m3x2_to_f16x2(__byte_perm(vr[2 * j], 0, 0x0020));
        vb1[2 * cc] = e4m3x2_to_f16x2(__byte_perm(vr[2 * j + 1], 0, 0x0020));
        vb0[2 * cc + 1] = e4m3x2_to_f16x2(__byte_perm(vr[2 * j], 0, 0x0031));
        vb1[2 * cc + 1] = e4m3x2_to_f16x2(__byte_perm(vr[2 * j + 1], 0, 0x0031));
      }
    }

#pragma unroll
    for (int i = 0; i < MTW; ++i) {
      float s[2][4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) mma16816(s[nt], qa[i][cc], kb0[nt][cc], kb1[nt][cc]);
      }
      float rmax[2] = {-1e30f, -1e30f};
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int half = r >> 1;
          const int key = tb + kw + 8 * nt + 2 * t + (r & 1);
          const int qp = qpos[i][half];
          const bool ok = key < hi && key <= qp && (W == 0 || key > qp - W) && rv[i][half];
          s[nt][r] = ok ? s[nt][r] : -1e30f;
          rmax[half] = fmaxf(rmax[half], s[nt][r]);
        }
      float alpha[2], mnew[2];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        rmax[half] = fmaxf(rmax[half], __shfl_xor_sync(0xffffffffu, rmax[half], 1));
        rmax[half] = fmaxf(rmax[half], __shfl_xor_sync(0xffffffffu, rmax[half], 2));
        mnew[half] = fmaxf(m_r[i][half], rmax[half]);
        alpha[half] = ex2(m_r[i][half] - mnew[half]);
        m_r[i][half] = mnew[half];
        l_r[i][half] *= alpha[half];
      }
      uint32_t pa[4];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        float p[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int half = r >> 1;
          p[r] = s[nt][r] > -1e29f ? ex2(s[nt][r] - mnew[half]) : 0.f;
          l_r[i][half] += p[r];
        }
        pa[2 * nt] = pack_half2(p[0], p[1]);
        pa[2 * nt + 1] = pack_half2(p[2], p[3]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[i][j][0] *= alpha[0];
        acc[i][j][1] *= alpha[0];
        acc[i][j][2] *= alpha[1];
        acc[i][j][3] *= alpha[1];
        mma16816(acc[i][j], pa, vb0[j], vb1[j]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  constexpr int NW = 4 * MG;
  constexpr int RW = MTW * 16;
  float* sm_acc = reinterpret_cast<float*>(smem);
  float* sm_m = sm_acc + NW * RW * 64;
  float* sm_l = sm_m + NW * RW;
#pragma unroll
  for (int i = 0; i < MTW; ++i) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      l_r[i][half] += __shfl_xor_sync(0xffffffffu, l_r[i][half], 1);
      l_r[i][half] += __shfl_xor_sync(0xffffffffu, l_r[i][half], 2);
    }
    if (t == 0) {
      sm_m[warp * RW + 16 * i + g] = m_r[i][0];
      sm_m[warp * RW + 16 * i + g + 8] = m_r[i][1];
      sm_l[warp * RW + 16 * i + g] = l_r[i][0];
      sm_l[warp * RW + 16 * i + g + 8] = l_r[i][1];
    }
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      float* r0 = sm_acc + (warp * RW + 16 * i + g) * 64 + 16 * cc + 4 * t;
      float* r1 = sm_acc + (warp * RW + 16 * i + g + 8) * 64 + 16 * cc + 4 * t;
      *reinterpret_cast<float4*>(r0) =
          make_float4(acc[i][2 * cc][0], acc[i][2 * cc + 1][0], acc[i][2 * cc][1], acc[i][2 * cc + 1][1]);
      *reinterpret_cast<float4*>(r1) =
          make_float4(acc[i][2 * cc][2], acc[i][2 * cc + 1][2], acc[i][2 * cc][3], acc[i][2 * cc + 1][3]);
    }
  }
  __syncthreads();
  for (int e = tid; e < rows_out * 16; e += NTHREADS) {
    const int r = e >> 4, d4 = (e & 15) * 4;
    const int mtile = r >> 4;
    const int grp = mtile / MTW;
    const int lr = (mtile % MTW) * 16 + (r & 15);
    float mx = -1e30f;
#pragma unroll
    for (int w = 0; w < 4; ++w) mx = fmaxf(mx, sm_m[(grp * 4 + w) * RW + lr]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float ls = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int ww = grp * 4 + w;
      const float wt = ex2(sm_m[ww * RW + lr] - mx);
      const float4 a = *reinterpret_cast<const float4*>(sm_acc + (ww * RW + lr) * 64 + d4);
      o.x += wt * a.x; o.y += wt * a.y; o.z += wt * a.z; o.w += wt * a.w;
      ls += wt * sm_l[ww * RW + lr];
    }
    *reinterpret_cast<float4*>(pacc_blk + (size_t)r * 64 + d4) = o;
    if (d4 == 0) { pm_blk[r] = mx; pl_blk[r] = ls; }
  }
  if (FUSED) {
    if (!fa.merge_ok) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(&fa.counters[b * HKV + h], 1) == NC - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const int row_len = (2 * HQ + 2 * HKV) * 64;
    const float vs = fa.v_scale[0];
    const float* pa_base = pacc + (size_t)((b * HKV + h) * NC) * BLOCK_M * 64;
    const float* pm_base = pm + (size_t)((b * HKV + h) * NC) * BLOCK_M;
    const float* pl_base = pl + (size_t)((b * HKV + h) * NC) * BLOCK_M;
    for (int rr = tid >> 4; rr < rows_out; rr += NTHREADS / 16) {
      const int dq = (tid & 15) * 4;
      float M = -1e30f, Ls = 0.f;
      float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int c = 0; c < NC; c += 4) {
        float mc[4], lc[4];
        float4 ac[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int cc = c + u < NC ? c + u : NC - 1;
          const bool v = c + u < NC;
          mc[u] = v ? __ldcg(pm_base + (size_t)cc * BLOCK_M + rr) : -1e30f;
          lc[u] = v ? __ldcg(pl_base + (size_t)cc * BLOCK_M + rr) : 0.f;
          ac[u] = v ? __ldcg(reinterpret_cast<const float4*>(pa_base + (size_t)cc * BLOCK_M * 64 + (size_t)rr * 64 + dq))
                    : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float Mn = fmaxf(M, mc[u]);
          const float a1 = ex2(M - Mn), a2 = ex2(mc[u] - Mn);
          o4.x = o4.x * a1 + ac[u].x * a2; o4.y = o4.y * a1 + ac[u].y * a2;
          o4.z = o4.z * a1 + ac[u].z * a2; o4.w = o4.w * a1 + ac[u].w * a2;
          Ls = Ls * a1 + lc[u] * a2;
          M = Mn;
        }
      }
      const float sc = vs / Ls;
      o4.x *= sc; o4.y *= sc; o4.z *= sc; o4.w *= sc;
      float ss = o4.x * o4.x + o4.y * o4.y + o4.z * o4.z + o4.w * o4.w;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float rinv = rsqrtf(ss / 64.f + 1e-5f);
      const int tok = rr >> 3, head = h * 8 + (rr & 7);
      const __nv_bfloat16* gp = fa.qkv + (size_t)(b * L + tok) * row_len + (HQ + 2 * HKV) * 64 + head * 64 + dq;
      const uint2 graw = *reinterpret_cast<const uint2*>(gp);
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&graw.x);
      const __nv_bfloat162 g1 = *reinterpret_cast<const __nv_bfloat162*>(&graw.y);
      const float r0 = o4.x * rinv / (1.f + __expf(-__bfloat162float(g0.x)));
      const float r1 = o4.y * rinv / (1.f + __expf(-__bfloat162float(g0.y)));
      const float r2 = o4.z * rinv / (1.f + __expf(-__bfloat162float(g1.x)));
      const float r3 = o4.w * rinv / (1.f + __expf(-__bfloat162float(g1.y)));
      __nv_bfloat162 w0 = __floats2bfloat162_rn(r0, r1), w1 = __floats2bfloat162_rn(r2, r3);
      uint2 outv;
      outv.x = *reinterpret_cast<uint32_t*>(&w0);
      outv.y = *reinterpret_cast<uint32_t*>(&w1);
      *reinterpret_cast<uint2*>(fa.out + ((size_t)(b * L + tok) * HQ + head) * 64 + dq) = outv;
    }
    if (tid == 0) fa.counters[b * HKV + h] = 0;
  }
}

template <int NSTAGE, int MTW, int MG, bool FUSED>
void launch(const at::Tensor& q16, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& pt,
            const at::Tensor& seqlens, const at::Tensor& pacc, const at::Tensor& pm, const at::Tensor& pl, int64_t L,
            int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B,
            const FusedArgs& fa) {
  const int pipe = NSTAGE * 2 * TILE_BYTES;
  const int merge = 4 * MG * (MTW * 16) * 64 * 4 + 2 * 4 * MG * (MTW * 16) * 4;
  const int smem = pipe > merge ? pipe : merge;
  auto kfn = attn_kernel<NSTAGE, MTW, MG, FUSED>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  dim3 grid(NC, B, HKV);
  kfn<<<grid, 128 * MG, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(q16.data_ptr()), reinterpret_cast<const uint8_t*>(kc.data_ptr()),
      reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seqlens.data_ptr<int>(),
      pacc.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)L, (int)HQ,
      (int)HKV, (int)P, (int)W, (int)NC, (int)BLOCK_M, fa);
}


__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_cp_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
constexpr int BN8 = 128;
constexpr int TILE8 = BN8 * 64;
constexpr float LOG2_448 = 8.807354922f;

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t cvt_h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t cvt_e4m3x2(uint32_t h2) {
  uint32_t r;
  asm("{ .reg .b16 d; cvt.rn.satfinite.e4m3x2.f16x2 d, %1; cvt.u32.u16 %0, d; }\n" : "=r"(r) : "r"(h2));
  return r;
}

template <int NSTAGE, int MTW, int MG, bool ONEROW>
__global__ void __launch_bounds__(128 * MG, (MG >= 2 ? (4 / MG) : MINB8_CFG))
attn8_kernel(const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
             const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
             float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl, int stride_pt, int L, int HQ,
             int HKV, int P, int W, int NC, int BLOCK_M, float qk_c) {
  constexpr int NTHREADS = 128 * MG;
  constexpr int CPT = (BN8 * 4) / NTHREADS;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mg = warp >> 2, kp = warp & 3;
  const int c = blockIdx.x / HKV, h = blockIdx.x % HKV, b = blockIdx.y;
  const int seq = seqlens[b];
  const int last = seq + L;
  const int first = W > 0 ? max(seq - W + 1, 0) : 0;
  const int chunk = ((last - first + NC - 1) / NC + BN8 - 1) / BN8 * BN8;
  const int lo = first + c * chunk;
  const int hi = min(lo + chunk, last);
  const int ntiles = lo < hi ? (hi - lo + BN8 - 1) / BN8 : 0;
  const int rows_out = L * 8;
  float* pacc_blk = pacc + (size_t)(((b * HKV + h) * NC + c) * BLOCK_M) * 64;
  float* pm_blk = pm + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  float* pl_blk = pl + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;

  if (ntiles == 0) {
    PDL_WAIT();
    for (int i = tid; i < rows_out * 64; i += NTHREADS) pacc_blk[i] = 0.f;
    if (tid < rows_out) { pm_blk[tid] = -1e30f; pl_blk[tid] = 0.f; }
    return;
  }
  PDL_TRIGGER();
  bool waited = false;
  const uint32_t sK0 = smem_u32(smem), sV0 = sK0 + NSTAGE * TILE8;
  const float qc = qk_c * kscale[0];

  const int ch_p = tid & 3;
  const int pshift = __ffs(P) - 1;
  const int pmask = P - 1;
  const int* pt_b = pt + (size_t)b * stride_pt;
  const uint32_t head_off = (uint32_t)(h * 64 + ch_p * 16);
  int keyu[CPT];
  uint32_t sou[CPT];
#pragma unroll
  for (int u = 0; u < CPT; ++u) {
    keyu[u] = (tid + NTHREADS * u) >> 2;
    sou[u] = swz(keyu[u], ch_p);
  }
  auto load_idx = [&](int tile, int (&idx)[CPT]) {
    const int tb = lo + tile * BN8;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const int pos = tb + keyu[u];
      idx[u] = (tile < ntiles && pos < hi) ? ldg_pt(pt_b + (pos >> pshift)) : -1;
    }
  };
  auto issue = [&](int tile, int stage, const int (&idx)[CPT]) {
    const int tb = lo + tile * BN8;
    if (!waited && PDL_GATE(tb + BN8 > seq)) { PDL_WAIT(); waited = true; }
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const bool ok = idx[u] >= 0;
      const uint32_t row = ok ? (((uint32_t)idx[u] << pshift) + (uint32_t)((tb + keyu[u]) & pmask)) : 0u;
      const uint32_t off = row * (uint32_t)(HKV * 64) + head_off;
      cp_async16(sK0 + stage * TILE8 + sou[u], kc + off, ok);
      cp_async16(sV0 + stage * TILE8 + sou[u], vc + off, ok);
    }
  };
  int pro[NSTAGE - 1][CPT];
  int nxt[CPT];
#pragma unroll
  for (int s = 0; s < NSTAGE - 1; ++s) load_idx(s, pro[s]);
  load_idx(NSTAGE - 1, nxt);
#pragma unroll
  for (int s = 0; s < NSTAGE - 1; ++s) {
    issue(s, s, pro[s]);
    cp_commit();
  }
  if (!waited) { PDL_WAIT(); waited = true; }

  uint32_t qa[MTW][2][4];
  int qpos[MTW][2];
#pragma unroll
  for (int i = 0; i < MTW; ++i) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int tok = 2 * (MTW * mg + i) + half;
      const bool rv = tok < L;
      qpos[i][half] = seq + tok;
      const uint8_t* qp = q8 + ((size_t)(b * L + (rv ? tok : 0)) * HQ + h * 8 + g) * 64;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const uint32_t lo4 = ld_after_wait_u32(qp + 32 * ks + 4 * t);
        const uint32_t hi4 = ld_after_wait_u32(qp + 32 * ks + 16 + 4 * t);
        qa[i][ks][half] = rv ? lo4 : 0u;
        qa[i][ks][2 + half] = rv ? hi4 : 0u;
      }
    }
  }

  float acc[MTW][9][4];
#pragma unroll
  for (int i = 0; i < MTW; ++i)
#pragma unroll
    for (int j = 0; j < 9; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  float m_r[MTW][2];
#pragma unroll
  for (int i = 0; i < MTW; ++i) m_r[i][0] = m_r[i][1] = -1e30f;

  const int kw = kp * 32;

  for (int it = 0; it < ntiles; ++it) {
    cp_wait<NSTAGE - 2>();
    __syncthreads();
    {
      const int nt_issue = it + NSTAGE - 1;
      issue(nt_issue, nt_issue % NSTAGE, nxt);
      cp_commit();
      load_idx(it + NSTAGE, nxt);
    }
    const int stage = it % NSTAGE;
    const uint32_t kS = sK0 + stage * TILE8, vS = sV0 + stage * TILE8;
    const int tb = lo + it * BN8;
    const bool need_mask = (tb + BN8 > hi) || (L > 1 && tb + BN8 - 1 > seq) || (W > 0 && L > 1 && tb <= seq + L - 1 - W);

    uint32_t kb[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) ldsm_x4(kb[nt], kS + swz(kw + 8 * nt + (lane & 7), lane >> 3));
    uint32_t vb0[8], vb1[8];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      uint32_t vr[4];
      ldsm_x4_t(vr, vS + swz(kw + lane, cc));
      vb0[2 * cc] = __byte_perm(vr[0], vr[1], 0x6420);
      vb1[2 * cc] = __byte_perm(vr[2], vr[3], 0x6420);
      vb0[2 * cc + 1] = __byte_perm(vr[0], vr[1], 0x7531);
      vb1[2 * cc + 1] = __byte_perm(vr[2], vr[3], 0x7531);
    }

#pragma unroll
    for (int i = 0; i < MTW; ++i) {
      float s[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
        mma_e4m3(s[nt], qa[i][0], kb[nt][0], kb[nt][1]);
        mma_e4m3(s[nt], qa[i][1], kb[nt][2], kb[nt][3]);
      }
      if (need_mask) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int half = r >> 1;
            const int key = tb + kw + 8 * nt + 2 * t + (r & 1);
            const int qp = qpos[i][half];
            const bool ok = key < hi && key <= qp && (W == 0 || key > qp - W);
            s[nt][r] = ok ? s[nt][r] : -1e37f;
          }
      }
      float rmax0 = -3e38f, rmax1 = -3e38f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        rmax0 = fmaxf(rmax0, fmaxf(s[nt][0], s[nt][1]));
        if (!ONEROW) rmax1 = fmaxf(rmax1, fmaxf(s[nt][2], s[nt][3]));
      }
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      const float mn0 = fmaxf(m_r[i][0], rmax0 * qc);
      const float alpha0 = ex2(m_r[i][0] - mn0);
      m_r[i][0] = mn0;
      float mn1 = m_r[i][1], alpha1 = 1.f;
      if (!ONEROW) {
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
        mn1 = fmaxf(m_r[i][1], rmax1 * qc);
        alpha1 = ex2(m_r[i][1] - mn1);
        m_r[i][1] = mn1;
      }
      const float off0 = LOG2_448 - mn0, off1 = LOG2_448 - mn1;
      uint32_t pe0[4], pe1[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        pe0[nt] = cvt_e4m3x2(ex2_h2(cvt_h2(fmaf(s[nt][0], qc, off0), fmaf(s[nt][1], qc, off0))));
        pe1[nt] = ONEROW ? 0u : cvt_e4m3x2(ex2_h2(cvt_h2(fmaf(s[nt][2], qc, off1), fmaf(s[nt][3], qc, off1))));
      }
      uint32_t pa[4];
      pa[0] = pe0[0] | (pe0[1] << 16);
      pa[1] = pe1[0] | (pe1[1] << 16);
      pa[2] = pe0[2] | (pe0[3] << 16);
      pa[3] = pe1[2] | (pe1[3] << 16);
      if (__any_sync(0xffffffffu, (alpha0 != 1.f) | (alpha1 != 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
          acc[i][j][0] *= alpha0;
          acc[i][j][1] *= alpha0;
          acc[i][j][2] *= alpha1;
          acc[i][j][3] *= alpha1;
        }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) mma_e4m3(acc[i][j], pa, vb0[j], vb1[j]);
      mma_e4m3(acc[i][8], pa, 0x38383838u, 0x38383838u);
    }
  }
  cp_wait<0>();
  __syncthreads();

  constexpr int NW = 4 * MG;
  constexpr int RW = MTW * 16;
  float* sm_acc = reinterpret_cast<float*>(smem);
  float* sm_m = sm_acc + NW * RW * 64;
  float* sm_l = sm_m + NW * RW;
#pragma unroll
  for (int i = 0; i < MTW; ++i) {
    if (t == 0) {
      sm_m[warp * RW + 16 * i + g] = m_r[i][0];
      sm_m[warp * RW + 16 * i + g + 8] = m_r[i][1];
      sm_l[warp * RW + 16 * i + g] = acc[i][8][0];
      sm_l[warp * RW + 16 * i + g + 8] = acc[i][8][2];
    }
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      float* r0 = sm_acc + (warp * RW + 16 * i + g) * 64 + 16 * cc + 4 * t;
      float* r1 = sm_acc + (warp * RW + 16 * i + g + 8) * 64 + 16 * cc + 4 * t;
      *reinterpret_cast<float4*>(r0) =
          make_float4(acc[i][2 * cc][0], acc[i][2 * cc + 1][0], acc[i][2 * cc][1], acc[i][2 * cc + 1][1]);
      *reinterpret_cast<float4*>(r1) =
          make_float4(acc[i][2 * cc][2], acc[i][2 * cc + 1][2], acc[i][2 * cc][3], acc[i][2 * cc + 1][3]);
    }
  }
  __syncthreads();
  for (int e = tid; e < rows_out * 16; e += NTHREADS) {
    const int r = e >> 4, d4 = (e & 15) * 4;
    const int mtile = r >> 4;
    const int grp = mtile / MTW;
    const int lr = (mtile % MTW) * 16 + (r & 15);
    float mx = -1e30f;
#pragma unroll
    for (int w = 0; w < 4; ++w) mx = fmaxf(mx, sm_m[(grp * 4 + w) * RW + lr]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float ls = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int ww = grp * 4 + w;
      const float wt = ex2(sm_m[ww * RW + lr] - mx);
      const float4 a = *reinterpret_cast<const float4*>(sm_acc + (ww * RW + lr) * 64 + d4);
      o.x += wt * a.x; o.y += wt * a.y; o.z += wt * a.z; o.w += wt * a.w;
      ls += wt * sm_l[ww * RW + lr];
    }
    *reinterpret_cast<float4*>(pacc_blk + (size_t)r * 64 + d4) = o;
    if (d4 == 0) { pm_blk[r] = mx; pl_blk[r] = ls; }
  }
}

template <int NSTAGE, int MTW, int MG, bool ONEROW>
void launch8(const at::Tensor& q8, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& pt, const at::Tensor& seqlens,
             const at::Tensor& kscale, const at::Tensor& pacc, const at::Tensor& pm, const at::Tensor& pl, int64_t L,
             int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c) {
  const int pipe = NSTAGE * 2 * TILE8;
  const int merge = 4 * MG * (MTW * 16) * 64 * 4 + 2 * 4 * MG * (MTW * 16) * 4;
  const int smem = pipe > merge ? pipe : merge;
  auto kfn = attn8_kernel<NSTAGE, MTW, MG, ONEROW>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  dim3 grid(NC * HKV, B, 1);
  launch_pdl(kfn, grid, dim3(128 * MG), smem,
      reinterpret_cast<const uint8_t*>(q8.data_ptr()), reinterpret_cast<const uint8_t*>(kc.data_ptr()),
      reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seqlens.data_ptr<int>(), kscale.data_ptr<float>(),
      pacc.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)L, (int)HQ, (int)HKV, (int)P,
      (int)W, (int)NC, (int)BLOCK_M, (float)qk_c);
}

template <int NSTAGE, int MTW, int MG, bool ONEROW>
__global__ void __launch_bounds__(128 * MG + 32, (MG >= 2 ? (4 / MG) : MINB8_CFG))
attn8pc_kernel(const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
               const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
               float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl, int stride_pt, int L, int HQ,
               int HKV, int P, int W, int NC, int BLOCK_M, float qk_c) {
  constexpr int NTHREADS = 128 * MG;
  constexpr int NWC = 4 * MG;
  constexpr int PIPE = NSTAGE * 2 * TILE8;
  constexpr int MERGE = 4 * MG * (MTW * 16) * 64 * 4 + 2 * 4 * MG * (MTW * 16) * 4;
  constexpr int REGION = PIPE > MERGE ? PIPE : MERGE;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mg = warp >> 2, kp = warp & 3;
  const int c = blockIdx.x / HKV, h = blockIdx.x % HKV, b = blockIdx.y;
  const int seq = seqlens[b];
  const int last = seq + L;
  const int first = W > 0 ? max(seq - W + 1, 0) : 0;
  const int chunk = ((last - first + NC - 1) / NC + BN8 - 1) / BN8 * BN8;
  const int lo = first + c * chunk;
  const int hi = min(lo + chunk, last);
  const int ntiles = lo < hi ? (hi - lo + BN8 - 1) / BN8 : 0;
  const int rows_out = L * 8;
  float* pacc_blk = pacc + (size_t)(((b * HKV + h) * NC + c) * BLOCK_M) * 64;
  float* pm_blk = pm + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  float* pl_blk = pl + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;

  if (ntiles == 0) {
    for (int i = tid; i < rows_out * 64; i += NTHREADS + 32) pacc_blk[i] = 0.f;
    if (tid < rows_out) { pm_blk[tid] = -1e30f; pl_blk[tid] = 0.f; }
    return;
  }
  const uint32_t sK0 = smem_u32(smem), sV0 = sK0 + NSTAGE * TILE8;
  const uint32_t bar_full = sK0 + REGION, bar_empty = bar_full + NSTAGE * 8;
  if (tid == 0) {
    for (int s_ = 0; s_ < NSTAGE; ++s_) {
      mbar_init(bar_full + s_ * 8, 32);
      mbar_init(bar_empty + s_ * 8, NWC);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  float acc[MTW][9][4];
  float m_r[MTW][2];
  if (warp == NWC) {
    const int pshift = __ffs(P) - 1;
    const int pmask = P - 1;
    const int* pt_b = pt + (size_t)b * stride_pt;
    const uint32_t head_off = (uint32_t)(h * 64);
    int cur[4], nx[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int pos = lo + lane + 32 * u;
      cur[u] = pos < hi ? ldg_pt(pt_b + (pos >> pshift)) : -1;
    }
    for (int j = 0; j < ntiles; ++j) {
      const int tb = lo + j * BN8;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int pos = tb + BN8 + lane + 32 * u;
        nx[u] = (j + 1 < ntiles && pos < hi) ? ldg_pt(pt_b + (pos >> pshift)) : -1;
      }
      const int stg = j % NSTAGE;
      if (j >= NSTAGE) mbar_wait(bar_empty + stg * 8, ((j / NSTAGE) - 1) & 1);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int key = lane + 32 * u;
        const bool ok = cur[u] >= 0;
        const uint32_t row = ok ? (((uint32_t)cur[u] << pshift) + (uint32_t)((tb + key) & pmask)) : 0u;
        const uint32_t off = row * (uint32_t)(HKV * 64) + head_off;
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
          const uint32_t so = swz(key, ch);
          cp_async16(sK0 + stg * TILE8 + so, kc + off + ch * 16, ok);
          cp_async16(sV0 + stg * TILE8 + so, vc + off + ch * 16, ok);
        }
      }
      mbar_cp_arrive(bar_full + stg * 8);
#pragma unroll
      for (int u = 0; u < 4; ++u) cur[u] = nx[u];
    }
  } else {
    const float qc = qk_c * kscale[0];
    uint32_t qa[MTW][2][4];
    int qpos[MTW][2];
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int tok = 2 * (MTW * mg + i) + half;
        const bool rv = tok < L;
        qpos[i][half] = seq + tok;
        const uint8_t* qp = q8 + ((size_t)(b * L + (rv ? tok : 0)) * HQ + h * 8 + g) * 64;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const uint32_t lo4 = *reinterpret_cast<const uint32_t*>(qp + 32 * ks + 4 * t);
          const uint32_t hi4 = *reinterpret_cast<const uint32_t*>(qp + 32 * ks + 16 + 4 * t);
          qa[i][ks][half] = rv ? lo4 : 0u;
          qa[i][ks][2 + half] = rv ? hi4 : 0u;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
#pragma unroll
      for (int j = 0; j < 9; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
      m_r[i][0] = m_r[i][1] = -1e30f;
    }
    const int kw = kp * 32;

    for (int it = 0; it < ntiles; ++it) {
      const int stage = it % NSTAGE;
      mbar_wait(bar_full + stage * 8, (it / NSTAGE) & 1);
      const uint32_t kS = sK0 + stage * TILE8, vS = sV0 + stage * TILE8;
      const int tb = lo + it * BN8;
      const bool need_mask = (tb + BN8 > hi) || (L > 1 && tb + BN8 - 1 > seq) || (W > 0 && L > 1 && tb <= seq + L - 1 - W);

      uint32_t kb[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) ldsm_x4(kb[nt], kS + swz(kw + 8 * nt + (lane & 7), lane >> 3));
      uint32_t vb0[8], vb1[8];
#pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        uint32_t vr[4];
        ldsm_x4_t(vr, vS + swz(kw + lane, cc));
        vb0[2 * cc] = __byte_perm(vr[0], vr[1], 0x6420);
        vb1[2 * cc] = __byte_perm(vr[2], vr[3], 0x6420);
        vb0[2 * cc + 1] = __byte_perm(vr[0], vr[1], 0x7531);
        vb1[2 * cc + 1] = __byte_perm(vr[2], vr[3], 0x7531);
      }
#pragma unroll
      for (int i = 0; i < MTW; ++i) {
        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
          mma_e4m3(s[nt], qa[i][0], kb[nt][0], kb[nt][1]);
          mma_e4m3(s[nt], qa[i][1], kb[nt][2], kb[nt][3]);
        }
        if (need_mask) {
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int half = r >> 1;
              const int key = tb + kw + 8 * nt + 2 * t + (r & 1);
              const int qp = qpos[i][half];
              const bool ok = key < hi && key <= qp && (W == 0 || key > qp - W);
              s[nt][r] = ok ? s[nt][r] : -1e37f;
            }
        }
        float rmax0 = -3e38f, rmax1 = -3e38f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          rmax0 = fmaxf(rmax0, fmaxf(s[nt][0], s[nt][1]));
          if (!ONEROW) rmax1 = fmaxf(rmax1, fmaxf(s[nt][2], s[nt][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        const float mn0 = fmaxf(m_r[i][0], rmax0 * qc);
        const float alpha0 = ex2(m_r[i][0] - mn0);
        m_r[i][0] = mn0;
        float mn1 = m_r[i][1], alpha1 = 1.f;
        if (!ONEROW) {
          rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
          rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
          mn1 = fmaxf(m_r[i][1], rmax1 * qc);
          alpha1 = ex2(m_r[i][1] - mn1);
          m_r[i][1] = mn1;
        }
        const float off0 = LOG2_448 - mn0, off1 = LOG2_448 - mn1;
        uint32_t pe0[4], pe1[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          pe0[nt] = cvt_e4m3x2(ex2_h2(cvt_h2(fmaf(s[nt][0], qc, off0), fmaf(s[nt][1], qc, off0))));
          pe1[nt] = ONEROW ? 0u : cvt_e4m3x2(ex2_h2(cvt_h2(fmaf(s[nt][2], qc, off1), fmaf(s[nt][3], qc, off1))));
        }
        uint32_t pa[4];
        pa[0] = pe0[0] | (pe0[1] << 16);
        pa[1] = pe1[0] | (pe1[1] << 16);
        pa[2] = pe0[2] | (pe0[3] << 16);
        pa[3] = pe1[2] | (pe1[3] << 16);
        if (__any_sync(0xffffffffu, (alpha0 != 1.f) | (alpha1 != 1.f))) {
#pragma unroll
          for (int j = 0; j < 9; ++j) {
            acc[i][j][0] *= alpha0;
            acc[i][j][1] *= alpha0;
            acc[i][j][2] *= alpha1;
            acc[i][j][3] *= alpha1;
          }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) mma_e4m3(acc[i][j], pa, vb0[j], vb1[j]);
        mma_e4m3(acc[i][8], pa, 0x38383838u, 0x38383838u);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_empty + stage * 8);
    }
  }
  __syncthreads();

  if (warp < NWC) {
    constexpr int NW = 4 * MG;
    constexpr int RW = MTW * 16;
    float* sm_acc = reinterpret_cast<float*>(smem);
    float* sm_m = sm_acc + NW * RW * 64;
    float* sm_l = sm_m + NW * RW;
#pragma unroll
    for (int i = 0; i < MTW; ++i) {
      if (t == 0) {
        sm_m[warp * RW + 16 * i + g] = m_r[i][0];
        sm_m[warp * RW + 16 * i + g + 8] = m_r[i][1];
        sm_l[warp * RW + 16 * i + g] = acc[i][8][0];
        sm_l[warp * RW + 16 * i + g + 8] = acc[i][8][2];
      }
#pragma unroll
      for (int cc = 0; cc < 4; ++cc) {
        float* r0 = sm_acc + (warp * RW + 16 * i + g) * 64 + 16 * cc + 4 * t;
        float* r1 = sm_acc + (warp * RW + 16 * i + g + 8) * 64 + 16 * cc + 4 * t;
        *reinterpret_cast<float4*>(r0) =
            make_float4(acc[i][2 * cc][0], acc[i][2 * cc + 1][0], acc[i][2 * cc][1], acc[i][2 * cc + 1][1]);
        *reinterpret_cast<float4*>(r1) =
            make_float4(acc[i][2 * cc][2], acc[i][2 * cc + 1][2], acc[i][2 * cc][3], acc[i][2 * cc + 1][3]);
      }
    }
  }
  __syncthreads();
  if (warp < NWC) {
    constexpr int NW = 4 * MG;
    constexpr int RW = MTW * 16;
    const float* sm_acc = reinterpret_cast<const float*>(smem);
    const float* sm_m = sm_acc + NW * RW * 64;
    const float* sm_l = sm_m + NW * RW;
    for (int e = tid; e < rows_out * 16; e += NTHREADS) {
      const int r = e >> 4, d4 = (e & 15) * 4;
      const int mtile = r >> 4;
      const int grp = mtile / MTW;
      const int lr = (mtile % MTW) * 16 + (r & 15);
      float mx = -1e30f;
#pragma unroll
      for (int w = 0; w < 4; ++w) mx = fmaxf(mx, sm_m[(grp * 4 + w) * RW + lr]);
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      float ls = 0.f;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const int ww = grp * 4 + w;
        const float wt = ex2(sm_m[ww * RW + lr] - mx);
        const float4 a = *reinterpret_cast<const float4*>(sm_acc + (ww * RW + lr) * 64 + d4);
        o.x += wt * a.x; o.y += wt * a.y; o.z += wt * a.z; o.w += wt * a.w;
        ls += wt * sm_l[ww * RW + lr];
      }
      *reinterpret_cast<float4*>(pacc_blk + (size_t)r * 64 + d4) = o;
      if (d4 == 0) { pm_blk[r] = mx; pl_blk[r] = ls; }
    }
  }
}

template <int NSTAGE, int MTW, int MG, bool ONEROW>
void launch8pc(const at::Tensor& q8, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& pt, const at::Tensor& seqlens,
               const at::Tensor& kscale, const at::Tensor& pacc, const at::Tensor& pm, const at::Tensor& pl, int64_t L,
               int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c) {
  const int pipe = NSTAGE * 2 * TILE8;
  const int merge = 4 * MG * (MTW * 16) * 64 * 4 + 2 * 4 * MG * (MTW * 16) * 4;
  const int smem = (pipe > merge ? pipe : merge) + 2 * NSTAGE * 8 + 64;
  auto kfn = attn8pc_kernel<NSTAGE, MTW, MG, ONEROW>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  dim3 grid(NC * HKV, B, 1);
  kfn<<<grid, 128 * MG + 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(q8.data_ptr()), reinterpret_cast<const uint8_t*>(kc.data_ptr()),
      reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seqlens.data_ptr<int>(), kscale.data_ptr<float>(),
      pacc.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)L, (int)HQ, (int)HKV, (int)P,
      (int)W, (int)NC, (int)BLOCK_M, (float)qk_c);
}

__device__ __forceinline__ void wgmma_e4m3_m64n128k32(float (&d)[64], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_e4m3_m64n64k32(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_e4m3_m64n64k32_h(uint32_t (&d)[16], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_e4m3_m64n128k32_h(uint32_t (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hsub2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ void wgmma_f16_m64n64k16_ra(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                         uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ uint64_t wgd(uint32_t addr, uint32_t layout, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | ((uint64_t)layout << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

#ifdef WG_TIME
__device__ long long g_wgtime[8];
__device__ long long g_wg3ev[8 * 64];
#endif
#ifndef WG_BN_CFG
#define WG_BN_CFG 64
#endif
#ifndef WG_S16
#define WG_S16 1
#endif
#if WG_S16
#define WG_M_OUT(m) ((m) * qc)
#else
#define WG_M_OUT(m) (m)
#endif
#ifndef WG_PV_OVERLAP
#define WG_PV_OVERLAP 0
#endif
#ifndef WG2
#ifndef WG2H
#define WG2H 0
#endif
#ifndef WG3
#define WG3 0
#endif
#define WG2 1
#endif
#ifndef WG_MINB_CFG
#define WG_MINB_CFG 5
#endif
constexpr int WG_BN = WG_BN_CFG;
constexpr int WG_NJ = WG_BN / 8;
constexpr int WG_NKC = WG_BN / 16;
#if WG_BN_CFG == 64
#define WG_S_MMA wgmma_e4m3_m64n64k32
#define WG_S_MMA16 wgmma_e4m3_m64n64k32_h
#else
#define WG_S_MMA wgmma_e4m3_m64n128k32
#define WG_S_MMA16 wgmma_e4m3_m64n128k32_h
#endif
constexpr int WG_TILE = WG_BN * 64;
constexpr int WG_VH = WG_BN * 128;

template <int NSTAGE>
__global__ void __launch_bounds__(128, WG_MINB_CFG)
attnwg_kernel(const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
              const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
              float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl, int stride_pt, int L, int HQ, int HKV,
              int P, int W, int NC, int BLOCK_M, float qk_c, int sb) {
  constexpr int CPT = (WG_BN * 4) / 128;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (base - raw);
  const uint32_t sQ = base, sVH0 = sQ + 4096, sK0 = sVH0 + 2 * WG_VH, sV0 = sK0 + NSTAGE * WG_TILE;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = blockIdx.x / HKV, h = blockIdx.x % HKV, b = blockIdx.y;
  const int seq = max(seqlens[b] - sb, 0);
  const int last = seq + L;
  const int first = W > 0 ? max(seq - W + 1, 0) : 0;
  const int chunk = ((last - first + NC - 1) / NC + WG_BN - 1) / WG_BN * WG_BN;
  const int lo = first + c * chunk;
  const int hi = min(lo + chunk, last);
  const int ntiles = lo < hi ? (hi - lo + WG_BN - 1) / WG_BN : 0;
  const int rows_out = L * 8;
  float* pacc_blk = pacc + (size_t)(((b * HKV + h) * NC + c) * BLOCK_M) * 64;
  float* pm_blk = pm + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  float* pl_blk = pl + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  if (ntiles == 0) {
    PDL_WAIT();
    for (int i = tid; i < rows_out * 64; i += 128) pacc_blk[i] = 0.f;
    if (tid < rows_out) { pm_blk[tid] = -1e30f; pl_blk[tid] = 0.f; }
    return;
  }
  PDL_TRIGGER();
  bool waited = false;
  const float qc = qk_c * kscale[0];
  const uint32_t qc2 = pack_half2(qc, qc);

  const int ch_p = tid & 3;
  const int pshift = __ffs(P) - 1;
  const int pmask = P - 1;
  const int* pt_b = pt + (size_t)b * stride_pt;
  const uint32_t head_off = (uint32_t)(h * 64 + ch_p * 16);
  const int ktid = tid >> 2;
  const uint32_t sou0 = swz(ktid, ch_p);
  auto load_idx = [&](int tile, int (&idx)[CPT]) {
    const int tb = lo + tile * WG_BN;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const int pos = tb + ktid + 32 * u;
      idx[u] = (tile < ntiles && pos < hi) ? ldg_pt(pt_b + (pos >> pshift)) : -1;
    }
  };
  auto issue = [&](int tile, int stage, const int (&idx)[CPT]) {
    const int tb = lo + tile * WG_BN;
    if (!waited && PDL_GATE(tb + WG_BN > seq)) { PDL_WAIT(); waited = true; }
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const bool ok = idx[u] >= 0;
      const uint32_t row = ok ? (((uint32_t)idx[u] << pshift) + (uint32_t)((tb + ktid + 32 * u) & pmask)) : 0u;
      const uint32_t off = row * (uint32_t)(HKV * 64) + head_off;
      cp_async16(sK0 + stage * WG_TILE + sou0 + 2048 * u, kc + off, ok);
      cp_async16(sV0 + stage * WG_TILE + sou0 + 2048 * u, vc + off, ok);
    }
  };
  int pro[NSTAGE - 1][CPT];
  int nxt[CPT];
#pragma unroll
  for (int s_ = 0; s_ < NSTAGE - 1; ++s_) load_idx(s_, pro[s_]);
  load_idx(NSTAGE - 1, nxt);
#pragma unroll
  for (int s_ = 0; s_ < NSTAGE - 1; ++s_) {
    issue(s_, s_, pro[s_]);
    cp_commit();
  }

  if (!waited) { PDL_WAIT(); waited = true; }
  for (int q = tid; q < 256; q += 128) {
    const int r = q >> 2, ch = q & 3;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < rows_out) v = ld_after_wait_v4(q8 + ((size_t)(b * L + (r >> 3)) * HQ + h * 8 + (r & 7)) * 64 + 16 * ch);
    *reinterpret_cast<uint4*>(smem + (sQ - base) + swz(r, ch)) = v;
  }

  const int r0 = 16 * warp + g, r1 = r0 + 8;
  const int qp0 = seq + (r0 >> 3), qp1 = seq + (r1 >> 3);
  const bool warp_active = 16 * warp < rows_out;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const uint64_t dq = wgd(sQ, 2, 16, 512), dq2 = dq + 2;
  uint64_t dk_cur = wgd(sK0, 2, 16, 512), dk_cur2 = dk_cur + 2;

#ifdef WG_TIME
  long long tph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  long long tlast = clock64();
#define TPH(i) { long long tn = clock64(); tph[i] += tn - tlast; tlast = tn; }
#else
#define TPH(i)
#endif
  for (int it = 0; it < ntiles; ++it) {
    TPH(7)
    cp_wait<NSTAGE - 2>();
    fence_async_smem();
    __syncthreads();
    TPH(0)
    {
      const int nt_issue = it + NSTAGE - 1;
      issue(nt_issue, nt_issue % NSTAGE, nxt);
      cp_commit();
      load_idx(it + NSTAGE, nxt);
    }
    TPH(1)
    const int stage = it % NSTAGE;
    const uint32_t kS = sK0 + stage * WG_TILE, vS = sV0 + stage * WG_TILE;
    const int tb = lo + it * WG_BN;
    const bool need_mask = (tb + WG_BN > hi) || (L > 1 && tb + WG_BN - 1 > seq) || (W > 0 && L > 1 && tb <= seq + L - 1 - W);

#if WG_S16
    uint32_t sc16[WG_NJ * 2];
    wg_fence();
    WG_S_MMA16(sc16, dq, dk_cur, 0);
    WG_S_MMA16(sc16, dq2, dk_cur2, 1);
    wg_commit();
#else
    float sc[WG_NJ * 4];
    wg_fence();
    WG_S_MMA(sc, dq, dk_cur, 0);
    WG_S_MMA(sc, dq2, dk_cur2, 1);
    wg_commit();
#endif

    const uint32_t sVH = sVH0 + (it & 1) * WG_VH;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const int item = tid + 128 * u;
      const int key = item >> 2, cch = item & 3;
      uint4 v;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(vS + swz(key, cch)));
      uint4 h0, h1;
      h0.x = e4m3x2_to_f16x2(v.x); h0.y = e4m3x2_to_f16x2(v.x >> 16); h0.z = e4m3x2_to_f16x2(v.y); h0.w = e4m3x2_to_f16x2(v.y >> 16);
      h1.x = e4m3x2_to_f16x2(v.z); h1.y = e4m3x2_to_f16x2(v.z >> 16); h1.z = e4m3x2_to_f16x2(v.w); h1.w = e4m3x2_to_f16x2(v.w >> 16);
      const uint32_t a0 = sVH + key * 128 + (((2 * cch) ^ (key & 7)) << 4);
      const uint32_t a1 = sVH + key * 128 + (((2 * cch + 1) ^ (key & 7)) << 4);
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a0), "r"(h0.x), "r"(h0.y), "r"(h0.z), "r"(h0.w));
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a1), "r"(h1.x), "r"(h1.y), "r"(h1.z), "r"(h1.w));
    }
    fence_async_smem();
    __syncthreads();
    TPH(2)
    wg_wait0();
#if WG_S16
#pragma unroll
    for (int i = 0; i < WG_NJ * 2; ++i) asm volatile("" : "+r"(sc16[i])::"memory");
#else
#pragma unroll
    for (int i = 0; i < WG_NJ * 4; ++i) asm volatile("" : "+f"(sc[i])::"memory");
#endif
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i])::"memory");

    TPH(3)
    uint32_t pk[WG_NJ][2];
    float alpha0 = 1.f, alpha1 = 1.f;
#if WG_S16
    if (warp_active) {
      if (need_mask) {
#pragma unroll
        for (int j = 0; j < WG_NJ; ++j) {
          uint32_t mk0 = 0u, mk1 = 0u;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = tb + 8 * j + 2 * t + (e & 1);
            const int qp = (e >> 1) ? qp1 : qp0;
            const bool ok = key < hi && key <= qp && (W == 0 || key > qp - W);
            if (e >> 1) mk1 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
            else mk0 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
          }
          sc16[2 * j] = (sc16[2 * j] & mk0) | (~mk0 & 0xFC00FC00u);
          sc16[2 * j + 1] = (sc16[2 * j + 1] & mk1) | (~mk1 & 0xFC00FC00u);
        }
      }
      uint32_t x0 = 0xFC00FC00u, x1 = 0xFC00FC00u;
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) {
        x0 = hmax2(x0, sc16[2 * j]);
        x1 = hmax2(x1, sc16[2 * j + 1]);
      }
      const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&x0));
      const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&x1));
      float rm0 = fmaxf(f0.x, f0.y), rm1 = fmaxf(f1.x, f1.y);
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
      const float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
      alpha0 = ex2((m0 - mn0) * qc);
      alpha1 = ex2((m1 - mn1) * qc);
      m0 = mn0;
      m1 = mn1;
      const uint32_t mb0 = pack_half2(fmaxf(mn0, -60000.f), fmaxf(mn0, -60000.f));
      const uint32_t mb1 = pack_half2(fmaxf(mn1, -60000.f), fmaxf(mn1, -60000.f));
      uint32_t ls0 = 0u, ls1 = 0u;
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) {
        pk[j][0] = ex2_h2(hmul2(hsub2(sc16[2 * j], mb0), qc2));
        pk[j][1] = ex2_h2(hmul2(hsub2(sc16[2 * j + 1], mb1), qc2));
        ls0 = hadd2(ls0, pk[j][0]);
        ls1 = hadd2(ls1, pk[j][1]);
      }
      const float2 g0 = __half22float2(*reinterpret_cast<__half2*>(&ls0));
      const float2 g1 = __half22float2(*reinterpret_cast<__half2*>(&ls1));
      l0 = l0 * alpha0 + g0.x + g0.y;
      l1 = l1 * alpha1 + g1.x + g1.y;
    } else {
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) pk[j][0] = pk[j][1] = 0u;
    }
#else
    if (warp_active) {
      if (need_mask) {
#pragma unroll
        for (int j = 0; j < WG_NJ; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = tb + 8 * j + 2 * t + (e & 1);
            const int qp = (e >> 1) ? qp1 : qp0;
            const bool ok = key < hi && key <= qp && (W == 0 || key > qp - W);
            sc[4 * j + e] = ok ? sc[4 * j + e] : -1e37f;
          }
      }
      float rm0 = -3e38f, rm1 = -3e38f;
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) {
        rm0 = fmaxf(rm0, fmaxf(sc[4 * j], sc[4 * j + 1]));
        rm1 = fmaxf(rm1, fmaxf(sc[4 * j + 2], sc[4 * j + 3]));
      }
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
      const float mn0 = fmaxf(m0, rm0 * qc), mn1 = fmaxf(m1, rm1 * qc);
      alpha0 = ex2(m0 - mn0);
      alpha1 = ex2(m1 - mn1);
      m0 = mn0;
      m1 = mn1;
      uint32_t ls0 = 0u, ls1 = 0u;
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) {
        pk[j][0] = ex2_h2(cvt_h2(fmaf(sc[4 * j], qc, -mn0), fmaf(sc[4 * j + 1], qc, -mn0)));
        pk[j][1] = ex2_h2(cvt_h2(fmaf(sc[4 * j + 2], qc, -mn1), fmaf(sc[4 * j + 3], qc, -mn1)));
        ls0 = hadd2(ls0, pk[j][0]);
        ls1 = hadd2(ls1, pk[j][1]);
      }
      const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&ls0));
      const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&ls1));
      l0 = l0 * alpha0 + f0.x + f0.y;
      l1 = l1 * alpha1 + f1.x + f1.y;
    } else {
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) pk[j][0] = pk[j][1] = 0u;
    }
#endif
    if (__any_sync(0xffffffffu, (alpha0 != 1.f) | (alpha1 != 1.f))) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= alpha0;
        o[4 * j + 1] *= alpha0;
        o[4 * j + 2] *= alpha1;
        o[4 * j + 3] *= alpha1;
      }
    }

    TPH(4)
    dk_cur = wgd(sK0 + ((it + 1) % NSTAGE) * WG_TILE, 2, 16, 512);
    dk_cur2 = dk_cur + 2;
    wg_fence();
#pragma unroll
    for (int kc2 = 0; kc2 < WG_NKC; ++kc2)
      wgmma_f16_m64n64k16_ra(o, pk[2 * kc2][0], pk[2 * kc2][1], pk[2 * kc2 + 1][0], pk[2 * kc2 + 1][1],
                             wgd(sVH + kc2 * 2048, 1, 8192, 1024), 1);
    wg_commit();
#if WG_PV_OVERLAP
#else
    wg_wait0();
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i])::"memory");
#endif
    TPH(5)
  }
  wg_wait0();
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i])::"memory");
  cp_wait<0>();
#ifdef WG_TIME
  if (tid == 0 && blockIdx.x == 3 && blockIdx.y == 3) for (int i = 0; i < 8; ++i) g_wgtime[i] = tph[i];
#endif

  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  if (r0 < rows_out) {
    if (t == 0) { pm_blk[r0] = WG_M_OUT(m0); pl_blk[r0] = l0; }
#pragma unroll
    for (int j = 0; j < 8; ++j) *reinterpret_cast<float2*>(pacc_blk + (size_t)r0 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j], o[4 * j + 1]);
  }
  if (r1 < rows_out) {
    if (t == 0) { pm_blk[r1] = WG_M_OUT(m1); pl_blk[r1] = l1; }
#pragma unroll
    for (int j = 0; j < 8; ++j) *reinterpret_cast<float2*>(pacc_blk + (size_t)r1 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2], o[4 * j + 3]);
  }
}

__device__ __forceinline__ void wgmma_f16_m64n8k16_ra(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ void cp_async16_zfill(uint32_t dst, const void* src, bool ignore) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n cp.async.cg.shared.global" CP_PF_QUAL " [%0], [%1], 16, p;\n}\n" ::"r"(dst), "l"(src), "r"((int)ignore));
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

#ifndef WG2_MINB
#define WG2_MINB 5
#endif

#ifndef WG2_NS
#define WG2_NS 2
#endif
#ifndef WG2_PFD
#define WG2_PFD 0
#endif
constexpr int WG2_NSTAGE_FIXED = WG2_NS;

__device__ unsigned long long g_wg2ts[1024 * 32];
__device__ __forceinline__ void pf_l2_slice(const char* base, size_t total, size_t idx, size_t n) {
  const size_t per = ((total / n) + 127) & ~(size_t)127;
  const size_t lo = idx * per;
  if (lo >= total) return;
  const size_t hi = min(lo + per, total);
  for (size_t o = lo; o < hi; o += 32768) {
    const size_t nb = min((size_t)32768, hi - o) & ~(size_t)15;
    if (nb) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + o), "r"((uint32_t)nb) : "memory");
  }
}
#define WG2TS(i) { if (ST && tid == 0) { unsigned long long tt_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tt_)); g_wg2ts[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 32 + (i)] = tt_; } }
#define WG2TP(it_, k_) { if (ST && tid == 0 && (it_) >= 1 && (it_) <= 2) { unsigned long long tt_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tt_)); g_wg2ts[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 32 + 16 + 5 * ((it_) - 1) + (k_)] = tt_; } }
template <int NS, int MINB, bool ST>
__global__ void __launch_bounds__(128, MINB)
attnwg2_kernel(const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
               const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
               float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl, int stride_pt, int L, int HQ, int HKV,
               int P, int W, int NC, int BLOCK_M, float qk_c, int sb, long long qlo_off, const char* pf, long long pfb, int pfpos) {
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (base - raw);
  const uint32_t sQ = base, sVH0 = sQ + 4096, sOne = sVH0 + 2 * 8192, sK0 = sOne + 512, sV0 = sK0 + NS * 4096, sQL = sV0 + NS * 4096;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = blockIdx.x / HKV, h = blockIdx.x % HKV, b = blockIdx.y;
  const int seq = max(seqlens[b] - sb, 0);
  const int last = seq + 8;
  const int first = W > 0 ? max(seq - W + 1, 0) : 0;
  const int chunk = ((last - first + NC - 1) / NC + 63) / 64 * 64;
  const int lo = first + c * chunk;
  const int hi = min(lo + chunk, last);
  const int ntiles = lo < hi ? (hi - lo + 63) / 64 : 0;
  WG2TS(0)
  float* pacc_blk = pacc + (size_t)(((b * HKV + h) * NC + c) * BLOCK_M) * 64;
  float* pm_blk = pm + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  float* pl_blk = pl + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  if (ntiles == 0) {
    PDL_WAIT();
    for (int i = tid; i < 64 * 64; i += 128) pacc_blk[i] = 0.f;
    if (tid < 64) { pm_blk[tid] = -1e30f; pl_blk[tid] = 0.f; }
    return;
  }
  PDL_TRIGGER();
  if (pfpos == 0 && pfb > 0 && tid == 0) pf_l2_slice(pf, (size_t)pfb, (size_t)blockIdx.x + (size_t)gridDim.x * blockIdx.y, (size_t)gridDim.x * gridDim.y);
  bool waited = false;
  const float qc = qk_c * kscale[0];
  const uint32_t qc2 = pack_half2(qc, qc);

  const int ch_p = tid & 3;
  const int ktid = tid >> 2;
  const int* ip = pt + (size_t)b * stride_pt + lo + ktid;
  const uint8_t* kp = kc + (h * 64 + ch_p * 16);
  const uint8_t* vp = vc + (h * 64 + ch_p * 16);
  const uint32_t row_bytes = (uint32_t)(HKV * 64);
  const uint32_t sd = swz(ktid, ch_p);
  int rem0 = hi - lo - ktid;
  auto load_idx = [&](int tile, int (&idx)[2]) {
    const int r = rem0 - tile * 64;
    idx[0] = r > 0 ? ldg_pt(ip + tile * 64) : -1;
    idx[1] = r > 32 ? ldg_pt(ip + tile * 64 + 32) : -1;
  };
  auto issue = [&](int tile, int stage, const int (&idx)[2]) {
    if (!waited && PDL_GATE(lo + tile * 64 + 64 > seq)) { PDL_WAIT(); waited = true; }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const bool ok = idx[u] >= 0;
      const size_t off = ok ? (size_t)((uint32_t)idx[u] * row_bytes) : 0;
      cp_async16_zfill(sK0 + stage * 4096 + sd + 2048 * u, kp + off, !ok);
      cp_async16_zfill(sV0 + stage * 4096 + sd + 2048 * u, vp + off, !ok);
    }
  };
  auto prefetch_rows = [&](const int (&idx)[2]) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (idx[u] >= 0) {
        const size_t off = (size_t)((uint32_t)idx[u] * row_bytes);
        if (ch_p == 0) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(kc + off));
        if (ch_p == 1) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(vc + off));
      }
    }
  };
  uint32_t vo[2];
  vo[0] = ktid * 128 + (((2 * ch_p) ^ (ktid & 7)) << 4);
  vo[1] = ktid * 128 + (((2 * ch_p + 1) ^ (ktid & 7)) << 4);
  auto widen = [&](int stage, uint32_t sVH) {
    uint4 v[2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "r"(sV0 + stage * 4096 + sd + 2048 * u));
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint4 h0, h1;
      h0.x = e4m3x2_to_f16x2(v[u].x); h0.y = e4m3x2_to_f16x2(v[u].x >> 16); h0.z = e4m3x2_to_f16x2(v[u].y); h0.w = e4m3x2_to_f16x2(v[u].y >> 16);
      h1.x = e4m3x2_to_f16x2(v[u].z); h1.y = e4m3x2_to_f16x2(v[u].z >> 16); h1.z = e4m3x2_to_f16x2(v[u].w); h1.w = e4m3x2_to_f16x2(v[u].w >> 16);
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sVH + vo[0] + 4096 * u), "r"(h0.x), "r"(h0.y), "r"(h0.z), "r"(h0.w));
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sVH + vo[1] + 4096 * u), "r"(h1.x), "r"(h1.y), "r"(h1.z), "r"(h1.w));
    }
  };
  asm volatile("" : "+r"(sd), "+r"(vo[0]), "+r"(vo[1]));
  {
    uint64_t ip_ = (uint64_t)ip, kp_ = (uint64_t)kp, vp_ = (uint64_t)vp;
    asm volatile("" : "+l"(ip_), "+l"(kp_), "+l"(vp_));
    ip = (const int*)ip_; kp = (const uint8_t*)kp_; vp = (const uint8_t*)vp_;
  }
  asm volatile("" : "+r"(rem0));
  int pro[NS - 1][2];
  int nxt[2];
#if WG2_PFD
  int nx2[2];
#endif
#pragma unroll
  for (int s_ = 0; s_ < NS - 1; ++s_) load_idx(s_, pro[s_]);
  load_idx(NS - 1, nxt);
#if WG2_PFD
  load_idx(NS, nx2);
#endif
#pragma unroll
  for (int s_ = 0; s_ < NS - 1; ++s_) {
    issue(s_, s_, pro[s_]);
    cp_commit();
  }

  WG2TS(1)
  if (!waited) { PDL_WAIT(); waited = true; }
  WG2TS(2)
  for (int q = tid; q < 256; q += 128) {
    const int r = q >> 2, ch = q & 3;
    const uint4 v = ld_after_wait_v4(q8 + ((size_t)(b * 8 + (r >> 3)) * HQ + h * 8 + (r & 7)) * 64 + 16 * ch);
    *reinterpret_cast<uint4*>(smem + (sQ - base) + swz(r, ch)) = v;
    if (qlo_off) *reinterpret_cast<uint4*>(smem + (sQL - base) + swz(r, ch)) = ld_after_wait_v4(q8 + qlo_off + ((size_t)(b * 8 + (r >> 3)) * HQ + h * 8 + (r & 7)) * 64 + 16 * ch);
  }
  *reinterpret_cast<uint32_t*>(smem + (sOne - base) + 4 * tid) = 0x3C003C00u;
  WG2TS(3)

  const int r0 = 16 * warp + g, r1 = r0 + 8;
  const int qp0 = seq + (r0 >> 3), qp1 = seq + (r1 >> 3);
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float ls[4] = {0.f, 0.f, 0.f, 0.f};
  float m0 = -1e30f, m1 = -1e30f;
  uint64_t dq = wgd(sQ, 2, 16, 512);
  uint64_t dk0 = wgd(sK0, 2, 16, 512);
  uint64_t dv0 = wgd(sVH0, 1, 8192, 1024);
  uint64_t d_one = wgd(sOne, 0, 128, 256);
  uint64_t dql = wgd(sQL, 2, 16, 512);
  asm volatile("" : "+l"(dq), "+l"(dk0), "+l"(dv0), "+l"(d_one), "+l"(dql));
  const uint64_t dq2 = dq + 2, dql2 = dql + 2;

  cp_wait<NS - 2>();
  widen(0, sVH0);
  fence_async_smem();
  __syncthreads();
  WG2TS(4)

  const int tb_hi = min(hi - 64, seq - 63);
  const int tb_lo = W > 0 ? seq + 8 - W : -0x40000000;

  auto step = [&](int PAR, int it) {
    const int tb = lo + it * 64;
    const int stage = it % NS;
    {
      issue(it + NS - 1, (it + NS - 1) % NS, nxt);
      cp_commit();
#if WG2_PFD
      prefetch_rows(nx2);
      nxt[0] = nx2[0];
      nxt[1] = nx2[1];
      load_idx(it + NS + 1, nx2);
#else
      load_idx(it + NS, nxt);
#endif
    }
    uint32_t sc16[16];
    {
      const uint64_t dk = dk0 + (uint64_t)(stage * 256);
      wg_fence();
      wgmma_e4m3_m64n64k32_h(sc16, dq, dk, 0);
      wgmma_e4m3_m64n64k32_h(sc16, dq2, dk + 2, 1);
      if (qlo_off) {
        wgmma_e4m3_m64n64k32_h(sc16, dql, dk, 1);
        wgmma_e4m3_m64n64k32_h(sc16, dql2, dk + 2, 1);
      }
      wg_commit();
      wg_wait0();
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(sc16[i])::"memory");

    if (tb < tb_lo || tb > tb_hi) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t mk0 = 0u, mk1 = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int key = tb + 8 * j + 2 * t + (e & 1);
          const int qp = (e >> 1) ? qp1 : qp0;
          const bool ok = key < hi && key <= qp && (W == 0 || key > qp - W);
          if (e >> 1) mk1 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
          else mk0 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
        }
        sc16[2 * j] = (sc16[2 * j] & mk0) | (~mk0 & 0xFC00FC00u);
        sc16[2 * j + 1] = (sc16[2 * j + 1] & mk1) | (~mk1 & 0xFC00FC00u);
      }
    }
    uint32_t x0 = 0xFC00FC00u, x1 = 0xFC00FC00u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x0 = hmax2(x0, sc16[2 * j]);
      x1 = hmax2(x1, sc16[2 * j + 1]);
    }
    const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&x0));
    const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&x1));
    float rm0 = fmaxf(f0.x, f0.y), rm1 = fmaxf(f1.x, f1.y);
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
    const float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
    const float alpha0 = ex2((m0 - mn0) * qc), alpha1 = ex2((m1 - mn1) * qc);
    m0 = mn0;
    m1 = mn1;
    const float nb0 = -fmaxf(mn0, -60000.f) * qc, nb1 = -fmaxf(mn1, -60000.f) * qc;
    const uint32_t nm0 = pack_half2(nb0, nb0), nm1 = pack_half2(nb1, nb1);
    uint32_t pk[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pk[j][0] = ex2_h2(hfma2(sc16[2 * j], qc2, nm0));
      pk[j][1] = ex2_h2(hfma2(sc16[2 * j + 1], qc2, nm1));
    }
    if (__any_sync(0xffffffffu, (alpha0 != 1.f) | (alpha1 != 1.f))) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= alpha0;
        o[4 * j + 1] *= alpha0;
        o[4 * j + 2] *= alpha1;
        o[4 * j + 3] *= alpha1;
      }
      ls[0] *= alpha0; ls[1] *= alpha0; ls[2] *= alpha1; ls[3] *= alpha1;
    }

    {
      const uint64_t dv = dv0 + (uint64_t)(PAR * 512);
      wg_fence();
#pragma unroll
      for (int kc2 = 0; kc2 < 4; ++kc2) {
        wgmma_f16_m64n64k16_ra(o, pk[2 * kc2][0], pk[2 * kc2][1], pk[2 * kc2 + 1][0], pk[2 * kc2 + 1][1], dv + (uint64_t)(kc2 * 128), 1);
        wgmma_f16_m64n8k16_ra(ls, pk[2 * kc2][0], pk[2 * kc2][1], pk[2 * kc2 + 1][0], pk[2 * kc2 + 1][1], d_one, 1);
      }
      wg_commit();
    }
    if (it + 1 < ntiles) {
      cp_wait<NS - 2>();
      widen((it + 1) % NS, sVH0 + (PAR ^ 1) * 8192);
    }
    wg_wait0();
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i])::"memory");
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(ls[i])::"memory");
    if (it + 1 < ntiles) {
      fence_async_smem();
      __syncthreads();
    }
  };
  for (int it = 0; it < ntiles; ++it) { step(it & 1, it); WG2TS(5 + (it < 7 ? it : 7)) }
  cp_wait<0>();
  if (pfpos == 1 && pfb > 0 && tid == 0) pf_l2_slice(pf, (size_t)pfb, (size_t)blockIdx.x + (size_t)gridDim.x * blockIdx.y, (size_t)gridDim.x * gridDim.y);

  if (t == 0) { pm_blk[r0] = m0 * qc; pl_blk[r0] = ls[0]; pm_blk[r1] = m1 * qc; pl_blk[r1] = ls[2]; }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    *reinterpret_cast<float2*>(pacc_blk + (size_t)r0 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j], o[4 * j + 1]);
    *reinterpret_cast<float2*>(pacc_blk + (size_t)r1 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2], o[4 * j + 3]);
  }
  WG2TS(13)
}



static int g_wg2_ns = 2;
static int g_wg2_stamp = 0;
static int g_wg2_wgs = 1;
static int g_wg2_warm = 0;
static const char* g_wg2_pf_ptr = nullptr;
static long long g_wg2_pf_bytes = 0;
static int g_wg2_pf_pos = -1;

template <int NS, int MINB, bool ST>
void launchwg2_t(const at::Tensor& q8, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& pt, const at::Tensor& seqlens,
                 const at::Tensor& kscale, const at::Tensor& pacc, const at::Tensor& pm, const at::Tensor& pl, int64_t L, int64_t HQ,
                 int64_t HKV, int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb, int64_t qlo_off) {
  const int smem = 1024 + 4096 + 2 * 8192 + 512 + NS * 8192 + (qlo_off ? 4096 : 0);
  auto kfn = attnwg2_kernel<NS, MINB, ST>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024 + 4096 + 2 * 8192 + 512 + NS * 8192 + 4096);
    init = true;
  }
  dim3 grid(NC * HKV, B, 1);
  launch_pdl(kfn, grid, dim3(128), smem,
      reinterpret_cast<const uint8_t*>(q8.data_ptr()), reinterpret_cast<const uint8_t*>(kc.data_ptr()),
      reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seqlens.data_ptr<int>(), kscale.data_ptr<float>(),
      pacc.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)L, (int)HQ, (int)HKV, (int)P,
      (int)W, (int)NC, (int)BLOCK_M, (float)qk_c, (int)sb, (long long)qlo_off, g_wg2_pf_ptr, g_wg2_pf_bytes, g_wg2_pf_pos);
}

void launchwg2(const at::Tensor& q8, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& pt, const at::Tensor& seqlens,
               const at::Tensor& kscale, const at::Tensor& pacc, const at::Tensor& pm, const at::Tensor& pl, int64_t L, int64_t HQ,
               int64_t HKV, int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb, int64_t qlo_off) {
#define WG2_ARGS q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, sb, qlo_off
  switch (g_wg2_ns) {
    default: launchwg2_t<WG2_NSTAGE_FIXED, WG2_MINB, false>(WG2_ARGS); break;
  }
#undef WG2_ARGS
}

template <int NSTAGE>
void launchwg(const at::Tensor& q8, const at::Tensor& kc, const at::Tensor& vc, const at::Tensor& pt, const at::Tensor& seqlens,
              const at::Tensor& kscale, const at::Tensor& pacc, const at::Tensor& pm, const at::Tensor& pl, int64_t L, int64_t HQ,
              int64_t HKV, int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb) {
  const int64_t qlo_off = q8.dim() == 4 ? q8.size(1) * q8.size(2) * q8.size(3) : 0;
  TORCH_CHECK(qlo_off == 0 || (WG2 && L == 8 && P == 1 && WG_BN == 64 && !WG2H && !WG3), "a two-term query needs the attnwg2 kernel");
#if WG2H
  if (L == 8 && P == 1 && WG_BN == 64 && W == 0 && HKV == 2) {
    launchwg2h(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, sb);
    return;
  }
#endif
#if WG3
  if (L == 8 && P == 1 && WG_BN == 64 && W == 0) {
    launchwg3(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, sb);
    return;
  }
#endif
#if WG2
  if (L == 8 && P == 1 && WG_BN == 64) {
    launchwg2(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, sb, qlo_off);
    return;
  }
#endif
  const int smem = 1024 + 4096 + 2 * WG_VH + NSTAGE * 2 * WG_TILE;
  auto kfn = attnwg_kernel<NSTAGE>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  dim3 grid(NC * HKV, B, 1);
  launch_pdl(kfn, grid, dim3(128), smem,
      reinterpret_cast<const uint8_t*>(q8.data_ptr()), reinterpret_cast<const uint8_t*>(kc.data_ptr()),
      reinterpret_cast<const uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(), seqlens.data_ptr<int>(), kscale.data_ptr<float>(),
      pacc.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)L, (int)HQ, (int)HKV, (int)P,
      (int)W, (int)NC, (int)BLOCK_M, (float)qk_c, (int)sb);
}

}

#ifndef OKC_WG_ONLY
void attn_l1(torch::Tensor q16, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,
             torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t L, int64_t HQ, int64_t HKV, int64_t P,
             int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B) {
  FusedArgs none{};
  if (L <= 2) launch<NSTAGE_CFG, 1, 1, false>(q16, kc, vc, pt, seqlens, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, none);
  else if (L <= 4) launch<NSTAGE_CFG, 2, 1, false>(q16, kc, vc, pt, seqlens, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, none);
  else launch<NSTAGE_CFG, 2, 2, false>(q16, kc, vc, pt, seqlens, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, none);
}

void attn_fused(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,
                torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, torch::Tensor cache_loc, torch::Tensor k_scale,
                torch::Tensor v_scale, torch::Tensor out, torch::Tensor counters, int64_t L, int64_t HQ, int64_t HKV,
                int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double q_mul, double log2_theta,
                int64_t rope, int64_t merge_ok) {
  FusedArgs fa;
  fa.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  fa.cache_loc = reinterpret_cast<const long long*>(cache_loc.data_ptr());
  fa.k_scale = k_scale.data_ptr<float>();
  fa.v_scale = v_scale.data_ptr<float>();
  fa.kc_w = reinterpret_cast<uint8_t*>(kc.data_ptr());
  fa.vc_w = reinterpret_cast<uint8_t*>(vc.data_ptr());
  fa.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  fa.counters = counters.data_ptr<int>();
  fa.q_mul = (float)q_mul;
  fa.log2_theta = (float)log2_theta;
  fa.rope = (int)rope;
  fa.merge_ok = (int)merge_ok;
  launch<NSTAGE_CFG, 1, 1, true>(qkv /*unused q16*/, kc, vc, pt, seqlens, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, fa);
}

void attn_f8(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale,
             torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t L, int64_t HQ, int64_t HKV, int64_t P, int64_t W,
             int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c) {
#ifdef ATTN8_PC
  if (L == 1) launch8pc<NSTAGE8_CFG, 1, 1, true>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c);
  else if (L == 2) launch8pc<NSTAGE8_CFG, 1, 1, false>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c);
  else if (L <= 4) launch8pc<NSTAGE8_CFG, 1, 2, false>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c);
  else launch8pc<NSTAGE8_CFG, 1, 4, false>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c);
  return;
#endif
  if (L == 1) launch8<NSTAGE8_CFG, 1, 1, true>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c);
  else if (L == 2) launch8<NSTAGE8_CFG, 1, 1, false>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c);
  else if (L <= 4) launch8<NSTAGE8_CFG, 1, 2, false>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c);
  else launch8<NSTAGE8_CFG, 1, 4, false>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c);
}

#endif

void attn_wg(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale,
             torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t L, int64_t HQ, int64_t HKV, int64_t P, int64_t W,
             int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c) {
  launchwg<NSTAGE_WG_CFG>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, 0);
}

void attn_wg_sb(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale,
                torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t L, int64_t HQ, int64_t HKV, int64_t P, int64_t W,
                int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb) {
  launchwg<NSTAGE_WG_CFG>(q8, kc, vc, pt, seqlens, kscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, sb);
}

void set_pdl(int64_t on) { g_pdl = (int)on; }
void set_wg2_ns(int64_t ns) { g_wg2_ns = (int)ns; }
void set_wg2_stamp(int64_t on) { g_wg2_stamp = (int)on; }
void set_wg2_wgs(int64_t n) { g_wg2_wgs = (int)n; }
void set_wg2_warm(int64_t on) { g_wg2_warm = (int)on; }
void set_wg2_pf(int64_t ptr, int64_t bytes, int64_t pos) { g_wg2_pf_ptr = reinterpret_cast<const char*>(ptr); g_wg2_pf_bytes = bytes; g_wg2_pf_pos = (int)pos; }
torch::Tensor wg2_stamps() {
  auto t = torch::empty({1024 * 32}, torch::dtype(torch::kInt64).device(torch::kCPU));
  cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(t.data_ptr(), g_wg2ts, sizeof(unsigned long long) * 1024 * 32);
  void* dev = nullptr;
  cudaGetSymbolAddress(&dev, g_wg2ts);
  cudaMemset(dev, 0, sizeof(unsigned long long) * 1024 * 32);
  return t;
}

#ifdef WG_TIME
torch::Tensor wg_time() {
  auto t = torch::empty({8 + 8 * 64}, torch::dtype(torch::kInt64).device(torch::kCPU));
  cudaMemcpyFromSymbol(t.data_ptr(), g_wgtime, sizeof(long long) * 8);
  cudaMemcpyFromSymbol(reinterpret_cast<long long*>(t.data_ptr()) + 8, g_wg3ev, sizeof(long long) * 8 * 64);
  return t;
}
#endif

#ifndef OKC_WG_ONLY
//

#ifdef ATTN8F_TIME
__device__ unsigned long long g_f8ts[4096 * 8];
#define TS(i) do { if (tid == 0) { unsigned long long tt_; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(tt_)); g_f8ts[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 8 + (i)] = tt_; } } while (0)
#else
#define TS(i)
#endif

namespace {

__device__ __forceinline__ void sincos_red(float x, float& s, float& c) {
  const float kf = rintf(x * 0.63661975f);
  float r = fmaf(kf, -1.5707963705062866f, x);
  r = fmaf(kf, 4.371138828673793e-08f, r);
  r = fmaf(kf, 1.7151245100058819e-15f, r);
  const float sr = __sinf(r), cr = __cosf(r);
  const int q = (int)kf & 3;
  const float s0 = (q & 1) ? cr : sr;
  const float c0 = (q & 1) ? -sr : cr;
  s = (q & 2) ? -s0 : s0;
  c = (q & 2) ? -c0 : c0;
}
__device__ __forceinline__ uint32_t e4m3x2_f32(float a, float b) {
  uint32_t r;
  asm("{ .reg .b16 d; cvt.rn.satfinite.e4m3x2.f32 d, %2, %1; cvt.u32.u16 %0, d; }\n" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x4_f32(float a, float b, float c, float d) {
  return e4m3x2_f32(a, b) | (e4m3x2_f32(c, d) << 16);
}
__device__ __forceinline__ int ld_in_s32(const int* p) {
  int r;
  asm volatile("ld.global.nc.s32 %0, [%1];\n" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ long long ld_in_s64(const long long* p) {
  long long r;
  asm volatile("ld.global.nc.s64 %0, [%1];\n" : "=l"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ float ld_in_f32(const float* p) {
  float r;
  asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ float bf_lo(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }

template <int NSTAGE, bool CL = false>
__global__ void __launch_bounds__(128, MINB8_CFG)
attn8f_kernel(const __nv_bfloat16* __restrict__ qkv, const long long* __restrict__ positions,
              const long long* __restrict__ cache_loc, uint8_t* kc, uint8_t* vc, const int* __restrict__ pt,
              const int* __restrict__ seqlens, const float* __restrict__ kscale, const float* __restrict__ vscale,
              float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl, int stride_pt, int HQ, int HKV,
              int P, int W, int NC, int BLOCK_M, float qk_c, float log2_theta, int rope, int nst, int early, int sort_shift, float* __restrict__ n32) {
  constexpr int NTHREADS = 128;
  const int qlo = (early >> 1) & 1;
  early &= 1;
  constexpr int CPT = (BN8 * 4) / NTHREADS;
  constexpr int WKS = 1024, TPW = WKS / BN8, NBK = 64, RPT = WKS / NTHREADS;
  __shared__ int sort_wtot[2];
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = CL ? (int)(blockIdx.x % NC) : (int)(blockIdx.x / HKV), h = CL ? (int)(blockIdx.x / NC) : (int)(blockIdx.x % HKV), b = blockIdx.y;  // CL: the NC chunks of a KV head are one cluster
  const int seq = ld_in_s32(seqlens + b);
  const long long pos_raw = ld_in_s64(positions + b), loc_raw = ld_in_s64(cache_loc + b);
  const float ksc = ld_in_f32(kscale), vsc = ld_in_f32(vscale);
  const int last = seq + 1;
  const int first = W > 0 ? max(seq - W + 1, 0) : 0;
  const int chunk = ((last - first + NC - 1) / NC + BN8 - 1) / BN8 * BN8;
  const int lo = first + c * chunk;
  const int hi = min(lo + chunk, last);
  const int ntiles = lo < hi ? (hi - lo + BN8 - 1) / BN8 : 0;
  float* pacc_blk = pacc + (size_t)(((b * HKV + h) * NC + c) * BLOCK_M) * 64;
  float* pm_blk = pm + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  float* pl_blk = pl + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  const int nw = (sort_shift >= 0 && P == 1 && W == 0 && lo < hi) ? max(0, min(hi, seq) - lo) / WKS : 0;
  const int ntiles_sorted = nw * TPW;

  TS(0);
  if (!CL && ntiles == 0) {  // CL: an empty chunk still takes part in the cluster merge (m = -1e30, l = 0, o = 0)
    PDL_WAIT();
    for (int i = tid; i < 8 * 64; i += NTHREADS) pacc_blk[i] = 0.f;
    if (tid < 8) { pm_blk[tid] = -1e30f; pl_blk[tid] = 0.f; }
    return;
  }
  PDL_TRIGGER();
  const bool owner = lo <= seq && seq < hi;
  const int new_tile = (seq - lo) / BN8, new_krow = (seq - lo) % BN8;
  const uint32_t sK0 = smem_u32(smem), sV0 = sK0 + nst * TILE8;
  const float qc = qk_c * ksc;

  const size_t row_len = (size_t)(2 * HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qrow = qkv + (size_t)b * row_len;
  uint2 raw[4];
  uint32_t kraw = 0, vraw = 0;
  const bool owner_warp = owner && warp == 0;
  auto load_qkv = [&]() {
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) raw[cc] = ld_after_wait_v2(qrow + (h * 8 + g) * 64 + 4 * t + 16 * cc);
    if (owner_warp) {
      kraw = ld_after_wait_u32(qrow + HQ * 64 + h * 64 + 2 * lane);
      vraw = ld_after_wait_u32(qrow + (HQ + HKV) * 64 + h * 64 + 2 * lane);
    }
  };
  if (!early) {
    PDL_WAIT();
    load_qkv();
  }

  const int ch_p = tid & 3;
  const int pshift = __ffs(P) - 1;
  const int pmask = P - 1;
  const int* pt_b = pt + (size_t)b * stride_pt;
  const uint32_t head_off = (uint32_t)(h * 64 + ch_p * 16);
  int keyu[CPT];
  uint32_t sou[CPT];
#pragma unroll
  for (int u = 0; u < CPT; ++u) {
    keyu[u] = (tid + NTHREADS * u) >> 2;
    sou[u] = swz(keyu[u], ch_p);
  }
  int* sidx = nullptr;
  int* shist = nullptr;
  int rv[RPT];
  if (nw > 0) {
    const int pipe_bytes = nst * 2 * TILE8;
    const int merge_bytes = 4 * 8 * 64 * 4 + 2 * 4 * 8 * 4;
    sidx = reinterpret_cast<int*>(smem + (((pipe_bytes > merge_bytes ? pipe_bytes : merge_bytes) + 127) & ~127));
    shist = sidx + 2 * WKS;
  }
  auto sort_load = [&](int w) {
#pragma unroll
    for (int e = 0; e < RPT; ++e) rv[e] = ldg_pt(pt_b + lo + w * WKS + e * NTHREADS + tid);
  };
  auto sort_place = [&](int w) {
    int* hist = shist + (w & 1) * 4 * NBK;
    int bk[RPT], rk[RPT];
#pragma unroll
    for (int e = 0; e < RPT; ++e) {
      bk[e] = max(0, min(rv[e] >> sort_shift, NBK - 1));
      const unsigned m = __match_any_sync(0xffffffffu, bk[e]);
      const int rin = __popc(m & ((1u << lane) - 1u));
      int base = 0;
      if (rin == 0) {
        base = hist[warp * NBK + bk[e]];
        hist[warp * NBK + bk[e]] = base + __popc(m);
      }
      base = __shfl_sync(0xffffffffu, base, __ffs(m) - 1);
      rk[e] = base + rin;
    }
    __syncthreads();
    if (tid < NBK) {
      const int h0 = hist[tid], h1 = hist[NBK + tid], h2 = hist[2 * NBK + tid], h3 = hist[3 * NBK + tid];
      int incl = h0 + h1 + h2 + h3;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += n;
      }
      if (lane == 31) sort_wtot[warp] = incl;
      asm volatile("bar.sync 1, 64;\n" ::: "memory");
      const int pre = incl - (h0 + h1 + h2 + h3) + (warp == 1 ? sort_wtot[0] : 0);
      hist[tid] = pre;
      hist[NBK + tid] = pre + h0;
      hist[2 * NBK + tid] = pre + h0 + h1;
      hist[3 * NBK + tid] = pre + h0 + h1 + h2;
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < RPT; ++e) sidx[(w & 1) * WKS + hist[warp * NBK + bk[e]] + rk[e]] = rv[e];
    int* other = shist + ((w + 1) & 1) * 4 * NBK;
    other[tid] = 0;
    other[tid + NTHREADS] = 0;
    __syncthreads();
  };
  if (nw > 0) {
    shist[tid] = 0;
    shist[tid + NTHREADS] = 0;
    shist[tid + 2 * NTHREADS] = 0;
    shist[tid + 3 * NTHREADS] = 0;
    __syncthreads();
    sort_load(0);
    sort_place(0);
  }
  auto load_idx = [&](int tile, int (&idx)[CPT]) {
    if (tile < ntiles_sorted) {
      const int* src = sidx + ((tile / TPW) & 1) * WKS + (tile % TPW) * BN8;
#pragma unroll
      for (int u = 0; u < CPT; ++u) idx[u] = src[keyu[u]];
      return;
    }
    const int tb = lo + tile * BN8;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const int pos = tb + keyu[u];
      idx[u] = (tile < ntiles && pos < hi) ? ((owner && pos == seq) ? -2 : ldg_pt(pt_b + (pos >> pshift))) : -1;
    }
  };
  auto issue = [&](int tile, int stage, const int (&idx)[CPT]) {
    if (tile >= ntiles) return;
    const int tb = lo + tile * BN8;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      if (idx[u] == -2) continue;
      const bool ok = idx[u] >= 0;
      const uint32_t row = ok ? (((uint32_t)idx[u] << pshift) + (uint32_t)((tb + keyu[u]) & pmask)) : 0u;
      const uint32_t off = row * (uint32_t)(HKV * 64) + head_off;
      cp_async16(sK0 + stage * TILE8 + sou[u], kc + off, ok);
      cp_async16(sV0 + stage * TILE8 + sou[u], vc + off, ok);
    }
  };
  int pro[NSTAGE - 1][CPT];
  int nxt[CPT];
#pragma unroll
  for (int s = 0; s < NSTAGE - 1; ++s) load_idx(s, pro[s]);
  load_idx(NSTAGE - 1, nxt);
#pragma unroll
  for (int s = 0; s < NSTAGE - 1; ++s) {
    issue(s, s, pro[s]);
    cp_commit();
  }
  TS(1);

  const float posf = (float)pos_raw;
  float cs[8], sn[8];
  float kcs = 1.f, ksn = 0.f;
  if (rope) {
    sincos_red(posf * ex2(-((float)lane * (1.f / 32.f)) * log2_theta), ksn, kcs);
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        cs[2 * m + e] = __shfl_sync(0xffffffffu, kcs, 8 * m + 2 * t + e);
        sn[2 * m + e] = __shfl_sync(0xffffffffu, ksn, 8 * m + 2 * t + e);
      }
  }

  TS(2);
  if (early) {
    PDL_WAIT();
    load_qkv();
  }
  TS(3);

  float v[16];
  float ss = 0.f;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    v[4 * cc] = bf_lo(raw[cc].x);
    v[4 * cc + 1] = bf_hi(raw[cc].x);
    v[4 * cc + 2] = bf_lo(raw[cc].y);
    v[4 * cc + 3] = bf_hi(raw[cc].y);
    ss += v[4 * cc] * v[4 * cc] + v[4 * cc + 1] * v[4 * cc + 1] + v[4 * cc + 2] * v[4 * cc + 2] + v[4 * cc + 3] * v[4 * cc + 3];
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  uint32_t qa[2][4], qb[2][4];
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    float x0 = v[4 * cc] * rq, x1 = v[4 * cc + 1] * rq, x2 = v[4 * cc + 2] * rq, x3 = v[4 * cc + 3] * rq;
    if (rope) {
      const float y0 = x0 * cs[2 * cc] - x1 * sn[2 * cc], y1 = x0 * sn[2 * cc] + x1 * cs[2 * cc];
      const float y2 = x2 * cs[2 * cc + 1] - x3 * sn[2 * cc + 1], y3 = x2 * sn[2 * cc + 1] + x3 * cs[2 * cc + 1];
      x0 = y0; x1 = y1; x2 = y2; x3 = y3;
    }
    qa[cc >> 1][(cc & 1) * 2] = e4m3x4_f32(x0, x1, x2, x3);
    qa[cc >> 1][(cc & 1) * 2 + 1] = 0u;
    qb[cc >> 1][(cc & 1) * 2] = 0u;
    qb[cc >> 1][(cc & 1) * 2 + 1] = 0u;
    if (qlo) {
      const uint32_t p4 = qa[cc >> 1][(cc & 1) * 2];
      const uint32_t h01 = e4m3x2_to_f16x2(p4), h23 = e4m3x2_to_f16x2(p4 >> 16);
      const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&h01)), hb = __half22float2(*reinterpret_cast<const __half2*>(&h23));
      qb[cc >> 1][(cc & 1) * 2] = e4m3x4_f32(x0 - ha.x, x1 - ha.y, x2 - hb.x, x3 - hb.y);
    }
  }

  uint32_t kq = 0, vq = 0;
  if (owner_warp) {
    float k0 = bf_lo(kraw), k1 = bf_hi(kraw);
    float sk = k0 * k0 + k1 * k1;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o);
    const float rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
    k0 *= rk;
    k1 *= rk;
    if (rope) {
      const float r0 = k0 * kcs - k1 * ksn, r1 = k0 * ksn + k1 * kcs;
      k0 = r0;
      k1 = r1;
    }
    kq = e4m3x2_f32(k0 / ksc, k1 / ksc);
    vq = e4m3x2_f32(bf_lo(vraw) / vsc, bf_hi(vraw) / vsc);
    const size_t dst = (size_t)loc_raw * (size_t)(HKV * 64) + h * 64 + 2 * lane;
    *reinterpret_cast<uint16_t*>(kc + dst) = (uint16_t)kq;
    *reinterpret_cast<uint16_t*>(vc + dst) = (uint16_t)vq;
  }

  float acc[9][4];
#pragma unroll
  for (int j = 0; j < 9; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float m_r = -1e30f;
  TS(4);

  const int kw = warp * 32;

  for (int it = 0; it < ntiles; ++it) {
    if (nw > 0) {
      const int wn = it / TPW + 1;
      if (wn < nw) {
        if (it % TPW == 1) sort_load(wn);
        else if (it % TPW == 3) sort_place(wn);
      }
    }
    cp_wait<NSTAGE - 2>();
    if (owner_warp && it == new_tile) {
      const int stg = it % NSTAGE;
      const int off = swz(new_krow, lane >> 3) + ((2 * lane) & 15);
      *reinterpret_cast<uint16_t*>(smem + stg * TILE8 + off) = (uint16_t)kq;
      *reinterpret_cast<uint16_t*>(smem + (nst + stg) * TILE8 + off) = (uint16_t)vq;
    }
    __syncthreads();
    {
      const int nt_issue = it + NSTAGE - 1;
      issue(nt_issue, nt_issue % NSTAGE, nxt);
      cp_commit();
      load_idx(it + NSTAGE, nxt);
    }
    const int stage = it % NSTAGE;
    const uint32_t kS = sK0 + stage * TILE8, vS = sV0 + stage * TILE8;
    const int tb = lo + it * BN8;
    const bool need_mask = (tb + BN8 > hi);

    uint32_t kb[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) ldsm_x4(kb[nt], kS + swz(kw + 8 * nt + (lane & 7), lane >> 3));
    uint32_t vb0[8], vb1[8];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      uint32_t vr[4];
      ldsm_x4_t(vr, vS + swz(kw + lane, cc));
      vb0[2 * cc] = __byte_perm(vr[0], vr[1], 0x6420);
      vb1[2 * cc] = __byte_perm(vr[2], vr[3], 0x6420);
      vb0[2 * cc + 1] = __byte_perm(vr[0], vr[1], 0x7531);
      vb1[2 * cc + 1] = __byte_perm(vr[2], vr[3], 0x7531);
    }

    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      mma_e4m3(s[nt], qa[0], kb[nt][0], kb[nt][1]);
      mma_e4m3(s[nt], qa[1], kb[nt][2], kb[nt][3]);
      if (qlo) {
        mma_e4m3(s[nt], qb[0], kb[nt][0], kb[nt][1]);
        mma_e4m3(s[nt], qb[1], kb[nt][2], kb[nt][3]);
      }
    }
    if (need_mask) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int key = tb + kw + 8 * nt + 2 * t + r;
          s[nt][r] = key < hi ? s[nt][r] : -1e37f;
        }
    }
    float rmax0 = -3e38f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) rmax0 = fmaxf(rmax0, fmaxf(s[nt][0], s[nt][1]));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
    const float mn0 = fmaxf(m_r, rmax0 * qc);
    const float alpha0 = ex2(m_r - mn0);
    m_r = mn0;
    const float off0 = LOG2_448 - mn0;
    uint32_t pe0[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) pe0[nt] = cvt_e4m3x2(ex2_h2(cvt_h2(fmaf(s[nt][0], qc, off0), fmaf(s[nt][1], qc, off0))));
    uint32_t pa[4];
    pa[0] = pe0[0] | (pe0[1] << 16);
    pa[1] = 0u;
    pa[2] = pe0[2] | (pe0[3] << 16);
    pa[3] = 0u;
    if (__any_sync(0xffffffffu, alpha0 != 1.f)) {
#pragma unroll
      for (int j = 0; j < 9; ++j) {
        acc[j][0] *= alpha0;
        acc[j][1] *= alpha0;
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) mma_e4m3(acc[j], pa, vb0[j], vb1[j]);
    mma_e4m3(acc[8], pa, 0x38383838u, 0x38383838u);
  }
  cp_wait<0>();
  __syncthreads();
  TS(5);

  float* sm_acc = reinterpret_cast<float*>(smem);
  float* sm_m = sm_acc + 4 * 8 * 64;
  float* sm_l = sm_m + 4 * 8;
  if (t == 0) {
    sm_m[warp * 8 + g] = m_r;
    sm_l[warp * 8 + g] = acc[8][0];
  }
#pragma unroll
  for (int cc = 0; cc < 4; ++cc)
    *reinterpret_cast<float4*>(sm_acc + (warp * 8 + g) * 64 + 16 * cc + 4 * t) =
        make_float4(acc[2 * cc][0], acc[2 * cc + 1][0], acc[2 * cc][1], acc[2 * cc + 1][1]);
  __syncthreads();
  {
    const int r = tid >> 4, d4 = (tid & 15) * 4;
    float mx = -1e30f;
#pragma unroll
    for (int w = 0; w < 4; ++w) mx = fmaxf(mx, sm_m[w * 8 + r]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float ls = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float wt = ex2(sm_m[w * 8 + r] - mx);
      const float4 a = *reinterpret_cast<const float4*>(sm_acc + (w * 8 + r) * 64 + d4);
      o.x += wt * a.x; o.y += wt * a.y; o.z += wt * a.z; o.w += wt * a.w;
      ls += wt * sm_l[w * 8 + r];
    }
    if constexpr (CL) {
      float* stg = reinterpret_cast<float*>(smem + 10240);  // [8 rows][64] o, then m[8], l[8]: inside the dead V tile buffer, so the shared memory stays that of the kernel without CL
      *reinterpret_cast<float4*>(stg + r * 64 + d4) = o;
      if (d4 == 0) { stg[512 + r] = mx; stg[520 + r] = ls; }
    } else {
      *reinterpret_cast<float4*>(pacc_blk + (size_t)r * 64 + d4) = o;
      if (d4 == 0) { pm_blk[r] = mx; pl_blk[r] = ls; }
    }
  }
  if constexpr (CL) {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");  // every chunk of the KV head is staged
    if (c < 8 && tid < 64) {  // CTA c (cluster rank) merges the row of query head c: dim `tid` of all 16 chunks
      __shared__ float d1_ss[2];
      const uint32_t stg_s = smem_u32(smem + 10240);
      float ml = -1e30f, ll = 0.f, ov[16];
      if (lane < 16) {  // lane j: m and l of chunk j
        uint32_t pe;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(pe) : "r"(stg_s), "r"((uint32_t)lane));
        asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(ml) : "r"(pe + (512 + c) * 4) : "memory");
        asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(ll) : "r"(pe + (520 + c) * 4) : "memory");
      }
#pragma unroll
      for (int cc = 0; cc < 16; ++cc) {
        uint32_t pe;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(pe) : "r"(stg_s), "r"((uint32_t)cc));
        asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(ov[cc]) : "r"(pe + (c * 64 + tid) * 4) : "memory");
      }
      asm volatile("barrier.cluster.arrive.release;\n" ::: "memory");  // my reads of the staging areas are done
      float M = ml;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
      const float wl = lane < 16 ? ex2(ml - M) : 0.f;
      float Ls = wl * ll;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) Ls += __shfl_xor_sync(0xffffffffu, Ls, off);
      float O = 0.f;
#pragma unroll
      for (int cc = 0; cc < 16; ++cc) O += __shfl_sync(0xffffffffu, wl, cc) * ov[cc];
      const float o1 = __fdiv_rn(O, Ls) * vsc;
      float ssq = o1 * o1;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, off);
      if (lane == 0) d1_ss[warp] = ssq;
      asm volatile("bar.sync 1, 64;\n" ::: "memory");
      const float tot = d1_ss[0] + d1_ss[1];
      n32[(size_t)b * (size_t)(HQ * 64) + (size_t)(h * 8 + c) * 64 + tid] = o1 * rsqrtf(tot * (1.f / 64.f) + 1e-5f);
    } else {
      asm volatile("barrier.cluster.arrive.release;\n" ::: "memory");
    }
    asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");  // nobody leaves before the others have read its staging area
  }
  TS(6);
}

}

#ifdef ATTN8F_TIME
torch::Tensor f8f_time() {
  auto t = torch::empty({4096 * 8}, torch::dtype(torch::kInt64).device(torch::kCPU));
  cudaMemcpyFromSymbol(t.data_ptr(), g_f8ts, sizeof(unsigned long long) * 4096 * 8);
  return t;
}
#endif

template <int NSTAGE>
static void launch_f8f(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
                       torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc,
                       torch::Tensor pm, torch::Tensor pl, int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC,
                       int64_t BLOCK_M, int64_t B, double qk_c, double log2_theta, int64_t rope, int64_t pdl, int64_t max_tiles, int64_t early,
                       int64_t sort_shift) {
  const int stages = (int)(max_tiles < NSTAGE ? max_tiles : NSTAGE);
  const int pipe = (stages < 1 ? 1 : stages) * 2 * TILE8;
  const int merge = 4 * 8 * 64 * 4 + 2 * 4 * 8 * 4;
#ifndef F8F_SMEM_PAD
#define F8F_SMEM_PAD 0
#endif
  constexpr int SORT_BYTES = (2 * 1024 + 2 * 4 * 64) * 4;
  const int base = (pipe > merge ? pipe : merge);
  const int smem = (sort_shift >= 0 ? ((base + 127) & ~127) + SORT_BYTES : base) + F8F_SMEM_PAD;
  auto kfn = attn8f_kernel<NSTAGE>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, NSTAGE * 2 * TILE8 + 128 + SORT_BYTES + F8F_SMEM_PAD);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NC * HKV, B, 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (g_pdl && pdl) ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kfn, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     reinterpret_cast<const long long*>(positions.data_ptr()), reinterpret_cast<const long long*>(cache_loc.data_ptr()),
                     reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(),
                     seqlens.data_ptr<int>(), kscale.data_ptr<float>(), vscale.data_ptr<float>(), pacc.data_ptr<float>(),
                     pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)HQ, (int)HKV, (int)P, (int)W, (int)NC,
                     (int)BLOCK_M, (float)qk_c, (float)log2_theta, (int)rope, stages < 1 ? 1 : stages, (int)early, (int)sort_shift, (float*)nullptr);
}

void attn_f8f(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
              torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc,
              torch::Tensor pm, torch::Tensor pl, int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC,
              int64_t BLOCK_M, int64_t B, double qk_c, double log2_theta, int64_t rope, int64_t pdl, int64_t nstage, int64_t max_tiles, int64_t early,
              int64_t sort_shift) {
#ifdef F8F_ALL_STAGES
  if (nstage <= 2) launch_f8f<2>(qkv, positions, cache_loc, kc, vc, pt, seqlens, kscale, vscale, pacc, pm, pl, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, log2_theta, rope, pdl, max_tiles, early, sort_shift);
  else if (nstage == 3) launch_f8f<3>(qkv, positions, cache_loc, kc, vc, pt, seqlens, kscale, vscale, pacc, pm, pl, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, log2_theta, rope, pdl, max_tiles, early, sort_shift);
  else launch_f8f<4>(qkv, positions, cache_loc, kc, vc, pt, seqlens, kscale, vscale, pacc, pm, pl, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, log2_theta, rope, pdl, max_tiles, early, sort_shift);
#else
  launch_f8f<2>(qkv, positions, cache_loc, kc, vc, pt, seqlens, kscale, vscale, pacc, pm, pl, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, log2_theta, rope, pdl, max_tiles, early, sort_shift);
#endif
}
#endif

#ifndef OKC_WG_ONLY

namespace {

template <int NSTAGE>
__global__ void __launch_bounds__(128, WG_MINB_CFG)
attnwgf_kernel(const __nv_bfloat16* __restrict__ qkv, const long long* __restrict__ positions, const long long* __restrict__ cache_loc,
               uint8_t* kc, uint8_t* vc, const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
               const float* __restrict__ vscale, float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl, int stride_pt,
               int L, int HQ, int HKV, int P, int W, int NC, int BLOCK_M, float qk_c, int sb, float log2_theta, int rope, int early) {
  constexpr int CPT = (WG_BN * 4) / 128;
  const int qlo = (early >> 1) & 1;
  early &= 1;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (base - raw);
  const uint32_t sQ = base, sVH0 = sQ + 4096, sK0 = sVH0 + 2 * WG_VH, sV0 = sK0 + NSTAGE * WG_TILE, sQL = sV0 + NSTAGE * WG_TILE;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = blockIdx.x / HKV, h = blockIdx.x % HKV, b = blockIdx.y;
  const int seq = max(ld_in_s32(seqlens + b) - sb, 0);
  const int last = seq + L;
  const int first = W > 0 ? max(seq - W + 1, 0) : 0;
  const int chunk = ((last - first + NC - 1) / NC + WG_BN - 1) / WG_BN * WG_BN;
  const int lo = first + c * chunk;
  const int hi = min(lo + chunk, last);
  const int ntiles = lo < hi ? (hi - lo + WG_BN - 1) / WG_BN : 0;
  const int rows_out = L * 8;
  float* pacc_blk = pacc + (size_t)(((b * HKV + h) * NC + c) * BLOCK_M) * 64;
  float* pm_blk = pm + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  float* pl_blk = pl + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  if (ntiles == 0) {
    PDL_WAIT();
    for (int i = tid; i < rows_out * 64; i += 128) pacc_blk[i] = 0.f;
    if (tid < rows_out) { pm_blk[tid] = -1e30f; pl_blk[tid] = 0.f; }
    return;
  }
  PDL_TRIGGER();
  const float ksc = ld_in_f32(kscale), vsc = ld_in_f32(vscale);
  const float qc = qk_c * ksc;
  const uint32_t qc2 = pack_half2(qc, qc);

  const size_t row_len = (size_t)(2 * HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qkv_b = qkv + (size_t)b * L * row_len;
  const int qr = tid >> 1, qh = tid & 1;
  uint4 qraw[4];
  uint32_t kraw[2] = {0, 0}, vraw[2] = {0, 0};
  const bool new_row[2] = {warp < L && seq + warp >= lo && seq + warp < hi, warp + 4 < L && seq + warp + 4 >= lo && seq + warp + 4 < hi};
  auto load_inputs = [&]() {
    if (qr < rows_out) {
      const __nv_bfloat16* qp = qkv_b + (size_t)(qr >> 3) * row_len + (h * 8 + (qr & 7)) * 64 + 32 * qh;
#pragma unroll
      for (int k = 0; k < 4; ++k) qraw[k] = ld_after_wait_v4(qp + 8 * k);
    }
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2)
      if (new_row[s2]) {
        const __nv_bfloat16* rp = qkv_b + (size_t)(warp + 4 * s2) * row_len + h * 64 + 2 * lane;
        kraw[s2] = ld_after_wait_u32(rp + HQ * 64);
        vraw[s2] = ld_after_wait_u32(rp + (HQ + HKV) * 64);
      }
  };
  if (!early) {
    PDL_WAIT();
    load_inputs();
  }

  const int ch_p = tid & 3;
  const int pshift = __ffs(P) - 1;
  const int pmask = P - 1;
  const int* pt_b = pt + (size_t)b * stride_pt;
  const uint32_t head_off = (uint32_t)(h * 64 + ch_p * 16);
  const int ktid = tid >> 2;
  const uint32_t sou0 = swz(ktid, ch_p);
  auto load_idx = [&](int tile, int (&idx)[CPT]) {
    const int tb = lo + tile * WG_BN;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const int pos = tb + ktid + 32 * u;
      idx[u] = (tile < ntiles && pos < hi) ? (pos >= seq ? -2 : ldg_pt(pt_b + (pos >> pshift))) : -1;
    }
  };
  auto issue = [&](int tile, int stage, const int (&idx)[CPT]) {
    const int tb = lo + tile * WG_BN;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      if (idx[u] == -2) continue;
      const bool ok = idx[u] >= 0;
      const uint32_t row = ok ? (((uint32_t)idx[u] << pshift) + (uint32_t)((tb + ktid + 32 * u) & pmask)) : 0u;
      const uint32_t off = row * (uint32_t)(HKV * 64) + head_off;
      cp_async16(sK0 + stage * WG_TILE + sou0 + 2048 * u, kc + off, ok);
      cp_async16(sV0 + stage * WG_TILE + sou0 + 2048 * u, vc + off, ok);
    }
  };
  int pro[NSTAGE - 1][CPT];
  int nxt[CPT];
#pragma unroll
  for (int s_ = 0; s_ < NSTAGE - 1; ++s_) load_idx(s_, pro[s_]);
  load_idx(NSTAGE - 1, nxt);
#pragma unroll
  for (int s_ = 0; s_ < NSTAGE - 1; ++s_) {
    issue(s_, s_, pro[s_]);
    cp_commit();
  }

  __shared__ float2 sm_cs[8][32];
  if (rope) {
    for (int e = tid; e < L * 32; e += 128) {
      const int j = e >> 5, i = e & 31;
      float s_, c_;
      sincos_red((float)ld_in_s64(positions + (size_t)b * L + j) * ex2(-((float)i * (1.f / 32.f)) * log2_theta), s_, c_);
      sm_cs[j][i] = make_float2(c_, s_);
    }
  }
  if (early) {
    PDL_WAIT();
    load_inputs();
  }
  __syncthreads();

  {
    uint4 out0 = make_uint4(0, 0, 0, 0), out1 = out0, lo0 = out0, lo1 = out0;
    if (qr < rows_out) {
      const int j = qr >> 3;
      float v[32];
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        v[8 * k] = bf_lo(qraw[k].x); v[8 * k + 1] = bf_hi(qraw[k].x); v[8 * k + 2] = bf_lo(qraw[k].y); v[8 * k + 3] = bf_hi(qraw[k].y);
        v[8 * k + 4] = bf_lo(qraw[k].z); v[8 * k + 5] = bf_hi(qraw[k].z); v[8 * k + 6] = bf_lo(qraw[k].w); v[8 * k + 7] = bf_hi(qraw[k].w);
      }
#pragma unroll
      for (int e = 0; e < 32; ++e) ss += v[e] * v[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      uint32_t pk4[8], pl4[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float x0 = v[4 * k] * rq, x1 = v[4 * k + 1] * rq, x2 = v[4 * k + 2] * rq, x3 = v[4 * k + 3] * rq;
        if (rope) {
          const float2 cs0 = sm_cs[j][16 * qh + 2 * k], cs1 = sm_cs[j][16 * qh + 2 * k + 1];
          const float y0 = x0 * cs0.x - x1 * cs0.y, y1 = x0 * cs0.y + x1 * cs0.x;
          const float y2 = x2 * cs1.x - x3 * cs1.y, y3 = x2 * cs1.y + x3 * cs1.x;
          x0 = y0; x1 = y1; x2 = y2; x3 = y3;
        }
        pk4[k] = e4m3x4_f32(x0, x1, x2, x3);
        if (qlo) {
          const uint32_t h01 = e4m3x2_to_f16x2(pk4[k]), h23 = e4m3x2_to_f16x2(pk4[k] >> 16);
          const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&h01)), hb = __half22float2(*reinterpret_cast<const __half2*>(&h23));
          pl4[k] = e4m3x4_f32(x0 - ha.x, x1 - ha.y, x2 - hb.x, x3 - hb.y);
        }
      }
      out0 = make_uint4(pk4[0], pk4[1], pk4[2], pk4[3]);
      out1 = make_uint4(pk4[4], pk4[5], pk4[6], pk4[7]);
      if (qlo) {
        lo0 = make_uint4(pl4[0], pl4[1], pl4[2], pl4[3]);
        lo1 = make_uint4(pl4[4], pl4[5], pl4[6], pl4[7]);
      }
    }
    *reinterpret_cast<uint4*>(smem + (sQ - base) + swz(qr, 2 * qh)) = out0;
    *reinterpret_cast<uint4*>(smem + (sQ - base) + swz(qr, 2 * qh + 1)) = out1;
    if (qlo) {
      *reinterpret_cast<uint4*>(smem + (sQL - base) + swz(qr, 2 * qh)) = lo0;
      *reinterpret_cast<uint4*>(smem + (sQL - base) + swz(qr, 2 * qh + 1)) = lo1;
    }
  }

  __shared__ uint16_t sm_nkv[4][2][2][32];
#pragma unroll
  for (int s2 = 0; s2 < 2; ++s2) {
    if (!new_row[s2]) continue;
    const int jj = warp + 4 * s2;
    float k0 = bf_lo(kraw[s2]), k1 = bf_hi(kraw[s2]);
    float sk = k0 * k0 + k1 * k1;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o2);
    const float rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
    k0 *= rk;
    k1 *= rk;
    if (rope) {
      const float2 cs0 = sm_cs[jj][lane];
      const float r0_ = k0 * cs0.x - k1 * cs0.y, r1_ = k0 * cs0.y + k1 * cs0.x;
      k0 = r0_;
      k1 = r1_;
    }
    const uint32_t nk = e4m3x2_f32(k0 / ksc, k1 / ksc);
    const uint32_t nv = e4m3x2_f32(bf_lo(vraw[s2]) / vsc, bf_hi(vraw[s2]) / vsc);
    const size_t dst = (size_t)ld_in_s64(cache_loc + (size_t)b * L + jj) * (size_t)(HKV * 64) + h * 64 + 2 * lane;
    *reinterpret_cast<uint16_t*>(kc + dst) = (uint16_t)nk;
    *reinterpret_cast<uint16_t*>(vc + dst) = (uint16_t)nv;
    sm_nkv[warp][s2][0][lane] = (uint16_t)nk;
    sm_nkv[warp][s2][1][lane] = (uint16_t)nv;
  }
  const int it_new = max(seq - lo, 0) / WG_BN;

  const int r0 = 16 * warp + g, r1 = r0 + 8;
  const int qp0 = seq + (r0 >> 3), qp1 = seq + (r1 >> 3);
  const bool warp_active = 16 * warp < rows_out;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const uint64_t dq = wgd(sQ, 2, 16, 512), dq2 = dq + 2, dql = wgd(sQL, 2, 16, 512), dql2 = dql + 2;
  uint64_t dk_cur = wgd(sK0, 2, 16, 512), dk_cur2 = dk_cur + 2;

#ifdef WG_TIME
  long long tph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  long long tlast = clock64();
#define TPH(i) { long long tn = clock64(); tph[i] += tn - tlast; tlast = tn; }
#else
#define TPH(i)
#endif
  for (int it = 0; it < ntiles; ++it) {
    TPH(7)
    cp_wait<NSTAGE - 2>();
    if (it >= it_new) {
#pragma unroll
      for (int s2 = 0; s2 < 2; ++s2) {
        const int jj = warp + 4 * s2;
        const int p = seq + jj - lo;
        if (jj < L && p >= 0 && seq + jj < hi && p / WG_BN == it) {
          const int off = swz(p % WG_BN, lane >> 3) + ((2 * lane) & 15);
          *reinterpret_cast<uint16_t*>(smem + (sK0 - base) + (it % NSTAGE) * WG_TILE + off) = sm_nkv[warp][s2][0][lane];
          *reinterpret_cast<uint16_t*>(smem + (sV0 - base) + (it % NSTAGE) * WG_TILE + off) = sm_nkv[warp][s2][1][lane];
        }
      }
    }
    fence_async_smem();
    __syncthreads();
    TPH(0)
    {
      const int nt_issue = it + NSTAGE - 1;
      issue(nt_issue, nt_issue % NSTAGE, nxt);
      cp_commit();
      load_idx(it + NSTAGE, nxt);
    }
    TPH(1)
    const int stage = it % NSTAGE;
    const uint32_t kS = sK0 + stage * WG_TILE, vS = sV0 + stage * WG_TILE;
    const int tb = lo + it * WG_BN;
    const bool need_mask = (tb + WG_BN > hi) || (L > 1 && tb + WG_BN - 1 > seq) || (W > 0 && L > 1 && tb <= seq + L - 1 - W);

#if WG_S16
    uint32_t sc16[WG_NJ * 2];
    wg_fence();
    WG_S_MMA16(sc16, dq, dk_cur, 0);
    WG_S_MMA16(sc16, dq2, dk_cur2, 1);
    if (qlo) {
      WG_S_MMA16(sc16, dql, dk_cur, 1);
      WG_S_MMA16(sc16, dql2, dk_cur2, 1);
    }
    wg_commit();
#else
    float sc[WG_NJ * 4];
    wg_fence();
    WG_S_MMA(sc, dq, dk_cur, 0);
    WG_S_MMA(sc, dq2, dk_cur2, 1);
    if (qlo) {
      WG_S_MMA(sc, dql, dk_cur, 1);
      WG_S_MMA(sc, dql2, dk_cur2, 1);
    }
    wg_commit();
#endif

    const uint32_t sVH = sVH0 + (it & 1) * WG_VH;
#pragma unroll
    for (int u = 0; u < CPT; ++u) {
      const int item = tid + 128 * u;
      const int key = item >> 2, cch = item & 3;
      uint4 v;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(vS + swz(key, cch)));
      uint4 h0, h1;
      h0.x = e4m3x2_to_f16x2(v.x); h0.y = e4m3x2_to_f16x2(v.x >> 16); h0.z = e4m3x2_to_f16x2(v.y); h0.w = e4m3x2_to_f16x2(v.y >> 16);
      h1.x = e4m3x2_to_f16x2(v.z); h1.y = e4m3x2_to_f16x2(v.z >> 16); h1.z = e4m3x2_to_f16x2(v.w); h1.w = e4m3x2_to_f16x2(v.w >> 16);
      const uint32_t a0 = sVH + key * 128 + (((2 * cch) ^ (key & 7)) << 4);
      const uint32_t a1 = sVH + key * 128 + (((2 * cch + 1) ^ (key & 7)) << 4);
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a0), "r"(h0.x), "r"(h0.y), "r"(h0.z), "r"(h0.w));
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(a1), "r"(h1.x), "r"(h1.y), "r"(h1.z), "r"(h1.w));
    }
    fence_async_smem();
    __syncthreads();
    TPH(2)
    wg_wait0();
#if WG_S16
#pragma unroll
    for (int i = 0; i < WG_NJ * 2; ++i) asm volatile("" : "+r"(sc16[i])::"memory");
#else
#pragma unroll
    for (int i = 0; i < WG_NJ * 4; ++i) asm volatile("" : "+f"(sc[i])::"memory");
#endif
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i])::"memory");

    TPH(3)
    uint32_t pk[WG_NJ][2];
    float alpha0 = 1.f, alpha1 = 1.f;
#if WG_S16
    if (warp_active) {
      if (need_mask) {
#pragma unroll
        for (int j = 0; j < WG_NJ; ++j) {
          uint32_t mk0 = 0u, mk1 = 0u;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = tb + 8 * j + 2 * t + (e & 1);
            const int qp = (e >> 1) ? qp1 : qp0;
            const bool ok = key < hi && key <= qp && (W == 0 || key > qp - W);
            if (e >> 1) mk1 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
            else mk0 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
          }
          sc16[2 * j] = (sc16[2 * j] & mk0) | (~mk0 & 0xFC00FC00u);
          sc16[2 * j + 1] = (sc16[2 * j + 1] & mk1) | (~mk1 & 0xFC00FC00u);
        }
      }
      uint32_t x0 = 0xFC00FC00u, x1 = 0xFC00FC00u;
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) {
        x0 = hmax2(x0, sc16[2 * j]);
        x1 = hmax2(x1, sc16[2 * j + 1]);
      }
      const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&x0));
      const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&x1));
      float rm0 = fmaxf(f0.x, f0.y), rm1 = fmaxf(f1.x, f1.y);
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
      const float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
      alpha0 = ex2((m0 - mn0) * qc);
      alpha1 = ex2((m1 - mn1) * qc);
      m0 = mn0;
      m1 = mn1;
      const uint32_t mb0 = pack_half2(fmaxf(mn0, -60000.f), fmaxf(mn0, -60000.f));
      const uint32_t mb1 = pack_half2(fmaxf(mn1, -60000.f), fmaxf(mn1, -60000.f));
      uint32_t ls0 = 0u, ls1 = 0u;
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) {
        pk[j][0] = ex2_h2(hmul2(hsub2(sc16[2 * j], mb0), qc2));
        pk[j][1] = ex2_h2(hmul2(hsub2(sc16[2 * j + 1], mb1), qc2));
        ls0 = hadd2(ls0, pk[j][0]);
        ls1 = hadd2(ls1, pk[j][1]);
      }
      const float2 g0 = __half22float2(*reinterpret_cast<__half2*>(&ls0));
      const float2 g1 = __half22float2(*reinterpret_cast<__half2*>(&ls1));
      l0 = l0 * alpha0 + g0.x + g0.y;
      l1 = l1 * alpha1 + g1.x + g1.y;
    } else {
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) pk[j][0] = pk[j][1] = 0u;
    }
#else
    if (warp_active) {
      if (need_mask) {
#pragma unroll
        for (int j = 0; j < WG_NJ; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = tb + 8 * j + 2 * t + (e & 1);
            const int qp = (e >> 1) ? qp1 : qp0;
            const bool ok = key < hi && key <= qp && (W == 0 || key > qp - W);
            sc[4 * j + e] = ok ? sc[4 * j + e] : -1e37f;
          }
      }
      float rm0 = -3e38f, rm1 = -3e38f;
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) {
        rm0 = fmaxf(rm0, fmaxf(sc[4 * j], sc[4 * j + 1]));
        rm1 = fmaxf(rm1, fmaxf(sc[4 * j + 2], sc[4 * j + 3]));
      }
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
      const float mn0 = fmaxf(m0, rm0 * qc), mn1 = fmaxf(m1, rm1 * qc);
      alpha0 = ex2(m0 - mn0);
      alpha1 = ex2(m1 - mn1);
      m0 = mn0;
      m1 = mn1;
      uint32_t ls0 = 0u, ls1 = 0u;
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) {
        pk[j][0] = ex2_h2(cvt_h2(fmaf(sc[4 * j], qc, -mn0), fmaf(sc[4 * j + 1], qc, -mn0)));
        pk[j][1] = ex2_h2(cvt_h2(fmaf(sc[4 * j + 2], qc, -mn1), fmaf(sc[4 * j + 3], qc, -mn1)));
        ls0 = hadd2(ls0, pk[j][0]);
        ls1 = hadd2(ls1, pk[j][1]);
      }
      const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&ls0));
      const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&ls1));
      l0 = l0 * alpha0 + f0.x + f0.y;
      l1 = l1 * alpha1 + f1.x + f1.y;
    } else {
#pragma unroll
      for (int j = 0; j < WG_NJ; ++j) pk[j][0] = pk[j][1] = 0u;
    }
#endif
    if (__any_sync(0xffffffffu, (alpha0 != 1.f) | (alpha1 != 1.f))) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= alpha0;
        o[4 * j + 1] *= alpha0;
        o[4 * j + 2] *= alpha1;
        o[4 * j + 3] *= alpha1;
      }
    }

    TPH(4)
    dk_cur = wgd(sK0 + ((it + 1) % NSTAGE) * WG_TILE, 2, 16, 512);
    dk_cur2 = dk_cur + 2;
    wg_fence();
#pragma unroll
    for (int kc2 = 0; kc2 < WG_NKC; ++kc2)
      wgmma_f16_m64n64k16_ra(o, pk[2 * kc2][0], pk[2 * kc2][1], pk[2 * kc2 + 1][0], pk[2 * kc2 + 1][1],
                             wgd(sVH + kc2 * 2048, 1, 8192, 1024), 1);
    wg_commit();
#if WG_PV_OVERLAP
#else
    wg_wait0();
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i])::"memory");
#endif
    TPH(5)
  }
  wg_wait0();
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i])::"memory");
  cp_wait<0>();
#ifdef WG_TIME
  if (tid == 0 && blockIdx.x == 3 && blockIdx.y == 3) for (int i = 0; i < 8; ++i) g_wgtime[i] = tph[i];
#endif

  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  if (r0 < rows_out) {
    if (t == 0) { pm_blk[r0] = WG_M_OUT(m0); pl_blk[r0] = l0; }
#pragma unroll
    for (int j = 0; j < 8; ++j) *reinterpret_cast<float2*>(pacc_blk + (size_t)r0 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j], o[4 * j + 1]);
  }
  if (r1 < rows_out) {
    if (t == 0) { pm_blk[r1] = WG_M_OUT(m1); pl_blk[r1] = l1; }
#pragma unroll
    for (int j = 0; j < 8; ++j) *reinterpret_cast<float2*>(pacc_blk + (size_t)r1 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2], o[4 * j + 3]);
  }
}

template <int NSTAGE>
static void launchwgf(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
                      torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc,
                      torch::Tensor pm, torch::Tensor pl, int64_t L, int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC,
                      int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb, double log2_theta, int64_t rope, int64_t pdl, int64_t early) {
  const int smem = 1024 + 4096 + 2 * WG_VH + NSTAGE * 2 * WG_TILE + ((early & 2) ? 4096 : 0);
  auto kfn = attnwgf_kernel<NSTAGE>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024 + 4096 + 2 * WG_VH + NSTAGE * 2 * WG_TILE + 4096);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NC * HKV, B, 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (g_pdl && pdl) ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kfn, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     reinterpret_cast<const long long*>(positions.data_ptr()), reinterpret_cast<const long long*>(cache_loc.data_ptr()),
                     reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(),
                     seqlens.data_ptr<int>(), kscale.data_ptr<float>(), vscale.data_ptr<float>(), pacc.data_ptr<float>(),
                     pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)L, (int)HQ, (int)HKV, (int)P, (int)W, (int)NC,
                     (int)BLOCK_M, (float)qk_c, (int)sb, (float)log2_theta, (int)rope, (int)early);
}


__device__ __forceinline__ uint32_t cl_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
__device__ __forceinline__ float cl_ld1(uint32_t a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ float4 cl_ld4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __noinline__ void cl_merge_fn(const bool dry, const uint32_t stg_s, const int NC, const int rr0, const int rr1, const int rstep, const int hl, const int b, const int h, const int HQ, const int HKV,
                                         const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out, const float vs, const uint2 graw0) {
  const unsigned hmask = ((threadIdx.x & 31) >> 4) ? 0xffff0000u : 0x0000ffffu;
  const uint32_t me = (uint32_t)(blockIdx.x % NC);
  for (int rr = rr0; rr < rr1; rr += rstep) {
    float mv[8], lv[8];
    float4 av[8];
#pragma unroll
    for (int cc = 0; cc < 8; ++cc)
      if (cc < NC) {
        const uint32_t pe = cl_mapa(stg_s, dry ? me : (uint32_t)cc);
        mv[cc] = cl_ld1(pe + (64 * 72 + rr) * 4);
        lv[cc] = cl_ld1(pe + (64 * 72 + 64 + rr) * 4);
        av[cc] = cl_ld4(pe + (rr * 72 + 4 * hl) * 4);
      }
    const int tok = b * 8 + (rr >> 3), hq = h * 8 + (rr & 7);
    const uint2 graw = dry ? make_uint2(0u, 0u) : (rr == rr0 ? graw0 : ld_after_wait_v2(qkv + (size_t)tok * ((size_t)(2 * HQ + 2 * HKV) * 64) + (size_t)(HQ + 2 * HKV) * 64 + (size_t)hq * 64 + 4 * hl));
    float M = -1e30f;
#pragma unroll
    for (int cc = 0; cc < 8; ++cc)
      if (cc < NC) M = fmaxf(M, mv[cc]);
    float Ls = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int cc = 0; cc < 8; ++cc)
      if (cc < NC) {
        const float wgt = ex2(mv[cc] - M);
        Ls += wgt * lv[cc];
        a0 += wgt * av[cc].x;
        a1 += wgt * av[cc].y;
        a2 += wgt * av[cc].z;
        a3 += wgt * av[cc].w;
      }
    const float sc = rcp_approx(Ls) * vs;
    float o0 = a0 * sc, o1 = a1 * sc, o2 = a2 * sc, o3 = a3 * sc;
    float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(hmask, ss, off);
    const float rq2 = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float L2E = 1.4426950408889634f;
    o0 *= rq2 * rcp_approx(1.f + ex2(-bf_lo(graw.x) * L2E));
    o1 *= rq2 * rcp_approx(1.f + ex2(-bf_hi(graw.x) * L2E));
    o2 *= rq2 * rcp_approx(1.f + ex2(-bf_lo(graw.y) * L2E));
    o3 *= rq2 * rcp_approx(1.f + ex2(-bf_hi(graw.y) * L2E));
    if (!dry) {
      *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * HQ + hq) * 64 + 4 * hl) = __floats2bfloat162_rn(o0, o1);
      *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * HQ + hq) * 64 + 4 * hl + 2) = __floats2bfloat162_rn(o2, o3);
    }
  }
}
template <int NS, int MINB, bool CL, bool ST, bool WARM = false>
__global__ void __launch_bounds__(128, MINB)
attnwg2f_kernel(const __nv_bfloat16* __restrict__ qkv, const long long* __restrict__ positions, const long long* __restrict__ cache_loc,
                uint8_t* kcw, uint8_t* vcw, const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
                const float* __restrict__ vscale, float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl, int stride_pt,
                int HQ, int HKV, int W, int NC, int BLOCK_M, float qk_c, int sb, float log2_theta, int rope, int qlo, __nv_bfloat16* out) {
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (base - raw);
  const uint32_t sQ = base, sVH0 = sQ + 4096, sOne = sVH0 + 2 * 8192, sK0 = sOne + 512, sV0 = sK0 + NS * 4096, sQL = sV0 + NS * 4096;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = CL ? (int)(blockIdx.x % NC) : (int)(blockIdx.x / HKV), h = CL ? (int)(blockIdx.x / NC) : (int)(blockIdx.x % HKV), b = blockIdx.y;
  const int seq = max(ld_in_s32(seqlens + b) - sb, 0);
  const long long posA = rope ? ld_in_s64(positions + (size_t)b * 8 + warp) : 0, posB = rope ? ld_in_s64(positions + (size_t)b * 8 + warp + 4) : 0;
  const float ksc = ld_in_f32(kscale), vsc = ld_in_f32(vscale);
  const long long locA = ld_in_s64(cache_loc + (size_t)b * 8 + warp), locB = ld_in_s64(cache_loc + (size_t)b * 8 + warp + 4);
  const int last = seq + 8;
  const int first = W > 0 ? max(seq - W + 1, 0) : 0;
  const int chunk = ((last - first + NC - 1) / NC + 63) / 64 * 64;
  const int lo = first + c * chunk;
  int hi = min(lo + chunk, last);
  int ntiles = lo < hi ? (hi - lo + 63) / 64 : 0;
  float* pacc_blk = pacc + (size_t)(((b * HKV + h) * NC + c) * BLOCK_M) * 64;
  float* pm_blk = pm + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  float* pl_blk = pl + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  if (!CL && ntiles == 0) {
    PDL_WAIT();
    for (int i = tid; i < 64 * 64; i += 128) pacc_blk[i] = 0.f;
    if (tid < 64) { pm_blk[tid] = -1e30f; pl_blk[tid] = 0.f; }
    return;
  }
  if (CL && ntiles == 0) { hi = lo; ntiles = 1; }
  PDL_TRIGGER();
  WG2TS(0)
  const float qc = qk_c * ksc;
  const uint32_t qc2 = pack_half2(qc, qc);

  const int ch_p = tid & 3;
  const int ktid = tid >> 2;
  const int* ip = pt + (size_t)b * stride_pt + lo + ktid;
  const uint8_t* kp = kcw + (h * 64 + ch_p * 16);
  const uint8_t* vp = vcw + (h * 64 + ch_p * 16);
  const uint32_t row_bytes = (uint32_t)(HKV * 64);
  uint32_t sd = swz(ktid, ch_p);
  int rem0 = hi - lo - ktid;
  int old0 = seq - lo - ktid;
  auto load_idx = [&](int tile, int (&idx)[2]) {
    const int r = rem0 - tile * 64, o = old0 - tile * 64;
    idx[0] = r > 0 ? (o > 0 ? ldg_pt(ip + tile * 64) : -2) : -1;
    idx[1] = r > 32 ? (o > 32 ? ldg_pt(ip + tile * 64 + 32) : -2) : -1;
  };
  auto issue = [&](int tile, int stage, const int (&idx)[2]) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (idx[u] == -2) continue;
      const bool ok = idx[u] >= 0;
      const size_t off = ok ? (size_t)((uint32_t)idx[u] * row_bytes) : 0;
      cp_async16_zfill(sK0 + stage * 4096 + sd + 2048 * u, kp + off, !ok);
      cp_async16_zfill(sV0 + stage * 4096 + sd + 2048 * u, vp + off, !ok);
    }
  };
  uint32_t vo[2];
  vo[0] = ktid * 128 + (((2 * ch_p) ^ (ktid & 7)) << 4);
  vo[1] = ktid * 128 + (((2 * ch_p + 1) ^ (ktid & 7)) << 4);
  auto widen = [&](int stage, uint32_t sVH) {
    uint4 v[2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "r"(sV0 + stage * 4096 + sd + 2048 * u));
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint4 h0, h1;
      h0.x = e4m3x2_to_f16x2(v[u].x); h0.y = e4m3x2_to_f16x2(v[u].x >> 16); h0.z = e4m3x2_to_f16x2(v[u].y); h0.w = e4m3x2_to_f16x2(v[u].y >> 16);
      h1.x = e4m3x2_to_f16x2(v[u].z); h1.y = e4m3x2_to_f16x2(v[u].z >> 16); h1.z = e4m3x2_to_f16x2(v[u].w); h1.w = e4m3x2_to_f16x2(v[u].w >> 16);
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sVH + vo[0] + 4096 * u), "r"(h0.x), "r"(h0.y), "r"(h0.z), "r"(h0.w));
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sVH + vo[1] + 4096 * u), "r"(h1.x), "r"(h1.y), "r"(h1.z), "r"(h1.w));
    }
  };
  asm volatile("" : "+r"(sd), "+r"(vo[0]), "+r"(vo[1]));
  {
    uint64_t ip_ = (uint64_t)ip, kp_ = (uint64_t)kp, vp_ = (uint64_t)vp;
    asm volatile("" : "+l"(ip_), "+l"(kp_), "+l"(vp_));
    ip = (const int*)ip_; kp = (const uint8_t*)kp_; vp = (const uint8_t*)vp_;
  }
  asm volatile("" : "+r"(rem0), "+r"(old0));
  int pro[NS - 1][2];
  int nxt[2];
#pragma unroll
  for (int s_ = 0; s_ < NS - 1; ++s_) load_idx(s_, pro[s_]);
  load_idx(NS - 1, nxt);
  __shared__ float2 sm_cs[8][32];
  if (rope) {
    float s_, c_;
    sincos_red((float)posA * ex2(-((float)lane * (1.f / 32.f)) * log2_theta), s_, c_);
    sm_cs[warp][lane] = make_float2(c_, s_);
    sincos_red((float)posB * ex2(-((float)lane * (1.f / 32.f)) * log2_theta), s_, c_);
    sm_cs[warp + 4][lane] = make_float2(c_, s_);
  }
#pragma unroll
  for (int s_ = 0; s_ < NS - 1; ++s_) {
    issue(s_, s_, pro[s_]);
    cp_commit();
  }
  if constexpr (CL && WARM) {
    if (warp >= 2) {
      cl_merge_fn(true, smem_u32(smem + (sQ - base)), NC, (warp << 1) | (lane >> 4), 64, 64, lane & 15, b, h, HQ, HKV, qkv, out, 0.f, make_uint2(0u, 0u));
    }
  }

  WG2TS(1)
  PDL_WAIT();
  WG2TS(2)
  const size_t row_len = (size_t)(2 * HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qkv_b = qkv + (size_t)b * 8 * row_len;
  const int qr = tid >> 1, qh = tid & 1;
  uint4 qraw[4];
  {
    const __nv_bfloat16* qp = qkv_b + (size_t)(qr >> 3) * row_len + (h * 8 + (qr & 7)) * 64 + 32 * qh;
#pragma unroll
    for (int k = 0; k < 4; ++k) qraw[k] = ld_after_wait_v4(qp + 8 * k);
  }
  uint32_t kraw[2] = {0, 0}, vraw[2] = {0, 0};
  const bool new_row[2] = {seq + warp >= lo && seq + warp < hi, seq + warp + 4 >= lo && seq + warp + 4 < hi};
#pragma unroll
  for (int s2 = 0; s2 < 2; ++s2)
    if (new_row[s2]) {
      const __nv_bfloat16* rp = qkv_b + (size_t)(warp + 4 * s2) * row_len + h * 64 + 2 * lane;
      kraw[s2] = ld_after_wait_u32(rp + HQ * 64);
      vraw[s2] = ld_after_wait_u32(rp + (HQ + HKV) * 64);
    }
  __syncthreads();

  {
    float v[32];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[8 * k] = bf_lo(qraw[k].x); v[8 * k + 1] = bf_hi(qraw[k].x); v[8 * k + 2] = bf_lo(qraw[k].y); v[8 * k + 3] = bf_hi(qraw[k].y);
      v[8 * k + 4] = bf_lo(qraw[k].z); v[8 * k + 5] = bf_hi(qraw[k].z); v[8 * k + 6] = bf_lo(qraw[k].w); v[8 * k + 7] = bf_hi(qraw[k].w);
    }
#pragma unroll
    for (int e = 0; e < 32; ++e) ss += v[e] * v[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const int j = qr >> 3;
    uint32_t pk4[8], pl4[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x0 = v[4 * k] * rq, x1 = v[4 * k + 1] * rq, x2 = v[4 * k + 2] * rq, x3 = v[4 * k + 3] * rq;
      if (rope) {
        const float2 cs0 = sm_cs[j][16 * qh + 2 * k], cs1 = sm_cs[j][16 * qh + 2 * k + 1];
        const float y0 = x0 * cs0.x - x1 * cs0.y, y1 = x0 * cs0.y + x1 * cs0.x;
        const float y2 = x2 * cs1.x - x3 * cs1.y, y3 = x2 * cs1.y + x3 * cs1.x;
        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
      }
      pk4[k] = e4m3x4_f32(x0, x1, x2, x3);
      if (qlo) {
        const uint32_t h01 = e4m3x2_to_f16x2(pk4[k]), h23 = e4m3x2_to_f16x2(pk4[k] >> 16);
        const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&h01)), hb = __half22float2(*reinterpret_cast<const __half2*>(&h23));
        pl4[k] = e4m3x4_f32(x0 - ha.x, x1 - ha.y, x2 - hb.x, x3 - hb.y);
      }
    }
    *reinterpret_cast<uint4*>(smem + (sQ - base) + swz(qr, 2 * qh)) = make_uint4(pk4[0], pk4[1], pk4[2], pk4[3]);
    *reinterpret_cast<uint4*>(smem + (sQ - base) + swz(qr, 2 * qh + 1)) = make_uint4(pk4[4], pk4[5], pk4[6], pk4[7]);
    if (qlo) {
      *reinterpret_cast<uint4*>(smem + (sQL - base) + swz(qr, 2 * qh)) = make_uint4(pl4[0], pl4[1], pl4[2], pl4[3]);
      *reinterpret_cast<uint4*>(smem + (sQL - base) + swz(qr, 2 * qh + 1)) = make_uint4(pl4[4], pl4[5], pl4[6], pl4[7]);
    }
  }
  *reinterpret_cast<uint32_t*>(smem + (sOne - base) + 4 * tid) = 0x3C003C00u;

  __shared__ uint16_t sm_nkv[4][2][2][32];
#pragma unroll
  for (int s2 = 0; s2 < 2; ++s2) {
    if (!new_row[s2]) continue;
    const int jj = warp + 4 * s2;
    float k0 = bf_lo(kraw[s2]), k1 = bf_hi(kraw[s2]);
    float sk = k0 * k0 + k1 * k1;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o2);
    const float rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
    k0 *= rk;
    k1 *= rk;
    if (rope) {
      const float2 cs0 = sm_cs[jj][lane];
      const float r0_ = k0 * cs0.x - k1 * cs0.y, r1_ = k0 * cs0.y + k1 * cs0.x;
      k0 = r0_;
      k1 = r1_;
    }
    const uint32_t nk = e4m3x2_f32(k0 / ksc, k1 / ksc);
    const uint32_t nv = e4m3x2_f32(bf_lo(vraw[s2]) / vsc, bf_hi(vraw[s2]) / vsc);
    const size_t dst = (size_t)(s2 ? locB : locA) * (size_t)(HKV * 64) + h * 64 + 2 * lane;
    *reinterpret_cast<uint16_t*>(kcw + dst) = (uint16_t)nk;
    *reinterpret_cast<uint16_t*>(vcw + dst) = (uint16_t)nv;
    sm_nkv[warp][s2][0][lane] = (uint16_t)nk;
    sm_nkv[warp][s2][1][lane] = (uint16_t)nv;
  }
  WG2TS(3)
  const int it_new = max(seq - lo, 0) / 64;
  auto inject = [&](int tile) {
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      const int jj = warp + 4 * s2;
      const int p = seq + jj - lo;
      if (new_row[s2] && p / 64 == tile) {
        const int off = swz(p % 64, lane >> 3) + ((2 * lane) & 15);
        *reinterpret_cast<uint16_t*>(smem + (sK0 - base) + (tile % NS) * 4096 + off) = sm_nkv[warp][s2][0][lane];
        *reinterpret_cast<uint16_t*>(smem + (sV0 - base) + (tile % NS) * 4096 + off) = sm_nkv[warp][s2][1][lane];
      }
    }
  };

  const int r0 = 16 * warp + g, r1 = r0 + 8;
  const int qp0 = seq + (r0 >> 3), qp1 = seq + (r1 >> 3);
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float ls[4] = {0.f, 0.f, 0.f, 0.f};
  float m0 = -1e30f, m1 = -1e30f;
  uint64_t dq = wgd(sQ, 2, 16, 512);
  uint64_t dk0 = wgd(sK0, 2, 16, 512);
  uint64_t dv0 = wgd(sVH0, 1, 8192, 1024);
  uint64_t d_one = wgd(sOne, 0, 128, 256);
  uint64_t dql = wgd(sQL, 2, 16, 512);
  asm volatile("" : "+l"(dq), "+l"(dk0), "+l"(dv0), "+l"(d_one), "+l"(dql));
  const uint64_t dq2 = dq + 2, dql2 = dql + 2;

  cp_wait<NS - 2>();
  if (it_new == 0) {
    inject(0);
    __syncthreads();
  }
  widen(0, sVH0);
  fence_async_smem();
  __syncthreads();
  WG2TS(4)

  const int tb_hi = min(hi - 64, seq - 63);
  const int tb_lo = W > 0 ? seq + 8 - W : -0x40000000;

  auto step = [&](int PAR, int it) {
    const int tb = lo + it * 64;
    const int stage = it % NS;
    {
      issue(it + NS - 1, (it + NS - 1) % NS, nxt);
      cp_commit();
      load_idx(it + NS, nxt);
    }
    uint32_t sc16[16];
    {
      const uint64_t dk = dk0 + (uint64_t)(stage * 256);
      wg_fence();
      wgmma_e4m3_m64n64k32_h(sc16, dq, dk, 0);
      wgmma_e4m3_m64n64k32_h(sc16, dq2, dk + 2, 1);
      if (qlo) {
        wgmma_e4m3_m64n64k32_h(sc16, dql, dk, 1);
        wgmma_e4m3_m64n64k32_h(sc16, dql2, dk + 2, 1);
      }
      wg_commit();
      wg_wait0();
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(sc16[i])::"memory");
    WG2TP(it, 0)

    if (tb < tb_lo || tb > tb_hi) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t mk0 = 0u, mk1 = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int key = tb + 8 * j + 2 * t + (e & 1);
          const int qp = (e >> 1) ? qp1 : qp0;
          const bool ok = key < hi && key <= qp && (W == 0 || key > qp - W);
          if (e >> 1) mk1 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
          else mk0 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
        }
        sc16[2 * j] = (sc16[2 * j] & mk0) | (~mk0 & 0xFC00FC00u);
        sc16[2 * j + 1] = (sc16[2 * j + 1] & mk1) | (~mk1 & 0xFC00FC00u);
      }
    }
    uint32_t x0 = 0xFC00FC00u, x1 = 0xFC00FC00u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x0 = hmax2(x0, sc16[2 * j]);
      x1 = hmax2(x1, sc16[2 * j + 1]);
    }
    const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&x0));
    const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&x1));
    float rm0 = fmaxf(f0.x, f0.y), rm1 = fmaxf(f1.x, f1.y);
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
    const float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
    const float alpha0 = ex2((m0 - mn0) * qc), alpha1 = ex2((m1 - mn1) * qc);
    m0 = mn0;
    m1 = mn1;
    const float nb0 = -fmaxf(mn0, -60000.f) * qc, nb1 = -fmaxf(mn1, -60000.f) * qc;
    const uint32_t nm0 = pack_half2(nb0, nb0), nm1 = pack_half2(nb1, nb1);
    uint32_t pk[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pk[j][0] = ex2_h2(hfma2(sc16[2 * j], qc2, nm0));
      pk[j][1] = ex2_h2(hfma2(sc16[2 * j + 1], qc2, nm1));
    }
    if (__any_sync(0xffffffffu, (alpha0 != 1.f) | (alpha1 != 1.f))) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= alpha0;
        o[4 * j + 1] *= alpha0;
        o[4 * j + 2] *= alpha1;
        o[4 * j + 3] *= alpha1;
      }
      ls[0] *= alpha0; ls[1] *= alpha0; ls[2] *= alpha1; ls[3] *= alpha1;
    }
    WG2TP(it, 1)
    {
      const uint64_t dv = dv0 + (uint64_t)(PAR * 512);
      wg_fence();
#pragma unroll
      for (int kc2 = 0; kc2 < 4; ++kc2) {
        wgmma_f16_m64n64k16_ra(o, pk[2 * kc2][0], pk[2 * kc2][1], pk[2 * kc2 + 1][0], pk[2 * kc2 + 1][1], dv + (uint64_t)(kc2 * 128), 1);
        wgmma_f16_m64n8k16_ra(ls, pk[2 * kc2][0], pk[2 * kc2][1], pk[2 * kc2 + 1][0], pk[2 * kc2 + 1][1], d_one, 1);
      }
      wg_commit();
    }
    WG2TP(it, 2)
    if (it + 1 < ntiles) {
      cp_wait<NS - 2>();
      if (it + 1 >= it_new && it + 1 <= it_new + 1) {
        inject(it + 1);
        __syncthreads();
      }
      widen((it + 1) % NS, sVH0 + (PAR ^ 1) * 8192);
    }
    WG2TP(it, 3)
    wg_wait0();
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i])::"memory");
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(ls[i])::"memory");
    if (it + 1 < ntiles) {
      fence_async_smem();
      __syncthreads();
    }
    WG2TP(it, 4)
  };
  for (int it = 0; it < ntiles; ++it) { step(it & 1, it); WG2TS(5 + (it < 6 ? it : 6)) }
  cp_wait<0>();
  WG2TS(12)

  if constexpr (!CL) {
    if (t == 0) { pm_blk[r0] = m0 * qc; pl_blk[r0] = ls[0]; pm_blk[r1] = m1 * qc; pl_blk[r1] = ls[2]; }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *reinterpret_cast<float2*>(pacc_blk + (size_t)r0 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(pacc_blk + (size_t)r1 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    WG2TS(13)
  } else {
    __syncthreads();
    float* stgO = reinterpret_cast<float*>(smem + (sQ - base));
    float* stgM = stgO + 64 * 72;
    float* stgL = stgM + 64;
    if (t == 0) { stgM[r0] = m0 * qc; stgL[r0] = ls[0]; stgM[r1] = m1 * qc; stgL[r1] = ls[2]; }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *reinterpret_cast<float2*>(stgO + r0 * 72 + 8 * j + 2 * t) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(stgO + r1 * 72 + 8 * j + 2 * t) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    const float vs = ld_in_f32(vscale);
    const int rank = (int)(blockIdx.x % NC);
    const int rpc = (64 + NC - 1) / NC;
    const int hw = (warp << 1) | (lane >> 4), hl = lane & 15;
    const int rr0 = rank * rpc + hw, rr1 = min(64, (rank + 1) * rpc);
    uint2 graw0 = make_uint2(0u, 0u);
    if (rr0 < rr1) graw0 = ld_after_wait_v2(qkv + (size_t)(b * 8 + (rr0 >> 3)) * ((size_t)(2 * HQ + 2 * HKV) * 64) + (size_t)(HQ + 2 * HKV) * 64 + (size_t)(h * 8 + (rr0 & 7)) * 64 + 4 * hl);
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    const uint32_t stg_s = smem_u32(stgO);
    if constexpr (WARM) {
      cl_merge_fn(false, stg_s, NC, rr0, rr1, 8, hl, b, h, HQ, HKV, qkv, out, vs, graw0);
    } else {
      const unsigned hmask = (lane >> 4) ? 0xffff0000u : 0x0000ffffu;
      for (int rr = rr0; rr < rr1; rr += 8) {
        float mv[8], lv[8];
        float4 av[8];
  #pragma unroll
        for (int cc = 0; cc < 8; ++cc)
          if (cc < NC) {
            const uint32_t pe = cl_mapa(stg_s, (uint32_t)cc);
            mv[cc] = cl_ld1(pe + (64 * 72 + rr) * 4);
            lv[cc] = cl_ld1(pe + (64 * 72 + 64 + rr) * 4);
            av[cc] = cl_ld4(pe + (rr * 72 + 4 * hl) * 4);
          }
        const int tok = b * 8 + (rr >> 3), hq = h * 8 + (rr & 7);
        const uint2 graw = rr == rr0 ? graw0 : ld_after_wait_v2(qkv + (size_t)tok * ((size_t)(2 * HQ + 2 * HKV) * 64) + (size_t)(HQ + 2 * HKV) * 64 + (size_t)hq * 64 + 4 * hl);
        float M = -1e30f;
  #pragma unroll
        for (int cc = 0; cc < 8; ++cc)
          if (cc < NC) M = fmaxf(M, mv[cc]);
        float Ls = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  #pragma unroll
        for (int cc = 0; cc < 8; ++cc)
          if (cc < NC) {
            const float wgt = ex2(mv[cc] - M);
            Ls += wgt * lv[cc];
            a0 += wgt * av[cc].x;
            a1 += wgt * av[cc].y;
            a2 += wgt * av[cc].z;
            a3 += wgt * av[cc].w;
          }
        float o0 = __fdiv_rn(a0, Ls) * vs, o1 = __fdiv_rn(a1, Ls) * vs, o2 = __fdiv_rn(a2, Ls) * vs, o3 = __fdiv_rn(a3, Ls) * vs;
        float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
  #pragma unroll
        for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(hmask, ss, off);
        const float rq2 = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        o0 *= rq2;
        o1 *= rq2;
        o2 *= rq2;
        o3 *= rq2;
        o0 *= __fdiv_rn(1.f, 1.f + expf(-bf_lo(graw.x)));
        o1 *= __fdiv_rn(1.f, 1.f + expf(-bf_hi(graw.x)));
        o2 *= __fdiv_rn(1.f, 1.f + expf(-bf_lo(graw.y)));
        o3 *= __fdiv_rn(1.f, 1.f + expf(-bf_hi(graw.y)));
        *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * HQ + hq) * 64 + 4 * hl) = __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * HQ + hq) * 64 + 4 * hl + 2) = __floats2bfloat162_rn(o2, o3);
      }
    }
    WG2TS(13)
    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  WG2TS(14)
}

template <int NS, int MINB, bool CL, bool ST, bool WARM = false>
static int launchwg2f_t(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
                         torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl,
                         int64_t HQ, int64_t HKV, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb, double log2_theta,
                         int64_t rope, int64_t qlo, int64_t pdl, torch::Tensor out) {
  const int smem = 1024 + 4096 + 2 * 8192 + 512 + NS * 8192 + (qlo ? 4096 : 0);
  auto kfn = attnwg2f_kernel<NS, MINB, CL, ST, WARM>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024 + 4096 + 2 * 8192 + 512 + NS * 8192 + 4096);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NC * HKV, B, 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int nat = 0;
  if (CL) {
    attr[nat].id = cudaLaunchAttributeClusterDimension;
    attr[nat].val.clusterDim.x = (unsigned)NC;
    attr[nat].val.clusterDim.y = 1;
    attr[nat].val.clusterDim.z = 1;
    ++nat;
  }
  if (g_pdl && pdl) {
    attr[nat].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[nat].val.programmaticStreamSerializationAllowed = 1;
    ++nat;
  }
  cfg.attrs = attr;
  cfg.numAttrs = nat;
  cudaLaunchKernelEx(&cfg, kfn, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     reinterpret_cast<const long long*>(positions.data_ptr()), reinterpret_cast<const long long*>(cache_loc.data_ptr()),
                     reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(),
                     seqlens.data_ptr<int>(), kscale.data_ptr<float>(), vscale.data_ptr<float>(), pacc.data_ptr<float>(),
                     pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)HQ, (int)HKV, (int)W, (int)NC,
                     (int)BLOCK_M, (float)qk_c, (int)sb, (float)log2_theta, (int)rope, (int)qlo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  return (int)cudaGetLastError();
}

template <int NS, int MINB>
static int64_t wg2f_clusters_t(int64_t nc, int64_t hkv, int64_t B) {
  auto kfn = attnwg2f_kernel<NS, MINB, true, false>;
  const int smem = 1024 + 4096 + 2 * 8192 + 512 + NS * 8192 + 4096;
  cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(nc * hkv), (unsigned)B, 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)nc;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = -1;
  const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)kfn, &cfg);
  return e == cudaSuccess ? n : -100 - (int)e;
}
template <int NS, int MINB, bool CL, bool WARM = false>
__global__ void __launch_bounds__(256, MINB)
attnwg2m_kernel(const __nv_bfloat16* __restrict__ qkv, const long long* __restrict__ positions, const long long* __restrict__ cache_loc,
                uint8_t* kcw, uint8_t* vcw, const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
                const float* __restrict__ vscale, float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl, int stride_pt,
                int HQ, int HKV, int W, int NC, int BLOCK_M, float qk_c, int sb, float log2_theta, int rope, int qlo, __nv_bfloat16* out) {
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (base - raw);
  constexpr uint32_t WGB = 2 * 8192 + 2 * NS * 4096;
  const int wgi = threadIdx.x >> 7;
  const int tid = threadIdx.x & 127, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const uint32_t sQ = base, sQL = base + 4096, sOne = base + 8192, sVH0 = base + 9216 + wgi * WGB, sK0 = sVH0 + 2 * 8192, sV0 = sK0 + NS * 4096;
  auto bar_wg = [&]() { if (wgi) asm volatile("bar.sync 2, 128;\n" ::: "memory"); else asm volatile("bar.sync 1, 128;\n" ::: "memory"); };
  auto bar_cta = [&]() { asm volatile("bar.sync 0, 256;\n" ::: "memory"); };
  const int c = CL ? (int)(blockIdx.x % NC) : (int)(blockIdx.x / HKV), h = CL ? (int)(blockIdx.x / NC) : (int)(blockIdx.x % HKV), b = blockIdx.y;
  const int seq = max(ld_in_s32(seqlens + b) - sb, 0);
  const long long posA = rope ? ld_in_s64(positions + (size_t)b * 8 + warp) : 0, posB = rope ? ld_in_s64(positions + (size_t)b * 8 + warp + 4) : 0;
  const float ksc = ld_in_f32(kscale), vsc = ld_in_f32(vscale);
  const long long locA = ld_in_s64(cache_loc + (size_t)b * 8 + warp), locB = ld_in_s64(cache_loc + (size_t)b * 8 + warp + 4);
  const int last = seq + 8;
  const int first = W > 0 ? max(seq - W + 1, 0) : 0;
  const int chunk = ((last - first + NC - 1) / NC + 63) / 64 * 64;
  const int lo = first + c * chunk;
  int hi = min(lo + chunk, last);
  int ntiles = lo < hi ? (hi - lo + 63) / 64 : 0;
  float* pacc_blk = pacc + (size_t)(((b * HKV + h) * NC + c) * BLOCK_M) * 64;
  float* pm_blk = pm + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  float* pl_blk = pl + (size_t)((b * HKV + h) * NC + c) * BLOCK_M;
  if (!CL && ntiles == 0) {
    PDL_WAIT();
    if (wgi == 0) {
      for (int i = tid; i < 64 * 64; i += 128) pacc_blk[i] = 0.f;
      if (tid < 64) { pm_blk[tid] = -1e30f; pl_blk[tid] = 0.f; }
    }
    return;
  }
  if (CL && ntiles == 0) { hi = lo; ntiles = 1; }
  PDL_TRIGGER();
  const int n1 = max(0, min(ntiles / 2, ntiles - 2));
  const int lo_c = lo, hi_c = hi, ntiles_c = ntiles;
  const int lo_w = lo_c + (wgi ? 0 : n1) * 64;
  const int hi_w = wgi ? min(lo_c + n1 * 64, hi_c) : hi_c;
  const int ntw = wgi ? n1 : ntiles_c - n1;
  const float qc = qk_c * ksc;
  const uint32_t qc2 = pack_half2(qc, qc);

  const int ch_p = tid & 3;
  const int ktid = tid >> 2;
  const int* ip = pt + (size_t)b * stride_pt + lo_w + ktid;
  const uint8_t* kp = kcw + (h * 64 + ch_p * 16);
  const uint8_t* vp = vcw + (h * 64 + ch_p * 16);
  const uint32_t row_bytes = (uint32_t)(HKV * 64);
  uint32_t sd = swz(ktid, ch_p);
  int rem0 = hi_w - lo_w - ktid;
  int old0 = seq - lo_w - ktid;
  auto load_idx = [&](int tile, int (&idx)[2]) {
    const int r = rem0 - tile * 64, o = old0 - tile * 64;
    idx[0] = r > 0 ? (o > 0 ? ldg_pt(ip + tile * 64) : -2) : -1;
    idx[1] = r > 32 ? (o > 32 ? ldg_pt(ip + tile * 64 + 32) : -2) : -1;
  };
  auto issue = [&](int tile, int stage, const int (&idx)[2]) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      if (idx[u] == -2) continue;
      const bool ok = idx[u] >= 0;
      const size_t off = ok ? (size_t)((uint32_t)idx[u] * row_bytes) : 0;
      cp_async16_zfill(sK0 + stage * 4096 + sd + 2048 * u, kp + off, !ok);
      cp_async16_zfill(sV0 + stage * 4096 + sd + 2048 * u, vp + off, !ok);
    }
  };
  uint32_t vo[2];
  vo[0] = ktid * 128 + (((2 * ch_p) ^ (ktid & 7)) << 4);
  vo[1] = ktid * 128 + (((2 * ch_p + 1) ^ (ktid & 7)) << 4);
  auto widen = [&](int stage, uint32_t sVH) {
    uint4 v[2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "r"(sV0 + stage * 4096 + sd + 2048 * u));
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint4 h0, h1;
      h0.x = e4m3x2_to_f16x2(v[u].x); h0.y = e4m3x2_to_f16x2(v[u].x >> 16); h0.z = e4m3x2_to_f16x2(v[u].y); h0.w = e4m3x2_to_f16x2(v[u].y >> 16);
      h1.x = e4m3x2_to_f16x2(v[u].z); h1.y = e4m3x2_to_f16x2(v[u].z >> 16); h1.z = e4m3x2_to_f16x2(v[u].w); h1.w = e4m3x2_to_f16x2(v[u].w >> 16);
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sVH + vo[0] + 4096 * u), "r"(h0.x), "r"(h0.y), "r"(h0.z), "r"(h0.w));
      asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(sVH + vo[1] + 4096 * u), "r"(h1.x), "r"(h1.y), "r"(h1.z), "r"(h1.w));
    }
  };
  asm volatile("" : "+r"(sd), "+r"(vo[0]), "+r"(vo[1]));
  {
    uint64_t ip_ = (uint64_t)ip, kp_ = (uint64_t)kp, vp_ = (uint64_t)vp;
    asm volatile("" : "+l"(ip_), "+l"(kp_), "+l"(vp_));
    ip = (const int*)ip_; kp = (const uint8_t*)kp_; vp = (const uint8_t*)vp_;
  }
  asm volatile("" : "+r"(rem0), "+r"(old0));
  int pro[NS - 1][2];
  int nxt[2];
#pragma unroll
  for (int s_ = 0; s_ < NS - 1; ++s_) load_idx(s_, pro[s_]);
  load_idx(NS - 1, nxt);
  __shared__ float2 sm_cs[8][32];
  if (rope && wgi == 0) {
    float s_, c_;
    sincos_red((float)posA * ex2(-((float)lane * (1.f / 32.f)) * log2_theta), s_, c_);
    sm_cs[warp][lane] = make_float2(c_, s_);
    sincos_red((float)posB * ex2(-((float)lane * (1.f / 32.f)) * log2_theta), s_, c_);
    sm_cs[warp + 4][lane] = make_float2(c_, s_);
  }
#pragma unroll
  for (int s_ = 0; s_ < NS - 1; ++s_) {
    issue(s_, s_, pro[s_]);
    cp_commit();
  }
  if constexpr (CL && WARM) {
    if (wgi == 1) {
      cl_merge_fn(true, smem_u32(smem + (sQ - base)), NC, (((wgi << 2) | warp) << 1) | (lane >> 4), 64, 64, lane & 15, b, h, HQ, HKV, qkv, out, 0.f, make_uint2(0u, 0u));
    }
  }

  if (wgi == 0) PDL_WAIT();
  const size_t row_len = (size_t)(2 * HQ + 2 * HKV) * 64;
  const __nv_bfloat16* qkv_b = qkv + (size_t)b * 8 * row_len;
  const int qr = tid >> 1, qh = tid & 1;
  uint4 qraw[4];
  {
    const __nv_bfloat16* qp = qkv_b + (size_t)(qr >> 3) * row_len + (h * 8 + (qr & 7)) * 64 + 32 * qh;
#pragma unroll
    for (int k = 0; k < 4; ++k) qraw[k] = wgi == 0 ? ld_after_wait_v4(qp + 8 * k) : make_uint4(0, 0, 0, 0);
  }
  uint32_t kraw[2] = {0, 0}, vraw[2] = {0, 0};
  const bool new_row[2] = {seq + warp >= lo_w && seq + warp < hi_w, seq + warp + 4 >= lo_w && seq + warp + 4 < hi_w};
#pragma unroll
  for (int s2 = 0; s2 < 2; ++s2)
    if (new_row[s2]) {
      const __nv_bfloat16* rp = qkv_b + (size_t)(warp + 4 * s2) * row_len + h * 64 + 2 * lane;
      kraw[s2] = ld_after_wait_u32(rp + HQ * 64);
      vraw[s2] = ld_after_wait_u32(rp + (HQ + HKV) * 64);
    }
  if (wgi == 0) bar_wg();

  if (wgi == 0) {
    float v[32];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      v[8 * k] = bf_lo(qraw[k].x); v[8 * k + 1] = bf_hi(qraw[k].x); v[8 * k + 2] = bf_lo(qraw[k].y); v[8 * k + 3] = bf_hi(qraw[k].y);
      v[8 * k + 4] = bf_lo(qraw[k].z); v[8 * k + 5] = bf_hi(qraw[k].z); v[8 * k + 6] = bf_lo(qraw[k].w); v[8 * k + 7] = bf_hi(qraw[k].w);
    }
#pragma unroll
    for (int e = 0; e < 32; ++e) ss += v[e] * v[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const int j = qr >> 3;
    uint32_t pk4[8], pl4[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x0 = v[4 * k] * rq, x1 = v[4 * k + 1] * rq, x2 = v[4 * k + 2] * rq, x3 = v[4 * k + 3] * rq;
      if (rope) {
        const float2 cs0 = sm_cs[j][16 * qh + 2 * k], cs1 = sm_cs[j][16 * qh + 2 * k + 1];
        const float y0 = x0 * cs0.x - x1 * cs0.y, y1 = x0 * cs0.y + x1 * cs0.x;
        const float y2 = x2 * cs1.x - x3 * cs1.y, y3 = x2 * cs1.y + x3 * cs1.x;
        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
      }
      pk4[k] = e4m3x4_f32(x0, x1, x2, x3);
      if (qlo) {
        const uint32_t h01 = e4m3x2_to_f16x2(pk4[k]), h23 = e4m3x2_to_f16x2(pk4[k] >> 16);
        const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&h01)), hb = __half22float2(*reinterpret_cast<const __half2*>(&h23));
        pl4[k] = e4m3x4_f32(x0 - ha.x, x1 - ha.y, x2 - hb.x, x3 - hb.y);
      }
    }
    *reinterpret_cast<uint4*>(smem + (sQ - base) + swz(qr, 2 * qh)) = make_uint4(pk4[0], pk4[1], pk4[2], pk4[3]);
    *reinterpret_cast<uint4*>(smem + (sQ - base) + swz(qr, 2 * qh + 1)) = make_uint4(pk4[4], pk4[5], pk4[6], pk4[7]);
    if (qlo) {
      *reinterpret_cast<uint4*>(smem + (sQL - base) + swz(qr, 2 * qh)) = make_uint4(pl4[0], pl4[1], pl4[2], pl4[3]);
      *reinterpret_cast<uint4*>(smem + (sQL - base) + swz(qr, 2 * qh + 1)) = make_uint4(pl4[4], pl4[5], pl4[6], pl4[7]);
    }
  }
  if (wgi == 0) *reinterpret_cast<uint32_t*>(smem + (sOne - base) + 4 * tid) = 0x3C003C00u;

  __shared__ uint16_t sm_nkv[4][2][2][32];
#pragma unroll
  for (int s2 = 0; s2 < 2; ++s2) {
    if (!new_row[s2]) continue;
    const int jj = warp + 4 * s2;
    float k0 = bf_lo(kraw[s2]), k1 = bf_hi(kraw[s2]);
    float sk = k0 * k0 + k1 * k1;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sk += __shfl_xor_sync(0xffffffffu, sk, o2);
    const float rk = rsqrtf(sk * (1.f / 64.f) + 1e-5f);
    k0 *= rk;
    k1 *= rk;
    if (rope) {
      const float2 cs0 = sm_cs[jj][lane];
      const float r0_ = k0 * cs0.x - k1 * cs0.y, r1_ = k0 * cs0.y + k1 * cs0.x;
      k0 = r0_;
      k1 = r1_;
    }
    const uint32_t nk = e4m3x2_f32(k0 / ksc, k1 / ksc);
    const uint32_t nv = e4m3x2_f32(bf_lo(vraw[s2]) / vsc, bf_hi(vraw[s2]) / vsc);
    const size_t dst = (size_t)(s2 ? locB : locA) * (size_t)(HKV * 64) + h * 64 + 2 * lane;
    *reinterpret_cast<uint16_t*>(kcw + dst) = (uint16_t)nk;
    *reinterpret_cast<uint16_t*>(vcw + dst) = (uint16_t)nv;
    sm_nkv[warp][s2][0][lane] = (uint16_t)nk;
    sm_nkv[warp][s2][1][lane] = (uint16_t)nv;
  }
  const int it_new = max(seq - lo_w, 0) / 64;
  auto inject = [&](int tile) {
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
      const int jj = warp + 4 * s2;
      const int p = seq + jj - lo_w;
      if (new_row[s2] && p / 64 == tile) {
        const int off = swz(p % 64, lane >> 3) + ((2 * lane) & 15);
        *reinterpret_cast<uint16_t*>(smem + (sK0 - base) + (tile % NS) * 4096 + off) = sm_nkv[warp][s2][0][lane];
        *reinterpret_cast<uint16_t*>(smem + (sV0 - base) + (tile % NS) * 4096 + off) = sm_nkv[warp][s2][1][lane];
      }
    }
  };

  const int r0 = 16 * warp + g, r1 = r0 + 8;
  const int qp0 = seq + (r0 >> 3), qp1 = seq + (r1 >> 3);
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float ls[4] = {0.f, 0.f, 0.f, 0.f};
  float m0 = -1e30f, m1 = -1e30f;
  uint64_t dq = wgd(sQ, 2, 16, 512);
  uint64_t dk0 = wgd(sK0, 2, 16, 512);
  uint64_t dv0 = wgd(sVH0, 1, 8192, 1024);
  uint64_t d_one = wgd(sOne, 0, 128, 256);
  uint64_t dql = wgd(sQL, 2, 16, 512);
  asm volatile("" : "+l"(dq), "+l"(dk0), "+l"(dv0), "+l"(d_one), "+l"(dql));
  const uint64_t dq2 = dq + 2, dql2 = dql + 2;

  if (ntw > 0) {
    cp_wait<NS - 2>();
    if (it_new == 0) {
      inject(0);
      bar_wg();
    }
    widen(0, sVH0);
  }
  fence_async_smem();
  bar_cta();

  const int tb_hi = min(hi_w - 64, seq - 63);
  const int tb_lo = W > 0 ? seq + 8 - W : -0x40000000;

  auto step = [&](int PAR, int it) {
    const int tb = lo_w + it * 64;
    const int stage = it % NS;
    {
      issue(it + NS - 1, (it + NS - 1) % NS, nxt);
      cp_commit();
      load_idx(it + NS, nxt);
    }
    uint32_t sc16[16];
    {
      const uint64_t dk = dk0 + (uint64_t)(stage * 256);
      wg_fence();
      wgmma_e4m3_m64n64k32_h(sc16, dq, dk, 0);
      wgmma_e4m3_m64n64k32_h(sc16, dq2, dk + 2, 1);
      if (qlo) {
        wgmma_e4m3_m64n64k32_h(sc16, dql, dk, 1);
        wgmma_e4m3_m64n64k32_h(sc16, dql2, dk + 2, 1);
      }
      wg_commit();
      wg_wait0();
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(sc16[i])::"memory");

    if (tb < tb_lo || tb > tb_hi) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t mk0 = 0u, mk1 = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int key = tb + 8 * j + 2 * t + (e & 1);
          const int qp = (e >> 1) ? qp1 : qp0;
          const bool ok = key < hi_w && key <= qp && (W == 0 || key > qp - W);
          if (e >> 1) mk1 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
          else mk0 |= ok ? ((e & 1) ? 0xFFFF0000u : 0x0000FFFFu) : 0u;
        }
        sc16[2 * j] = (sc16[2 * j] & mk0) | (~mk0 & 0xFC00FC00u);
        sc16[2 * j + 1] = (sc16[2 * j + 1] & mk1) | (~mk1 & 0xFC00FC00u);
      }
    }
    uint32_t x0 = 0xFC00FC00u, x1 = 0xFC00FC00u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x0 = hmax2(x0, sc16[2 * j]);
      x1 = hmax2(x1, sc16[2 * j + 1]);
    }
    const float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&x0));
    const float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&x1));
    float rm0 = fmaxf(f0.x, f0.y), rm1 = fmaxf(f1.x, f1.y);
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
    const float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
    const float alpha0 = ex2((m0 - mn0) * qc), alpha1 = ex2((m1 - mn1) * qc);
    m0 = mn0;
    m1 = mn1;
    const float nb0 = -fmaxf(mn0, -60000.f) * qc, nb1 = -fmaxf(mn1, -60000.f) * qc;
    const uint32_t nm0 = pack_half2(nb0, nb0), nm1 = pack_half2(nb1, nb1);
    uint32_t pk[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pk[j][0] = ex2_h2(hfma2(sc16[2 * j], qc2, nm0));
      pk[j][1] = ex2_h2(hfma2(sc16[2 * j + 1], qc2, nm1));
    }
    if (__any_sync(0xffffffffu, (alpha0 != 1.f) | (alpha1 != 1.f))) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= alpha0;
        o[4 * j + 1] *= alpha0;
        o[4 * j + 2] *= alpha1;
        o[4 * j + 3] *= alpha1;
      }
      ls[0] *= alpha0; ls[1] *= alpha0; ls[2] *= alpha1; ls[3] *= alpha1;
    }
    {
      const uint64_t dv = dv0 + (uint64_t)(PAR * 512);
      wg_fence();
#pragma unroll
      for (int kc2 = 0; kc2 < 4; ++kc2) {
        wgmma_f16_m64n64k16_ra(o, pk[2 * kc2][0], pk[2 * kc2][1], pk[2 * kc2 + 1][0], pk[2 * kc2 + 1][1], dv + (uint64_t)(kc2 * 128), 1);
        wgmma_f16_m64n8k16_ra(ls, pk[2 * kc2][0], pk[2 * kc2][1], pk[2 * kc2 + 1][0], pk[2 * kc2 + 1][1], d_one, 1);
      }
      wg_commit();
    }
    if (it + 1 < ntw) {
      cp_wait<NS - 2>();
      if (it + 1 >= it_new && it + 1 <= it_new + 1) {
        inject(it + 1);
        bar_wg();
      }
      widen((it + 1) % NS, sVH0 + (PAR ^ 1) * 8192);
    }
    wg_wait0();
#pragma unroll
    for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(o[i])::"memory");
#pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(ls[i])::"memory");
    if (it + 1 < ntw) {
      fence_async_smem();
      bar_wg();
    }
  };
  for (int it = 0; it < ntw; ++it) step(it & 1, it);
  cp_wait<0>();

  bar_wg();
  {
    float* o_mrg = reinterpret_cast<float*>(smem + 9216 + WGB);
    float* s_mrg = reinterpret_cast<float*>(smem + 9216 + WGB + 2 * 8192);
    if (wgi == 1) {
#pragma unroll
      for (int i = 0; i < 32; ++i) o_mrg[i * 128 + tid] = o[i];
      s_mrg[tid] = m0 * qc;
      s_mrg[128 + tid] = m1 * qc;
      s_mrg[256 + tid] = ls[0];
      s_mrg[384 + tid] = ls[2];
    }
    bar_cta();
    if (wgi == 0) {
      const float mb0 = s_mrg[tid], mb1 = s_mrg[128 + tid], lb0 = s_mrg[256 + tid], lb1 = s_mrg[384 + tid];
      const float ma0 = m0 * qc, ma1 = m1 * qc;
      const float M0 = fmaxf(ma0, mb0), M1 = fmaxf(ma1, mb1);
      const float wa0 = ex2(ma0 - M0), wb0 = ex2(mb0 - M0), wa1 = ex2(ma1 - M1), wb1 = ex2(mb1 - M1);
      ls[0] = wa0 * ls[0] + wb0 * lb0;
      ls[2] = wa1 * ls[2] + wb1 * lb1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] = wa0 * o[4 * j] + wb0 * o_mrg[(4 * j) * 128 + tid];
        o[4 * j + 1] = wa0 * o[4 * j + 1] + wb0 * o_mrg[(4 * j + 1) * 128 + tid];
        o[4 * j + 2] = wa1 * o[4 * j + 2] + wb1 * o_mrg[(4 * j + 2) * 128 + tid];
        o[4 * j + 3] = wa1 * o[4 * j + 3] + wb1 * o_mrg[(4 * j + 3) * 128 + tid];
      }
      m0 = M0 / qc;
      m1 = M1 / qc;
    }
  }

  if constexpr (!CL) {
    if (wgi == 0) {
    if (t == 0) { pm_blk[r0] = m0 * qc; pl_blk[r0] = ls[0]; pm_blk[r1] = m1 * qc; pl_blk[r1] = ls[2]; }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *reinterpret_cast<float2*>(pacc_blk + (size_t)r0 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(pacc_blk + (size_t)r1 * 64 + 8 * j + 2 * t) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    }
  } else {
    float* stgO = reinterpret_cast<float*>(smem + (sQ - base));
    float* stgM = stgO + 64 * 72;
    float* stgL = stgM + 64;
    if (wgi == 0 && t == 0) { stgM[r0] = m0 * qc; stgL[r0] = ls[0]; stgM[r1] = m1 * qc; stgL[r1] = ls[2]; }
    if (wgi == 0) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<float2*>(stgO + r0 * 72 + 8 * j + 2 * t) = make_float2(o[4 * j], o[4 * j + 1]);
        *reinterpret_cast<float2*>(stgO + r1 * 72 + 8 * j + 2 * t) = make_float2(o[4 * j + 2], o[4 * j + 3]);
      }
    }
    const float vs = ld_in_f32(vscale);
    const int rank = (int)(blockIdx.x % NC);
    const int rpc = (64 + NC - 1) / NC;
    const int hw = (((wgi << 2) | warp) << 1) | (lane >> 4), hl = lane & 15;
    const int rr0 = rank * rpc + hw, rr1 = min(64, (rank + 1) * rpc);
    uint2 graw0 = make_uint2(0u, 0u);
    if (rr0 < rr1) graw0 = ld_after_wait_v2(qkv + (size_t)(b * 8 + (rr0 >> 3)) * ((size_t)(2 * HQ + 2 * HKV) * 64) + (size_t)(HQ + 2 * HKV) * 64 + (size_t)(h * 8 + (rr0 & 7)) * 64 + 4 * hl);
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    const uint32_t stg_s = smem_u32(stgO);
    if constexpr (WARM) {
      cl_merge_fn(false, stg_s, NC, rr0, rr1, 16, hl, b, h, HQ, HKV, qkv, out, vs, graw0);
    } else {
      const unsigned hmask = (lane >> 4) ? 0xffff0000u : 0x0000ffffu;
      for (int rr = rr0; rr < rr1; rr += 16) {
        float mv[8], lv[8];
        float4 av[8];
  #pragma unroll
        for (int cc = 0; cc < 8; ++cc)
          if (cc < NC) {
            const uint32_t pe = cl_mapa(stg_s, (uint32_t)cc);
            mv[cc] = cl_ld1(pe + (64 * 72 + rr) * 4);
            lv[cc] = cl_ld1(pe + (64 * 72 + 64 + rr) * 4);
            av[cc] = cl_ld4(pe + (rr * 72 + 4 * hl) * 4);
          }
        const int tok = b * 8 + (rr >> 3), hq = h * 8 + (rr & 7);
        const uint2 graw = rr == rr0 ? graw0 : ld_after_wait_v2(qkv + (size_t)tok * ((size_t)(2 * HQ + 2 * HKV) * 64) + (size_t)(HQ + 2 * HKV) * 64 + (size_t)hq * 64 + 4 * hl);
        float M = -1e30f;
  #pragma unroll
        for (int cc = 0; cc < 8; ++cc)
          if (cc < NC) M = fmaxf(M, mv[cc]);
        float Ls = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  #pragma unroll
        for (int cc = 0; cc < 8; ++cc)
          if (cc < NC) {
            const float wgt = ex2(mv[cc] - M);
            Ls += wgt * lv[cc];
            a0 += wgt * av[cc].x;
            a1 += wgt * av[cc].y;
            a2 += wgt * av[cc].z;
            a3 += wgt * av[cc].w;
          }
        float o0 = __fdiv_rn(a0, Ls) * vs, o1 = __fdiv_rn(a1, Ls) * vs, o2 = __fdiv_rn(a2, Ls) * vs, o3 = __fdiv_rn(a3, Ls) * vs;
        float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
  #pragma unroll
        for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(hmask, ss, off);
        const float rq2 = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        o0 *= rq2;
        o1 *= rq2;
        o2 *= rq2;
        o3 *= rq2;
        o0 *= __fdiv_rn(1.f, 1.f + expf(-bf_lo(graw.x)));
        o1 *= __fdiv_rn(1.f, 1.f + expf(-bf_hi(graw.x)));
        o2 *= __fdiv_rn(1.f, 1.f + expf(-bf_lo(graw.y)));
        o3 *= __fdiv_rn(1.f, 1.f + expf(-bf_hi(graw.y)));
        *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * HQ + hq) * 64 + 4 * hl) = __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * HQ + hq) * 64 + 4 * hl + 2) = __floats2bfloat162_rn(o2, o3);
      }
    }
    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
}


template <int NS, int MINB, bool CL, bool WARM = false>
static int launchwg2m_t(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
                         torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl,
                         int64_t HQ, int64_t HKV, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb, double log2_theta,
                         int64_t rope, int64_t qlo, int64_t pdl, torch::Tensor out) {
  constexpr int WGB = 2 * 8192 + 2 * NS * 4096;
  const int smem = 1024 + 9216 + 2 * WGB;
  auto kfn = attnwg2m_kernel<NS, MINB, CL, WARM>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NC * HKV, B, 1);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int nat = 0;
  if (CL) {
    attr[nat].id = cudaLaunchAttributeClusterDimension;
    attr[nat].val.clusterDim.x = (unsigned)NC;
    attr[nat].val.clusterDim.y = 1;
    attr[nat].val.clusterDim.z = 1;
    ++nat;
  }
  if (g_pdl && pdl) {
    attr[nat].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[nat].val.programmaticStreamSerializationAllowed = 1;
    ++nat;
  }
  cfg.attrs = attr;
  cfg.numAttrs = nat;
  cudaLaunchKernelEx(&cfg, kfn, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     reinterpret_cast<const long long*>(positions.data_ptr()), reinterpret_cast<const long long*>(cache_loc.data_ptr()),
                     reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(),
                     seqlens.data_ptr<int>(), kscale.data_ptr<float>(), vscale.data_ptr<float>(), pacc.data_ptr<float>(),
                     pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)HQ, (int)HKV, (int)W, (int)NC,
                     (int)BLOCK_M, (float)qk_c, (int)sb, (float)log2_theta, (int)rope, (int)qlo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  return (int)cudaGetLastError();
}

template <int NS, int MINB>
static int64_t wg2m_clusters_t(int64_t nc, int64_t hkv, int64_t B) {
  auto kfn = attnwg2m_kernel<NS, MINB, true>;
  constexpr int WGB = 2 * 8192 + 2 * NS * 4096;
  const int smem = 1024 + 9216 + 2 * WGB;
  cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(nc * hkv), (unsigned)B, 1);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)nc;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = -1;
  const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)kfn, &cfg);
  return e == cudaSuccess ? n : -100 - (int)e;
}
}

void attn_wgf(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
              torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl,
              int64_t L, int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb,
              double log2_theta, int64_t rope, int64_t pdl, int64_t early) {
  launchwgf<NSTAGE_WG_CFG>(qkv, positions, cache_loc, kc, vc, pt, seqlens, kscale, vscale, pacc, pm, pl, L, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, sb,
                           log2_theta, rope, pdl, early);
}

int64_t attn_wg2f(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
               torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl,
               int64_t HQ, int64_t HKV, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb, double log2_theta,
               int64_t rope, int64_t qlo, int64_t pdl, torch::Tensor out, int64_t cl) {
#define WG2F_ARGS qkv, positions, cache_loc, kc, vc, pt, seqlens, kscale, vscale, pacc, pm, pl, HQ, HKV, W, NC, BLOCK_M, B, qk_c, sb, log2_theta, rope, qlo, pdl, out
  if (g_wg2_wgs == 2) {
    return launchwg2m_t<2, 2, false>(WG2F_ARGS);
  }
  switch (g_wg2_ns) {
    case 3: return launchwg2f_t<3, 4, false, false>(WG2F_ARGS);
    default: return launchwg2f_t<3, 4, false, false>(WG2F_ARGS);
  }
#undef WG2F_ARGS
}
#endif

template <int NSTAGE>
static void launch_f8c(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
                       torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc,
                       torch::Tensor pm, torch::Tensor pl, int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC,
                       int64_t BLOCK_M, int64_t B, double qk_c, double log2_theta, int64_t rope, int64_t pdl, int64_t max_tiles, int64_t early,
                       int64_t sort_shift, torch::Tensor n32) {
  TORCH_CHECK(NC == 16 && HKV * 8 == HQ && B == 1, "attn_f8c: one request, 16 chunks, 8 query heads per KV head");
  const int stages = (int)(max_tiles < NSTAGE ? max_tiles : NSTAGE);
  const int pipe = (stages < 1 ? 1 : stages) * 2 * TILE8;
  const int merge = 4 * 8 * 64 * 4 + 2 * 4 * 8 * 4;
  const int base = (pipe > merge ? pipe : merge);
  const int smem = base;  // the cluster staging area sits at byte 10240 (inside the V tile buffer): the footprint of attn8f_kernel, so the CTAs start beside the projection kernel ahead
  auto kfn = attn8f_kernel<NSTAGE, true>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, NSTAGE * 2 * TILE8 + 128);
    cudaFuncSetAttribute(kfn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(NC * HKV), (unsigned)B, 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 16;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (g_pdl && pdl) ? 2 : 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kfn, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                     reinterpret_cast<const long long*>(positions.data_ptr()), reinterpret_cast<const long long*>(cache_loc.data_ptr()),
                     reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()), pt.data_ptr<int>(),
                     seqlens.data_ptr<int>(), kscale.data_ptr<float>(), vscale.data_ptr<float>(), pacc.data_ptr<float>(),
                     pm.data_ptr<float>(), pl.data_ptr<float>(), (int)pt.stride(0), (int)HQ, (int)HKV, (int)P, (int)W, (int)NC,
                     (int)BLOCK_M, (float)qk_c, (float)log2_theta, (int)rope, stages < 1 ? 1 : stages, (int)early, (int)sort_shift, n32.data_ptr<float>());
  TORCH_CHECK(e == cudaSuccess, "attn_f8c launch failed: ", cudaGetErrorString(e));
}

void attn_f8c(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
              torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc,
              torch::Tensor pm, torch::Tensor pl, int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC,
              int64_t BLOCK_M, int64_t B, double qk_c, double log2_theta, int64_t rope, int64_t pdl, int64_t nstage, int64_t max_tiles, int64_t early,
              int64_t sort_shift, torch::Tensor n32) {
  launch_f8c<2>(qkv, positions, cache_loc, kc, vc, pt, seqlens, kscale, vscale, pacc, pm, pl, HQ, HKV, P, W, NC, BLOCK_M, B, qk_c, log2_theta, rope, pdl, max_tiles, early, sort_shift, n32);
}
'''
att_COUNTERS = torch.zeros(1 << 16, dtype=torch.int32, device="cuda") if torch.cuda.is_available() else None
att_FUSED_DECODE = os.environ.get("OKC_FUSED", "0") == "1"
att_FUSED_MAX_NC = 64
att_FUSED_TP = {}
att_USE_CUDA = os.environ.get("OKC_CUDA", "1" if att_CUDA_SRC is not None else "0") == "1"
F8 = os.environ.get("OKC_F8", "1") == "1"
F8_ROUTE = {(True, True, 0), (True, False, 0), (True, False, 1), (True, False, 2)} if os.environ.get("OKC_F8_ALL", "0") != "1" else None
F8_TP = {
    (False, False, 1): 640, (False, False, 2): 640,
    (True, False, 0): 256,
    (False, True, 1): 256, (False, True, 2): 384,
}
att_PROLOGUE_DELAY = 0
att_PDL = int(os.environ.get("OKC_PDL", "2"))
att_PDL_EARLY_MAX_CTAS = 132
att_COMBINE_TRIGGER = True
att_COMBINE_TRIGGER_MAX_GRID = 512
att_COMBINE_EARLY = False
att_COMBINE_ONESHOT = True
WG = os.environ.get("OKC_WG", "1")
QLO = os.environ.get("OKC_QLO", "0") == "1"
att_CUDA_MIN_TILES = 1
att_CUDA_TP = {}
att_CPP_DECL = ("void attn_l1(torch::Tensor q16, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,"
             " torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t L, int64_t HQ, int64_t HKV, int64_t P,"
             " int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B);"
             "void attn_fused(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,"
             " torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, torch::Tensor cache_loc, torch::Tensor k_scale,"
             " torch::Tensor v_scale, torch::Tensor out, torch::Tensor counters, int64_t L, int64_t HQ, int64_t HKV,"
             " int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double q_mul, double log2_theta,"
             " int64_t rope, int64_t merge_ok);"
             "void attn_f8(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,"
             " torch::Tensor kscale, torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t L, int64_t HQ,"
             " int64_t HKV, int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c);"
             "void attn_wg(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,"
             " torch::Tensor kscale, torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t L, int64_t HQ,"
             " int64_t HKV, int64_t P, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c);"
"void attn_f8c(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,"
             " torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc,"
             " torch::Tensor pm, torch::Tensor pl, int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC,"
             " int64_t BLOCK_M, int64_t B, double qk_c, double log2_theta, int64_t rope, int64_t pdl, int64_t nstage,"
             " int64_t max_tiles, int64_t early, int64_t sort_shift, torch::Tensor n32);"
             "void attn_f8f(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,"
             " torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc,"
             " torch::Tensor pm, torch::Tensor pl, int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC,"
             " int64_t BLOCK_M, int64_t B, double qk_c, double log2_theta, int64_t rope, int64_t pdl, int64_t nstage,"
             " int64_t max_tiles, int64_t early, int64_t sort_shift);"
             "void attn_wgf(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,"
             " torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc,"
             " torch::Tensor pm, torch::Tensor pl, int64_t L, int64_t HQ, int64_t HKV, int64_t P, int64_t W, int64_t NC,"
             " int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb, double log2_theta, int64_t rope, int64_t pdl, int64_t early);"
             "void set_pdl(int64_t on);void set_wg2_ns(int64_t ns);void set_wg2_stamp(int64_t on);void set_wg2_wgs(int64_t n);void set_wg2_warm(int64_t on);void set_wg2_pf(int64_t ptr, int64_t bytes, int64_t pos);torch::Tensor wg2_stamps();"
             "int64_t attn_wg2f(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,"
             " torch::Tensor seqlens, torch::Tensor kscale, torch::Tensor vscale, torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl,"
             " int64_t HQ, int64_t HKV, int64_t W, int64_t NC, int64_t BLOCK_M, int64_t B, double qk_c, int64_t sb, double log2_theta,"
             " int64_t rope, int64_t qlo, int64_t pdl, torch::Tensor out, int64_t cl);"
             + ("torch::Tensor wg_time();" if os.environ.get("OKC_WG_TIME") else "")
             + ("torch::Tensor f8f_time();" if os.environ.get("OKC_F8F_TIME") else ""))
att_EXT = None
att_EXTRA_NVCC = []
def att_cuda_ext():
    global att_EXT
    if att_EXT is None:
        from pathlib import Path
        from torch.utils.cpp_extension import load_inline
        src = att_CUDA_SRC
        if src is None or os.environ.get("OKC_DEV") == "1":
            src = (Path(__file__).resolve().parent.parent / "tools" / "attn_cuda_l1.cu").read_text()
        import hashlib
        att_EXT = load_inline(name="okc_attn_l1" + "".join(c if c.isalnum() else "_" for c in " ".join(att_EXTRA_NVCC)) + "_" + hashlib.md5(src.encode()).hexdigest()[:8], cpp_sources=att_CPP_DECL, cuda_sources=src,
                           functions=["attn_l1", "attn_fused", "attn_f8", "attn_wg", "attn_f8f", "attn_wgf", "set_pdl", "set_wg2_ns", "set_wg2_stamp", "set_wg2_wgs", "set_wg2_warm", "set_wg2_pf", "wg2_stamps", "attn_wg2f", "attn_f8c"] + (["wg_time"] if os.environ.get("OKC_WG_TIME") else []) + (["f8f_time"] if os.environ.get("OKC_F8F_TIME") else []),
                           extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DWG_TIME"] if os.environ.get("OKC_WG_TIME") else []) + (["-DATTN8F_TIME"] if os.environ.get("OKC_F8F_TIME") else []) + list(att_EXTRA_NVCC),
                           verbose=False)
        att_EXT.set_pdl(int(att_PDL > 0))
    return att_EXT
att_TUNED = {
    (True, True, 0): (32, 4, 512), (True, False, 0): (128, 4, 320),
    (True, True, 1): (64, 4, 512), (True, False, 1): (32, 2, 1024),
    (True, True, 2): (32, 2, 1024), (True, False, 2): (32, 2, 1024),
    (False, True, 0): (32, 4, 128), (False, False, 0): (128, 4, 256),
    (False, True, 1): (64, 4, 512), (False, True, 2): (64, 4, 256),
}
@triton.jit
def att_prologue(qkv_ptr, pos_ptr, loc_ptr, kscale_ptr, vscale_ptr, q_out_ptr, kc_ptr, vc_ptr, q_mul, log2_theta,
              HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, ROPE: tl.constexpr, Q8: tl.constexpr, att_PDL: tl.constexpr,
              DELAY: tl.constexpr, Q8LO: tl.constexpr = False):
    if att_PDL == 2:
        tl.extra.cuda.gdc_launch_dependents()
    if att_PDL > 0:
        tl.extra.cuda.gdc_wait()
    t = tl.program_id(0)
    if DELAY > 0:
        slow = tl.load(kscale_ptr)
        for _ in range(DELAY):
            slow = slow * 1.0000001 + 1e-9
        kscale_ptr = kscale_ptr + (slow - slow).to(tl.int32)
    row = qkv_ptr + t * ((HQ + 2 * HKV) * D + HQ * D)
    i2 = tl.arange(0, D // 2)[None, :]
    hq = tl.arange(0, HQ)[:, None]
    hk = tl.arange(0, HKV)[:, None]
    if ROPE:
        ang = tl.load(pos_ptr + t).to(tl.float32) * tl.exp2(-(i2.to(tl.float32) / (D // 2)) * log2_theta)
        cs, sn = tl.cos(ang), tl.sin(ang)
    ks = tl.load(kscale_ptr)
    vs = tl.load(vscale_ptr)
    qe = tl.load(row + hq * D + 2 * i2).to(tl.float32)
    qo = tl.load(row + hq * D + 2 * i2 + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D + 1e-5)[:, None]
    qe, qo = qe * r, qo * r
    if ROPE:
        qe, qo = qe * cs - qo * sn, qe * sn + qo * cs
    q_mul = q_mul * ks
    dst = q_out_ptr + t * HQ * D + hq * D + 2 * i2
    if Q8:
        tl.store(dst, qe.to(tl.float8e4nv))
        tl.store(dst + 1, qo.to(tl.float8e4nv))
        if Q8LO:
            lo_dst = dst + tl.num_programs(0) * (HQ * D)
            tl.store(lo_dst, (qe - qe.to(tl.float8e4nv).to(tl.float32)).to(tl.float8e4nv))
            tl.store(lo_dst + 1, (qo - qo.to(tl.float8e4nv).to(tl.float32)).to(tl.float8e4nv))
    else:
        tl.store(dst, (qe * q_mul).to(tl.float16))
        tl.store(dst + 1, (qo * q_mul).to(tl.float16))
    ke = tl.load(row + HQ * D + hk * D + 2 * i2).to(tl.float32)
    ko = tl.load(row + HQ * D + hk * D + 2 * i2 + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / D + 1e-5)[:, None]
    ke, ko = ke * r, ko * r
    if ROPE:
        ke, ko = ke * cs - ko * sn, ke * sn + ko * cs
    loc = tl.load(loc_ptr + t)
    kdst = kc_ptr + loc * (HKV * D) + hk * D + 2 * i2
    tl.store(kdst, (ke / ks).to(tl.float8e4nv))
    tl.store(kdst + 1, (ko / ks).to(tl.float8e4nv))
    ve = tl.load(row + (HQ + HKV) * D + hk * D + 2 * i2).to(tl.float32)
    vo = tl.load(row + (HQ + HKV) * D + hk * D + 2 * i2 + 1).to(tl.float32)
    vdst = vc_ptr + loc * (HKV * D) + hk * D + 2 * i2
    tl.store(vdst, (ve / vs).to(tl.float8e4nv))
    tl.store(vdst + 1, (vo / vs).to(tl.float8e4nv))
@triton.jit
def att_attn(q_ptr, kc_ptr, vc_ptr, pt_ptr, seqlens_ptr, pacc_ptr, pm_ptr, pl_ptr, stride_pt,
          L: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
          P: tl.constexpr, WINDOW: tl.constexpr, NC: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
          PF: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    h = tl.program_id(2)
    seq = tl.load(seqlens_ptr + b)
    last = seq + L
    first = 0
    if WINDOW > 0:
        first = tl.maximum(seq - WINDOW + 1, 0)
    chunk = tl.cdiv(tl.cdiv(last - first, NC), BLOCK_N) * BLOCK_N
    lo = first + c * chunk
    hi = tl.minimum(lo + chunk, last)
    r = tl.arange(0, BLOCK_M)
    rvalid = r < L * G
    j = r // G
    d = tl.arange(0, D)
    qptr = q_ptr + ((b * L + j) * HQ + h * G + (r % G))[:, None] * D + d[None, :]
    q = tl.load(qptr, mask=rvalid[:, None], other=0.0)
    qpos = seq + j
    m_i = tl.full([BLOCK_M], -1e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    ar = tl.arange(0, BLOCK_N)
    if PF:
        kpos = lo + ar
        kvalid = kpos < hi
        page = tl.load(pt_ptr + b * stride_pt + kpos // P, mask=kvalid, other=0)
        kvptr = (page.to(tl.int64) * P + kpos % P)[:, None] * (HKV * D) + h * D + d[None, :]
        k = tl.load(kc_ptr + kvptr, mask=kvalid[:, None], other=0.0, eviction_policy="evict_first")
        v = tl.load(vc_ptr + kvptr, mask=kvalid[:, None], other=0.0, eviction_policy="evict_first")
    for start in range(lo, hi, BLOCK_N):
        kpos = start + ar
        kvalid = kpos < hi
        if PF:
            npos = kpos + BLOCK_N
            nvalid = npos < hi
            npage = tl.load(pt_ptr + b * stride_pt + npos // P, mask=nvalid, other=0)
            nptr = (npage.to(tl.int64) * P + npos % P)[:, None] * (HKV * D) + h * D + d[None, :]
            k_next = tl.load(kc_ptr + nptr, mask=nvalid[:, None], other=0.0, eviction_policy="evict_first")
            v_next = tl.load(vc_ptr + nptr, mask=nvalid[:, None], other=0.0, eviction_policy="evict_first")
        else:
            page = tl.load(pt_ptr + b * stride_pt + kpos // P, mask=kvalid, other=0)
            kvptr = (page.to(tl.int64) * P + kpos % P)[:, None] * (HKV * D) + h * D + d[None, :]
            k = tl.load(kc_ptr + kvptr, mask=kvalid[:, None], other=0.0, eviction_policy="evict_first")
        s = tl.dot(q, tl.trans(k.to(tl.float16)))
        ok = (kpos[None, :] <= qpos[:, None]) & kvalid[None, :] & rvalid[:, None]
        if WINDOW > 0:
            ok = ok & (kpos[None, :] > qpos[:, None] - WINDOW)
        s = tl.where(ok, s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.where(ok, tl.exp2(s - m_new[:, None]), 0.0)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        if not PF:
            v = tl.load(vc_ptr + kvptr, mask=kvalid[:, None], other=0.0, eviction_policy="evict_first")
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
        m_i = m_new
        if PF:
            k = k_next
            v = v_next
    base = ((b * HKV + h) * NC + c) * BLOCK_M
    tl.store(pacc_ptr + (base + r)[:, None] * D + d[None, :], acc)
    tl.store(pm_ptr + base + r, m_i)
    tl.store(pl_ptr + base + r, l_i)
@triton.jit
def att_combine(pacc_ptr, pm_ptr, pl_ptr, qkv_ptr, vscale_ptr, out_ptr,
             L: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
             NC: tl.constexpr, NC_P2: tl.constexpr, CB: tl.constexpr, BLOCK_M: tl.constexpr, att_PDL: tl.constexpr, TRIG: tl.constexpr,
             EARLY: tl.constexpr, ONE: tl.constexpr):
    t = tl.program_id(0)
    hq = tl.program_id(1)
    b = t // L
    j = t % L
    h = hq // G
    r = j * G + hq % G
    pbase = (b * HKV + h) * NC * BLOCK_M + r
    if TRIG:
        tl.extra.cuda.gdc_launch_dependents()
    if att_PDL > 0:
        tl.extra.cuda.gdc_wait()
    cs = tl.arange(0, NC_P2)
    d = tl.arange(0, D)
    mv = tl.load(pm_ptr + pbase + cs * BLOCK_M, mask=cs < NC, other=-1e30)
    lv = tl.load(pl_ptr + pbase + cs * BLOCK_M, mask=cs < NC, other=0.0)
    if EARLY or ONE:
        gate = tl.load(qkv_ptr + t * ((HQ + 2 * HKV) * D + HQ * D) + (HQ + 2 * HKV) * D + hq * D + d).to(tl.float32)
        vs = tl.load(vscale_ptr)
        if NC <= CB or ONE:
            a = tl.load(pacc_ptr + (pbase + cs * BLOCK_M)[:, None] * D + d[None, :], mask=(cs < NC)[:, None], other=0.0)
    M = tl.max(mv, 0)
    w = tl.exp2(mv - M)
    Lsum = tl.sum(w * lv, 0)
    if (EARLY and NC <= CB) or ONE:
        acc = tl.sum(a * w[:, None], 0)
    else:
        acc = tl.zeros([D], tl.float32)
        for c0 in range(0, NC, CB):
            cc = c0 + tl.arange(0, CB)
            mc = tl.load(pm_ptr + pbase + cc * BLOCK_M, mask=cc < NC, other=-1e30)
            a2 = tl.load(pacc_ptr + (pbase + cc * BLOCK_M)[:, None] * D + d[None, :], mask=(cc < NC)[:, None], other=0.0)
            acc += tl.sum(a2 * tl.exp2(mc - M)[:, None], 0)
    if not (EARLY or ONE):
        vs = tl.load(vscale_ptr)
        gate = tl.load(qkv_ptr + t * ((HQ + 2 * HKV) * D + HQ * D) + (HQ + 2 * HKV) * D + hq * D + d).to(tl.float32)
    o = acc / Lsum * vs
    o = o * tl.rsqrt(tl.sum(o * o, 0) / D + 1e-5)
    o = o * tl.sigmoid(gate)
    tl.store(out_ptr + t * HQ * D + hq * D + d, o.to(tl.bfloat16))
def att_fa3(data):
    """SGLang's own path (FusedQKNorm, cache store, FA3, norm-gate), used where it beats the Triton kernel."""
    _between()
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
    from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    fp8 = torch.float8_e4m3fn
    key = (hq, hkv, d)
    if key not in att_STATE:
        att_STATE[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=att_RMS_EPS)
    if cfg["rope_theta"]:
        q, k = att_STATE[key](qkv, data["positions"], att_cos_sin(cfg["rope_theta"], d, qkv.device))
    else:
        q, k = att_STATE[key](qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(k.to(fp8).view(torch.uint8), v.to(fp8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(fp8), k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(out, tuple):
        out = out[0]
    from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=att_RMS_EPS,
                      has_norm=True)
    return o.view(batch, length, hq * d)
att_STATE = {}
att_ROPE = {}
def att_cos_sin(theta, d, device):
    cache = att_ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(1 << 21, dtype=torch.float, device=device), inv_freq)
        cache = att_ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache
ATT_BETWEEN = None
def _between():
    if ATT_BETWEEN is not None:
        ATT_BETWEEN()
def att_fused(data, cfg, cls):
    """One CUDA kernel for decode steps (1-2 tokens per request): q norm/RoPE, new K/V rows, split-KV attention,
    chunk merge by the last CTA of each (request, kv head), output norm * sigmoid(gate)."""
    global att_COUNTERS
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    P, W = cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    if att_COUNTERS is None or att_COUNTERS.device != dev:
        att_COUNTERS = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    block_m = 16
    n_max = data["page_table"].shape[1] * P
    if W:
        n_max = min(n_max, W + L)
    tp = att_FUSED_TP.get((L == 1, W > 0, cls), 512)
    nc = max(1, min(256, triton.cdiv(tp, B * HKV), n_max // (att_CUDA_MIN_TILES * 64)))
    merge_ok = nc <= att_FUSED_MAX_NC and B * HKV <= att_COUNTERS.numel()
    pacc = torch.empty((B * HKV * nc * block_m, D), dtype=torch.float32, device=dev)
    pm = torch.empty((B * HKV * nc * block_m,), dtype=torch.float32, device=dev)
    pl = torch.empty_like(pm)
    out = torch.empty((B, L, HQ * D), dtype=torch.bfloat16, device=dev)
    _between()
    att_cuda_ext().attn_fused(qkv, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], pacc, pm, pl,
                           data["cache_loc"], data["k_scale"], data["v_scale"], out, att_COUNTERS, L, HQ, HKV, P, W, nc,
                           block_m, B, cfg["qk_scale_factor"] * cfg["sm_scale"] * att_LOG2E,
                           math.log2(cfg["rope_theta"]) if cfg["rope_theta"] else 0.0, int(bool(cfg["rope_theta"])),
                           int(merge_ok))
    if not merge_ok:
        att_combine[(B * L, HQ)](pacc, pm, pl, qkv, data["v_scale"], out, L=L, G=HQ // HKV, HQ=HQ, HKV=HKV, D=D, NC=nc,
                              NC_P2=triton.next_power_of_2(nc), CB=min(32, triton.next_power_of_2(nc)), BLOCK_M=block_m,
                              att_PDL=min(att_PDL, 1), TRIG=att_COMBINE_TRIGGER and att_PDL > 0 and B * L * HQ <= att_COMBINE_TRIGGER_MAX_GRID, launch_pdl=att_PDL > 0, EARLY=att_COMBINE_EARLY,
                              ONE=att_COMBINE_ONESHOT and nc > 32, num_warps=8 if att_COMBINE_ONESHOT and nc > 32 else 2)
    return out
ATT128_NS16 = 2
ATT128_NS32 = 2
ATT128_EARLY_TOKENS = ()
ATT128_TP16 = 256
ATT128_TP32 = 256
ATT128_PERSIST = False
ATT128_PDL_MASK = 7
ATT128_COMB2 = False
ATT128_PF_MB = 0.0
ATT128_PF_POS = 0
_ATT128_OW = {}
_ATT128_BUF = {}
def _att128_empty(tag, shape, dtype, dev, a128):
    """torch.empty, or (ATT128_PERSIST, sliding verify chain) a persistent buffer per tag and shape: an oracle that skips the producer then leaves the data of the eager run behind."""
    if not (ATT128_PERSIST and a128):
        return torch.empty(shape, dtype=dtype, device=dev)
    key = (tag, tuple(shape), dtype)
    buf = _ATT128_BUF.get(key)
    if buf is None:
        buf = _ATT128_BUF[key] = torch.empty(shape, dtype=dtype, device=dev)
    return buf
def _f8(data, cfg, cls, wg=False):
    """fp8 tensor-core attention: prologue (q norm/RoPE -> e4m3, new K/V rows), attn_f8 (split-KV partials), combine."""
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    P, W = cfg["page_size"], cfg["window"]
    T = B * L
    qkv = data["qkv"]
    dev = qkv.device
    qlo = QLO and wg and (W > 0 or B == 1) and L == 8 and P == 1
    a128 = bool(wg and W > 0 and L == 8 and P == 1 and T in (128, 256))  # the sliding verify layers of 16 / 32 requests (tools/make_attn128.py)
    q8 = _att128_empty("q8", ((2, T, HQ, D) if qlo else (T, HQ, D)), torch.float8_e4m3fn, dev, a128)
    block_m = max(16, triton.next_power_of_2(L * (HQ // HKV)))
    n_max = data["page_table"].shape[1] * P
    if W:
        n_max = min(n_max, W + L)
    tp = F8_TP.get((L == 1, W > 0, cls), 512)
    if a128 and (ATT128_TP16 if T == 128 else ATT128_TP32) is not None:
        tp = ATT128_TP16 if T == 128 else ATT128_TP32
    nc = max(1, min(256, triton.cdiv(tp, B * HKV), n_max // 128))
    pdl = (2 if (nc * HKV * B <= att_PDL_EARLY_MAX_CTAS or (a128 and T in ATT128_EARLY_TOKENS)) else 1) if att_PDL else 0
    pdl = min(pdl, att_PDL)
    pdl_m = ATT128_PDL_MASK if a128 else 7  # bit 0: prologue, 1: attention kernel, 2: combine launched with the programmatic attribute (waits only for the previous kernel's end otherwise)
    att_prologue[(T,)](qkv, data["positions"], data["cache_loc"], data["k_scale"], data["v_scale"], q8,
                    data["k_cache"], data["v_cache"], cfg["qk_scale_factor"] * cfg["sm_scale"] * att_LOG2E,
                    math.log2(cfg["rope_theta"]) if cfg["rope_theta"] else 0.0,
                    HQ=HQ, HKV=HKV, D=D, ROPE=bool(cfg["rope_theta"]), Q8=True, att_PDL=(pdl if pdl_m & 1 else 0), DELAY=att_PROLOGUE_DELAY, Q8LO=qlo, launch_pdl=(pdl > 0 and bool(pdl_m & 1)), num_warps=2)
    pacc = _att128_empty("pacc", (B * HKV * nc * block_m, D), torch.float32, dev, a128)
    pm = _att128_empty("pm", (B * HKV * nc * block_m,), torch.float32, dev, a128)
    pl = _att128_empty("pl", (B * HKV * nc * block_m,), torch.float32, dev, a128)
    ext = att_cuda_ext()
    if wg:
        ext.set_wg2_ns((ATT128_NS16 if T == 128 else ATT128_NS32) if a128 else 2)
        ow = _ATT128_OW.get("w")
        if a128 and ATT128_PF_MB > 0 and ATT128_PF_POS >= 0 and ow is not None:
            ext.set_wg2_pf(ow.data_ptr(), min(int(ATT128_PF_MB * 1e6) & ~127, ow.numel() * ow.element_size()), ATT128_PF_POS)
        else:
            ext.set_wg2_pf(0, 0, -1)
    if a128 and not (pdl_m & 2):
        ext.set_pdl(0)
    (ext.attn_wg if wg else ext.attn_f8)(q8.view(torch.uint8), data["k_cache"], data["v_cache"], data["page_table"],
                                          data["seq_lens"], data["k_scale"], pacc, pm, pl, L, HQ, HKV, P, W, nc, block_m, B,
                                          cfg["qk_scale_factor"] * cfg["sm_scale"] * att_LOG2E)
    if a128 and not (pdl_m & 2):
        ext.set_pdl(int(att_PDL > 0))
    out = _att128_empty("out", (B, L, HQ * D), torch.bfloat16, dev, a128)
    _between()
    att_combine[(T, HQ)](pacc, pm, pl, qkv, data["v_scale"], out, L=L, G=HQ // HKV, HQ=HQ, HKV=HKV, D=D, NC=nc,
                      NC_P2=triton.next_power_of_2(nc), CB=min(32, triton.next_power_of_2(nc)), BLOCK_M=block_m,
                      att_PDL=(min(pdl, 1) if pdl_m & 4 else 0), TRIG=att_COMBINE_TRIGGER and pdl > 0 and T * HQ <= att_COMBINE_TRIGGER_MAX_GRID, launch_pdl=(pdl > 0 and bool(pdl_m & 4)), EARLY=att_COMBINE_EARLY,
                      ONE=att_COMBINE_ONESHOT and nc > 32, num_warps=8 if att_COMBINE_ONESHOT and nc > 32 else 2)
    return out
att_FUSE8 = os.environ.get("OKC_FUSE8", "1") == "1"
att_FUSE8_ROUTE = {(True, 0), (True, 1), (True, 2), (False, 0), (False, 1), (False, 2)}
att_FUSE8_TP = {}
att_FUSE8_EARLY = False
att_FUSE8_NSTAGE = {}
att_FUSE8_NC = {(True, 1): 8}
att_F8_SORT = os.environ.get("OKC_F8_SORT", "1") == "1"
att_FUSE8_PDL = {(False, 1): 0, (False, 2): 0}
def att_f8fused(data, cfg, cls):
    """L == 1: attn_f8f (q norm/RoPE, the new K/V row and the split-KV attention in one kernel), then the combine."""
    B = cfg["batch"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    P, W = cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    block_m = 16
    n_max = data["page_table"].shape[1] * P
    if W:
        n_max = min(n_max, W + 1)
    tp = att_FUSE8_TP.get((W > 0, cls), F8_TP.get((True, W > 0, cls), 512))
    nc = max(1, min(256, triton.cdiv(tp, B * HKV), n_max // 128))
    if (W > 0, cls) in att_FUSE8_NC:
        nc = att_FUSE8_NC[(W > 0, cls)]
    span = min(n_max, W) if W else n_max
    max_tiles = -(-(-(-span // nc)) // 128)
    pacc = torch.empty((B * HKV * nc * block_m, D), dtype=torch.float32, device=dev)
    pm = torch.empty((B * HKV * nc * block_m,), dtype=torch.float32, device=dev)
    pl = torch.empty_like(pm)
    sort_shift = -1
    if att_F8_SORT and W == 0 and P == 1:
        sort_shift = max(0, (int(data["k_cache"].shape[0]) - 1).bit_length() - 6)
    att_cuda_ext().attn_f8f(qkv, data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
                         data["seq_lens"], data["k_scale"], data["v_scale"], pacc, pm, pl, HQ, HKV, P, W, nc, block_m, B,
                         cfg["qk_scale_factor"] * cfg["sm_scale"] * att_LOG2E,
                         math.log2(cfg["rope_theta"]) if cfg["rope_theta"] else 0.0, int(bool(cfg["rope_theta"])),
                         int(att_FUSE8_PDL.get((W > 0, cls), 1)), int(att_FUSE8_NSTAGE.get((W > 0, cls), 2)), max_tiles, int(att_FUSE8_EARLY) | (2 if (QLO and (W > 0 or B == 1)) else 0), sort_shift)
    out = torch.empty((B, 1, HQ * D), dtype=torch.bfloat16, device=dev)
    pdl = 1 if att_PDL else 0
    _between()
    att_combine[(B, HQ)](pacc, pm, pl, qkv, data["v_scale"], out, L=1, G=HQ // HKV, HQ=HQ, HKV=HKV, D=D, NC=nc,
                      NC_P2=triton.next_power_of_2(nc), CB=min(32, triton.next_power_of_2(nc)), BLOCK_M=block_m,
                      att_PDL=pdl, TRIG=att_COMBINE_TRIGGER and pdl > 0 and B * HQ <= att_COMBINE_TRIGGER_MAX_GRID, launch_pdl=pdl > 0, EARLY=att_COMBINE_EARLY,
                      ONE=att_COMBINE_ONESHOT and nc > 32, num_warps=8 if att_COMBINE_ONESHOT and nc > 32 else 2)
    return out
att_FUSE_WG = os.environ.get("OKC_FUSE_WG", "1") == "1"
att_FUSE_WG_ROUTE = {(True, 1), (True, 2)}
att_FUSE_WG_PDL = {}
att_FUSE_WG_TP = {}
def att_wgfused(data, cfg, cls):
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    P, W = cfg["page_size"], cfg["window"]
    T = B * L
    qkv = data["qkv"]
    dev = qkv.device
    block_m = max(16, triton.next_power_of_2(L * (HQ // HKV)))
    n_max = data["page_table"].shape[1] * P
    if W:
        n_max = min(n_max, W + L)
    tp = att_FUSE_WG_TP.get((W > 0, cls), F8_TP.get((False, W > 0, cls), 512))
    nc = max(1, min(256, triton.cdiv(tp, B * HKV), n_max // 128))
    pacc = torch.empty((B * HKV * nc * block_m, D), dtype=torch.float32, device=dev)
    pm = torch.empty((B * HKV * nc * block_m,), dtype=torch.float32, device=dev)
    pl = torch.empty_like(pm)
    att_cuda_ext().attn_wgf(qkv, data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"],
                         data["k_scale"], data["v_scale"], pacc, pm, pl, L, HQ, HKV, P, W, nc, block_m, B,
                         cfg["qk_scale_factor"] * cfg["sm_scale"] * att_LOG2E, 0,
                         math.log2(cfg["rope_theta"]) if cfg["rope_theta"] else 0.0, int(bool(cfg["rope_theta"])),
                         int(att_FUSE_WG_PDL.get((W > 0, cls), 1)), int(att_FUSE8_EARLY) | (2 if (QLO and W > 0 and L == 8 and P == 1) else 0))
    out = torch.empty((B, L, HQ * D), dtype=torch.bfloat16, device=dev)
    pdl = 1 if att_PDL else 0
    _between()
    att_combine[(T, HQ)](pacc, pm, pl, qkv, data["v_scale"], out, L=L, G=HQ // HKV, HQ=HQ, HKV=HKV, D=D, NC=nc,
                      NC_P2=triton.next_power_of_2(nc), CB=min(32, triton.next_power_of_2(nc)), BLOCK_M=block_m,
                      att_PDL=pdl, TRIG=att_COMBINE_TRIGGER and pdl > 0 and T * HQ <= att_COMBINE_TRIGGER_MAX_GRID, launch_pdl=pdl > 0, EARLY=att_COMBINE_EARLY,
                      ONE=att_COMBINE_ONESHOT and nc > 32, num_warps=8 if att_COMBINE_ONESHOT and nc > 32 else 2)
    return out
ATT128_FUSE = True
ATT128_CL = False
ATT128_DEBUG = False
ATT128_WARM = False
ATT128_WGS = 1
ATT128_NSF16 = 2
ATT128_NSF32 = 2
ATT128_CL16 = False
ATT128_CL32 = False
ATT128_WGS16 = 2
ATT128_WGS32 = 2
def att_wg2fused(data, cfg, cls):
    """Sliding verify layers of 16 / 32 requests: attnwg2f (prologue folded into the wgmma attention kernel; tools/make_attn128.py), then the Triton combine."""
    global ATT128_CL16, ATT128_CL32
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    P, W = cfg["page_size"], cfg["window"]
    T = B * L
    qkv = data["qkv"]
    dev = qkv.device
    block_m = max(16, triton.next_power_of_2(L * (HQ // HKV)))
    n_max = min(data["page_table"].shape[1] * P, W + L)
    tp = (ATT128_TP16 if T == 128 else ATT128_TP32)
    if tp is None:
        tp = F8_TP.get((False, True, cls), 512)
    nc = max(1, min(256, triton.cdiv(tp, B * HKV), n_max // 128))
    cl_v = ATT128_CL16 if T == 128 else ATT128_CL32
    cl_v = ATT128_CL if cl_v is None else cl_v
    wgs_v = ATT128_WGS16 if T == 128 else ATT128_WGS32
    wgs_v = ATT128_WGS if wgs_v is None else wgs_v
    cl = bool(cl_v and nc <= 8)
    if cl:
        pacc = _att128_empty("pacc1", (1,), torch.float32, dev, True)
        pm = pl = pacc
    else:
        pacc = _att128_empty("pacc", (B * HKV * nc * block_m, D), torch.float32, dev, True)
        pm = _att128_empty("pm", (B * HKV * nc * block_m,), torch.float32, dev, True)
        pl = _att128_empty("pl", (B * HKV * nc * block_m,), torch.float32, dev, True)
    out = _att128_empty("out", (B, L, HQ * D), torch.bfloat16, dev, True)
    ext = att_cuda_ext()
    ext.set_wg2_ns(ATT128_NSF16 if T == 128 else ATT128_NSF32)
    ext.set_wg2_wgs(wgs_v)
    ext.set_wg2_warm(1 if (ATT128_WARM and cl) else 0)
    pdl = 1 if (att_PDL and ATT128_PDL_MASK & 2) else 0
    pdl_c = 1 if (att_PDL and ATT128_PDL_MASK & 4) else 0
    rc = ext.attn_wg2f(qkv, data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"],
                       data["k_scale"], data["v_scale"], pacc, pm, pl, HQ, HKV, W, nc, block_m, B,
                       cfg["qk_scale_factor"] * cfg["sm_scale"] * att_LOG2E, 0,
                       math.log2(cfg["rope_theta"]) if cfg["rope_theta"] else 0.0, int(bool(cfg["rope_theta"])), int(bool(QLO)), pdl, out, int(cl))
    if rc:
        if cl:  # the cluster launch was refused (cluster size / resources): this layer file runs the Triton combine from now on
            if T == 128:
                ATT128_CL16 = False
            else:
                ATT128_CL32 = False
            if ATT128_DEBUG:
                print("EXPFAIL cluster launch refused: rc=%d nc=%d T=%d wgs=%d ns=%d (falling back to the partial buffers + combine)" % (rc, nc, T, wgs_v, ATT128_NSF16 if T == 128 else ATT128_NSF32), flush=True)
            return att_wg2fused(data, cfg, cls)
        raise RuntimeError("attn_wg2f launch failed: %d" % rc)
    if cl:
        return out
    _between()
    if ATT128_COMB2 and nc <= 16:
        ext.att_comb2(pacc, pm, pl, qkv, data["v_scale"], out, L, HQ, HKV, nc, block_m, T, pdl_c)
        return out
    att_combine[(T, HQ)](pacc, pm, pl, qkv, data["v_scale"], out, L=L, G=HQ // HKV, HQ=HQ, HKV=HKV, D=D, NC=nc,
                      NC_P2=triton.next_power_of_2(nc), CB=min(32, triton.next_power_of_2(nc)), BLOCK_M=block_m,
                      att_PDL=pdl_c, TRIG=att_COMBINE_TRIGGER and pdl_c > 0 and T * HQ <= att_COMBINE_TRIGGER_MAX_GRID, launch_pdl=pdl_c > 0, EARLY=att_COMBINE_EARLY,
                      ONE=att_COMBINE_ONESHOT and nc > 32, num_warps=8 if att_COMBINE_ONESHOT and nc > 32 else 2)
    return out
def att_kernel_fn(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    P, W = cfg["page_size"], cfg["window"]
    G = HQ // HKV
    T = B * L
    qkv = data["qkv"]
    dev = qkv.device
    cls = 0 if B <= 4 else 1 if B <= 24 else 2
    if (att_USE_CUDA and att_FUSE8 and L == 1 and G == 8 and D == 64 and (W > 0, cls) in att_FUSE8_ROUTE and data["positions"].dtype == torch.int64
            and data["cache_loc"].dtype == torch.int64 and qkv.is_contiguous()):
        return att_f8fused(data, cfg, cls)
    if (ATT128_FUSE and att_USE_CUDA and L == 8 and G == 8 and D == 64 and P == 1 and W > 0 and T in (128, 256) and data["positions"].dtype == torch.int64
            and data["cache_loc"].dtype == torch.int64 and qkv.is_contiguous()):
        return att_wg2fused(data, cfg, cls)
    if (att_USE_CUDA and att_FUSE_WG and 2 <= L <= 8 and G == 8 and D == 64 and (W > 0, cls) in att_FUSE_WG_ROUTE and data["positions"].dtype == torch.int64
            and data["cache_loc"].dtype == torch.int64 and qkv.is_contiguous()):
        return att_wgfused(data, cfg, cls)
    if att_USE_CUDA and att_FUSED_DECODE and L <= 2 and G == 8 and D == 64:
        return att_fused(data, cfg, cls)
    if att_USE_CUDA and G == 8 and D == 64 and L <= 8 and (WG == "all" or (WG == "1" and L >= 2)):
        return _f8(data, cfg, cls, wg=True)
    if att_USE_CUDA and F8 and G == 8 and D == 64 and L <= 8 and (F8_ROUTE is None or (L == 1, W > 0, cls) in F8_ROUTE):
        return _f8(data, cfg, cls)
    use_cuda = att_USE_CUDA and L <= 2 and W == 0 and cls >= 1 and G == 8 and D == 64
    if use_cuda:
        block_n = 64
        target_programs = att_CUDA_TP.get((L == 1, W > 0, cls), 512)
    else:
        plan = att_TUNED.get((L == 1, W > 0, cls))
        if plan is None:
            return att_fa3(data)
        block_n, num_warps, target_programs = plan
    q16 = torch.empty((T, HQ, D), dtype=torch.float16, device=dev)
    att_prologue[(T,)](qkv, data["positions"], data["cache_loc"], data["k_scale"], data["v_scale"], q16,
                    data["k_cache"], data["v_cache"], cfg["qk_scale_factor"] * cfg["sm_scale"] * att_LOG2E,
                    math.log2(cfg["rope_theta"]) if cfg["rope_theta"] else 0.0,
                    HQ=HQ, HKV=HKV, D=D, ROPE=bool(cfg["rope_theta"]), Q8=False, att_PDL=min(att_PDL, 1), DELAY=att_PROLOGUE_DELAY, launch_pdl=att_PDL > 0, num_warps=2)
    block_m = max(16, triton.next_power_of_2(L * G))
    n_max = data["page_table"].shape[1] * P
    if W:
        n_max = min(n_max, W + L)
    nc = max(1, min(256, triton.cdiv(target_programs, B * HKV), n_max // ((att_CUDA_MIN_TILES if use_cuda else 2) * block_n)))
    pacc = torch.empty((B * HKV * nc * block_m, D), dtype=torch.float32, device=dev)
    pm = torch.empty((B * HKV * nc * block_m,), dtype=torch.float32, device=dev)
    pl = torch.empty_like(pm)
    if use_cuda:
        att_cuda_ext().attn_l1(q16, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], pacc, pm, pl,
                            L, HQ, HKV, P, W, nc, block_m, B)
    else:
      att_attn[(nc, B, HKV)](q16, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], pacc, pm, pl,
                        data["page_table"].stride(0), L=L, G=G, HQ=HQ, HKV=HKV, D=D, P=P, WINDOW=W, NC=nc,
                        BLOCK_N=block_n, BLOCK_M=block_m, PF=att_PREFETCH, num_warps=num_warps, num_stages=att_NUM_STAGES)
    out = torch.empty((B, L, HQ * D), dtype=torch.bfloat16, device=dev)
    _between()
    att_combine[(T, HQ)](pacc, pm, pl, qkv, data["v_scale"], out, L=L, G=G, HQ=HQ, HKV=HKV, D=D, NC=nc,
                      NC_P2=triton.next_power_of_2(nc), CB=min(32, triton.next_power_of_2(nc)), BLOCK_M=block_m,
                      att_PDL=min(att_PDL, 1), TRIG=att_COMBINE_TRIGGER and att_PDL > 0 and T * HQ <= att_COMBINE_TRIGGER_MAX_GRID, launch_pdl=att_PDL > 0, EARLY=att_COMBINE_EARLY,
                      ONE=att_COMBINE_ONESHOT and nc > 32, num_warps=8 if att_COMBINE_ONESHOT and nc > 32 else 2)
    return out
import os
import torch
import os
import torch
import triton
import triton.language as tl
# ====================================================================================================================================
# component: fused decode attention kernel from team vjeux's muse_attention_decode.py (v298), https://github.com/vjeux/okc-2026, Apache License 2.0.
# Changes: every top-level Python name is prefixed va_ (the CUDA source is unchanged apart from the `fpart` condition below), the torch fallback and the problem's kernel_fn are dropped;
# the plan overrides (VA128_TUNED, va_TUNED, va_OKC_W0_*) and the dispatch (kernel_fn at the end of this file) are ours.
# ====================================================================================================================================
va_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
namespace {
#ifndef OKC_SM90
#define OKC_SM90 0
#endif
#ifndef OKC_NP
#define OKC_NP 128
#endif
#ifndef OKC_WS
#define OKC_WS 1
#endif
#ifndef OKC_WS8
#define OKC_WS8 1
#endif
#ifndef OKC_NP8
#define OKC_NP8 128
#endif
#ifndef OKC_WSMINB
#define OKC_WSMINB 2
#endif
#ifndef OKC_SETMAXNREG
#define OKC_SETMAXNREG 1
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
#ifndef OKC_PREGS
#define OKC_PREGS 0
#endif
#ifndef OKC_TMAPG
#define OKC_TMAPG 1
#endif
#ifndef OKC_XHALFPV
#define OKC_XHALFPV 0
#endif
#ifndef OKC_XNOWAIT
#define OKC_XNOWAIT 0
#endif
#ifndef OKC_FENCEAR
#define OKC_FENCEAR 0
#endif
#ifndef OKC_MRGDBG
#define OKC_MRGDBG 0
#endif
#ifndef OKC_MERGE2
#define OKC_MERGE2 1
#endif
#ifndef OKC_MERGE3
#define OKC_MERGE3 1
#endif
#ifndef OKC_IDXFIRST
#define OKC_IDXFIRST 1
#endif
#ifndef OKC_ONETILE
#define OKC_ONETILE 1
#endif
#ifndef OKC_MAGICDIV
#define OKC_MAGICDIV 1
#endif
#ifndef OKC_SC1
#define OKC_SC1 1
#endif
#ifndef OKC_ONE
#define OKC_ONE 1
#endif
#ifndef OKC_QDIRECT
#define OKC_QDIRECT 1
#endif
#ifndef OKC_SPEC
#define OKC_SPEC 1
#endif
#ifndef OKC_PDLLATE
#define OKC_PDLLATE 0
#endif
#ifndef OKC_QP16
#define OKC_QP16 1
#endif
#ifndef OKC_ONENEW
#define OKC_ONENEW 1
#endif
#ifndef OKC_SC8
#define OKC_SC8 1
#endif
#ifndef OKC_PINDIV
#define OKC_PINDIV 1
#endif
#ifndef OKC_ONEPRED
#define OKC_ONEPRED 1
#endif
#ifndef OKC_LATETID
#define OKC_LATETID 1
#endif
#ifndef OKC_PFASTPR
#define OKC_PFASTPR 1
#endif
#ifndef OKC_PFAST
#define OKC_PFAST 1
#endif
#ifndef OKC_PGCONT
#define OKC_PGCONT 0
#endif
#ifndef OKC_TMAPG8
#define OKC_TMAPG8 0
#endif
#ifndef OKC_ST8F
#define OKC_ST8F 4
#endif
#ifndef OKC_COOP
#define OKC_COOP 1
#endif
#ifndef OKC_PVW
#define OKC_PVW 0
#endif
#ifndef OKC_WGDEC
#define OKC_WGDEC 1
#endif
#ifndef OKC_SEGDBG
#define OKC_SEGDBG 0
#endif
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#ifndef OKC_EXH2
#define OKC_EXH2 0
#endif
#ifndef OKC_PV8
#define OKC_PV8 1
#endif
#ifndef OKC_PROF
#define OKC_PROF 0
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0
#endif
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#ifndef OKC_PV8FLAT
#define OKC_PV8FLAT 1
#endif
#ifndef OKC_QSS
#define OKC_QSS 1
#endif
#ifndef OKC_PV8SYNC
#define OKC_PV8SYNC 0
#endif
#ifndef OKC_Q8RAW
#define OKC_Q8RAW 1
#endif
#ifndef OKC_PROBE_O8
#define OKC_PROBE_O8 0
#endif
#ifndef OKC_P8EMU
#define OKC_P8EMU 0
#endif
#ifndef OKC_FLATCOOP1C
#define OKC_FLATCOOP1C 0
#endif
#ifndef OKC_RAWTHR
#define OKC_RAWTHR 0
#endif
#ifndef OKC_PCHK
#define OKC_PCHK 1
#endif
#ifndef OKC_TURN
#define OKC_TURN 0
#endif
#ifndef OKC_CLSM
#define OKC_CLSM 0
#endif
#ifndef OKC_PDLKV
#define OKC_PDLKV 0
#endif
#ifndef OKC_BRFREE
#define OKC_BRFREE 0
#endif
#ifndef OKC_RARE
#define OKC_RARE 1
#endif
#ifndef OKC_PREUNR
#define OKC_PREUNR 1
#endif
#ifndef OKC_FIN1
#define OKC_FIN1 0
#endif
#ifndef OKC_PCHKTEST
#define OKC_PCHKTEST 0
#endif
#ifndef OKC_UNEV
#define OKC_UNEV 0
#endif
#ifndef OKC_W0L1
#define OKC_W0L1 0
#endif
#ifndef OKC_SEGK8
#define OKC_SEGK8 600
#endif
#ifndef OKC_SEGK1
#define OKC_SEGK1 400
#endif
#ifndef OKC_W0SPREAD
#define OKC_W0SPREAD 0
#endif
#ifndef OKC_W0EARLY
#define OKC_W0EARLY 1
#endif
#ifndef OKC_W0FORCEBAD
#define OKC_W0FORCEBAD 0
#endif
#ifndef OKC_W0BID
#define OKC_W0BID 1
#endif
#ifndef OKC_W0ENABLE
#define OKC_W0ENABLE 0
#endif
#ifndef OKC_CLR2
#define OKC_CLR2 1
#endif
#ifndef OKC_DBGON
#define OKC_DBGON 0
#endif
#ifndef OKC_BALPART
#define OKC_BALPART 0
#endif
#ifndef OKC_CONT
#define OKC_CONT 0
#endif
#ifndef OKC_DYN
#define OKC_DYN 0
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 3
#endif
#if OKC_DYN && !OKC_CONT
#error "OKC_DYN needs OKC_CONT"
#endif
#ifndef OKC_FINWARM
#define OKC_FINWARM 0
#endif
#ifndef OKC_PVW1
#define OKC_PVW1 1
#endif
#ifndef OKC_NOXCH1
#define OKC_NOXCH1 0
#endif
#ifndef OKC_TANHSIG
#define OKC_TANHSIG 0
#endif
#ifndef OKC_PVSPLIT
#define OKC_PVSPLIT 1
#endif
#ifndef OKC_QKZ
#define OKC_QKZ 0
#endif
#ifndef OKC_XP_NORESC
#define OKC_XP_NORESC 0
#endif
#ifndef OKC_INV2
#define OKC_INV2 1
#endif
#ifndef OKC_OZF
#define OKC_OZF 1
#endif
#ifndef OKC_XP_ARRALL
#define OKC_XP_ARRALL 1
#endif
#ifndef OKC_XP_MASKRO
#define OKC_XP_MASKRO 0
#endif
#ifndef OKC_XP_NOMASK
#define OKC_XP_NOMASK 0
#endif
#ifndef OKC_IRANGE
#define OKC_IRANGE 0
#endif
#ifndef OKC_PATCHNI
#define OKC_PATCHNI 1
#endif
#ifndef OKC_DSHFL
#define OKC_DSHFL 1
#endif
#ifndef OKC_PARITY
#define OKC_PARITY 1
#endif
#ifndef OKC_SENSE2
#define OKC_SENSE2 0
#endif
#ifndef OKC_UNRN
#define OKC_UNRN 1
#endif
#ifndef OKC_ADDRN
#define OKC_ADDRN 1
#endif
#ifndef OKC_OFF32
#define OKC_OFF32 1
#endif
#ifndef OKC_UNR8
#define OKC_UNR8 2
#endif
#ifndef OKC_RED4
#define OKC_RED4 1
#endif
#ifndef OKC_SWAPHALF
#define OKC_SWAPHALF 0
#endif
#ifndef OKC_LATESYNC
#define OKC_LATESYNC 1
#endif
#ifndef OKC_LATESYNCN
#define OKC_LATESYNCN 1
#endif
#ifndef OKC_QKFIRST
#define OKC_QKFIRST 1
#endif
#ifndef OKC_FPART
#define OKC_FPART 1
#endif
#ifndef OKC_EARLYBAR
#define OKC_EARLYBAR 1
#endif
#ifndef OKC_PTPF
#define OKC_PTPF 1
#endif
#ifndef OKC_FPRO
#define OKC_FPRO 0
#endif
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
#ifndef OKC_COOPGUARD
#define OKC_COOPGUARD 1
#endif
__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
#ifndef OKC_PK2
#define OKC_PK2 1
#endif
#ifndef OKC_YIELD
#define OKC_YIELD 0
#endif
#ifndef OKC_ST1F
#define OKC_ST1F 3
#endif
#ifndef OKC_STN
#define OKC_STN 3
#endif
#ifndef OKC_PACK4
#define OKC_PACK4 0
#endif
#ifndef OKC_UARGS
#define OKC_UARGS 1
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#ifndef OKC_INEW
#define OKC_INEW 0
#endif
#ifndef OKC_ADDR
#define OKC_ADDR 1
#endif
#ifndef OKC_FASTSC
#define OKC_FASTSC 1
#endif
#ifndef OKC_STSM
#define OKC_STSM 0
#endif
#ifndef OKC_STSMPR
#define OKC_STSMPR 1
#endif
#ifndef OKC_TCHUNK
#define OKC_TCHUNK 1
#endif
#ifndef OKC_EXPPOLY
#define OKC_EXPPOLY 0
#endif
#ifndef OKC_EXH8
#define OKC_EXH8 0
#endif
#ifndef OKC_LAZY1
#define OKC_LAZY1 0
#endif
#ifndef OKC_NOSYNC0
#define OKC_NOSYNC0 1
#endif
#ifndef OKC_LAZYMAX
#define OKC_LAZYMAX 1
#endif
#ifndef OKC_QROLL
#define OKC_QROLL 0
#endif
#ifndef OKC_CLR4
#define OKC_CLR4 1
#endif
#ifndef OKC_SENSE
#define OKC_SENSE 0
#endif
#ifndef OKC_WSPLIT
#define OKC_WSPLIT 500
#endif
#ifndef OKC_F2
#define OKC_F2 0
#endif
#ifndef OKC_S2
#define OKC_S2 0
#endif
#ifndef OKC_PTR
#define OKC_PTR 0
#endif
#ifndef OKC_PTRD
#define OKC_PTRD 2
#endif
#ifndef OKC_XP_NOTR
#define OKC_XP_NOTR 0
#endif
#ifndef OKC_XP_NOFENCE
#define OKC_XP_NOFENCE 0
#endif
#ifndef OKC_XP_NOEXP
#define OKC_XP_NOEXP 0
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0
#endif
#ifndef OKC_SMDBG
#define OKC_SMDBG 0
#endif
#ifndef OKC_CLDBG
#define OKC_CLDBG 0
#endif
#ifndef OKC_PROFDEP
#define OKC_PROFDEP 0
#endif
#ifndef OKC_SPINDBG
#define OKC_SPINDBG 0
#endif
template <int L, bool F>
struct Cfg {
  static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
  static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
  static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);
  static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
  static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;
  static constexpr int NTX = NT + NP;
  static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);
  static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
  static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;
struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;
  int cs, ncl;
  float* scratch;
  int* bar;
  int ld_qkv, row_bytes;
  float scale_log2;
  int tma;
  int coop;
  int lp;
  int lrb;
  int off32;
  int w0;
  int resident;
  unsigned ns_magic;
  int unev;
  int pdlf;
  CUtensorMap tk, tv;
  CUtensorMap tpt;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async4z(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
#ifndef OKC_TMA
#define OKC_TMA 0
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  for (int spin = 0; spin < (1 << 16); ++spin) {
    uint32_t ok;
    asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) break;
  }
#endif
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void tma_load_1d(void* dst, const CUtensorMap* map, int c0, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];\n"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}
__device__ __forceinline__ void tma_row(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
#else
  const uint32_t h = prmt(x, 0u, 0x7170);
  const uint32_t bits = ((h & 0x007f007fu) << 7) | ((h & 0x00800080u) << 8);
  __half2 v = *reinterpret_cast<const __half2*>(&bits);
  v = __hmul2(v, __floats2half2_rn(256.f, 256.f));
  return *reinterpret_cast<uint32_t*>(&v);
#endif
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
#if OKC_P8EMU
  {
    uint16_t q8;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q8) : "f"(ex2(lo)), "f"(ex2(hi)));
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(q8));
    return h;
  }
#endif
#if OKC_EXH2
  uint32_t x = pack_h2(lo, hi), y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
#else
  return pack_h2(ex2(lo), ex2(hi));
#endif
}
__device__ __forceinline__ float pr8(float x) {
#if OKC_PROBE_O8
  return __half2float(__nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3), __NV_E4M3));
#else
  return x;
#endif
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  mma_f16(c, cvt2(a0), cvt2(a1), cvt2(a0 >> 16), cvt2(a1 >> 16), cvt2(b0), cvt2(b0 >> 16));
  mma_f16(c, cvt2(a2), cvt2(a3), cvt2(a2 >> 16), cvt2(a3 >> 16), cvt2(b1), cvt2(b1 >> 16));
#endif
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}
__device__ __forceinline__ void gpu_fence() {
#if OKC_FENCEAR
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
  __threadfence();
#endif
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
#else
  red_f32(a, x); red_f32(a + 1, y); red_f32(a + 2, z); red_f32(a + 3, w);
#endif
}
__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k)                                                                                      \
  if (OKC_DBGON && p.dbg && threadIdx.x == 0)                                                       \
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
#endif
}
#ifndef OKC_PROF
#define OKC_PROF 0
#endif
#if OKC_PROF
#define PROF_INIT long long _pt = clock64(); long long _pa[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define PROF_MARK(k) do { const long long _t = clock64(); _pa[k] += _t - _pt; _pt = _t; } while (0)
#define PROF_TILE (_pa[7] += 1)
#define PROF_DUMP do { if (p.dbg && lane == 0) { \
    const int _w = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * (blockDim.x / 32) + warp; \
    for (int _k = 0; _k < 8; ++_k) atomicAdd(reinterpret_cast<unsigned long long*>(p.dbg + 65536 + _w * 8 + _k), \
                                             (unsigned long long)_pa[_k]); } } while (0)
#else
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
#endif
__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(da), "l"(db), "r"(0));
#endif
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
#endif
}
__device__ __forceinline__ int fdiv_i(int x, int d) {
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
__device__ __forceinline__ uint32_t ex2_e4m3x4_h(float x0, float x1, float x2, float x3) {
  uint32_t a, b, ea, eb;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(a) : "f"(x0), "f"(x1));
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(b) : "f"(x2), "f"(x3));
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(ea) : "r"(a));
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(eb) : "r"(b));
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(ea));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(eb));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float sigm(float x) {
#if OKC_TANHSIG
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
#else
  return __fdividef(1.f, 1.f + __expf(-x));
#endif
}
__device__ __forceinline__ float ex2_poly(float x) {
  x = fmaxf(x, -127.f);
  const float j = floorf(x);
  const float f = x - j;
  float p = fmaf(f, 0.0790209f, 0.2249424f);
  p = fmaf(f, p, 0.6960656f);
  p = fmaf(f, p, 0.9999893f);
  return __int_as_float(__float_as_int(p) + ((int)j << 23));
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !OKC_PDLLATE
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
#if OKC_OFF32
typedef int ix_t;
#else
typedef int64_t ix_t;
#endif
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
#if OKC_OFF32
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
#endif
  return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
#if OKC_PACK4
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n"
      "cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n"
      "mov.b32 %0, {l, h};\n}"
      : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
#else
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
#endif
}
__device__ __forceinline__ void wgmma_m64n64k16_f16_tb(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                       uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}
__device__ __forceinline__ void red_v2(float* a, float x, float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
#else
  red_f32(a, x); red_f32(a + 1, y);
#endif
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}
__device__ __forceinline__ int cl_rank(const Params& p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
#else
  return blockIdx.x % p.cs;
#endif
}
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
  __syncthreads();
  if (threadIdx.x == 0) {
    int* bar = p.bar + cl_gid(p);
    __threadfence();
    atomicAdd(bar, 1);
    const int target = phase * p.cs;
    SPIN_T0;
    while (true) {
      int v;
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(bar));
      if (v >= target) break;
      SPIN_CHECK;
    }
    __threadfence();
  }
  __syncthreads();
#endif
}
__device__ __forceinline__ void cl_done(const Params& p) {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  if (threadIdx.x == 0) {
    int* bar = p.bar + cl_gid(p);
    if (atomicAdd(bar, 1) == 3 * p.cs - 1) *bar = 0;
  }
#endif
}
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
#else
  const float* g = p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats;
  return __ldcg(reinterpret_cast<const float4*>(g));
#endif
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
#else
  return __ldcg(p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats);
#endif
}
template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];
  uint64_t pbar[4];
  int pgc;
  int dbgn;
  int vidx;
  alignas(128) int pidx[4][80];
  uint64_t full[8];
  uint64_t empty[8];
  uint64_t vtf[2];
  uint64_t vte[2];
  uint64_t qdone;
  int claim[2];
  int nxt[4][2];
  int idx[2 * Cfg<L, F>::STAGES * TILE];
#if OKC_SM90
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
  alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
#else
  uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 32768];
#endif
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];
  __nv_bfloat16 gst[L * 4 * 64];
  uint8_t kn[L * ROWB];
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];
  float scl[4];
  long long cloc[L];
  int flag;
  int sense;
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
                                           const int row0, const int bp, float* RB, float* RL) {
  constexpr int NT = Cfg<L, false>::NT;
  const int tid = threadIdx.x;
  bool fin = true;
    const int clu = fdiv_i(blockIdx.x, CS);
    const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
    for (int e = tid; e < RPC * 16; e += NT) {
      const int row = row0 + (e >> 4);
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
      const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
      red_v4(acc, a.x, a.y, a.z, a.w);
    }
    for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
      S.flag = (old == p.ncl - 1);
    }
    __syncthreads();
    fin = S.flag;
    if (fin) {
      __threadfence();
      for (int e = tid; e < RPC * 16; e += NT) {
        const int row = row0 + (e >> 4);
        constexpr int NCM = 4;
        float4 v[NCM];
#pragma unroll
        for (int c = 0; c < NCM; ++c)
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < RPC; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
          a += __ldcg(lw);
          *lw = 0.f;
        }
        RL[e] = a;
      }
      if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
      __syncthreads();
    }
  return fin;
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
                                               const int n_keys, const int chunk) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int tid = threadIdx.x;
  const int CS = p.cs, rank = cl_rank(p);
  const int RPC = fdiv_i(L * 16, CS);
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  float* PB = reinterpret_cast<float*>(S.k);
  float* PL = PB + L * 16 * 64;
  float* RB = PL + 1024;
  float* RL = RB + RPC * 64;
  constexpr int REGION = L * 16 * 64 + 1024;
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  {
    float* g = p.scratch + ((int64_t)cl_gid(p) * CS + rank) * REGION;
    for (int e = tid; e < L * 16 * 64; e += NT) g[e] = PB[e];
    for (int e = tid; e < L * 16; e += NT) g[L * 16 * 64 + e] = PL[e];
    __threadfence();
  }
#endif
  if (OKC_CLDBG) DBG(7);
  cl_sync(p, 1);
  DBG(4);
  long long dbgc0 = 0;
  if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
  const int row0 = rank * RPC;
#if OKC_CLR2
  if constexpr (L == 1) {
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
    int TOT = TOT0;
    if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));
    if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
    for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {
      float4 v[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < TOT) {
          if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
#else
          else v[u].x = cl_ld1(p, PL, q, L * 16 * 64 + row0 + rl, REGION);
#endif
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        for (int off = 1; off < CS; off <<= 1) {
          v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
          v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
          v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
          v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
        }
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        if (k < TOT && q == 0) {
          if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
          else RL[rl] = v[u].x;
        }
      }
    }
    }
  } else
#endif
  {
  constexpr int CSMAX = 16;
#if OKC_CLR4
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll 1
    for (int q0 = 0; q0 < CS; q0 += 4) {
      float4 v[4];
      float lv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
#else
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  if (false)
#endif
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 v[CSMAX];
    float lv[CSMAX];
#pragma unroll
    for (int q = 0; q < CSMAX; ++q) {
      if (q < CS) {
        v[q] = cl_ld4(p, PB, q, off, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
#else
        lv[q] = lrow ? cl_ld1(p, PL, q, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
      }
    }
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll
    for (int q = 0; q < CSMAX; ++q)
      if (q < CS) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; la += lv[q]; }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  }
  if (OKC_CLDBG) {
    long long c1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
  }
  if (OKC_CLDBG) DBG(8);
  DBG(14);
  cl_sync(p, 2);
  cl_done(p);
  DBG(6);
  bool fin = true;
  if (OKC_CLDBG) DBG(9);
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    if (OKC_CLDBG) DBG(10);
    long long dbgc2 = 0;
    if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc2));
    const float vscale = S.scl[1];
    for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {
      const int e = eb + (tid & 31);
      const bool act = e < RPC * 16;
      const int rl = act ? (e >> 4) : 0, c4 = e & 15;
      const int row = row0 + rl;
      const int j = row >> 4, hh = row & 15;
      const float lsum = act ? RL[rl] : 0.f;
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
      float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 gt = __bfloat1622float2(g2[k]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
        ow[k] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
    }
    if (OKC_CLDBG) {
      long long c3;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3));
      if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
    }
    DBG(5);
  }
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
  for (int e = threadIdx.x; e < RPC * 8; e += NT) {
    const int rl = e >> 3, ch = e & 7;
    const int row = row0 + rl, j = row >> 4, hh = row & 15;
    cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
               p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
  }
}
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (OKC_SC1 && p.nc == 1) {
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
    }
    return;
  }
  if (OKC_SC8 && p.nc == 8) {
    if (act) {
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
      }
    }
    return;
  }
#pragma unroll 1
  for (int c0 = 0; c0 < p.nc; c0 += 4) {
    float4 xa[4], xb[4];
    float lc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      lc[u] = 0.f;
      if (act && c < p.nc) {
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
  const int tid = threadIdx.x;
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      if constexpr (!PTR)
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
#if OKC_UARGS
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
#else
#define UNI(x) (x)
#endif
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
  constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;
  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;
    constexpr int PK = TILE / PR;
    if (!CONT && !skip_init_) {
      if (ROLE == 2 && tid == 0) {
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));
        }
        if constexpr (PTR) {
          for (int k = 0; k < 2; ++k) {
            mbar_init_n(&S.vtf[k], NP);
            mbar_init_n(&S.vte[k], NT / 32);
          }
          mbar_init_n(&S.qdone, NT / 32);
        }
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      const int q = tid - NT;
      if (q == 0) FPRO_STAMP(42);
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
#if OKC_PFAST
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
#endif
      constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
      constexpr int PS = 4, PD = 3;
      int pgb = 0;
      if constexpr (TMAPG_ON) {
        if constexpr (OKC_PGCONT) {
          pgb = S.pgc;
        } else {
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        }
      }
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & ~3LL;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & ~3LL;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      if constexpr (TMAPG_ON) {
        for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);
      if (OKC_FPRO >= 2 && q == 0) {
        asm volatile("" :: "r"(pg[0]), "r"(pg[PK - 1]));
        volatile int sink = pg[0] + pg[PK - 1];
        (void)sink;
        FPRO_STAMP(45);
      }
      auto ptr_transpose = [&](int y) {
        if constexpr (PTR) {
          const int sty = (tb + y) % STAGES;
          if (y == 0) {
            mbar_wait_full(&S.qdone, 0);
            for (int e = q; e < 4 * 32; e += NP)
              *reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
                  make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
          }
          mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);
          const int t0 = start + y * TILE;
          const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
          if (nlo < nhi) {
            for (int e = q; e < (nhi - nlo) * 8; e += NP) {
              const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
              *reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
                  *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
            }
            asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
          }
          if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);
          const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
          const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
          const int pr0 = (pvw >= 4) ? 1 : 0;
          const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
          const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
          const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
          const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
          uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              uint32_t r0, r1, r2, r3;
              ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
              for (int g2 = 0; g2 < 2; ++g2) {
                const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
              }
            }
          }
          fence_proxy_async();
          mbar_arrive(&S.vtf[y & 1]);
        }
      };
      PROF_INIT
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);
        }
        PROF_MARK(2);
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        PROF_MARK(0);
        if (x == 0 && q == 0) FPRO_STAMP(46);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
#if OKC_PFAST
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#endif
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
#if OKC_OFF32
            if (p.off32) {
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
#endif
            {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        if (x == 0 && q == 0) FPRO_STAMP(43);
        if constexpr (PTR) {
          if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
        }
        PROF_MARK(1);
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      if constexpr (PTR) {
        for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y) ptr_transpose(y);
      }
      if constexpr (TMAPG_ON && OKC_PGCONT) {
        if (q == 0) S.pgc = pgb + ntiles;
      }
      PROF_DUMP;
      if constexpr (!CONT) {
        cp_wait<0>();
        __syncthreads();
      }
      return true;
    }
  }
  if constexpr (ROLE != 1) {
  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;
#if OKC_TMA
    const int nv = max(0, min(TILE, min(end, seq) - (start + x * TILE)));
    if (p.tma) {
      if (tid == 0) mbar_expect_tx(&S.mbar[st], nv * 2 * ROWB);
      if (tid < nv) {
        const int pos = start + x * TILE + tid;
        const int row = (idxs[tid] << p.lp) + (pos & (p.P - 1));
        tma_row(S.k + st * STAGE_BYTES + tid * ROWB, &p.tk, pair * 128, row, &S.mbar[st]);
        tma_row(S.v + st * STAGE_BYTES + tid * ROWB, &p.tv, pair * 128, row, &S.mbar[st]);
      }
    }
#endif
#if OKC_BRFREE && !OKC_TMA
    {
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const int t0x = start + x * TILE;
      auto rows = [&](auto o32) {
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) {
          const int r = crow0 + RPP * k;
          const int pos = t0x + r;
          const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
          const bool cached = pos < end && pos < seq;
          const bool issue = cached || pos >= end;
          const bool fresh = with_new && !cached && pos < end;
          const int ix = idxs[r];
          const uint8_t* ks;
          const uint8_t* vs;
          if constexpr (decltype(o32)::value) {
            const uint32_t off = ((((uint32_t)ix << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
            ks = p.k_cache + off;
            vs = p.v_cache + off;
          } else {
            const int64_t off = (((int64_t)ix << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + cchunk * 16;
            ks = p.k_cache + off;
            vs = p.v_cache + off;
          }
          if (issue) {
            cp_async16(kst + so, cached ? ks : p.k_cache, cached ? 16 : 0);
            cp_async16(vst + so, cached ? vs : p.v_cache, cached ? 16 : 0);
          }
          if (fresh) {
            *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + so) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + so) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
            generic = true;
          }
        }
      };
#if OKC_OFF32
      if (p.off32) rows(std::true_type{});
      else
#endif
        rows(std::false_type{});
      if (L == 8 && generic) fence_proxy_async();
      return;
    }
#endif
#if OKC_PFASTPR && OKC_OFF32 && !OKC_TMA
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#endif
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
#if OKC_TMA
        if (p.tma) continue;
#endif
#if OKC_OFF32
        if (p.off32) {
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
#endif
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          generic = true;
        }
      } else {
        *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
#if OKC_BRFREE
    const int pos = start + y * TILE + prow;
    const bool val = pos < end && pos < seq;
    if (phalf == 0 && prow < TILE && y < ntiles)
      cp_async4z(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), val ? pt_row + (pos >> p.lp) : pt_row, val ? 4 : 0);
#else
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
#endif
  };
  auto ws_patch = [&](int i, int st) {
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        if constexpr (!PTR)
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        if constexpr (!PTR)
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
#if OKC_TMA
  if (p.tma && tid == 0) {
    for (int st = 0; st < STAGES; ++st) mbar_init(&S.mbar[st]);
    mbar_fence_init();
  }
#endif
  int tidL = tid, partL = part;
  constexpr int QPASS = L * 16 / RPP;
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
  constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
                        (!FLAT || OKC_PV8FLAT);
  constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
#if OKC_PDLKV
  if (__builtin_expect(p.pdlf != 0, 0)) {
    if constexpr (!WS) {
#pragma unroll
      for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
    }
    if (tid < 8) cp_async16(smem_u32(&S.ifreq[tid * 4]), p.inv_freq + tid * 4, 16);
    else if (tid == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    else if (tid == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tid == 10)
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
    else if (tid >= 16 && tid < 16 + L) {
      const int jj = tid - 16;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
    }
    cp_commit();
    cp_wait<0>();
    csync<WS, NT>();
    DBG(1);
    if constexpr (!WS) {
      constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
#pragma unroll 1
      for (int k = 0; k < STAGES - 1; ++k) {
        if (k < PRE && k < ntiles) issue_kv(k, false);
        issue_idx(k + STAGES - 1);
        if (k < PRE - 1 || k == STAGES - 2) cp_commit();
      }
    }
    DBG(8);
    pdl_wait();
    if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
#pragma unroll
    for (int ps = 0; ps < QPASS; ++ps) {
      const int rr = ps * RPP + (tid >> 3);
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + (rr >> 4)) * p.ld_qkv + (16 * pair + (rr & 15)) * 64 + (tid & 7) * 8));
      *reinterpret_cast<uint4*>(&S.qst()[rr * 64 + (tid & 7) * 8]) = v;
    }
    if (has_new) {
#pragma unroll
      for (int ps = 0; ps < KPASS; ++ps) {
        const int rr = ps * RPP + (tid >> 3);
        if (rr < L * 4) {
          const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
          const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + (tid & 7) * 8;
          *reinterpret_cast<uint4*>(&S.kvst[rr * 64 + (tid & 7) * 8]) =
              __ldcg(reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col));
        }
      }
    }
    if (split == 0 && (FLAT || !M_CL)) {
      tfor<L * 16, NT>(tid, [&](int e) {
        const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
      });
    }
  } else
#endif
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (OKC_LATETID && !WS && (MODE & 8)) {
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }
  pdl_wait();
  if (tid == 0) FPRO_STAMP(44);
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0 && (FLAT || !M_CL)) {
    tfor<L * 16, NT>(tidL, [&](int e) {
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  DBG(1);
  if constexpr (!WS) {
    constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
    bool one = false;
#if OKC_ONETILE && OKC_OFF32 && !OKC_TMA
    if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        if constexpr (OKC_ONEPRED) {
          const int pr = start + r;
          const bool cached = !OKC_ONENEW || pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
        } else if (!OKC_ONENEW || start + r < cend) {
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
          cp_async16(kst + so, p.k_cache + off, 16);
          cp_async16(vst + so, p.v_cache + off, 16);
        } else if (start + r >= end) {
          cp_async16_zero(kst + so, p.k_cache);
          cp_async16_zero(vst + so, p.v_cache);
        }
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
#endif
    if (!one) {
#if OKC_PREUNR
#pragma unroll
#else
#pragma unroll 1
#endif
    for (int k = 0; k < STAGES - 1; ++k) {
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  DBG(8);
  }
  if constexpr (IDXF) {
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];
      float sv, cv;
#if OKC_FASTSC
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
#else
      sincosf(ang, &sv, &cv);
#endif
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();
  DBG(9);
  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;
  if constexpr (QDIR && OKC_QP16) {
    constexpr int RP4 = NT / 4;
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = ps * RP4 + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]);
        const float2 fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#if OKC_QROLL
#pragma unroll 1
#else
#pragma unroll
#endif
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }
    if constexpr (WS) {
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();
  DBG(10);
  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4;
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      ss = oct_sum(ss);
      float sc;
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        sc = __fdividef(1.f, kscale);
      } else {
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  DBG(11);
  if (!WS && has_new) {
    for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
      const int st = x % STAGES;
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();
  }
  if constexpr (!FLAT && OKC_FINWARM) {
    if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
  }
  DBG(2);
  constexpr int MT = 1;
  constexpr int NROW = (L == 1) ? 1 : 2;
  constexpr bool S2 = Cfg<L, FLAT>::S2;
  constexpr bool F2 = Cfg<L, FLAT>::F2;
  const int sid = (S2 || F2) ? (warp >> 3) : 0;
  const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
                          : ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));
  const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
                            : ((L == 1) ? (warp >> 1) : (warp & 3));
  const int wgi = (S2 || F2) ? 2 * sid + hk : hk;
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);
  if constexpr (L == 1) {
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }
  PROF_INIT
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else {
      cp_wait<STAGES - 2>();
#if OKC_TMA
      if (p.tma) mbar_wait(&S.mbar[i % STAGES], (i / STAGES) & 1);
#endif
      __syncthreads();
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
      PROF_MARK(1);
    }
#if OKC_NOCOMPUTE
    if constexpr (WS) { __syncwarp(); if (lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]); }
    continue;
#endif
    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    PROF_MARK(2);
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
#if OKC_LAZY1
    if (__any_sync(0xffffffffu, (m_r[0] == -INFINITY) || (mx > m_r[0] + 8.f))) {
      const float mq = quad_max(mx);
      const float nd = (m_r[0] == -INFINITY) ? mq : fmaxf(mq, m_r[0]);
      if (m_r[0] != -INFINITY && nd != m_r[0]) {
        const float alpha = ex2(m_r[0] - nd);
        l_r[0] *= alpha;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
      m_r[0] = nd;
    }
    const float m_new = m_r[0];
    if (m_new != -INFINITY) {
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - m_new);
          s[nt][e] = pv;
          ls += pv;
        }
      l_r[0] += ls;
#else
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
      const float alpha = ex2(m_r[0] - m_new);
      m_r[0] = m_new;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - m_new);
          s[nt][e] = pv;
          ls += pv;
        }
      if constexpr (ONE) {
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#endif
#pragma unroll
      for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    if constexpr (WS) {
      __syncwarp();
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_MARK(3);
    PROF_TILE;
    if (i == 0) DBG(13);
#if OKC_SEGDBG
    if (p.dbg && tid == 0 && (i & 15) == 15) {
      const int cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
      const int n = S.dbgn;
      if (n < 16) {
        p.dbg[cta * DBGSTRIDE + 32 + n] = gtime();
        p.dbg[cta * DBGSTRIDE + 48 + n] = (long long)b * 1000000 + start + (i + 1) * TILE;
        S.dbgn = n + 1;
      }
    }
#endif
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint8_t* V16 = S.kvq;
  const uint32_t v16_base = smem_u32(V16) + hk * 8192;
  uint32_t qa8[2][4];
  if constexpr (!QDIR) {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
    if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();
    }
    if constexpr (PTR) {
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.qdone);
    }
  }
  float cr[2] = {0.f, 0.f};
  const float ssc = OKC_Q8RAW ? sl2 : 1.f;
  const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
  if constexpr (OKC_OZF) {
    float* oz = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  const uint32_t ONES = 0x3C003C00u;
  const int ckey = tid >> 2, cq = tid & 3;
  constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);
  constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
  constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
  constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
                         !PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                         !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
#if OKC_DSHFL
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
#else
  const uint64_t qdesc0 = desc_sw64(smem_u32(S.q8s) + hk * 4096);
  const uint64_t kdesc0 = desc_sw128(smem_u32(S.k) + hk * 64);
#endif
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;
  uint32_t i_lo = 0, i_span = 0;
  if constexpr (OKC_IRANGE) {
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi_all - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (OKC_RARE && WS && ADDR) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  PROF_INIT
  constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
  if constexpr (TURN && OKC_TURN == 1) {
    if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);
  }
  int i_cur = 0, cnt2 = 0;
  if constexpr (F2) {
    if (tid == 0) { S.claim[0] = 0; S.claim[1] = 0; }
    csync<WS, NT>();
    if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
    wgsync(wgi);
    i_cur = S.nxt[wgi][0];
  }
  const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
  constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);
    if (F2 && i >= ntiles) break;
    if constexpr (F2) {
      if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
      const int st0 = (tb + i) % STAGES;
      mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);
      const int t0n = start + i * TILE;
      const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
      if (nlo < nhi) {
        for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
          const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        fence_proxy_async();
        wgsync(wgi);
      }
      PROF_MARK(0);
    } else if constexpr (WS) {
      bool patched;
      if constexpr (ADDR) {
        mbar_wait_full(&S.full[st_c], ph_c);
        if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else patched = (i >= i_new) && ws_patch(i, st_c);
      } else if constexpr (OKC_INEW) {
        mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
        patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
      } else {
        patched = ws_acquire(i, (tb + i) % STAGES);
      }
      if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
      else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else if constexpr (S2) {
      cp_wait<2>();
      __syncthreads();
      PROF_MARK(0);
      if (jj == 0) DBG(12);
      if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
      issue_idx(2 * jj + 2 * STAGES - 2);
      cp_commit();
      if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
      issue_idx(2 * jj + 2 * STAGES - 1);
      cp_commit();
      PROF_MARK(1);
      if (i >= ntiles) continue;
    } else {
      if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();
#if OKC_TMA
      if (p.tma) mbar_wait(&S.mbar[i % STAGES], (i / STAGES) & 1);
#endif
      __syncthreads();
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if constexpr (!OKC_QKFIRST) {
        if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
        issue_idx(i + 2 * STAGES - 2);
        cp_commit();
      }
      PROF_MARK(1);
    }
    const int st = ADDR ? st_c : (tb + i) % STAGES;
    const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
    if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {
      wgmma_wait<0>();
      float* od = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    float s[32];
    wgmma_fence();
    if constexpr (PV8 && OKC_QSS && ADDR) {
#if OKC_DSHFL
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
#else
      const uint64_t kd = kdesc0 + (uint64_t)(st * (STAGE_BYTES >> 4));
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qdesc0 + 2, kd + 2, 1);
#endif
    } else if constexpr (PV8 && OKC_QSS) {
      const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
      else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
    } else {
      wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
    }
    wgmma_commit();
    if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (PV8 && FLAT && OKC_PVW1) {
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);
    const uint32_t v16b = smem_u32(V16t) + hk * 8192;
    uint8_t* vtb = ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
    if constexpr (PV8 && !PTR) {
      if (F2 ? cnt2 == 0 : jj == 0) {
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    }
    if constexpr (PTR) {
    } else if constexpr (PV8) {
      const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
      for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);
        if constexpr (STSM_ON) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
        }
        }
      }
      if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN) fence_proxy_async();
    } else {
      const uint8_t* V = S.v + st * STAGE_BYTES;
      const bool dec = WS && OKC_WGDEC;
      const int wt = tid & 127;
      const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
        const int hd = c >> 2, fc = (c & 3) * 2;
        const int ckey = vkey;
        const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
      }
      if (OKC_PVW) fence_proxy_async();
    }
    if constexpr (PTR) {
    } else if (LSYNC || LSYNCN) {
    } else if ((WS && OKC_WGDEC) || PV8) wgsync(wgi);
    else csync<WS, NT>();
    PROF_MARK(2);
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    if constexpr (PV8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    if constexpr (WS) {
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
    }
    if constexpr (PTR) {
      if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
    }
    PROF_MARK(3);
    const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = OKC_XP_NOMASK || common_t ||
                          (OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
#if OKC_XP_MASKRO
            if (pos < vlo || pos > vhi) asm volatile("" ::"f"(s[4 * nt + 2 * hf + e]));
#else
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
#endif
          }
      }
    }
#if OKC_PROF && OKC_PROFDEP
    {
      float t = __shfl_sync(0xffffffffu, fmaxf(s[0], s[31]), 0);
      asm volatile("" ::"f"(t) : "memory");
      PROF_MARK(3);
    }
#endif
    constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
#if OKC_LAZYMAX
    if (!OKC_RAWTHR && !chk) {
      mlo *= ssc;
      mhi *= ssc;
    }
#else
    mlo = quad_max(mlo) * ssc;
    mhi = quad_max(mhi) * ssc;
#endif
    float dlo, dhi;
    if (first) {
      if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
      if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
                                                                       : (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
        if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#if !OKC_XP_NORESC
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
#endif
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
      }
    }
    PROF_MARK(4);
    if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);
    if constexpr (TURN && OKC_TURN == 2) {
      if (hk == 1 && jj == 0) bar_sync_n(6, 256);
    }
#if OKC_PROF && !OKC_PROFPV8
    {
      uint32_t pa[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        pa[ks][0] = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
        pa[ks][1] = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
        pa[ks][2] = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
        pa[ks][3] = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[ks][e]));
      PROF_MARK(5);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int mi = lane >> 3;
        const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
          uint32_t b0a, b1a, b0b, b1b;
          ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
          mma_f16(o[0][2 * dp], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0a, b1a);
          mma_f16(o[0][2 * dp + 1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0b, b1b);
        }
        mma_f16(lacc, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], ONES, ONES);
      }
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(o[0][t][e]));
      PROF_MARK(6);
    }
#else
    if constexpr (PV8) {
      constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                           !TURN && !PTR;
      if constexpr (PK2) {
        auto pack2 = [&]() {
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
          }
        };
        pack2();
        if (chk) {
          constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
            float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
              hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
            }
            hlo = quad_max(hlo) * ssc;
            hhi = quad_max(hhi) * ssc;
            const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
            pack2();
          }
        }
        float* odk = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if constexpr (LSYNC) {
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();
        if constexpr (ADDR) {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        } else {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
        }
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#if OKC_EXH8
        pa[kk][0] = ex2_e4m3x4_h(fmaf(sv[0], ssc, -dlo), fmaf(sv[1], ssc, -dlo), fmaf(sv[4], ssc, -dlo), fmaf(sv[5], ssc, -dlo));
        pa[kk][1] = ex2_e4m3x4_h(fmaf(sv[2], ssc, -dhi), fmaf(sv[3], ssc, -dhi), fmaf(sv[6], ssc, -dhi), fmaf(sv[7], ssc, -dhi));
        pa[kk][2] = ex2_e4m3x4_h(fmaf(sv[8], ssc, -dlo), fmaf(sv[9], ssc, -dlo), fmaf(sv[12], ssc, -dlo), fmaf(sv[13], ssc, -dlo));
        pa[kk][3] = ex2_e4m3x4_h(fmaf(sv[10], ssc, -dhi), fmaf(sv[11], ssc, -dhi), fmaf(sv[14], ssc, -dhi), fmaf(sv[15], ssc, -dhi));
        continue;
#endif
#if OKC_XP_NOEXP
#define ex2(x) (x)
#endif
#if OKC_EXPPOLY > 0
#define EXQ(x, q) ((q) < OKC_EXPPOLY ? ex2_poly(x) : ex2(x))
#else
#define EXQ(x, q) ex2(x)
#endif
        bool rchk = chk;
#pragma unroll 1
        for (;;) {
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {
                wgmma_wait<0>();
                float* odw = &o[0][0][0];
#pragma unroll
                for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
                for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
              }
#pragma unroll
              for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
              lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
              cr[0] = nlo; cr[1] = nhi;
              dlo = nlo; dhi = nhi;
              rchk = false;
            }
          }
        }
        }
#undef EXQ
#if OKC_XP_NOEXP
#undef ex2
#endif
        if constexpr (PVSPLIT) {
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          else wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
          wgmma_commit();
        }
      }
      if constexpr (TURN && OKC_TURN == 1) {
        if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
      }
      if constexpr (TURN && OKC_TURN == 2) {
        if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
      }
      float* od = &o[0][0][0];
      if constexpr (PVSPLIT) {
        if constexpr (OKC_PVSPLIT == 1) {
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        }
      } else {
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);
      wgmma_fence();
      if constexpr (ADDR) {
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
      } else {
        const uint32_t vtaddr = smem_u32(vtb);
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
      }
      wgmma_commit();
      if (OKC_PV8SYNC) {
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
      }
      }
    } else {
#if OKC_PVW
    {
      uint32_t pa[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        pa[ks][0] = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
        pa[ks][1] = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
        pa[ks][2] = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
        pa[ks][3] = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      }
      float* od = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
      wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        wgmma_m64n64k16_f16_tb(od, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], desc_sw128(v16b + ks * 2048));
      wgmma_commit();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) mma_f16(lacc, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], ONES, ONES);
    }
    PROF_MARK(5);
#else
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
      const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
      const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
      const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      const int mi = lane >> 3;
      const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t b0a, b1a, b0b, b1b;
        ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
        mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
        mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
      }
      mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
    }
#endif
    }
    PROF_MARK(5);
#endif
    PROF_TILE;
    if (i == 0) DBG(13);
    if constexpr (F2) {
      i_cur = S.nxt[wgi][(cnt2 + 1) & 1];
      ++cnt2;
    }
#if OKC_YIELD > 0
    if constexpr (FLAT && WS) {
      if (blockIdx.x * 2 < gridDim.x) __nanosleep(OKC_YIELD);
    }
#endif
    if constexpr (ADDR) {
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    }
  }
  PROF_DUMP;
  pdl_launch_dependents();
  if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
  wgmma_wait<0>();
  if constexpr (PV8) {
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  }
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];
  l_r[1] = 0.25f * lacc[2];
  if constexpr (F2) {
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
    if (sid == 1) {
      xs[0] = m_r[0]; xs[1] = m_r[1]; xs[2] = l_r[0]; xs[3] = l_r[1];
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) xs[4 + 4 * t + e] = o[0][t][e];
    }
    csync<WS, NT>();
    if (sid == 0) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
        const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
        const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m_r[r] = mm;
        l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
          o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
        }
      }
    }
  }
#else
  uint8_t* K16 = S.kvq;
  uint8_t* V16 = S.kvq + 2 * 64 * 128;
  const uint32_t k16_base = smem_u32(K16) + hk * 8192, v16_base = smem_u32(V16) + hk * 8192;
  uint32_t qa[4][4];
  {
    const uint32_t qs = smem_u32((hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES);
    const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int row = 16 * wsub + (mi & 1) * 8 + rr;
      ldsm_x4(qs + row * 128 + (2 * ks + (mi >> 1)) * 16, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]);
    }
  }
  __syncthreads();
  float cr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
  const uint32_t ONES = 0x3C003C00u;
  const int ckey = tid >> 2, cq = tid & 3;
  for (int i = 0; i < ntiles; ++i) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
    issue_idx(i + 2 * STAGES - 2);
    cp_commit();
    {
      const uint8_t* K = S.k + (i % STAGES) * STAGE_BYTES;
      const uint8_t* V = S.v + (i % STAGES) * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = 2 * cq + u;
        const int hd = c >> 2, fc = (c & 3) * 2;
        const int src = ckey * ROWB + ((c ^ (ckey & 7)) << 4);
        const int dst0 = hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4);
        const int dst1 = hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4);
        const uint4 kb = lds128(K + src);
        const uint4 vb = lds128(V + src);
        *reinterpret_cast<uint4*>(K16 + dst0) = make_uint4(cvt2(kb.x), cvt2(kb.x >> 16), cvt2(kb.y), cvt2(kb.y >> 16));
        *reinterpret_cast<uint4*>(K16 + dst1) = make_uint4(cvt2(kb.z), cvt2(kb.z >> 16), cvt2(kb.w), cvt2(kb.w >> 16));
        *reinterpret_cast<uint4*>(V16 + dst0) = make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
        *reinterpret_cast<uint4*>(V16 + dst1) = make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
      }
    }
    __syncthreads();
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
#pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
    float s[4][4];
    const float ilo = first ? 0.f : -cr[0], ihi = first ? 0.f : -cr[1];
#pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
      const int nt = 4 * kh + nn;
      s[nn][0] = ilo; s[nn][1] = ilo; s[nn][2] = ihi; s[nn][3] = ihi;
      const int key = 8 * nt + (lane & 7);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        uint32_t b0a, b1a, b0b, b1b;
        ldsm_x4(k16_base + key * 128 + (((4 * h2 + (lane >> 3)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
        mma_f16(s[nn], qa[2 * h2][0], qa[2 * h2][1], qa[2 * h2][2], qa[2 * h2][3], b0a, b1a);
        mma_f16(s[nn], qa[2 * h2 + 1][0], qa[2 * h2 + 1][1], qa[2 * h2 + 1][2], qa[2 * h2 + 1][3], b0b, b1b);
      }
    }
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nn = 0; nn < 4; ++nn)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 32 * kh + 8 * nn + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[nn][2 * hf + e] = -INFINITY;
          }
      }
    }
    float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
      mlo = fmaxf(mlo, fmaxf(s[nn][0], s[nn][1]));
      mhi = fmaxf(mhi, fmaxf(s[nn][2], s[nn][3]));
    }
    mlo = quad_max(mlo);
    mhi = quad_max(mhi);
    if (first) {
      const float nlo = (mlo == -INFINITY) ? 0.f : mlo, nhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = nlo; cr[1] = nhi;
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= nlo; s[nn][1] -= nlo; s[nn][2] -= nhi; s[nn][3] -= nhi; }
      first = false;
    } else if (__any_sync(0xffffffffu, mlo > 8.f || mhi > 8.f)) {
      const float dlo = fmaxf(mlo, 0.f), dhi = fmaxf(mhi, 0.f);
      const float alo = ex2(-dlo), ahi = ex2(-dhi);
      cr[0] += dlo; cr[1] += dhi;
#pragma unroll
      for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
      lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= dlo; s[nn][1] -= dlo; s[nn][2] -= dhi; s[nn][3] -= dhi; }
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int ks = 2 * kh + kk;
      const uint32_t a0 = pack_h2(ex2(s[2 * kk][0]), ex2(s[2 * kk][1]));
      const uint32_t a1 = pack_h2(ex2(s[2 * kk][2]), ex2(s[2 * kk][3]));
      const uint32_t a2 = pack_h2(ex2(s[2 * kk + 1][0]), ex2(s[2 * kk + 1][1]));
      const uint32_t a3 = pack_h2(ex2(s[2 * kk + 1][2]), ex2(s[2 * kk + 1][3]));
      const int mi = lane >> 3;
      const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t b0a, b1a, b0b, b1b;
        ldsm_x4_t(v16_base + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
        mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
        mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
      }
      mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
    }
    }
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];
  l_r[1] = 0.25f * lacc[2];
#endif
  }
  DBG(3);
  bool do_red = true;
  if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;
  if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
    cp_wait<0>();
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
    }
    csync<WS, NT>();
    if (wsub == 0) {
      const float m1 = xs[0], l1 = xs[1];
      const float mm = fmaxf(m_r[0], m1);
      const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
      const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
      m_r[0] = mm;
      l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
        o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
      }
    } else {
      do_red = false;
    }
  }
  if (M_CL) {
    cp_wait<0>();
    csync<WS, NT>();
    float* PB = reinterpret_cast<float*>(S.k);
    float* PL = PB + L * 16 * 64;
#pragma unroll 1
    for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      const int mt = r >> 1, hf = r & 1;
      const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
      const int row = j * 16 + hk * 8 + g;
      const float lsum = quad_sum(l_r[r]);
      if (do_red && mine) {
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
            const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
            *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
          }
        }
        if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
      }
    }
    }
    csync<WS, NT>();
    cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    return true;
  }
  if (do_red) {
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else if constexpr (OKC_RED4) {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    } else {
#pragma unroll
      for (int t = 0; t < 8; ++t) red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  if (OKC_MRGDBG) DBG(7);
  constexpr bool MRG2 = OKC_MERGE2;
  const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
  if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
  csync<WS, NT>();
  if (OKC_MRGDBG) DBG(6);
  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
    DBG(4);
  } else if (!FLAT && M_COOP) {
    const int split_idx = (int)blockIdx.x;
    int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
                   ? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);
    int R = fdiv_i(L * 16 + nact - 1, nact);
    if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
    if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
      int* flag = p.ws_cnt + 24576 + bp;
      int sense;
      if (OKC_SENSE2) sense = S.sense;
      else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(flag) : "memory");
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
      if (old + mine == n_keys) {
        p.ws_cnt[bp] = 0;
        asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
          if (v != sense) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0 && OKC_PARITY) {
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      else old = atomicAdd(c, mine);
      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
#ifdef OKC_SPINTEST
          if (v >= n_keys + 1) break;
#else
          if (v >= n_keys) break;
#endif
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0) {
      atomicAdd(p.ws_cnt + bp, end - start);
      int v;
      SPIN_T0;
      for (int spin = 0;; ++spin) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
        if (v >= n_keys) break;
        SPIN_CHECK;
        if (OKC_SPINDBG && spin > (1 << 20)) {
          printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n", blockIdx.x,
                 blockIdx.y, blockIdx.z, bp, v, n_keys, start, end);
          break;
        }
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    DBG(4);
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
#if OKC_FIN1
#pragma unroll 1
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
#else
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
#endif
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
    if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
      csync<WS, NT>();
      if (tid == 0) {
        const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
        if (old + 1 == nact) {
          p.ws_cnt[bp] = 0;
          p.ws_cnt[16384 + bp] = 0;
        }
      }
    }
    DBG(5);
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    if constexpr (MRG2) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    else old = atomicAdd(p.ws_cnt + bp, mine);
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  DBG(4);
  if (S.flag) {
  if constexpr (!MRG2) gpu_fence();
  DBG(14);
  if (p.nc == 1) {
    fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  DBG(5);
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
  }
  }
  if constexpr (CONT) csync<WS, NT>();
  else __syncthreads();
  }
  return true;
}
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  if constexpr (!OKC_MERGE3) gpu_fence();
  csync<WS, NT>();
  constexpr bool PAR = OKC_PARITY;
  if (tid == 0 && PAR) {
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    else old = atomicAdd(ac, 1);
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      if (OKC_W0ENABLE) {
        cnt[2] = 0;
        cnt[3] = 0;
        for (int k = 0; k < 8; ++k) p.ws_cnt[30030 + k] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0 && OKC_SENSE) {
    int sense;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt) : "memory");
    if (old + 1 == G) {
      cnt[0] = 0;
      asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
        if (v != sense) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0) {
    atomicAdd(cnt, 1);
    int v;
    SPIN_T0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
      if (v >= G) break;
      SPIN_CHECK;
      __nanosleep(64);
    }
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const float s0 = sigm(gt.x), s1 = sigm(gt.y);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  if (!OKC_SENSE && !PAR) {
    csync<WS, NT>();
    if (tid == 0) {
      const int old = atomicAdd(cnt + 1, 1);
      if (old + 1 == G) {
        cnt[0] = 0;
        cnt[1] = 0;
        cnt[2] = 0;
        cnt[3] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
    }
  }
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  DBG(0);
#if OKC_SMDBG
  if (p.dbg && threadIdx.x == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = smid;
  }
#endif
  if (!FLAT) {
    const int split = blockIdx.x, b = blockIdx.y;
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & ~15;
#if OKC_TCHUNK
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      else chunk = fdiv_i(ntl, p.n_splits) << 6;
    }
#endif
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    const int unev_tiles = (n_keys + 63) >> 6;
    const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
    if (unev) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
      const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(unev_tiles * w_s / wn) * 64;
      end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
    }
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {
        pdl_wait();
        cluster_stage_gate<L>(p, S, b, pair);
        if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
        cp_commit();
        float* PB = reinterpret_cast<float*>(S.k);
        float* PL = PB + L * 16 * 64;
        for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
        for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
        cp_wait<0>();
        __syncthreads();
        cluster_finish<L>(p, S, b, pair, n_keys, chunk);
      }
      return;
    }
    if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
                                  chunk, 0, SPEC ? seq_ld : seq))
      return;
    seq = seq_ld;
    }
  }
  if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
    if (p.coop && threadIdx.x == 0) {
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
  const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
    const int Gx = gridDim.x;
    w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
    if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
    if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
    gpu_fence();
    atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);
  }
  if (w0g && threadIdx.x == 32) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const int Gx = gridDim.x;
    const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);
    w0g_gen = (int)(og / (unsigned)Gx);
    w0g_par = w0g_gen & 1;
    if (og % (unsigned)Gx == (unsigned)Gx - 1) {
      for (int i = 0; i < Gx / 2; ++i) p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
      p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
    }
    w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
    if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
    if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
    __threadfence();
    atomicAdd(p.ws_cnt + 32001, 1);
    w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
  }
  constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
                         !OKC_SWAPHALF && !OKC_DYN;
  if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
    if (threadIdx.x == 32) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (fpart && p.B > 32) {
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg) ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (OKC_PTPF && mi != 0u && csf < cef) {
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) FPRO_STAMP(40);
  const int64_t T0 = S.cum[p.B];
  constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
  const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
  const int c = blockIdx.x, G = gridDim.x;
#if OKC_BALPART
  const unsigned Tq = (unsigned)T / (unsigned)G, Tr = (unsigned)T - Tq * (unsigned)G;
  int cs = (int)(c * Tq + min((unsigned)c, Tr)), ce = cs + (int)Tq + ((unsigned)c < Tr ? 1 : 0);
#else
  const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
  int cs, ce;
  if constexpr (fpart) {
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }
#endif
  if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
    const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
    if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
    else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
  }
  int vc = c;
  if (w0on) {
    if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
      unsigned smid = w0_smid;
      int* reg = p.ws_cnt + 31000;
      int* arrive = p.ws_cnt + 30002;
      int* bad = p.ws_cnt + 30003;
      int rank = w0_rank;
      if (!OKC_W0EARLY) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
        if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);
        if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;
        gpu_fence();
        atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
      }
      int v;
      SPIN_T0;
      if (OKC_W0SPREAD) {
        for (int k = 0; k < 8; ++k) {
          const int need = (G - k + 7) >> 3;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
            if (v >= need) break;
            SPIN_CHECK;
          }
        }
      } else {
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
          if (v >= G) break;
          SPIN_CHECK;
        }
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
      if (OKC_W0BID && !v) {
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1)) : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (w0g) {
    if (threadIdx.x == 32) {
      const unsigned smid = (unsigned)w0g_rank >> 2;
      int rank = w0g_rank & 3;
      int v;
      const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
        if ((int)((unsigned)v - need) >= 0) break;
        SPIN_CHECK;
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
      if (!v) {
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1)) : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (SEGK > 0 && !fpart) {
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
    if constexpr (L == 8 || OKC_FLATCOOP1C) {
      if (p.coop) {
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
    if (threadIdx.x == Cfg<L, FLAT>::NT) {
      for (int st = 0; st < 4; ++st) mbar_init_n(&S.pbar[st], 1);
      S.pgc = 0;
      mbar_fence_init();
    }
    __syncthreads();
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {
    if (threadIdx.x == 0) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
      }
#if OKC_DYN
      for (int k = 0; k < 16; ++k) {
        mbar_init_n(&S.dqf[k], 1);
        mbar_init_n(&S.dqe[k], Cfg<L, FLAT>::NT / 32);
      }
#endif
      mbar_fence_init();
    }
  }
  if (threadIdx.x == 0 && !fpart) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();
  if (threadIdx.x == 0) FPRO_STAMP(41);
  const int nseg = S.nseg;
#if OKC_SEGDBG
  if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 7] = nseg;
  if (threadIdx.x == 0) S.dbgn = 0;
#endif
#if OKC_SEGDBG
  if (p.dbg && threadIdx.x == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 24] = smid;
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 25] = vc;
  }
#endif
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
      const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
      if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            OKC_CONT ? tb : 0, 0,
                            OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      if (lead) p.dbg[dbase + 1] = gtime();
    }
    if constexpr (R == 1 && OKC_CONT) cp_wait<0>();
  };
#if OKC_DYN
  auto run_dynamic = [&](auto role) {
    constexpr int R = decltype(role)::value;
    constexpr int QN = 16;
    const int NCH = G * OKC_DYNK;
    int tb = 0, qk = 0;
    if constexpr (R == 1) {
      const int q = threadIdx.x - Cfg<L, FLAT>::NT;
      int c = blockIdx.x;
#pragma unroll 1
      for (;;) {
        if (q == 0) {
          int n = 0;
          if (c < NCH) {
            const int cs = (int)((int64_t)c * T / NCH), ce = (int)((int64_t)(c + 1) * T / NCH);
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b) >> 1;
              if (S.cum[mid + 1] <= cs) lo_b = mid + 1; else hi_b = mid;
            }
            for (int b = lo_b; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
              S.pseg[n][0] = b;
              S.pseg[n][1] = max(cs, S.cum[b]) - S.cum[b];
              S.pseg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
              ++n;
            }
          }
          S.pnseg = n;
          S.pchunk = c;
          for (int k = 0; k < n + (c < NCH ? 0 : 1); ++k) {
            const int slot = qk % QN;
            if (qk >= QN) mbar_wait_full(&S.dqe[slot], ((qk / QN) - 1) & 1);
            if (c < NCH) {
              S.dq[slot][0] = S.pseg[k][0];
              S.dq[slot][1] = S.pseg[k][1];
              S.dq[slot][2] = S.pseg[k][2];
              S.dq[slot][3] = c;
            } else {
              S.dq[slot][0] = -1;
            }
            mbar_arrive(&S.dqf[slot]);
            ++qk;
          }
        }
        asm volatile("bar.sync 2, %0;\n" ::"n"(Cfg<L, FLAT>::NP) : "memory");
        const int n = S.pnseg, cc = S.pchunk;
        if (cc >= NCH) break;
#pragma unroll 1
        for (int k = 0; k < n; ++k) {
          const int b = S.pseg[k][0];
          const int seq = __ldg(p.seq_lens + b);
          const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
          const int s0 = S.pseg[k][1] + lo, s1 = S.pseg[k][2] + lo;
          if (s0 < s1) {
            segment<L, FLAT, 1>(p, S, b, pair, s0 == lo, s0, s1, seq, seq + L - lo, cc - fdiv_i(cc, p.nc) * p.nc, 0, tb);
            tb += (s1 - s0 + TILE - 1) / TILE;
          }
        }
        if (q == 0) {
          const int old = atomicAdd(p.ws_cnt + 30010 + pair, 1);
          if (old == NCH - 1) p.ws_cnt[30010 + pair] = 0;
          c = G + old;
        }
        asm volatile("bar.sync 2, %0;\n" ::"n"(Cfg<L, FLAT>::NP) : "memory");
      }
      cp_wait<0>();
    } else {
#pragma unroll 1
      for (;;) {
        const int slot = qk % QN;
        mbar_wait_full(&S.dqf[slot], (qk / QN) & 1);
        const int b = S.dq[slot][0], r0 = S.dq[slot][1], r1 = S.dq[slot][2], cc = S.dq[slot][3];
        __syncwarp();
        if ((threadIdx.x & 31) == 0) mbar_arrive(&S.dqe[slot]);
        ++qk;
        if (b < 0) break;
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        const int s0 = r0 + lo, s1 = r1 + lo;
        if (s0 < s1) {
          segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, seq + L - lo, cc - fdiv_i(cc, p.nc) * p.nc, 0, tb);
          tb += (s1 - s0 + TILE - 1) / TILE;
        }
      }
    }
  };
#endif
  if constexpr (Cfg<L, FLAT>::WS) {
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
#endif
#if OKC_DYN
      run_dynamic(std::integral_constant<int, 1>());
#else
      run_segments(std::integral_constant<int, 1>());
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
#endif
#if OKC_DYN
      run_dynamic(std::integral_constant<int, 2>());
#else
      run_segments(std::integral_constant<int, 2>());
#endif
      if constexpr (L == 8 || OKC_FLATCOOP1C) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}
}
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
  Params p = p0;
  p.pdlf = pdl ? 1 : 0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
  typedef void (*KernFn)(const Params);
  static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
#if OKC_ONE
  static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
#endif
#if OKC_SPEC
  static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
#endif
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
#if OKC_ONE
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
#endif
#if OKC_SPEC
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
#endif
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
#if OKC_ONE
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
#endif
#if OKC_SPEC
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
#endif
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
  q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
            (int)grid.x <= 2 * nsm) ? nsm : 0;
  const bool cl = cs > 1 && clusters;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
#if OKC_ONE
  if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
#endif
#if OKC_SPEC
  if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
#endif
  if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
    int occ_k = occ_c;
    KernFn plain = kn[1];
#if OKC_ONE
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
#endif
#if OKC_SPEC
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
#endif
#ifdef OKC_COOPGUARD_TEST
    occ_k = 0;
#endif
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (!p.flat && cs > 1 && !clusters) kern = kn[0];
  if (cl || pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
    if (cl) {
      attr[na].id = cudaLaunchAttributeClusterDimension;
      attr[na].val.clusterDim.x = cs;
      attr[na].val.clusterDim.y = 1;
      attr[na].val.clusterDim.z = 1;
      ++na;
    }
    if (pdl) {
      attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[na].val.programmaticStreamSerializationAllowed = 1;
      ++na;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, q);
  } else {
    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode() {
  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
  return encode;
}
static CUtensorMap pt_map(void* base, long long n) {
  CUtensorMap m;
  cuuint64_t dims[1] = {(cuuint64_t)n};
  cuuint64_t strides[1] = {0};
  cuuint32_t box[1] = {64};
  cuuint32_t es[1] = {1};
  const CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_INT32, 1, base, dims, strides, box, es,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (page table) failed: ", (int)r);
  return m;
}
static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {128, 1};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.scratch = scratch.data_ptr<float>();
  p.bar = bar.data_ptr<int>();
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
  TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "OKC_OFF32: out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
  p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
  p.w0 = (int)((tma >> 2) & 4095);
  if (p.w0 == 0) p.w0 = 1024;
  if (p.tma) {
    const long long rows = k_cache.numel() / (Hkv * 64);
    p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
    p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
  } else {
    memset(&p.tk, 0, sizeof(p.tk));
    memset(&p.tv, 0, sizeof(p.tv));
  }
  memset(&p.tpt, 0, sizeof(p.tpt));
  const bool pdl = ((tma >> 16) & 1) && major >= 9;
  if (L == 1) launch<1>(p, grid, stream, (int)cs, major >= 9, pdl);
  else launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
}
"""
va_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma);
"""
va_MOD = None
va_INV_FREQ = {}
va_WS = {}
va_NUM_SMS = {}
va_LOG2E = 1.4426950408889634
def va_build(tag="", flags=()):
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return load_inline(
        name=f"okc_attn_v298{tag}_{arch}",
        cpp_sources=va_CPP_SRC,
        cuda_sources=va_CUDA_SRC,
        functions=["run"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-DOKC_SM90={1 if major >= 9 else 0}",
                           "--expt-relaxed-constexpr", *flags],
        verbose=False,
    )
def va_module():
    global va_MOD
    if va_MOD is None:
        va_MOD = va_build()
    return va_MOD
def va_inv_freq(theta, device):
    key = (float(theta), str(device))
    t = va_INV_FREQ.get(key)
    if t is None:
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        else:
            t = torch.zeros(32, device=device)
        va_INV_FREQ[key] = t.float().contiguous()
    return t
def va_workspace(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets them)."""
    key = str(device)
    ws = va_WS.get(key)
    if ws is None or ws[0].numel() < n_rows * 64:
        n = max(n_rows, 1 << 15)
        ws = (torch.zeros(n * 64, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        va_WS[key] = ws
    return ws
def va_num_sms(device):
    key = str(device)
    if key not in va_NUM_SMS:
        va_NUM_SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return va_NUM_SMS[key]
va_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}
VA128_TUNED = {"16_8_0_1": {"w0": 1024}, "32_8_0_1": {"w0": 1024}}  # plan overrides for the verify full layers (tools/make_attn128.py): {"16_8_0_1": {"n_splits": 198, "w0": 1024}, ...}
va_OKC_FLATCOOP = 1
va_OKC_PDL = 0
va_OKC_FLAT1B = 0
va_OKC_PLAIN8 = 1
va_OKC_F2 = 0
va_OKC_S2 = 0
va_OKC_W0_L1 = 1024
va_OKC_W0_PR = 1024
va_OKC_W0_L8 = 1135
def va_plan(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    sms = va_num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= 512:
        ft = sms if (L == 8 and va_OKC_F2 and torch.cuda.get_device_capability(device)[0] >= 9) else target
        return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + 63) // 64)
    reqs = B * pairs
    if L == 8 and va_OKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
        target = sms
    if not window:
        if L == 1 and B == 1 and va_OKC_FLAT1B:
            return dict(n_splits=max(1, ((target * 21) // 22) // pairs), flat=1, cs=0, ncl=1, nc=4)
        if L == 8:
            n = max(1, min(tiles, ((target * 21) // 22) // reqs))
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
    if L == 1 and reqs < 24:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16 and va_OKC_PLAIN8:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if L == 8 and reqs >= 16 and va_OKC_PLAIN8:
        n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    cs = 16
    limit = 2 * sms if L == 1 else sms
    if L == 8 and target == sms:
        limit = (sms * 15) // 16
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and ncl > 1:
        ncl -= 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=max(1, min(ncl, 4)))
va_CL = {}
def va_cluster_bufs(n_ctas, L, device):
    """sm_80 emulation buffers for the cluster path (unused on sm_90 beyond a pointer)."""
    key = str(device)
    need = n_ctas * (L * 16 * 64 + 1024)
    cur = va_CL.get(key)
    if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
        cur = (torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
               torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device))
        va_CL[key] = cur
    return cur
def va_launch(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = va_plan(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = va_TUNED.get((B, L, bool(window), pairs)) or VA128_TUNED.get("%d_%d_%d_%d" % (B, L, int(bool(window)), pairs))
    if tuned and not override:
        override = tuned
    if override:
        plan = dict(plan, **override)
        if "cs" in override and override["cs"] > 1:
            plan["flat"] = 0
            if "ncl" not in override:
                plan["ncl"] = max(1, plan["n_splits"] // override["cs"])
            plan["n_splits"] = plan["cs"] * plan["ncl"]
            if "nc" not in override:
                plan["nc"] = max(1, min(plan["ncl"], 4))
        elif "n_splits" in override and "nc" not in override:
            plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    if flat:
        coop = int(plan.get("coop", int(va_OKC_FLATCOOP and L == 8 and
                                        n_splits * pairs <= 2 * va_num_sms(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * va_num_sms(device))))
    w0 = int(plan.get("w0", (va_OKC_W0_L1 if L == 1 else va_OKC_W0_L8) if (flat and (coop or L == 1)) else
                      (va_OKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024)))
    use_pdl = va_OKC_PDL if pdl is None else bool(pdl)
    tma = int(plan.get("tma", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = va_workspace(B * pairs * nc * L * 16, device)
    n_ctas = n_splits * (1 if flat else B) * pairs
    scratch, bar = va_cluster_bufs(n_ctas if cs > 1 else 1, L, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * va_LOG2E
    (_mod or va_module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], va_inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, scratch, bar, tma)
    return out
def va_supported(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)
def va_fits(data):
    """Sizes the CUDA path's 32-bit indexing covers (caches of any size are fine: 64-bit offsets past 4 GB)."""
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < (1 << 31) and data["page_table"].numel() < (1 << 31) and out_elems < (1 << 31))
VA_CLASSES = set(c for c in os.environ.get("OKC_VA_CLASSES", "full1b1,full1,full8,slide1").split(",") if c)
VA_FLAGS = ("-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1")
_VA = {}
def va_warm():
    if "mod" not in _VA:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major == 9 else "")
        _VA["mod"] = va_build("l", VA_FLAGS)
def va_prepare():
    if "mod" not in _VA:
        va_warm()
    if "selftest" not in _VA:
        _VA["selftest"] = True
        dev = torch.device("cuda")
        g = torch.Generator(device=dev).manual_seed(4242)
        for window, L, B, ctx, P in ((2048, 1, 1, 3000, 1), (2048, 1, 16, 2500, 1), (2048, 1, 32, 2500, 1), (0, 1, 1, 3000, 1), (0, 1, 16, 1500, 1), (0, 1, 33, 1000, 1),
                                     (0, 8, 1, 3000, 1), (0, 8, 16, 1500, 1), (0, 8, 32, 800, 1), (2048, 8, 1, 3000, 1), (2048, 8, 16, 3000, 1), (2048, 8, 32, 3000, 1)):
            cfg = dict(batch=B, q_len=L, num_q_heads=16, num_kv_heads=2, head_dim=64, page_size=P, window=window, rope_theta=500000.0 if window else 0.0,
                       qk_scale_factor=5.4730064863875, sm_scale=0.125)
            seq = torch.full((B,), ctx, dtype=torch.int32, device=dev)
            per = (ctx + L + P - 1) // P
            pt = torch.arange(B * per, dtype=torch.int32, device=dev).view(B, per)
            pos = (seq[:, None].long() + torch.arange(L, device=dev)).view(B, L)
            loc = (torch.gather(pt.long(), 1, pos // P) * P + pos % P).reshape(-1)
            kc = torch.zeros((B * per, P, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
            vc = torch.zeros_like(kc)
            qkv = (torch.randn(B * L, 2304, generator=g, device=dev) * 0.1).to(torch.bfloat16)
            one = torch.ones((), dtype=torch.float32, device=dev)
            va_launch({"config": cfg, "qkv": qkv, "seq_lens": seq, "cache_loc": loc, "k_cache": kc, "v_cache": vc, "page_table": pt, "k_scale": one, "v_scale": one},
                      _mod=_VA["mod"], pdl=False)
        torch.cuda.synchronize()
def va_class(cfg):
    return ("slide" if cfg["window"] else "full") + (("1b1" if cfg["batch"] == 1 else "1") if cfg["q_len"] == 1 else ("8b1" if cfg["batch"] == 1 else "8"))
def va_use(cfg, adata):
    if va_class(cfg) not in VA_CLASSES:
        return False
    kc, vc = adata["k_cache"], adata["v_cache"]
    rows = kc.numel() // max(1, cfg["num_kv_heads"] * cfg["head_dim"])
    return bool(va_supported(cfg) and kc.numel() < (1 << 32) and vc.numel() < (1 << 32) and rows < (1 << 31) and adata["page_table"].numel() < (1 << 31)
                and cfg["batch"] * cfg["q_len"] * 2304 < (1 << 31))
import torch
att_FUSE_WG_ROUTE = {(True, 0)}
att_FUSE_WG_TP[(True, 0)] = 20
_fp_old = 'OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1'
va_CUDA_SRC = va_CUDA_SRC.replace(_fp_old, 'OKC_FPART && L == 1 && !OKC_W0L1')
class _TritonNw:
    def __init__(self, kern, by_grid0=None, nw=None, only_kw=None):
        self.kern, self.by_grid0, self.nw, self.only_kw = kern, by_grid0 or {}, nw, only_kw
    def __getitem__(self, grid):
        fn = self.kern[grid]
        nw = self.by_grid0.get(grid[0], self.nw)
        def run(*a, **kw):
            if nw is not None and not kw.get('ONE') and (self.only_kw is None or kw.get(self.only_kw)):
                kw['num_warps'] = nw
            return fn(*a, **kw)
        return run
att_combine = _TritonNw(att_combine, by_grid0={1: 1, 128: 1})
att_prologue = _TritonNw(att_prologue, nw=4, only_kw='Q8')
import hashlib as _zh_hashlib
ZH_VARIANTS = {'v2gft': ['-DZH_S32=1', '-DZH_QLO=1', '-DZH_PLO=1', '-DZH_UNG=1', '-DZH_LFAST=1', '-DZH_TRIG=2']}
# ====================================================================================================================================
# component: vp2 verify kernel from ZhimaoL/sglang okc_patch/_cuda_src_vfg.py (Apache License 2.0), as published in keell0renz/muse-open-kernel-challenge (Apache License 2.0).
# Changes: tensor arguments and a launch wrapper, optional hardening flags (fp32 scores, two-term query / P); the dispatch is ours.
# ====================================================================================================================================
ZH_VP2_SRC = r'''/* ZhimaoL/sglang okc_patch/_cuda_src_vfg.py (Apache-2.0), as published inside keell0renz/muse-open-kernel-challenge kernels/muse_attention_decode.py (Apache-2.0):
   vp2 = the attention of one verify block (8 tokens) of ONE request over a 2048-key sliding window: a cluster of 16 CTAs per KV head, one 128-key tile per CTA, the partial
   (max, sum, O) of every CTA pushed to the CTAs that own the output rows through distributed shared memory, merged there with the block's own new keys, RMS-norm * sigmoid(gate).
   OKC edits (marked "OKC:"): programmatic dependent launch (the cache gather and the table setup before griddepcontrol.wait, the qkv / gate reads after it), optional two-term
   query (ZH_QLO), fp32 scores (ZH_S32), two-term P (ZH_PLO), tensor arguments and a launch wrapper that returns the CUDA error; the unused parts of the published file are dropped.
   Template of tools/make_zhattn.py (it expands the marker line "@@QK32@@" with the fp32-score wgmma wrappers). */
#ifndef MOE_PROBE
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>
namespace cg = cooperative_groups;

#ifndef ZH_QLO
#define ZH_QLO 0
#endif
#ifndef ZH_S32
#define ZH_S32 0
#endif
#ifndef ZH_PLO
#define ZH_PLO 0
#endif
#ifndef ZH_DONE
#define ZH_DONE 0
#endif
#ifndef ZH_LFAST
#define ZH_LFAST 0
#endif
#ifndef ZH_UNG
#define ZH_UNG 0
#endif
#ifndef ZH_TRIG
#define ZH_TRIG 1
#endif

#define V_L 8
#define V_HQ 16
#define V_HKV 2
#define V_D 64
#define V_QKVW ((2 * V_HQ + 2 * V_HKV) * V_D)
#define V_MINIT (-1.0e30f)

namespace zhvp2 {

__device__ __forceinline__ uint32_t v_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void v_cpa16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(v_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void v_fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ float v_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t v_ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t v_cvt_e4m3x2h(uint32_t h2) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return (uint32_t)r;
}
__device__ __forceinline__ uint32_t v_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint32_t v_e4m3x2(float lo, float hi) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float2 v_e4m3x2_dec(uint32_t two) {
  __half2_raw const h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xFFFFu), __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ void v_ldsm4t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void v_sincos(float ang, float* sn, float* cs) {
  double const a = (double)ang;
  float const r = (float)(a - 6.283185307179586 * floor(a * 0.15915494309189535 + 0.5));
  __sincosf(r, sn, cs);
}
__device__ __forceinline__ unsigned long long v_desc(uint32_t saddr) {
  return (unsigned long long)((saddr >> 4) & 0x3FFF) | (1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) | (1ull << 62);
}
template <int N> __device__ __forceinline__ void zf_f32(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(x[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void zf_u32(uint32_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+r"(x[i]) :: "memory");
}
template <int M, int N> __device__ __forceinline__ void zf_u32(uint32_t (&x)[M][N]) {
#pragma unroll
  for (int i = 0; i < M; i++) zf_u32(x[i]);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
#define V_QK16_OUT "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"

__device__ __forceinline__ void wg_qk16_0(uint32_t (&d)[32], const uint32_t (&a)[4], unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n" V_QK16_OUT ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
        "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]),
        "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]),
        "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wg_qk16_1(uint32_t (&d)[32], const uint32_t (&a)[4], unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n" V_QK16_OUT ", {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
#define V_QK32_OUT "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"
__device__ __forceinline__ void wg_qk32_0(float (&d)[64], const uint32_t (&a)[4], unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3\n" V_QK32_OUT ", {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
        "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
        "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
        "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
        "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wg_qk32_1(float (&d)[64], const uint32_t (&a)[4], unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3\n" V_QK32_OUT ", {%64,%65,%66,%67}, %68, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ __half2 v_h2(uint32_t v) { return *reinterpret_cast<__half2*>(&v); }
__device__ __forceinline__ uint32_t v_u(__half2 v) { return *reinterpret_cast<uint32_t*>(&v); }

__device__ __forceinline__ void wg_pv(float (&d)[32], const uint32_t (&a)[4], unsigned long long db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3\n"
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}

#define Q_BLK 1120
#define Q_TX 1056
struct VP2Smem {
  uint8_t kt[128 * 128];
  uint8_t vt[128 * 128];
  uint8_t pt[64 * 128];
#if ZH_PLO
  uint8_t ptl[64 * 128];
#endif
  uint8_t mrb[16 * Q_BLK];
  float2 tab[256];
  float kdec[8 * 65];
  float qdec[4 * 65];
  float vdec[8 * 64];
  float pp[4 * 8];
  float lrow[64];
  uint8_t qs[64 * 160];
  alignas(16) uint32_t nks[128 * 8];
  alignas(8) unsigned long long mbm;
  alignas(8) unsigned long long mbml;
  alignas(8) unsigned long long mbs[16];
};

__global__ void __launch_bounds__(256, 1)
vp2_kernel(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ page_table,
           const int* __restrict__ seq_lens, const long long* __restrict__ cache_loc,
           uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache, const float* __restrict__ inv_freq,
           int window, float c2, float k_rscale, float v_rscale, float eps,
           __nv_bfloat16* __restrict__ out, float v_scale, int pt_stride, unsigned long long* __restrict__ stamps, float* __restrict__ out32, unsigned* __restrict__ ctr) {
  {
    int const b = (int)blockIdx.y;
    qkv += (long long)b * 8 * V_QKVW;
    out += (long long)b * 8 * (V_HQ * V_D);
    out32 += (long long)b * 8 * (V_HQ * V_D);
    page_table += (long long)b * pt_stride;
    seq_lens += b;
    cache_loc += 8 * b;
  }
  extern __shared__ uint8_t smem_raw[];
  VP2Smem& sm = *reinterpret_cast<VP2Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  int const tid = threadIdx.x, lane = tid & 31;
  int const wg = tid >> 7;
  int const w = (tid >> 5) & 3;
  int const g = lane >> 2, t = lane & 3;
  unsigned const r = cg::this_cluster().block_rank();
  int const hk = (int)blockIdx.x >> 4;
  int const otok = (int)r >> 1, oh0 = 8 * hk + 4 * ((int)r & 1);
  __nv_bfloat162 gpre = __float2bfloat162_rn(0.f);
#define ZST(i) do { if (stamps != nullptr && (tid & 127) == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); stamps[((int)blockIdx.x * 2 + wg) * 16 + (i)] = t_; } } while (0)
  ZST(0);
#if ZH_TRIG == 2
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  if (tid == 0) {
    uint32_t const mb = v_u32(&sm.mbm);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(16 * Q_TX) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  int const seq = seq_lens[0];
  int const lo = max(0, seq - window + 1);
  int const n = seq - lo;
  int const chunk = (((n + 15) / 16) + 127) / 128 * 128;
  int const p0 = min(seq, lo + (int)r * chunk), p1 = min(seq, p0 + chunk);
  int const ntiles = (p1 - p0 + 127) >> 7;
  float const nk_ifr = inv_freq[lane];

  __nv_bfloat162 nk_kraw[2], nk_vraw[2], nk_qraw = __float2bfloat162_rn(0.f);
  long long nk_crow = 0;

  int const gch = tid & 7, grs = tid >> 3;
  {
    int rws[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      int const pos = p0 + grs + 32 * k;
      rws[k] = (ntiles > 0 && pos < p1) ? page_table[pos] : -1;
    }
#pragma unroll
    for (int k = 0; k < 4; k++) {
      int const gi = grs + 32 * k;
      int const off = gi * 128 + ((gch ^ (gi & 7)) << 4);
      if (rws[k] >= 0) {
        v_cpa16(sm.kt + off, k_cache + (long long)rws[k] * 128 + gch * 16);
        v_cpa16(sm.vt + off, v_cache + (long long)rws[k] * 128 + gch * 16);
      } else {
        *reinterpret_cast<uint4*>(sm.kt + off) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sm.vt + off) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  {
    float sn_, cs_;
    v_sincos((float)(seq + (tid >> 5)) * nk_ifr, &sn_, &cs_);
    sm.tab[tid] = make_float2(cs_, sn_);
  }
  ZST(1);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  ZST(2);
#if ZH_TRIG == 1
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  if (wg == 1) {
    uint32_t const d_ = v_u32(&sm.nks[(tid & 127) * 8]);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int const j = w + 4 * i;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d_ + 4 * i),
                   "l"(qkv + (long long)j * V_QKVW + (V_HQ + hk) * V_D + 2 * lane) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d_ + 8 + 4 * i),
                   "l"(qkv + (long long)j * V_QKVW + (V_HQ + V_HKV + hk) * V_D + 2 * lane) : "memory");
    }
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d_ + 16),
                 "l"(qkv + (long long)otok * V_QKVW + (oh0 + w) * V_D + 2 * lane) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d_ + 24), "l"(cache_loc + otok) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  } else {
    int const qrow = tid >> 1, qh = tid & 1;
    const uint8_t* const qsrc = reinterpret_cast<const uint8_t*>(qkv)
        + 2 * ((long long)(qrow >> 3) * V_QKVW + (8 * hk + (qrow & 7)) * V_D) + 64 * qh;
#pragma unroll
    for (int c = 0; c < 4; c++) v_cpa16(sm.qs + qrow * 160 + 64 * qh + 16 * c, qsrc + 16 * c);
    asm volatile("cp.async.commit_group;" ::: "memory");
#if !ZH_UNG
    gpre = *reinterpret_cast<const __nv_bfloat162*>(qkv + (long long)otok * V_QKVW + (V_HQ + 2 * V_HKV) * V_D
                                                     + (oh0 + w) * V_D + 2 * lane);
#endif
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  ZST(3);
  uint32_t qf[2][4];
#if ZH_QLO
  uint32_t qfl[2][4];
#endif
  if (wg == 0) {
    float x[2][16];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      int const tok = 2 * w + e;
      float ss = 0.f;
#pragma unroll
      for (int c4 = 0; c4 < 4; c4++) {
        uint2 const raw = *reinterpret_cast<const uint2*>(sm.qs + (8 * tok + g) * 160 + 32 * c4 + 8 * t);
        __nv_bfloat162 const u0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        __nv_bfloat162 const u1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        x[e][4 * c4 + 0] = __bfloat162float(u0.x); x[e][4 * c4 + 1] = __bfloat162float(u0.y);
        x[e][4 * c4 + 2] = __bfloat162float(u1.x); x[e][4 * c4 + 3] = __bfloat162float(u1.y);
#pragma unroll
        for (int i = 0; i < 4; i++) ss += x[e][4 * c4 + i] * x[e][4 * c4 + i];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      float const rn = rsqrtf(ss * (1.0f / V_D) + eps);
#pragma unroll
      for (int c4 = 0; c4 < 4; c4++)
#pragma unroll
        for (int i2 = 0; i2 < 2; i2++) {
          float2 const t2_ = sm.tab[tok * 32 + 8 * c4 + 2 * t + i2];
          float const cs = t2_.x, sn = t2_.y;
          float const ev = x[e][4 * c4 + 2 * i2] * rn, od = x[e][4 * c4 + 2 * i2 + 1] * rn;
          x[e][4 * c4 + 2 * i2] = ev * cs - od * sn;
          x[e][4 * c4 + 2 * i2 + 1] = ev * sn + od * cs;
        }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ks++)
#pragma unroll
      for (int e = 0; e < 2; e++)
#pragma unroll
        for (int hi = 0; hi < 2; hi++) {
          int const c4 = 2 * ks + hi;
          uint32_t const h01 = v_e4m3x2(x[e][4 * c4], x[e][4 * c4 + 1]), h23 = v_e4m3x2(x[e][4 * c4 + 2], x[e][4 * c4 + 3]);
          qf[ks][e + 2 * hi] = h01 | (h23 << 16);
#if ZH_QLO
          float2 const d01 = v_e4m3x2_dec(h01), d23 = v_e4m3x2_dec(h23);
          qfl[ks][e + 2 * hi] = v_e4m3x2(x[e][4 * c4] - d01.x, x[e][4 * c4 + 1] - d01.y)
                                | (v_e4m3x2(x[e][4 * c4 + 2] - d23.x, x[e][4 * c4 + 3] - d23.y) << 16);
#endif
        }
  } else {
    {
      uint32_t const* s_ = &sm.nks[(tid & 127) * 8];
      nk_kraw[0] = *reinterpret_cast<const __nv_bfloat162*>(s_); nk_kraw[1] = *reinterpret_cast<const __nv_bfloat162*>(s_ + 1);
      nk_vraw[0] = *reinterpret_cast<const __nv_bfloat162*>(s_ + 2); nk_vraw[1] = *reinterpret_cast<const __nv_bfloat162*>(s_ + 3);
      nk_qraw = *reinterpret_cast<const __nv_bfloat162*>(s_ + 4);
      nk_crow = *reinterpret_cast<const long long*>(s_ + 6);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int const j = w + 4 * i;
      float2 kv = __bfloat1622float2(nk_kraw[i]);
      float2 const vv = __bfloat1622float2(nk_vraw[i]);
      float ks = kv.x * kv.x + kv.y * kv.y;
#pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) ks += __shfl_xor_sync(0xffffffffu, ks, o2);
      float const krn = rsqrtf(ks * (1.0f / V_D) + eps);
      float2 const tk_ = sm.tab[j * 32 + lane];
      float const ck = tk_.x, sk = tk_.y;
      kv.x *= krn; kv.y *= krn;
      uint32_t const k8 = v_e4m3x2((kv.x * ck - kv.y * sk) * k_rscale, (kv.x * sk + kv.y * ck) * k_rscale);
      uint32_t const v8 = v_e4m3x2(vv.x * v_rscale, vv.y * v_rscale);
      if (j == otok && (r & 1) == 0) {
        *reinterpret_cast<uint16_t*>(k_cache + nk_crow * 128 + hk * 64 + 2 * lane) = (uint16_t)k8;
        *reinterpret_cast<uint16_t*>(v_cache + nk_crow * 128 + hk * 64 + 2 * lane) = (uint16_t)v8;
      }
      float2 const kd = v_e4m3x2_dec(k8), vd = v_e4m3x2_dec(v8);
      sm.kdec[j * 65 + 2 * lane] = kd.x; sm.kdec[j * 65 + 2 * lane + 1] = kd.y;
      *reinterpret_cast<float2*>(sm.vdec + j * 64 + 2 * lane) = vd;
    }
    {
      float2 qv = __bfloat1622float2(nk_qraw);
      float qs = qv.x * qv.x + qv.y * qv.y;
#pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o2);
      float const qrn = rsqrtf(qs * (1.0f / V_D) + eps);
      float2 const tq_ = sm.tab[otok * 32 + lane];
      float const cq = tq_.x, sq = tq_.y;
      qv.x *= qrn; qv.y *= qrn;
      float const q0 = qv.x * cq - qv.y * sq, q1 = qv.x * sq + qv.y * cq;
      float2 qd = v_e4m3x2_dec(v_e4m3x2(q0, q1));
#if ZH_QLO
      {
        float2 const ql = v_e4m3x2_dec(v_e4m3x2(q0 - qd.x, q1 - qd.y));
        qd.x += ql.x; qd.y += ql.y;
      }
#endif
      sm.qdec[w * 65 + 2 * lane] = qd.x; sm.qdec[w * 65 + 2 * lane + 1] = qd.y;
    }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  v_fence_async();
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  ZST(4);
  uint8_t* const mrb = sm.mrb;
  uint32_t const mbpush = v_u32(&sm.mbm);
  if (wg == 0) {
    float mref[2] = {V_MINIT, V_MINIT};
    float lA = 0.f, lB = 0.f;
    int const tokA = 2 * w, tokB = 2 * w + 1;
    int const lowA = seq + tokA - window + 1, lowB = seq + tokB - window + 1;
    if (ntiles > 0) {
      uint32_t const kb = v_u32(sm.kt) + 64 * hk;
      int const tbase = p0, tlim = p1;
      int const rA = 16 * w + g, rB = rA + 8;
#if ZH_S32
      float sc[64];
      wg_fence();
      wg_qk32_0(sc, qf[0], v_desc(kb));
      wg_qk32_1(sc, qf[1], v_desc(kb + 32));
#if ZH_QLO
      wg_qk32_1(sc, qfl[0], v_desc(kb));
      wg_qk32_1(sc, qfl[1], v_desc(kb + 32));
#endif
      wg_commit();
      wg_wait0();
      zf_f32(sc);
      zf_u32(qf);
#if ZH_QLO
      zf_u32(qfl);
#endif
      if (tbase < lowB) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
          int const pos = tbase + 2 * t + e;
          if (pos < lowA) sc[e] = -INFINITY;
          if (pos < lowB) sc[2 + e] = -INFINITY;
        }
      }
      if (tbase + 128 > tlim) {
#pragma unroll
        for (int j8 = 0; j8 < 16; j8++)
#pragma unroll
          for (int e = 0; e < 2; e++)
            if (tbase + 8 * j8 + 2 * t + e >= tlim) { sc[4 * j8 + e] = -INFINITY; sc[4 * j8 + 2 + e] = -INFINITY; }
      }
      float mxA = sc[0], mxB = sc[2];
#pragma unroll
      for (int j8 = 0; j8 < 16; j8++) {
        mxA = fmaxf(mxA, fmaxf(sc[4 * j8], sc[4 * j8 + 1]));
        mxB = fmaxf(mxB, fmaxf(sc[4 * j8 + 2], sc[4 * j8 + 3]));
      }
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
      mxA *= c2; mxB *= c2;
      if (mxA > mref[0] + 8.5f) mref[0] = ceilf(mxA * 8.f) * 0.125f - 8.f;
      if (mxB > mref[1] + 8.5f) mref[1] = ceilf(mxB * 8.f) * 0.125f - 8.f;
      {
        float const bA = mref[0] > -1.0e29f ? -mref[0] : 0.f, bB = mref[1] > -1.0e29f ? -mref[1] : 0.f;
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          uint32_t cA0, cA1, cB0, cB1;
          {
            float const a0 = v_ex2(fmaf(sc[8 * jj + 0], c2, bA)), a1 = v_ex2(fmaf(sc[8 * jj + 1], c2, bA));
            float const a2 = v_ex2(fmaf(sc[8 * jj + 4], c2, bA)), a3 = v_ex2(fmaf(sc[8 * jj + 5], c2, bA));
            float const b0 = v_ex2(fmaf(sc[8 * jj + 2], c2, bB)), b1 = v_ex2(fmaf(sc[8 * jj + 3], c2, bB));
            float const b2 = v_ex2(fmaf(sc[8 * jj + 6], c2, bB)), b3 = v_ex2(fmaf(sc[8 * jj + 7], c2, bB));
            cA0 = v_e4m3x2(a0, a1); cA1 = v_e4m3x2(a2, a3);
            cB0 = v_e4m3x2(b0, b1); cB1 = v_e4m3x2(b2, b3);
            uint32_t const wA = cA0 | (cA1 << 16), wB = cB0 | (cB1 << 16);
            *reinterpret_cast<uint32_t*>(sm.pt + rA * 128 + ((jj ^ (rA & 7)) << 4) + 4 * t) = wA;
            *reinterpret_cast<uint32_t*>(sm.pt + rB * 128 + ((jj ^ (rB & 7)) << 4) + 4 * t) = wB;
            float2 const d0 = v_e4m3x2_dec(cA0), d1 = v_e4m3x2_dec(cA1), d2 = v_e4m3x2_dec(cB0), d3 = v_e4m3x2_dec(cB1);
#if ZH_LFAST
            lA += (a0 + a1) + (a2 + a3);
            lB += (b0 + b1) + (b2 + b3);
#else
            lA += (d0.x + d0.y) + (d1.x + d1.y);
            lB += (d2.x + d2.y) + (d3.x + d3.y);
#endif
#if ZH_PLO
            uint32_t const eA0 = v_e4m3x2(a0 - d0.x, a1 - d0.y), eA1 = v_e4m3x2(a2 - d1.x, a3 - d1.y);
            uint32_t const eB0 = v_e4m3x2(b0 - d2.x, b1 - d2.y), eB1 = v_e4m3x2(b2 - d3.x, b3 - d3.y);
            *reinterpret_cast<uint32_t*>(sm.ptl + rA * 128 + ((jj ^ (rA & 7)) << 4) + 4 * t) = eA0 | (eA1 << 16);
            *reinterpret_cast<uint32_t*>(sm.ptl + rB * 128 + ((jj ^ (rB & 7)) << 4) + 4 * t) = eB0 | (eB1 << 16);
#if !ZH_LFAST
            float2 const f0 = v_e4m3x2_dec(eA0), f1 = v_e4m3x2_dec(eA1), f2 = v_e4m3x2_dec(eB0), f3 = v_e4m3x2_dec(eB1);
            lA += (f0.x + f0.y) + (f1.x + f1.y);
            lB += (f2.x + f2.y) + (f3.x + f3.y);
#endif
#endif
          }
        }
      }
#else
      uint32_t sc[32];
      wg_fence();
      wg_qk16_0(sc, qf[0], v_desc(kb));
      wg_qk16_1(sc, qf[1], v_desc(kb + 32));
#if ZH_QLO
      wg_qk16_1(sc, qfl[0], v_desc(kb));
      wg_qk16_1(sc, qfl[1], v_desc(kb + 32));
#endif
      wg_commit();
      wg_wait0();
      zf_u32(sc);
      zf_u32(qf);
#if ZH_QLO
      zf_u32(qfl);
#endif
      if (tbase < lowB) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
          int const pos = tbase + 2 * t + e;
          uint32_t const keep = e ? 0x0000FFFFu : 0xFFFF0000u, neg = e ? 0xFC000000u : 0x0000FC00u;
          if (pos < lowA) sc[0] = (sc[0] & keep) | neg;
          if (pos < lowB) sc[1] = (sc[1] & keep) | neg;
        }
      }
      if (tbase + 128 > tlim) {
#pragma unroll
        for (int j8 = 0; j8 < 16; j8++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            uint32_t const keep = e ? 0x0000FFFFu : 0xFFFF0000u, neg = e ? 0xFC000000u : 0x0000FC00u;
            if (tbase + 8 * j8 + 2 * t + e >= tlim) {
              sc[2 * j8] = (sc[2 * j8] & keep) | neg;
              sc[2 * j8 + 1] = (sc[2 * j8 + 1] & keep) | neg;
            }
          }
      }
      __half2 mA2 = v_h2(sc[0]), mB2 = v_h2(sc[1]);
#pragma unroll
      for (int j8 = 1; j8 < 16; j8++) { mA2 = __hmax2(mA2, v_h2(sc[2 * j8])); mB2 = __hmax2(mB2, v_h2(sc[2 * j8 + 1])); }
      float mxA = fmaxf(__low2float(mA2), __high2float(mA2)), mxB = fmaxf(__low2float(mB2), __high2float(mB2));
      mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1)); mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
      mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1)); mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
      mxA *= c2; mxB *= c2;
      if (mxA > mref[0] + 8.5f) mref[0] = ceilf(mxA * 8.f) * 0.125f - 8.f;
      if (mxB > mref[1] + 8.5f) mref[1] = ceilf(mxB * 8.f) * 0.125f - 8.f;
      __half2 const c1h = __float2half2_rn(c2);
      __half2 const bA = __float2half2_rn(mref[0] > -1.0e29f ? -mref[0] : -60000.f);
      __half2 const bB = __float2half2_rn(mref[1] > -1.0e29f ? -mref[1] : -60000.f);
#pragma unroll
      for (int j8 = 0; j8 < 16; j8++) {
        sc[2 * j8] = v_ex2h2(v_u(__hfma2(v_h2(sc[2 * j8]), c1h, bA)));
        sc[2 * j8 + 1] = v_ex2h2(v_u(__hfma2(v_h2(sc[2 * j8 + 1]), c1h, bB)));
      }
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        uint32_t const wA = v_cvt_e4m3x2h(sc[4 * jj]) | (v_cvt_e4m3x2h(sc[4 * jj + 2]) << 16);
        uint32_t const wB = v_cvt_e4m3x2h(sc[4 * jj + 1]) | (v_cvt_e4m3x2h(sc[4 * jj + 3]) << 16);
        *reinterpret_cast<uint32_t*>(sm.pt + rA * 128 + ((jj ^ (rA & 7)) << 4) + 4 * t) = wA;
        *reinterpret_cast<uint32_t*>(sm.pt + rB * 128 + ((jj ^ (rB & 7)) << 4) + 4 * t) = wB;
        {
          float2 const a0 = v_e4m3x2_dec(wA), a1 = v_e4m3x2_dec(wA >> 16), c0 = v_e4m3x2_dec(wB), c1 = v_e4m3x2_dec(wB >> 16);
          lA += (a0.x + a0.y) + (a1.x + a1.y);
          lB += (c0.x + c0.y) + (c1.x + c1.y);
        }
      }
#endif
    }
    lA += __shfl_xor_sync(0xffffffffu, lA, 1); lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1); lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    v_fence_async();
    __threadfence_block();
    asm volatile("bar.arrive 1, 256;" ::: "memory");
    ZST(6);
    if (t == 0) {
      uint32_t d0, d1, b0, b1;
      int const owA = 4 * w + (g >> 2), owB = owA + 2, rib = g & 3;
      uint32_t const mbsrc = mbpush;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d0) : "r"(v_u32(mrb + r * Q_BLK + 1088 + rib * 4)), "r"(owA));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b0) : "r"(mbsrc), "r"(owA));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d1) : "r"(v_u32(mrb + r * Q_BLK + 1088 + rib * 4)), "r"(owB));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b1) : "r"(mbsrc), "r"(owB));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(d0), "f"(mref[0]), "r"(b0) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(d1), "f"(mref[1]), "r"(b1) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(d0 + 16), "f"(lA), "r"(b0) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(d1 + 16), "f"(lB), "r"(b1) : "memory");
    }

    float nk_m = V_MINIT, nk_l = 0.f, nk_o0 = 0.f, nk_o1 = 0.f;
    {
      int const j = lane & 7, dq = 16 * (lane >> 3);
      float d = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) d += sm.qdec[w * 65 + dq + i] * sm.kdec[j * 65 + dq + i];
      d += __shfl_xor_sync(0xffffffffu, d, 8);
      d += __shfl_xor_sync(0xffffffffu, d, 16);
      float const sj = j <= otok ? c2 * d : V_MINIT;
      float mx = sj;
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      float const pj = j <= otok ? v_ex2(sj - mx) : 0.f;
      float sl = pj;
      sl += __shfl_xor_sync(0xffffffffu, sl, 1);
      sl += __shfl_xor_sync(0xffffffffu, sl, 2);
      sl += __shfl_xor_sync(0xffffffffu, sl, 4);
      nk_m = mx; nk_l = sl;
      if (lane < 8) sm.pp[w * 8 + lane] = pj;
      __syncwarp();
#pragma unroll
      for (int jj = 0; jj < V_L; jj++) {
        float const p = sm.pp[w * 8 + jj];
        float2 const v = *reinterpret_cast<const float2*>(sm.vdec + jj * 64 + 2 * lane);
        nk_o0 += p * v.x; nk_o1 += p * v.y;
      }
    }
    ZST(7);
    asm volatile("{\n.reg .pred p;\nPHW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@!p bra PHW_%=;\n}\n"
                 :: "r"(v_u32(&sm.mbm)) : "memory");
    ZST(8);
    {
      int const sl = lane & 15;
      float const ms = *reinterpret_cast<const float*>(mrb + sl * Q_BLK + 1088 + w * 4);
      float const ls = *reinterpret_cast<const float*>(mrb + sl * Q_BLK + 1104 + w * 4);
      float M = fmaxf(ms, nk_m);
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o2));
      float const ws = v_ex2(ms - M);
      float L2 = ls * ws;
#pragma unroll
      for (int o2 = 1; o2 < 16; o2 <<= 1) L2 += __shfl_xor_sync(0xffffffffu, L2, o2);
      float const wn = v_ex2(nk_m - M);
      L2 += nk_l * wn;
      float b0 = nk_o0 * wn, b1 = nk_o1 * wn;
#pragma unroll
      for (int src = 0; src < 16; src++) {
        float const wt = __shfl_sync(0xffffffffu, ws, src);
        float2 const ov = *reinterpret_cast<const float2*>(mrb + src * Q_BLK + w * 272 + 8 * lane);
        b0 += ov.x * wt; b1 += ov.y * wt;
      }
      float const inv = __fdividef(v_scale, L2);
      b0 *= inv; b1 *= inv;
      float ss = b0 * b0 + b1 * b1;
#pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
      float const rn = rsqrtf(ss * (1.0f / V_D) + eps);
#if ZH_UNG
      *reinterpret_cast<float2*>(out32 + (long long)otok * (V_HQ * V_D) + (oh0 + w) * V_D + 2 * lane) = make_float2(b0 * rn, b1 * rn);
#else
      float const s0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gpre.x)));
      float const s1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gpre.y)));
      *reinterpret_cast<__nv_bfloat162*>(out + (long long)otok * (V_HQ * V_D) + (oh0 + w) * V_D + 2 * lane) =
          __floats2bfloat162_rn(b0 * rn * s0, b1 * rn * s1);
#endif
    }
    ZST(9);
#if ZH_DONE
    __threadfence();
    asm volatile("bar.sync 2, 128;" ::: "memory");
    if ((tid & 127) == 0) atomicAdd(ctr, 1u);
#endif
  } else {
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; i++) o[i] = 0.f;
    uint32_t va[4][4];
    if (ntiles > 0) {
      uint32_t const vaddr = v_u32(sm.vt);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        int const key = 32 * ks + 8 * (lane >> 3) + (lane & 7);
        uint32_t r0, r1, r2, r3;
        v_ldsm4t(r0, r1, r2, r3, vaddr + key * 128 + ((((4 * hk + w) ^ (key & 7))) << 4));
        va[ks][0] = v_prmt(r0, r1, 0x6420); va[ks][1] = v_prmt(r0, r1, 0x7531);
        va[ks][2] = v_prmt(r2, r3, 0x6420); va[ks][3] = v_prmt(r2, r3, 0x7531);
      }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    ZST(5);
    if (ntiles > 0) {
      uint32_t const pb = v_u32(sm.pt);
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ks++) wg_pv(o, va[ks], v_desc(pb + 32 * ks));
#if ZH_PLO
      uint32_t const pbl = v_u32(sm.ptl);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) wg_pv(o, va[ks], v_desc(pbl + 32 * ks));
#endif
      wg_commit();
      wg_wait0();
      zf_f32(o);
      zf_u32(va);
    }
    ZST(6);
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      int const ow = 2 * jj + (t >> 1);
      uint32_t mbr;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mbr) : "r"(mbpush), "r"(ow));
#pragma unroll
      for (int e = 0; e < 2; e++) {
        int const rib = 2 * (t & 1) + e;
        float const v0 = o[4 * jj + e], v1 = o[4 * jj + 2 + e];
        uint32_t dst;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(v_u32(mrb + r * Q_BLK + rib * 272 + (16 * w + 2 * g) * 4)), "r"(ow));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(dst), "f"(v0), "f"(v1), "r"(mbr) : "memory");
      }
    }
    ZST(7);
  }
#undef ZST
}

}

#ifndef MOE_PROBE
int64_t zh_vp2_launch(torch::Tensor qkv, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
                      torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t window, double c2, double k_rscale,
                      double v_rscale, double v_scale, double eps, int64_t pdl, torch::Tensor stamps, int64_t use_stamps, torch::Tensor out32, torch::Tensor ctr) {
  static bool configured = false;
  int const smem = (int)sizeof(zhvp2::VP2Smem) + 1024;
  if (!configured) {
    cudaFuncSetAttribute(zhvp2::vp2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(zhvp2::vp2_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(32, (unsigned)B, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int na = 0;
  attr[na].id = cudaLaunchAttributeClusterDimension;
  attr[na].val.clusterDim.x = 16;
  attr[na].val.clusterDim.y = 1;
  attr[na].val.clusterDim.z = 1;
  ++na;
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  cudaError_t e = cudaLaunchKernelEx(&cfg, zhvp2::vp2_kernel, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                                     reinterpret_cast<const int*>(page_table.data_ptr()), reinterpret_cast<const int*>(seq_lens.data_ptr()),
                                     reinterpret_cast<const long long*>(cache_loc.data_ptr()), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
                                     reinterpret_cast<uint8_t*>(v_cache.data_ptr()), reinterpret_cast<const float*>(inv_freq.data_ptr()), (int)window,
                                     (float)c2, (float)k_rscale, (float)v_rscale, (float)eps, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                     (float)v_scale, (int)page_table.stride(0), use_stamps ? reinterpret_cast<unsigned long long*>(stamps.data_ptr()) : nullptr, reinterpret_cast<float*>(out32.data_ptr()), reinterpret_cast<unsigned*>(ctr.data_ptr()));
  if (e != cudaSuccess) {
    cudaGetLastError();
    return (int64_t)e;
  }
  return 0;
}

int64_t zh_vp2_clusters() {
  int const smem = (int)sizeof(zhvp2::VP2Smem) + 1024;
  cudaFuncSetAttribute(zhvp2::vp2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(zhvp2::vp2_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(32, 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 16;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int n = -1;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)zhvp2::vp2_kernel, &cfg);
  return e == cudaSuccess ? n : -100 - (int64_t)e;
}
#endif
'''
ZH_VP2_CPP = ("int64_t zh_vp2_launch(torch::Tensor qkv, torch::Tensor page_table, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,"
              " torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t window, double c2, double k_rscale, double v_rscale, double v_scale, double eps, int64_t pdl,"
              " torch::Tensor stamps, int64_t use_stamps, torch::Tensor out32, torch::Tensor ctr);"
              "int64_t zh_vp2_clusters();")
ZH_EXTS = {}
ZH_ERRS = {}
def _zh_build(var):
    try:
        from torch.utils.cpp_extension import load_inline
        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                 "-U__CUDA_NO_HALF2_OPERATORS__"] + list(ZH_VARIANTS[var])
        ZH_EXTS[var] = load_inline(name="okc_zh_vp2_" + _zh_hashlib.md5((ZH_VP2_SRC + " ".join(flags)).encode()).hexdigest()[:10], cpp_sources=ZH_VP2_CPP, cuda_sources=ZH_VP2_SRC,
                                   functions=["zh_vp2_launch", "zh_vp2_clusters"], extra_cuda_cflags=flags, verbose=False)
    except Exception as exc:
        ZH_ERRS[var] = repr(exc)[-1500:]
        print("OKC zh: build failed", var, ZH_ERRS[var], flush=True)

# ---- standalone glue (tools/make_attn_standalone.py): background builds, dispatch ----------------------------------------------------------------------------------------------
import threading as _sa_threading

SA_ZH = True
SA_D1CL = False
SA_VA_FAST = True
SA_ZH_VARIANT = "v2ft"
_SA_ZH_ALL = {"v2ft": ["-DZH_S32=1", "-DZH_QLO=1", "-DZH_PLO=1", "-DZH_LFAST=1", "-DZH_TRIG=2"], "v1ft": ["-DZH_S32=1", "-DZH_QLO=1", "-DZH_LFAST=1", "-DZH_TRIG=2"],
               "v1t": ["-DZH_S32=1", "-DZH_QLO=1", "-DZH_TRIG=2"], "v0": [], "v0f": ["-DZH_LFAST=1"], "v2": ["-DZH_S32=1", "-DZH_QLO=1", "-DZH_PLO=1"]}
ZH_VARIANTS = {k: _SA_ZH_ALL[k] for k in ['v2ft']}
ZH_EXTS = {}
ZH_ERRS = {}
_SA = {"threads": [], "joined": False, "errs": []}

# ---- CUDA chunk merge (replaces the Triton att_combine for up to 16 chunks): one warp per (token, query head), all loads issued up front ----------------------------------------------
SA_COMB_CUDA = True
SA_COMB_MIN_T = 256  # the CUDA merge only from this many tokens on (measured: faster at 256 tokens, slower at 1 and 128)
SA_COMB_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float sa_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

template <int NC>
__global__ void __launch_bounds__(128) sa_comb_kernel(const float* __restrict__ pacc, const float* __restrict__ pm, const float* __restrict__ pl, const __nv_bfloat16* __restrict__ qkv,
                                                      const float* __restrict__ vscale, __nv_bfloat16* __restrict__ out, int total, int L, int G, int HQ, int HKV, int BLOCK_M, int pdl) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pid = blockIdx.x * 4 + warp;
  if (pid >= total) return;
  const int t = pid / HQ, hq = pid - t * HQ;
  const int b = t / L, j = t - b * L, h = hq / G;
  const int r = j * G + (hq - h * G);
  const size_t pbase = ((size_t)(b * HKV + h) * NC) * BLOCK_M + r;
  const size_t row = (size_t)t * (size_t)((2 * HQ + 2 * HKV) * 64);
  const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(qkv + row + (size_t)((HQ + 2 * HKV) * 64) + (size_t)hq * 64 + 2 * lane);
  const float vs = vscale[0];
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  float2 a[NC];
  float m[NC], l[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    a[c] = *reinterpret_cast<const float2*>(pacc + (pbase + (size_t)c * BLOCK_M) * 64 + 2 * lane);
    m[c] = pm[pbase + (size_t)c * BLOCK_M];
    l[c] = pl[pbase + (size_t)c * BLOCK_M];
  }
  float M = m[0];
#pragma unroll
  for (int c = 1; c < NC; ++c) M = fmaxf(M, m[c]);
  float Ls = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    const float w = sa_ex2(m[c] - M);
    Ls += w * l[c];
    o0 += w * a[c].x;
    o1 += w * a[c].y;
  }
  const float inv = vs / Ls;
  o0 *= inv;
  o1 *= inv;
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float g0 = __bfloat162float(g2.x), g1 = __bfloat162float(g2.y);
  const float s0 = 1.f / (1.f + __expf(-g0)), s1 = 1.f / (1.f + __expf(-g1));
  *reinterpret_cast<__nv_bfloat162*>(out + (size_t)pid * 64 + 2 * lane) = __floats2bfloat162_rn(o0 * rr * s0, o1 * rr * s1);
}

template <int NC>
static void sa_comb_launch(torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, torch::Tensor qkv, torch::Tensor vscale, torch::Tensor out, int64_t T, int64_t L, int64_t G, int64_t HQ, int64_t HKV,
                           int64_t BLOCK_M, int64_t pdl) {
  const int total = (int)(T * HQ);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)((total + 3) / 4));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, sa_comb_kernel<NC>, pacc.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), vscale.data_ptr<float>(),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), total, (int)L, (int)G, (int)HQ, (int)HKV, (int)BLOCK_M, (int)pdl);
}

void sa_comb(torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, torch::Tensor qkv, torch::Tensor vscale, torch::Tensor out, int64_t T, int64_t L, int64_t G, int64_t HQ, int64_t HKV,
             int64_t NC, int64_t BLOCK_M, int64_t pdl) {
  switch ((int)NC) {
#define SA_CASE(N) case N: sa_comb_launch<N>(pacc, pm, pl, qkv, vscale, out, T, L, G, HQ, HKV, BLOCK_M, pdl); break;
    SA_CASE(1) SA_CASE(2) SA_CASE(3) SA_CASE(4) SA_CASE(5) SA_CASE(6) SA_CASE(7) SA_CASE(8) SA_CASE(9) SA_CASE(10) SA_CASE(11) SA_CASE(12) SA_CASE(13) SA_CASE(14) SA_CASE(15) SA_CASE(16)
#undef SA_CASE
    default: TORCH_CHECK(false, "sa_comb: NC must be 1..16");
  }
}
"""
SA_COMB_CPP = "void sa_comb(torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, torch::Tensor qkv, torch::Tensor vscale, torch::Tensor out, int64_t T, int64_t L, int64_t G, int64_t HQ, int64_t HKV, int64_t NC, int64_t BLOCK_M, int64_t pdl);"
_SA_COMB = {}


def _sa_build_comb():
    try:
        from torch.utils.cpp_extension import load_inline
        import hashlib
        _SA_COMB["ext"] = load_inline(name="okc_sa_comb_" + hashlib.md5(SA_COMB_SRC.encode()).hexdigest()[:8], cpp_sources=SA_COMB_CPP, cuda_sources=SA_COMB_SRC, functions=["sa_comb"],
                                      extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    except Exception as exc:  # noqa: BLE001
        _SA["errs"].append("comb: " + repr(exc)[-600:])


class _SaCombine:
    """att_combine[(T, HQ)](pacc, pm, pl, qkv, vscale, out, **kw): the CUDA merge for up to 16 chunks, the Triton kernel otherwise."""
    def __init__(self, tri):
        self.tri = tri

    def __getitem__(self, grid):
        tri_run = self.tri[grid]

        def run(pacc, pm, pl, qkv, vscale, out, **kw):
            ext = _SA_COMB.get("ext")
            nc = kw.get("NC", 99)
            if SA_COMB_CUDA and ext is not None and grid[0] >= SA_COMB_MIN_T and nc <= 16 and not kw.get("ONE") and pacc.is_contiguous() and qkv.is_contiguous() and out.is_contiguous() and kw.get("D", 64) == 64:
                ext.sa_comb(pacc, pm, pl, qkv, vscale, out, grid[0], kw["L"], kw["G"], kw["HQ"], kw["HKV"], nc, kw["BLOCK_M"], int(bool(kw.get("launch_pdl", False))))
                return None
            return tri_run(pacc, pm, pl, qkv, vscale, out, **kw)
        return run


att_combine = _SaCombine(att_combine)

ATT_PDL_DEFAULT = att_PDL


def _sa_build_att():
    try:
        att_cuda_ext()
    except Exception as exc:  # noqa: BLE001
        _SA["errs"].append("att: " + repr(exc)[-600:])


def _sa_build_va():
    try:
        va_prepare()
    except Exception as exc:  # noqa: BLE001
        _SA["errs"].append("va: " + repr(exc)[-600:])


SA_VA_MOD = "modp"
SA_VA_MOD_BY_CLASS = {}  # vjeux class (full1b1, full1, full8, slide1, ...) -> module key ("mod" layer flags, "modp" his defaults); overrides SA_VA_MOD
VA_FLAGS_FAST = ("-DOKC_QDIRECT=1", "-DOKC_PK2=1", "-DOKC_W0ENABLE=1")


def _sa_build_va_fast():
    try:
        _VA["modp"] = va_build("p", VA_FLAGS_FAST)
    except Exception as exc:  # noqa: BLE001
        _SA["errs"].append("va fast: " + repr(exc)[-600:])


SA_VA_EXTRA = {}  # module key suffix -> compile flags: further builds of vjeux's kernels (A/B arms select them through SA_VA_MOD / SA_VA_MOD_BY_CLASS as "mod" + suffix)


def _sa_build_va_extra(name):
    try:
        _VA["mod" + name] = va_build(name, tuple(SA_VA_EXTRA[name]))
    except Exception as exc:  # noqa: BLE001
        _SA["errs"].append("va extra " + name + ": " + repr(exc)[-600:])


def _sa_build_zh(var):
    _zh_build(var)


def _sa_start():
    if _SA["threads"]:
        return
    if torch.cuda.is_available():
        _maj, _mnr = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{_maj}.{_mnr}" + ("a" if _maj == 9 else "")
    fns = [(_sa_build_att, ()), (_sa_build_va, ())] + ([(_sa_build_va_fast, ())] if SA_VA_FAST else []) + [(_sa_build_va_extra, (k,)) for k in SA_VA_EXTRA] + ([(_sa_build_comb, ())] if "_sa_build_comb" in globals() else []) + ([(_sa_build_zh, (v,)) for v in ZH_VARIANTS] if SA_ZH else [])
    for fn, args in fns:
        th = _sa_threading.Thread(target=fn, args=args, daemon=True)
        th.start()
        _SA["threads"].append(th)


def _sa_ready():
    if _SA["joined"]:
        return
    _sa_start()
    for th in _SA["threads"]:
        th.join()
    _SA["joined"] = True
    if SA_ZH:
        _SA["zh_dummy"] = torch.zeros(1, dtype=torch.int64, device="cuda")
        _SA["zh_dummy32"] = torch.zeros(8, dtype=torch.float32, device="cuda")
        _SA["zh_ctr"] = torch.zeros(4, dtype=torch.int32, device="cuda")
    _SA["d1_dummy"] = torch.zeros(8 * 8 * 8 * 64, dtype=torch.float32, device="cuda")
    for e in _SA["errs"]:
        print("OKC build:", e, flush=True)
    print("OKC attention builds: att", att_EXT is not None, "va", "mod" in _VA, "va fast", "modp" in _VA, "zh", {v: v in ZH_EXTS for v in ZH_VARIANTS} if SA_ZH else None, flush=True)


_sa_start()


def sa_d1cl_ok(cfg, data):
    return bool(SA_D1CL and att_USE_CUDA and att_FUSE8 and att_EXT is not None and cfg["batch"] == 1 and cfg["q_len"] == 1 and cfg["window"] == 2048 and cfg["page_size"] == 1
                and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64 and data["page_table"].shape[1] >= 2049
                and data["positions"].dtype == torch.int64 and data["cache_loc"].dtype == torch.int64 and data["qkv"].is_contiguous())


def sa_d1cl(data, cfg, cls):
    """decode, one request, sliding: attn8f as a cluster of 16 CTAs (one 128-key tile each), merged through distributed shared memory, norm * sigmoid(gate) in the same kernel."""
    HQ, HKV, D = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    P, W = cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    dummy = _SA["d1_dummy"]
    out = torch.empty((1, 1, HQ * D), dtype=torch.bfloat16, device=dev)
    att_cuda_ext().attn_f8c(qkv, data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
                         data["seq_lens"], data["k_scale"], data["v_scale"], dummy, dummy, dummy, HQ, HKV, P, W, 16, 16, 1,
                         cfg["qk_scale_factor"] * cfg["sm_scale"] * att_LOG2E,
                         math.log2(cfg["rope_theta"]) if cfg["rope_theta"] else 0.0, int(bool(cfg["rope_theta"])),
                         int(att_FUSE8_PDL.get((True, cls), 1)), int(att_FUSE8_NSTAGE.get((True, cls), 2)), 1, int(att_FUSE8_EARLY) | (2 if QLO else 0), -1, out.view(torch.float32))
    return out


def sa_zh_ok(cfg, data):
    if not (SA_ZH and ZH_EXTS.get(SA_ZH_VARIANT) is not None):
        return False
    pt = data["page_table"]
    return bool(cfg["batch"] == 1 and cfg["q_len"] == 8 and cfg["window"] == 2048 and cfg["page_size"] == 1 and cfg["rope_theta"] and cfg["num_q_heads"] == 16
                and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64 and pt.dtype == torch.int32 and pt.stride(1) == 1 and data["cache_loc"].dtype == torch.int64
                and data["seq_lens"].dtype == torch.int32 and data["k_cache"].dtype == torch.float8_e4m3fn and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
                and data["qkv"].dtype == torch.bfloat16 and data["qkv"].is_contiguous() and data["qkv"].numel() == 8 * 2304)


def sa_zh(data, cfg):
    qkv = data["qkv"]
    dev = qkv.device
    out = torch.empty((1, 8, 1024), dtype=torch.bfloat16, device=dev)
    kvs = float(cfg["kv_scale"])
    c2 = cfg["qk_scale_factor"] * cfg["sm_scale"] * kvs * va_LOG2E
    rc = ZH_EXTS[SA_ZH_VARIANT].zh_vp2_launch(qkv, data["page_table"], data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], va_inv_freq(cfg["rope_theta"], dev), out, 1,
                                     int(cfg["window"]), c2, 1.0 / kvs, 1.0 / kvs, kvs, att_RMS_EPS, 0, _SA["zh_dummy"], 0, _SA["zh_dummy32"], _SA["zh_ctr"])
    if rc:
        raise RuntimeError("zh vp2 launch failed: %d" % rc)
    return out


def _sa_off(flag, exc):
    print("OKC route disabled:", flag, repr(exc)[:300], flush=True)
    globals()[flag] = False


def kernel_fn(data):
    global att_PDL
    _sa_ready()
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    att_PDL = 0 if (B * L == 8 and not cfg["window"]) else ATT_PDL_DEFAULT
    if sa_zh_ok(cfg, data):
        try:
            return sa_zh(data, cfg)
        except Exception as exc:  # noqa: BLE001
            _sa_off("SA_ZH", exc)
    cls = 0 if B <= 4 else 1 if B <= 24 else 2
    if sa_d1cl_ok(cfg, data):
        try:
            return sa_d1cl(data, cfg, cls)
        except Exception as exc:  # noqa: BLE001
            _sa_off("SA_D1CL", exc)
    if va_use(cfg, data) and "mod" in _VA:
        try:
            return va_launch({"config": cfg, "qkv": data["qkv"], "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"], "k_cache": data["k_cache"], "v_cache": data["v_cache"],
                              "page_table": data["page_table"], "k_scale": data["k_scale"], "v_scale": data["v_scale"]}, _mod=_VA.get(SA_VA_MOD_BY_CLASS.get(va_class(cfg), SA_VA_MOD)) or _VA["mod"], pdl=False)
        except Exception as exc:  # noqa: BLE001
            print("OKC va route failed, using ours:", repr(exc)[:300], flush=True)
    return att_kernel_fn(data)

VA_CLASSES = set(['full1b1', 'full1', 'full8b1', 'full8', 'slide1'])

va_TUNED[(16,1,True,1)] = dict(n_splits=12,nc=1)

# draw sb1d e
