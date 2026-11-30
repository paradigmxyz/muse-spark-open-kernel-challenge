// Tree-masked DFLASH verify (Muse Spark per rank: 16 q / 2 kv heads, dim 64, FP8 e4m3 KV, page 1): each row attends
// its <= 8 table keys in FP32 with FA3's FP8 P convention and merges with the prefix call's FP32 split partials
// (FA3's, or prefix_kernel's below); one bf16 rounding.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "prefill_attention.cuh"

namespace sglang {
namespace muse_spark_verify_tree {

inline constexpr int ROWS = 8;         // verify rows per request
inline constexpr int SLOTS = 8;        // correction keys per row
inline constexpr int MAX_SPLITS = 256;  // FA3's split bound
inline constexpr int WARPS = 4;        // (row, head) pairs per CTA

struct Params {
  const uint8_t* q;   // [T, 16, 64] e4m3 (row stride q_stride bytes)
  const uint8_t* kc;  // [slots, 2 * 64] e4m3 rows, kv_stride bytes apart
  const uint8_t* vc;
  const int* table;   // [T, 8]
  const float* o_part;    // prefix call [S, 16, T, 64] FP32 normalized split outputs (FA3's or prefix_kernel's)
  const float* lse_part;  // prefix call [S, 16, T] natural-log split LSE
  const int* sched;       // split counts by virtual batch (FA3 metadata, or prefix_kernel's per-request counts); batch order at order_off
  __nv_bfloat16* out;     // [T, 16, 64]
  int64_t q_stride, kv_stride, o_split, o_head, o_row, l_split, l_head, out_stride;
  int order_off;  // < 0: virtual batch = request
  int num_splits;
  float c;        // softmax scale * k scale * log2(e)
  float v_scale;
};

SGL_DEVICE float2 e4m3x2(uint16_t bits) {
  __nv_fp8x2_e4m3 v;
  v.__x = static_cast<__nv_fp8x2_storage_t>(bits);
  return static_cast<float2>(v);
}

SGL_DEVICE float round_e4m3(float x) {
  uint16_t h;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(0.f), "f"(x));
  __nv_fp8_e4m3 v;
  v.__x = static_cast<__nv_fp8_storage_t>(h & 0xff);
  return static_cast<float>(v);
}

template <bool kUsePDL>
__global__ __launch_bounds__(32 * WARPS) void correct_kernel(const Params __grid_constant__ a) {
  __shared__ float s_scale[WARPS][MAX_SPLITS];
  __shared__ float s_ot[WARPS][64];
  const int vb = blockIdx.x, r = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.z * WARPS + warp, g = h >> 3;
  const int b = a.order_off >= 0 ? a.sched[a.order_off + vb] : vb;
  const int t = b * ROWS + r;

  const int j = lane >> 2, quarter = lane & 3;
  device::PDLTriggerSecondary<kUsePDL>();  // a dependent grid still waits for this grid to complete
  const int slot = a.table[t * SLOTS + j];
  const uint8_t* qp = a.q + t * a.q_stride + h * 64;
  uint16_t vbits[SLOTS];  // V of every key at dims 2 * lane, issued with the K loads
#pragma unroll
  for (int k = 0; k < SLOTS; ++k) {
    const int sk = __shfl_sync(0xffffffffu, slot, 4 * k);
    vbits[k] = sk >= 0 ? *reinterpret_cast<const uint16_t*>(a.vc + static_cast<int64_t>(sk) * a.kv_stride + g * 64 + 2 * lane)
                       : uint16_t(0);
  }
  float s = 0.f;
  if (slot >= 0) {
    const uint8_t* kp = a.kc + static_cast<int64_t>(slot) * a.kv_stride + g * 64 + quarter * 16;
    const uint4 kq = *reinterpret_cast<const uint4*>(kp);
    const uint4 qq = *reinterpret_cast<const uint4*>(qp + quarter * 16);
    const uint32_t* kw = reinterpret_cast<const uint32_t*>(&kq);
    const uint32_t* qw = reinterpret_cast<const uint32_t*>(&qq);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint16_t kb = static_cast<uint16_t>(kw[w] >> (16 * hh)), qb = static_cast<uint16_t>(qw[w] >> (16 * hh));
        const float2 kf = e4m3x2(kb);
        const float2 qf = e4m3x2(qb);
        s = fmaf(qf.x, kf.x, s);
        s = fmaf(qf.y, kf.y, s);
      }
    }
  }
  s += __shfl_xor_sync(0xffffffffu, s, 1);
  s += __shfl_xor_sync(0xffffffffu, s, 2);
  if (slot < 0) s = -INFINITY;
  float m = s;
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
  const float off = m * a.c - 8.f;
  const float pj = exp2f(fmaf(s, a.c, -off));  // 0 for an empty slot
  float l = quarter == 0 ? pj : 0.f;
#pragma unroll
  for (int x = 1; x < 32; x <<= 1) l += __shfl_xor_sync(0xffffffffu, l, x);
  const float pe = round_e4m3(pj);
  float2 ot = make_float2(0.f, 0.f);
#pragma unroll
  for (int k = 0; k < SLOTS; ++k) {
    const float pk = __shfl_sync(0xffffffffu, pe, 4 * k);  // 0 for an empty slot
    const float2 v = e4m3x2(vbits[k]);
    ot.x = fmaf(pk, v.x, ot.x);
    ot.y = fmaf(pk, v.y, ot.y);
  }
  const float inv_l = a.v_scale / l;
  s_ot[warp][2 * lane] = ot.x * inv_l;
  s_ot[warp][2 * lane + 1] = ot.y * inv_l;
  const float lse_t = (m * a.c - 8.f + __log2f(l)) * 0.69314718055994531f;

  device::PDLWaitPrimary<kUsePDL>();  // the prefix call's partials (after FA3, also its combine's write of `out`)

  const int ns = min(a.sched[vb], a.num_splits);
  constexpr int PRE = 4;
  const int sg = lane >> 3, dq = lane & 7;
  const float* op = a.o_part + h * a.o_head + t * a.o_row + dq * 8;
  float4 xp[PRE][2];
#pragma unroll
  for (int i = 0; i < PRE; ++i) {
    const int sp = sg + 4 * i;
    if (sp < ns) {
      xp[i][0] = *reinterpret_cast<const float4*>(op + sp * a.o_split);
      xp[i][1] = *reinterpret_cast<const float4*>(op + sp * a.o_split + 4);
    }
  }
  float lv[MAX_SPLITS / 32];
  float mx = lse_t;
#pragma unroll
  for (int i = 0; i < MAX_SPLITS / 32; ++i) {
    const int sp = lane + 32 * i;
    lv[i] = sp < ns ? a.lse_part[sp * a.l_split + h * a.l_head + t] : -INFINITY;
    mx = fmaxf(mx, lv[i]);
  }
#pragma unroll
  for (int x = 16; x >= 1; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < MAX_SPLITS / 32; ++i) {
    lv[i] = expf(lv[i] - mx);
    sum += lv[i];
  }
#pragma unroll
  for (int x = 16; x >= 1; x >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, x);
  const float wt = expf(lse_t - mx);
  sum += wt;
  const float inv = 1.f / sum;
#pragma unroll
  for (int i = 0; i < MAX_SPLITS / 32; ++i) {
    const int sp = lane + 32 * i;
    if (sp < ns) s_scale[warp][sp] = lv[i] * inv;
  }
  __syncwarp();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < PRE; ++i) {
    const int sp = sg + 4 * i;
    const float sc = sp < ns ? s_scale[warp][sp] : 0.f;
    if (sc > 0.f) {
      acc[0] = fmaf(sc, xp[i][0].x, acc[0]);
      acc[1] = fmaf(sc, xp[i][0].y, acc[1]);
      acc[2] = fmaf(sc, xp[i][0].z, acc[2]);
      acc[3] = fmaf(sc, xp[i][0].w, acc[3]);
      acc[4] = fmaf(sc, xp[i][1].x, acc[4]);
      acc[5] = fmaf(sc, xp[i][1].y, acc[5]);
      acc[6] = fmaf(sc, xp[i][1].z, acc[6]);
      acc[7] = fmaf(sc, xp[i][1].w, acc[7]);
    }
  }
#pragma unroll 4
  for (int sp = sg + 4 * PRE; sp < ns; sp += 4) {
    const float sc = s_scale[warp][sp];
    const float4 x0 = *reinterpret_cast<const float4*>(op + sp * a.o_split);
    const float4 x1 = *reinterpret_cast<const float4*>(op + sp * a.o_split + 4);
    if (sc > 0.f) {
      acc[0] = fmaf(sc, x0.x, acc[0]);
      acc[1] = fmaf(sc, x0.y, acc[1]);
      acc[2] = fmaf(sc, x0.z, acc[2]);
      acc[3] = fmaf(sc, x0.w, acc[3]);
      acc[4] = fmaf(sc, x1.x, acc[4]);
      acc[5] = fmaf(sc, x1.y, acc[5]);
      acc[6] = fmaf(sc, x1.z, acc[6]);
      acc[7] = fmaf(sc, x1.w, acc[7]);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 16);
  }
  if (sg == 0) {
    const float sct = wt * inv;
    alignas(16) __nv_bfloat162 o2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x = fmaf(sct, s_ot[warp][dq * 8 + 2 * i], acc[2 * i]);
      const float y = fmaf(sct, s_ot[warp][dq * 8 + 2 * i + 1], acc[2 * i + 1]);
      o2[i] = __floats2bfloat162_rn(x, y);
    }
    *reinterpret_cast<uint4*>(a.out + t * a.out_stride + h * 64 + dq * 8) = *reinterpret_cast<const uint4*>(o2);
  }
}

/**
 * Correction + split merge of one layer, written in place to `out`.
 * \param q        uint8 [T, 16, 64] (the e4m3 query of the prefix call)
 * \param kc, vc   uint8 [slots, 128] the layer's K / V rows
 * \param table    int32 [T, 8]
 * \param o_part   fp32 [S, 16, T, 64]; lse_part fp32 [S, 16, T] (the prefix call's partials: FA3's 3rd / 4th outputs with S >= 2, or prefix_kernel's)
 * \param sched    int32 split counts by virtual batch (FA3's scheduler metadata, or prefix_kernel's per-request counts)
 * \param order_off offset of the batch order vector in sched, or -1 (request order)
 * \param out      bf16 [T, 16, 64], overwritten
 */
template <bool kUsePDL>
void correct(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kc,
    tvm::ffi::TensorView vc,
    tvm::ffi::TensorView table,
    tvm::ffi::TensorView o_part,
    tvm::ffi::TensorView lse_part,
    tvm::ffi::TensorView sched,
    tvm::ffi::TensorView out,
    int64_t order_off,
    double c,
    double v_scale) {
  using namespace host;
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  SymbolicSize T{"rows"}, QS{"q_stride"}, R{"slots"}, RS{"kv_stride"}, S{"splits"}, OS0{"o_split"}, OS1{"o_head"},
      OS2{"o_row"}, LS0{"l_split"}, LS1{"l_head"}, OUTS{"out_stride"}, M{"sched"};
  TensorMatcher({T, 16, 64}).with_strides({QS, 64, 1}).with_dtype<uint8_t>().with_device(device_).verify(q);
  TensorMatcher({R, 128}).with_strides({RS, 1}).with_dtype<uint8_t>().with_device(device_).verify(kc).verify(vc);
  TensorMatcher({T, SLOTS}).with_dtype<int32_t>().with_device(device_).verify(table);
  TensorMatcher({S, 16, T, 64}).with_strides({OS0, OS1, OS2, 1}).with_dtype<fp32_t>().with_device(device_).verify(
      o_part);
  TensorMatcher({S, 16, T}).with_strides({LS0, LS1, 1}).with_dtype<fp32_t>().with_device(device_).verify(lse_part);
  TensorMatcher({M}).with_dtype<int32_t>().with_device(device_).verify(sched);
  TensorMatcher({T, 16, 64}).with_strides({OUTS, 64, 1}).with_dtype<bf16_t>().with_device(device_).verify(out);
  const int64_t rows = T.unwrap();
  RuntimeCheck(rows % ROWS == 0, "8 verify rows per request");
  RuntimeCheck(S.unwrap() >= 2 && S.unwrap() <= MAX_SPLITS, "FA3 split partials must exist (2..256 splits)");
  if (rows == 0) return;
  Params a{};
  a.q = static_cast<const uint8_t*>(q.data_ptr());
  a.kc = static_cast<const uint8_t*>(kc.data_ptr());
  a.vc = static_cast<const uint8_t*>(vc.data_ptr());
  a.table = static_cast<const int*>(table.data_ptr());
  a.o_part = static_cast<const float*>(o_part.data_ptr());
  a.lse_part = static_cast<const float*>(lse_part.data_ptr());
  a.sched = static_cast<const int*>(sched.data_ptr());
  a.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  a.q_stride = QS.unwrap();
  a.kv_stride = RS.unwrap();
  a.o_split = OS0.unwrap();
  a.o_head = OS1.unwrap();
  a.o_row = OS2.unwrap();
  a.l_split = LS0.unwrap();
  a.l_head = LS1.unwrap();
  a.out_stride = OUTS.unwrap();
  a.order_off = static_cast<int>(order_off);
  a.num_splits = static_cast<int>(S.unwrap());
  a.c = static_cast<float>(c);
  a.v_scale = static_cast<float>(v_scale);
  const dim3 grid(static_cast<unsigned>(rows / ROWS), ROWS, 16 / WARPS);
  LaunchKernel(grid, 32 * WARPS, device_.unwrap()).enable_pdl(kUsePDL)(correct_kernel<kUsePDL>, a);
}

// Prefix call of a verify layer (full, or window w > 0: row r sees keys [p - 8 + r - w, p)): the prefill kernel's FP8 tile
// pipeline (FA3 numerics), one CTA per (request, split)
// over both kv heads (128-byte cache rows), a producer warpgroup gathering the paged cache; FA3-layout partials.
namespace pa = muse_spark_prefill_attn;
inline constexpr int RS = 6, PD = 3;  // ring stages per kv head; tiles loading ahead of the one being finished
inline constexpr int PRING = RS * pa::STAGE, kPSmem = 2048 + 8192 + 2 * PRING;

struct PParams {
  pa::Params p;  // po / pml: O [S, 16, T, 64] / LSE [S, 16, T]; seqlens: p
  int* sched;
  int64_t q_stride;
};

SGL_DEVICE void cp16(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}

template <bool kWin>  // a window's per-row key floor is a runtime value: its own build keeps the full one's registers
__global__ void __launch_bounds__(384, 1) prefix_kernel(const PParams __grid_constant__ a) {
  using namespace pa;
  const pa::Params& p = a.p;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  const uint32_t bars = smem_u32(base);
  uint8_t* qs = base + 1024;
  uint8_t* ring = qs + 8192;
  const int b = blockIdx.x, sp = blockIdx.y, S = gridDim.y, tid = threadIdx.x;
  const int nk = p.seqlens[b], nt = (nk + NK - 1) / NK;
  const int t0 = kWin ? max(0, nk - ROWS - p.window) / NK : 0, ns = min(nt - t0, S);  // splits with keys, first
  if (sp == 0 && tid == 0) a.sched[b] = ns;
  if (sp >= ns) return;
  const int t_begin = t0 + (nt - t0) * sp / ns, t_end = t0 + (nt - t0) * (sp + 1) / ns - 1;
  if (tid == 0) {
    for (int s = 0; s < RS; ++s) {
      mbar_init(bars + 8 * s, 128);
      mbar_init(bars + 8 * RS + 8 * s, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid < 128) {  // producer: 16-byte chunk c of rows tid / 8 + 16 k; K straight to its slot, V rows into the V^T slot
    const int n = t_end - t_begin + 1, c = tid & 7, hh = c >> 2, cc = c & 3;
    const int* pt = p.page_table + (int64_t)b * p.max_pages;
    auto load_slots = [&](int i, int (&e)[8]) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int pos = key_tile(t_begin, t_end, t_begin + i) * NK + (tid >> 3) + 16 * k;
        e[k] = i < n && pos < nk ? pt[pos] : -1;
      }
    };
    int e0[8], e1[8];
    load_slots(0, e0);
    load_slots(1, e1);
    auto step = [&](const int i, int (&e)[8]) {
      const int j = i - PD;  // finish tile j before issuing tile i: the consumers' release of i - RS is a step older
      if (j >= 0 && j < n) {
        if (i < n) asm volatile("cp.async.wait_group %0;" ::"n"(PD - 1) : "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
      bar_sync(2, 128);
      const int s = j % RS;
      const int d0 = 4 * (tid & 15), c2 = (tid >> 4) & 7;
      uint4 w[2][4];  // V^T in place: every block is read before any is written
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2)
        vt_block(ring + h2 * PRING + s * STAGE + TILE_K + ((c2 >> 1) * 32 + (c2 & 1) * 16) * 64 + d0, 64, w[h2]);
      bar_sync(2, 128);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2)
#pragma unroll
        for (int dd = 0; dd < 4; ++dd)
          *reinterpret_cast<uint4*>(ring + h2 * PRING + s * STAGE + TILE_K + (d0 + dd) * 128 + ((c2 ^ ((d0 + dd) & 7)) << 4)) = w[h2][dd];
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(bars + 8 * s);
      }
      if (i < n) {
        const int s = i % RS;
        mbar_wait(bars + 8 * RS + 8 * s, ((i / RS) & 1) ^ 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int r = (tid >> 3) + 16 * k, nb = e[k] >= 0 ? 16 : 0;
          const int64_t row = (int64_t)max(e[k], 0) * p.kv_stride + c * 16;
          uint8_t* st = ring + hh * PRING + s * STAGE;
          cp16(smem_u32(st + r * 64 + ((cc ^ ((r >> 1) & 3)) << 4)), p.kc + row, nb);
          cp16(smem_u32(st + TILE_K + r * 64 + cc * 16), p.vc + row, nb);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        load_slots(i + 2, e);
      }
    };
    for (int i = 0; i < n + PD; i += 2) {
      step(i, e0);
      step(i + 1, e1);
    }
    return;
  }
  const int ctid = tid - 128, wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2, t4 = lane & 3;
  for (int i = ctid & 127; i < 256; i += 128) {
    const int r = i >> 2, c = i & 3;
    *reinterpret_cast<uint4*>(qs + wg * 4096 + r * 64 + ((c ^ ((r >> 1) & 3)) << 4)) =
        *reinterpret_cast<const uint4*>(p.q + (ROWS * b + (r >> 3)) * a.q_stride + (8 * wg + (r & 7)) * 64 + c * 16);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_sync(1, 256);
  State st;
#pragma unroll
  for (int i = 0; i < 32; ++i) st.o[i] = 0.f;
  st.mA = st.mB = -1e30f;
  st.lA = st.lB = 0.f;
  const int kmin = kWin ? nk - ROWS + 2 * w - p.window : -1;
  const Ctx cx{p, qs, ring + wg * PRING, bars, wg, lane, t4, nk - 1, nk - 1, kmin, kmin + kWin, nk, 1, 0, 0, t_begin, t_end, 2, RS};
  float s[64];
  if (wg) bar_arrive(4, 256);  // warpgroup 0 takes the first softmax turn
  uint32_t p0[4][4], p1[4][4];
  {
    mbar_wait(bars, 0);
    issue_qk(cx, s, cx.ring);
    wg_wait<0>();
    float scA, scB;
    softmax_tile<48>(cx, st, s, t_end, p0, scA, scB);
  }
  int t = t_begin + 1;
  for (; t + 1 <= t_end; t += 2) {
    pipe_step<48>(cx, st, s, t, p0, p1);
    pipe_step<48>(cx, st, s, t + 1, p1, p0);
  }
  if (t <= t_end) {
    pipe_step<48>(cx, st, s, t, p0, p1);
    pipe_last(cx, st, t_end, p1);
  } else {
    pipe_last(cx, st, t_end, p0);
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float l = half ? st.lB : st.lA;
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const size_t r = ((size_t)sp * 16 + 8 * wg + g) * p.total + ROWS * b + 2 * w + half;
    const float inv = l > 0.f ? p.v_scale / l : 0.f;  // a window row with no key in this split: O 0, LSE -inf
#pragma unroll
    for (int jj = 0; jj < 8; ++jj)
      *reinterpret_cast<float2*>(p.po + r * 64 + 8 * jj + 2 * t4) =
          make_float2(st.o[4 * jj + 2 * half] * inv, st.o[4 * jj + 2 * half + 1] * inv);
    if (t4 == 0) p.pml[r] = ((half ? st.mB : st.mA) * p.c - POFF + __log2f(l)) * 0.69314718055994531f;
  }
}

/**
 * Prefix attention of verify rows (non-causal over each request's p old keys; window w > 0: row r sees [p - 8 + r - w, p))
 * as FA3-layout split partials.
 * \param q        uint8 [8B, 16, 64] e4m3; kc, vc uint8 [rows, 128]; page_table int32 [B, P]; prefix_lens int32 [B]
 * \param o_part   fp32 [S, 16, 8B, 64] normalized; lse_part fp32 [S, 16, 8B]; sched int32 [>= B] <- S per request
 */
void prefix(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kc,
    tvm::ffi::TensorView vc,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView prefix_lens,
    tvm::ffi::TensorView o_part,
    tvm::ffi::TensorView lse_part,
    tvm::ffi::TensorView sched,
    int64_t page,
    int64_t window,
    double c,
    double v_scale) {
  using namespace host;
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  SymbolicSize T{"rows"}, QS{"q_stride"}, R{"slots"}, KS{"kv_stride"}, B{"batch"}, P{"pages"}, PS{"pt_stride"}, S{"splits"};
  TensorMatcher({T, 16, 64}).with_strides({QS, 64, 1}).with_dtype<uint8_t>().with_device(device_).verify(q);
  TensorMatcher({R, 128}).with_strides({KS, 1}).with_dtype<uint8_t>().with_device(device_).verify(kc).verify(vc);
  TensorMatcher({B, P}).with_strides({PS, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(prefix_lens).verify(sched);
  TensorMatcher({S, 16, T, 64}).with_dtype<fp32_t>().with_device(device_).verify(o_part);
  TensorMatcher({S, 16, T}).with_dtype<fp32_t>().with_device(device_).verify(lse_part);
  RuntimeCheck(T.unwrap() == ROWS * B.unwrap() && S.unwrap() >= 2 && S.unwrap() <= MAX_SPLITS && page == 1, "prefix");
  if (B.unwrap() == 0) return;
  PParams a{};
  a.p = {static_cast<const uint8_t*>(q.data_ptr()), static_cast<const uint8_t*>(kc.data_ptr()),
         static_cast<const uint8_t*>(vc.data_ptr()), static_cast<const int*>(page_table.data_ptr())};
  a.p.seqlens = static_cast<const int*>(prefix_lens.data_ptr());
  a.p.kv_stride = KS.unwrap();
  a.p.max_pages = static_cast<int>(PS.unwrap());
  a.p.window = static_cast<int>(window);
  a.p.c = static_cast<float>(c);
  a.p.v_scale = static_cast<float>(v_scale);
  a.p.total = static_cast<int>(T.unwrap());
  a.p.po = static_cast<float*>(o_part.data_ptr());
  a.p.pml = static_cast<float*>(lse_part.data_ptr());
  a.sched = static_cast<int*>(sched.data_ptr());
  a.q_stride = QS.unwrap();
  static const bool smem_ready = [] {
    RuntimeDeviceCheck(cudaFuncSetAttribute(prefix_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPSmem));
    RuntimeDeviceCheck(cudaFuncSetAttribute(prefix_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPSmem));
    return true;
  }();
  (void)smem_ready;
  LaunchKernel(dim3(static_cast<unsigned>(B.unwrap()), static_cast<unsigned>(S.unwrap())), 384, device_.unwrap(), kPSmem)
      (window ? prefix_kernel<true> : prefix_kernel<false>, a);  // no PDL: early-resident CTAs (one per SM) would starve a predecessor's tail
}

}  // namespace muse_spark_verify_tree
}  // namespace sglang
