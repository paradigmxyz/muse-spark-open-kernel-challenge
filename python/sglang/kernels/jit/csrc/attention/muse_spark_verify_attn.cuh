// SPDX-License-Identifier: Apache-2.0
// Muse Spark full-attention target verify, SM90 (after gauravjain14/muse-okc-submissions, Apache-2.0). e4m3 Q, paged
// e4m3 K/V (page size 1, d64), 8 q heads per KV head, L <= 8 causal tokens per request. A CTA (one warpgroup) owns
// the 64 (token, head) rows of a KV head over a range of 64-key tiles: FP8 wgmma QK^T, FP32 online softmax, P in f16
// (finer than FA3's e4m3 P), f16 mma PV on exactly converted V; four CTAs per SM hide each other's latency. Splits
// merge in a cluster through DSMEM, then the last CTA per row slice merges the clusters; o-norm + sigmoid gate fused.
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "cute/arch/mma_sm90.hpp"
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <utility>

namespace sglang {
namespace {
namespace msv {

namespace cg = cooperative_groups;
constexpr int kStages = 4, kVf = 4096 + 2 * kStages * 4096, kSmem = kVf + 64 * 144 + 16, kOs = 68;

struct Params {
  const uint8_t *q, *k, *v;
  const __nv_bfloat16* g;
  __nv_bfloat16* o;
  const int *pt, *seqlen;
  float* ws;
  int* cnt;
  int64_t q_tok, k_slot, v_slot, g_tok, o_tok, pt_row;
  int L, hkv;
  float sl2, eps;
};

__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// K-major operand, 64-byte rows, 64B swizzle
__device__ __forceinline__ uint64_t desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | (32ull << 32) | (2ull << 62);
}
template <size_t... I>
__device__ __forceinline__ void qk(float (&s)[32], uint64_t da, uint64_t db, bool acc, std::index_sequence<I...>) {
  cute::SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>::fma(
      da, db, s[I]..., acc ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero);
}
__device__ __forceinline__ uint32_t h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void __launch_bounds__(128) attn(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) uint8_t base[];  // no static shared memory: 1024-aligned
  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(base));
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, tig = lane & 3;
  const int h = blockIdx.y, b = blockIdx.z, L = p.L, nsplit = gridDim.x, seq = p.seqlen[b];
  const int tpc = ((seq + 63) / 64 + nsplit - 1) / nsplit, t0 = blockIdx.x * tpc;
  const int n = max(0, min((seq + 63) / 64, t0 + tpc) - t0), *pt = p.pt + b * p.pt_row;

  for (int i = tid; i < 256; i += 128) {  // Q rows r = token * 8 + head
    const int r = i >> 2, c = i & 3, t = r >> 3;
    cp16(sb + r * 64 + ((c ^ ((r >> 1) & 3)) << 4),
         p.q + (b * L + min(t, L - 1)) * p.q_tok + (h * 8 + (r & 7)) * 64 + c * 16, t < L);
  }
  const int key = tid >> 1, c0 = (tid & 1) * 2;
  auto slot_of = [&](int i) {
    const int pos = (t0 + i) * 64 + key;
    return i < n && pos < seq ? pt[pos] : -1;
  };
  auto issue = [&](int i, int slot) {
    const uint32_t st = sb + 4096 + (i % kStages) * 4096 + key * 64;
    const uint8_t *kr = p.k + max(slot, 0) * p.k_slot + h * 64, *vr = p.v + max(slot, 0) * p.v_slot + h * 64;
    for (int c = c0; c < c0 + 2; ++c) {
      cp16(st + ((c ^ ((key >> 1) & 3)) << 4), kr + c * 16, slot >= 0);
      cp16(st + kStages * 4096 + c * 16, vr + c * 16, slot >= 0);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  for (int i = 0; i < kStages - 1; ++i) issue(i, slot_of(i));
  int ns = slot_of(kStages - 1), ns2 = slot_of(kStages);  // page table two tiles ahead

  // rows of this thread: r0 = 16w + gid (token 2w), r0 + 8 (token 2w + 1) see keys <= p0, p1
  const int p0 = 2 * w < L ? seq - L + 2 * w : -1, p1 = 2 * w + 1 < L ? p0 + 1 : -1;
  float s[32], o[32] = {}, m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  for (int i = 0; i < n; ++i) {
    asm volatile("cp.async.wait_group %0;\nfence.proxy.async.shared::cta;\n" ::"n"(kStages - 2) : "memory");
    __syncthreads();
    issue(i + kStages - 1, ns);
    ns = ns2, ns2 = slot_of(i + kStages + 1);
    const uint32_t st = (i % kStages) * 4096;
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    qk(s, desc(sb), desc(sb + 4096 + st), false, std::make_index_sequence<32>{});
    qk(s, desc(sb) + 2, desc(sb + 4096 + st) + 2, true, std::make_index_sequence<32>{});
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    for (int j = tid; j < 256; j += 128) {
      const int r = j >> 2, c = j & 3;
      const uint4 raw = *reinterpret_cast<const uint4*>(base + 4096 + kStages * 4096 + st + r * 64 + c * 16);
      uint32_t hv[8];
      for (int e = 0; e < 8; ++e) {
        __half2_raw x = __nv_cvt_fp8x2_to_halfraw2(reinterpret_cast<const uint16_t*>(&raw)[e], __NV_E4M3);
        hv[e] = x.x | ((uint32_t)x.y << 16);
      }
      uint4* dst = reinterpret_cast<uint4*>(base + kVf + r * 144 + c * 32);
      dst[0] = make_uint4(hv[0], hv[1], hv[2], hv[3]), dst[1] = make_uint4(hv[4], hv[5], hv[6], hv[7]);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    for (int j = 0; j < 32; ++j) asm volatile("" : "+f"(s[j])::"memory");
    const int kb = (t0 + i) * 64;
    if (kb + 63 > p0)
      for (int j = 0; j < 32; ++j)
        if (kb + (j >> 2) * 8 + tig * 2 + (j & 1) > ((j & 2) ? p1 : p0)) s[j] = -INFINITY;
    float x0 = m0, x1 = m1;
    for (int j = 0; j < 32; j += 4) x0 = fmaxf(x0, fmaxf(s[j], s[j + 1])), x1 = fmaxf(x1, fmaxf(s[j + 2], s[j + 3]));
    for (int d = 1; d < 4; d <<= 1) x0 = fmaxf(x0, __shfl_xor_sync(~0u, x0, d)), x1 = fmaxf(x1, __shfl_xor_sync(~0u, x1, d));
    const float b0 = x0 == -INFINITY ? 0.f : x0 * p.sl2, b1 = x1 == -INFINITY ? 0.f : x1 * p.sl2;
    if (x0 != m0 || x1 != m1) {
      const float r0 = ex2(m0 * p.sl2 - b0), r1 = ex2(m1 * p.sl2 - b1);
      l0 *= r0, l1 *= r1;
      for (int j = 0; j < 32; j += 4) o[j] *= r0, o[j + 1] *= r0, o[j + 2] *= r1, o[j + 3] *= r1;
    }
    m0 = x0, m1 = x1;
    for (int j = 0; j < 32; j += 4) {
      s[j] = ex2(fmaf(s[j], p.sl2, -b0)), s[j + 1] = ex2(fmaf(s[j + 1], p.sl2, -b0));
      s[j + 2] = ex2(fmaf(s[j + 2], p.sl2, -b1)), s[j + 3] = ex2(fmaf(s[j + 3], p.sl2, -b1));
      l0 += s[j] + s[j + 1], l1 += s[j + 2] + s[j + 3];
    }
    __syncthreads();
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a0 = h2(s[8 * kk], s[8 * kk + 1]), a1 = h2(s[8 * kk + 2], s[8 * kk + 3]);
      const uint32_t a2 = h2(s[8 * kk + 4], s[8 * kk + 5]), a3 = h2(s[8 * kk + 6], s[8 * kk + 7]);
      for (int dp = 0; dp < 8; dp += 2) {
        uint32_t v[4];
        const uint32_t addr = sb + kVf + (16 * kk + (lane & 15)) * 144 + (dp + (lane >> 4)) * 16;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                     : "r"(addr));
        for (int e = 0; e < 2; ++e) {
          float* d = o + 4 * (dp + e);
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(v[2 * e]), "r"(v[2 * e + 1]));
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  for (int d = 1; d < 4; d <<= 1) l0 += __shfl_xor_sync(~0u, l0, d), l1 += __shfl_xor_sync(~0u, l1, d);
  __syncthreads();

  // this split's partial O[64][kOs], (max in log2 units, sum) in columns 64, 65
  float* so = reinterpret_cast<float*>(base + 4096);
  const int r0 = 16 * w + gid;
  for (int j = 0; j < 32; j += 4) {
    const int col = (j >> 2) * 8 + tig * 2;
    *reinterpret_cast<float2*>(so + r0 * kOs + col) = make_float2(o[j], o[j + 1]);
    *reinterpret_cast<float2*>(so + (r0 + 8) * kOs + col) = make_float2(o[j + 2], o[j + 3]);
  }
  if (tig == 0) so[r0 * kOs + 64] = m0 * p.sl2, so[r0 * kOs + 65] = l0, so[r0 * kOs + 608] = m1 * p.sl2, so[r0 * kOs + 609] = l1;
  cg::cluster_group cl = cg::this_cluster();
  cl.sync();
  const int cs = cl.num_blocks(), rank = cl.block_rank(), rp = 64 / cs, nc = nsplit / cs, d4 = (tid & 15) * 4;
  float acc[8][6];  // per row chunk: O[4], max, sum
  auto merge = [&](int c, int parts, bool gl, auto&& src) {  // gl: partials of other CTAs in global memory
    auto ld = [&](const float* a) { return gl ? __ldcg(a) : *a; };
    float mx = -INFINITY, l = 0.f, a[4] = {};
    for (int q = 0; q < parts; ++q) mx = fmaxf(mx, ld(src(q) + 64));
    for (int q = 0; q < parts; ++q) {
      const float* r = src(q);
      const float wq = ex2(ld(r + 64) - (mx == -INFINITY ? 0.f : mx));
      for (int e = 0; e < 4; ++e) a[e] += wq * ld(r + d4 + e);
      l += wq * ld(r + 65);
    }
    acc[c][0] = a[0], acc[c][1] = a[1], acc[c][2] = a[2], acc[c][3] = a[3], acc[c][4] = mx, acc[c][5] = l;
  };
  for (int c = 0; c < rp / 8; ++c) {
    const int row = rank * rp + c * 8 + (tid >> 4);
    merge(c, cs, false, [&](int q) { return cl.map_shared_rank(so, q) + row * kOs; });
  }
  cl.sync();
  if (nc > 1) {  // publish the cluster's rows; the last cluster per row slice merges all of them
    float* ws = p.ws + (int64_t)(b * p.hkv + h) * nc * 64 * kOs;
    for (int c = 0; c < rp / 8; ++c) {
      float* dst = ws + ((blockIdx.x / cs) * 64 + rank * rp + c * 8 + (tid >> 4)) * kOs;
      *reinterpret_cast<float4*>(dst + d4) = make_float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
      if (d4 == 0) dst[64] = acc[c][4], dst[65] = acc[c][5];
    }
    __threadfence();
    __syncthreads();
    int& last = *reinterpret_cast<int*>(base + kVf + 64 * 144);
    if (tid == 0) {
      int* ctr = p.cnt + (b * p.hkv + h) * 8 + rank;
      last = atomicAdd(ctr, 1) == nc - 1;
      if (last) atomicExch(ctr, 0);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = 0; c < rp / 8; ++c) {
      const float* src = ws + (rank * rp + c * 8 + (tid >> 4)) * kOs;
      merge(c, nc, true, [&](int q) { return src + q * 64 * kOs; });
    }
  }

  // output rounded to bf16 as FA3 writes it, then per-head RMS norm and sigmoid gate
  for (int c = 0; c < rp / 8; ++c) {
    const int row = rank * rp + c * 8 + (tid >> 4), t = row >> 3;
    const float inv = acc[c][5] > 0.f ? 1.f / acc[c][5] : 0.f;
    float x[4], ss = 0.f;
    for (int e = 0; e < 4; ++e) x[e] = __bfloat162float(__float2bfloat16_rn(acc[c][e] * inv)), ss += x[e] * x[e];
    for (int d = 1; d < 16; d <<= 1) ss += __shfl_xor_sync(~0u, ss, d);
    if (t >= L) continue;
    const float rstd = 1.f / sqrtf(ss / 64.f + p.eps);
    const int64_t col = (h * 8 + (row & 7)) * 64 + d4;
    const __nv_bfloat16* gv = p.g + (b * L + t) * p.g_tok + col;
    for (int e = 0; e < 4; ++e)
      p.o[(b * L + t) * p.o_tok + col + e] = __float2bfloat16_rn(x[e] * rstd * (1.f / (1.f + expf(-__bfloat162float(gv[e])))));
  }
}

}  // namespace msv

// q [B*L, Hq*64] e4m3; k/v [slots, (1,) Hkv, 64] e4m3; gate/out [B*L, Hq*64] bf16 row-strided; page_table [B, *],
// seqlen [B] (incl. new tokens) int32; splits a multiple of cluster (1, 2, 4 or 8)
void muse_spark_verify_attn(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView pt,
    tvm::ffi::TensorView seqlen,
    tvm::ffi::TensorView ws,
    tvm::ffi::TensorView cnt,
    int64_t L,
    int64_t splits,
    int64_t cluster,
    double scale,
    double eps) {
  using namespace host;
  msv::Params p{
      (const uint8_t*)q.data_ptr(), (const uint8_t*)k.data_ptr(), (const uint8_t*)v.data_ptr(),
      (const __nv_bfloat16*)gate.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (const int*)pt.data_ptr(),
      (const int*)seqlen.data_ptr(), (float*)ws.data_ptr(), (int*)cnt.data_ptr(), q.stride(0), k.stride(0),
      v.stride(0), gate.stride(0), out.stride(0), pt.stride(0), (int)L, (int)(q.size(1) / 512),
      (float)(scale * 1.4426950408889634), (float)eps};
  static const bool attr = [] {
    CHECK_CUDA(cudaFuncSetAttribute(msv::attn, cudaFuncAttributeMaxDynamicSharedMemorySize, msv::kSmem));
    return true;
  }();
  (void)attr;
  const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(p.hkv), static_cast<unsigned>(seqlen.size(0)));
  LaunchKernel(grid, 128, q.device(), msv::kSmem)
      .enable_cluster(dim3(static_cast<unsigned>(cluster), 1, 1))(msv::attn, p);
}

}  // namespace
}  // namespace sglang
