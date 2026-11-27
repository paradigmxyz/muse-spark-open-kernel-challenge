# okc: problem=muse_bf16_proj
"""Dense projections for Muse Spark Open, sliced from our decode-layer file (tools/make_proj_standalone.py): register-direct kernels (<= 8 tokens),
vendored sk2 / bfp TMA kernels with 12-bit lossless weights (16 / 32 tokens; vjeux/okc-2026 Apache-2.0, NathenFernandes/muse-bf16-proj MIT), pinned cuBLASLt algorithms (128 / 256 tokens)."""
from typing import TypedDict
import os
from pathlib import Path
import torch
import torch.nn.functional as F
import os
import torch
import os
from pathlib import Path
import torch
proj_CUDA_SRC = r'''// Skinny GEMM out[m, n] = x[m, :] . W[n, :] for m <= 32 tokens (BF16 weights; the router passes its FP32 weights as
//
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <torch/extension.h>

namespace cg = cooperative_groups;

#ifndef NSTAGE_CFG
#define NSTAGE_CFG 8
#endif

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16p(uint32_t dst, const void* src, bool pred) {
  int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void lds_v4(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t lds_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
template <uint32_t SEL>
__device__ __forceinline__ uint32_t prmt(uint32_t lo, uint32_t hi) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(lo), "r"(hi), "n"(SEL));
  return d;
}

constexpr int TILE = 2048;
constexpr int proj_TILE_C = 1680;

#ifndef SK_ONLY
template <int NT, bool TWO, int NSTAGE>
__global__ void __launch_bounds__(128)
gemv_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ w2,
            void* __restrict__ out, int M, int N, int K, int out_f32) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nb = blockIdx.x;
  const int kb_total = K >> 6, kb_per = kb_total >> 2;
  const size_t tile0 = ((size_t)nb * kb_total + (size_t)warp * kb_per) * TILE;
  const uint8_t* wp = w + tile0;
  const uint8_t* wp2 = TWO ? w2 + tile0 : nullptr;
  const int kbase = warp * kb_per * 64;
  constexpr int WB = TWO ? 2 * TILE : TILE;
  constexpr int SLOT = WB + NT * 1024;
  const uint32_t ring = smem_u32(smem) + warp * NSTAGE * SLOT;

  auto issue = [&](int it) {
    if (it < kb_per) {
      const uint32_t dst = ring + (it % NSTAGE) * SLOT;
#pragma unroll
      for (int j = 0; j < 4; ++j) cp_async16(dst + (j * 32 + lane) * 16, wp + (size_t)it * TILE + (j * 32 + lane) * 16);
      if (TWO) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          cp_async16(dst + TILE + (j * 32 + lane) * 16, wp2 + (size_t)it * TILE + (j * 32 + lane) * 16);
      }
#pragma unroll
      for (int j = 0; j < 2 * NT; ++j) {
        const int q = j * 32 + lane, row = q >> 3, c = q & 7;
        cp_async16p(dst + WB + row * 128 + ((c ^ (row & 7)) << 4),
                    x + (size_t)(row < M ? row : 0) * K + kbase + it * 64 + c * 8, row < M);
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int s = 0; s < NSTAGE - 1; ++s) issue(s);

  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

  const int arow = (lane & 7) + 8 * ((lane >> 3) & 1);
  for (int it = 0; it < kb_per; ++it) {
    cp_wait<NSTAGE - 2>();
    __syncwarp();
    issue(it + NSTAGE - 1);
    const uint32_t slot = ring + (it % NSTAGE) * SLOT;
    uint32_t xb[NT][4][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int ksp = 0; ksp < 2; ++ksp) {
        const int row = nt * 8 + (lane & 7);
        const int csel = 2 * (2 * ksp + (lane >> 4)) + ((lane >> 3) & 1);
        uint32_t r[4];
        ldsm_x4(r, slot + WB + row * 128 + ((csel ^ (row & 7)) << 4));
        xb[nt][2 * ksp][0] = r[0];
        xb[nt][2 * ksp][1] = r[1];
        xb[nt][2 * ksp + 1][0] = r[2];
        xb[nt][2 * ksp + 1][1] = r[3];
      }
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      const int chunk = 2 * ks + (lane >> 4);
      ldsm_x4(a, slot + arow * 128 + ((chunk ^ (arow & 7)) << 4));
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a, xb[nt][ks][0], xb[nt][ks][1]);
      if (TWO) {
        uint32_t a2[4];
        ldsm_x4(a2, slot + TILE + arow * 128 + ((chunk ^ (arow & 7)) << 4));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a2, xb[nt][ks][0], xb[nt][ks][1]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  float* red = reinterpret_cast<float*>(smem);
  constexpr int NTOK = 8 * NT;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    red[(warp * 16 + g) * NTOK + nt * 8 + 2 * t] = acc[nt][0];
    red[(warp * 16 + g) * NTOK + nt * 8 + 2 * t + 1] = acc[nt][1];
    red[(warp * 16 + g + 8) * NTOK + nt * 8 + 2 * t] = acc[nt][2];
    red[(warp * 16 + g + 8) * NTOK + nt * 8 + 2 * t + 1] = acc[nt][3];
  }
  __syncthreads();
  for (int e = tid; e < 16 * NTOK; e += 128) {
    const int tok = e / 16, row = e % 16;
    if (tok < M) {
      float v = 0.f;
#pragma unroll
      for (int wv = 0; wv < 4; ++wv) v += red[(wv * 16 + row) * NTOK + tok];
      const size_t o = (size_t)tok * N + nb * 16 + row;
      if (out_f32) reinterpret_cast<float*>(out)[o] = v;
      else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16(v);
    }
  }
}

template <int NT, bool TWO>
void launch(const at::Tensor& x, const at::Tensor& w, const at::Tensor& w2, at::Tensor& out, int64_t M, int64_t N,
            int64_t K) {
  constexpr int NSTAGE = (TWO && NT == 4) ? 6 : NSTAGE_CFG;
  constexpr int SLOT = (TWO ? 2 * TILE : TILE) + NT * 1024;
  const int pipe = 4 * NSTAGE * SLOT;
  const int red = 4 * 16 * 8 * NT * 4;
  const int smem = pipe > red ? pipe : red;
  auto kfn = gemv_kernel<NT, TWO, NSTAGE>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  kfn<<<N / 16, 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const uint8_t*>(w.data_ptr()),
      TWO ? reinterpret_cast<const uint8_t*>(w2.data_ptr()) : nullptr, out.data_ptr(), (int)M, (int)N, (int)K,
      out.scalar_type() == at::kFloat ? 1 : 0);
}


#endif

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst), "l"(src),
               "r"(bytes), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(dst),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
               "l"(map), "r"(c0), "r"(c1), "r"(bar)
               : "memory");
}

#ifdef PROJ_WTMA
#define SK_WTMA true
#else
#define SK_WTMA false
#endif
static const long long* g_pf_segs = nullptr;
static int g_pf_n = 0;
static int g_sk_min_smem = 0;
static int g_carveout = -1;
#ifdef SK_NOX
#define SK_NOX_FLAG 1
#else
#define SK_NOX_FLAG 0
#endif
#ifdef SK_TRACE
#define SK_NSLOT 6
__device__ unsigned long long g_trace[SK_NSLOT][1024][5];
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}
__device__ __forceinline__ int trace_slot(int N, int K) { return N == 4096 ? 0 : N == 256 ? 1 : N == 8192 ? (K == 1024 ? 2 : 3) : N == 2304 ? 4 : 5; }
#define TRACE_ON (true)
#define TRACE(i) if (TRACE_ON && (threadIdx.x == 0 || (threadIdx.x == 32 && (i) == 1) || (threadIdx.x == 32 && (i) == 2))) g_trace[trace_slot(N, K)][blockIdx.y * gridDim.x + blockIdx.x][i] = gtimer();
#else
#define TRACE(i)
#endif

__device__ __forceinline__ void comp_decode(uint32_t tp, int lane, uint32_t (&a)[4][4]) {
  uint32_t lo[8], pn[4];
  lds_v4(tp + lane * 16, lo[0], lo[1], lo[2], lo[3]);
  lds_v4(tp + 512 + lane * 16, lo[4], lo[5], lo[6], lo[7]);
  lds_v4(tp + 1024 + lane * 16, pn[0], pn[1], pn[2], pn[3]);
  const uint32_t sw = lds_u32(tp + 1536 + lane * 4);
  const uint32_t hd = lds_u32(tp + 1664);
  if (!(hd & 0x100u)) {
    const uint32_t base4 = (hd & 0xFFu) * 0x01010101u;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t h0 = ((pn[ks] & 0x0F0F0F0Fu) | ((sw << (2 * ks)) & 0x80808080u)) + base4;
      const uint32_t h1 = (((pn[ks] >> 4) & 0x0F0F0F0Fu) | ((sw << (2 * ks + 1)) & 0x80808080u)) + base4;
      a[ks][0] = prmt<0x5140>(lo[2 * ks], h0);
      a[ks][1] = prmt<0x7362>(lo[2 * ks], h0);
      a[ks][2] = prmt<0x5140>(lo[2 * ks + 1], h1);
      a[ks][3] = prmt<0x7362>(lo[2 * ks + 1], h1);
    }
  } else {
    const uint32_t base = hd & 0xFFu;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t v[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int j = 2 * q + e, hh = j >> 2, i = j & 3;
          const uint32_t off = (pn[ks] >> (8 * i + 4 * hh)) & 0xFu;
          const uint32_t sign = (sw >> (8 * i + 7 - (2 * ks + hh))) & 1u;
          const uint32_t pair = off ? base + off - 1 : 0u;
          v[e] = (sign << 15) | (pair << 8) | ((lo[2 * ks + hh] >> (8 * i)) & 0xFFu);
        }
        a[ks][q] = v[0] | (v[1] << 16);
      }
  }
}

template <int NT, int RW, int KW, int KS, int S, int G, bool TWO, bool proj_COMP = false>
struct SkCfg {
  static constexpr int BN = 16 * RW;
  static constexpr int CW = RW * KW;
  static constexpr int XROWS = 8 * NT;
  static constexpr int XB = XROWS * 128;
  static constexpr int WB = proj_COMP ? RW * proj_TILE_C : BN * 128;
  static constexpr int XS = G * XB, WS = G * WB;
  static constexpr int WSP = proj_COMP ? (WS + 1023) / 1024 * 1024 : WS;
  static constexpr int TX = XS + (TWO ? 2 : 1) * WS;
  static constexpr int STAGE = XS + (TWO ? 2 : 1) * WSP;
  static constexpr int RING = S * STAGE;
  static constexpr int PAIRS = 4 * NT;
  static constexpr int SLOTS = (PAIRS + KS - 1) / KS;
  static constexpr int RECV = KS > 1 ? KS * SLOTS * RW * 8 * 16 : 0;
  static constexpr int SMEM = RING + RECV + 2 * S * 8 + 1024;
};

template <int NT, int RW, int KW, int KS, int S, int G, bool TWO, bool proj_COMP>
__global__ void __launch_bounds__(32 * (RW * KW + 1), 1)
skinny_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const uint8_t* __restrict__ w,
              const uint8_t* __restrict__ w2, void* __restrict__ out, int M, int N, int K, int out_f32, int pdl, int ldo,
              const long long* __restrict__ pf_segs, int pf_n) {
  using C = SkCfg<NT, RW, KW, KS, S, G, TWO, proj_COMP>;
  constexpr bool WT = SK_WTMA && !proj_COMP && !TWO;
  static_assert(G % KW == 0, "k-blocks per stage must split evenly between the K warps");
  static_assert(!(TWO && proj_COMP), "the router's two matrices stay uncompressed");
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (base - raw);
  const uint32_t recv = base + C::RING;
  const uint32_t bar_full = recv + C::RECV;
  const uint32_t bar_empty = bar_full + S * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cb = blockIdx.x, ksl = blockIdx.y;
  const int kb_total = K >> 6, st_total = kb_total / G;
  const int st_base = st_total / KS, st_rem = st_total % KS;
  const int nst = st_base + (ksl < st_rem ? 1 : 0);
  const int kb0 = (ksl * st_base + (ksl < st_rem ? ksl : st_rem)) * G;
  const bool consumer = warp < C::CW;
  const int r = warp % RW, kk = warp / RW;
  TRACE(0)
#ifdef SK_TRACE
  if (tid == 0 && TRACE_ON) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;\n" : "=r"(smid));
    g_trace[trace_slot(N, K)][blockIdx.y * gridDim.x + blockIdx.x][4] = smid;
  }
#endif
  if (pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (warp == C::CW && lane == 0) {
    for (int s = 0; s < S; ++s) {
      mbar_init(bar_full + s * 8, 1);
      mbar_init(bar_empty + s * 8, C::CW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(&xmap) : "memory");
    if (WT) asm volatile("prefetch.tensormap [%0];\n" ::"l"(&wmap) : "memory");
    const size_t off = ((size_t)cb * kb_total + kb0) * C::WB;
    for (int j = 0; j < S && j < nst; ++j) {
      const uint32_t st = base + j * C::STAGE;
      mbar_expect_tx(bar_full + j * 8, C::TX - C::XS * SK_NOX_FLAG);
      if (WT) tma_load_3d(st + C::XS, &wmap, 0, cb * C::BN, kb0 + j * G, bar_full + j * 8);
      else bulk_g2s(st + C::XS, w + off + (size_t)j * C::WS, C::WS, bar_full + j * 8);
      if (TWO) bulk_g2s(st + C::XS + C::WSP, w2 + off + (size_t)j * C::WS, C::WS, bar_full + j * 8);
    }
    if (pdl) asm volatile("griddepcontrol.wait;\n" ::: "memory");
    for (int j = 0; j < S && j < nst; ++j) {
#ifndef SK_NOX
      tma_load_3d(base + j * C::STAGE, &xmap, 0, 0, kb0 + j * G, bar_full + j * 8);
#endif
    }
  }
  __syncthreads();

  if (!consumer) {
    if (lane == 0) {
      const size_t off = ((size_t)cb * kb_total + kb0) * C::WB;
      for (int j = S; j < nst; ++j) {
        const int s = j % S;
        mbar_wait(bar_empty + s * 8, ((j / S) - 1) & 1);
        mbar_expect_tx(bar_full + s * 8, C::TX - C::XS * SK_NOX_FLAG);
        const uint32_t st = base + s * C::STAGE;
        if (WT) tma_load_3d(st + C::XS, &wmap, 0, cb * C::BN, kb0 + j * G, bar_full + s * 8);
        else bulk_g2s(st + C::XS, w + off + (size_t)j * C::WS, C::WS, bar_full + s * 8);
        if (TWO) bulk_g2s(st + C::XS + C::WSP, w2 + off + (size_t)j * C::WS, C::WS, bar_full + s * 8);
#ifndef SK_NOX
        tma_load_3d(st, &xmap, 0, 0, kb0 + j * G, bar_full + s * 8);
#endif
      }
      if (pf_n) {
        const unsigned nct = gridDim.x * gridDim.y, cta = blockIdx.y * gridDim.x + blockIdx.x;
        for (int i = cta; i < pf_n; i += nct) {
          const longlong2 seg = reinterpret_cast<const longlong2*>(pf_segs)[i];
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(seg.x), "r"((unsigned)seg.y) : "memory");
        }
      }
    }
  } else {
    float acc[2][NT][4];
#ifdef SK_DECONLY
    uint32_t sink = 0;
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int i = 0; i < NT; ++i) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
    const int arow = (lane & 7) + 8 * ((lane >> 3) & 1);
    int cs = 0;
    uint32_t phase = 0;
    for (int j = 0; j < nst; ++j) {
      mbar_wait(bar_full + cs * 8, phase);
      if (j == 0) { TRACE(1) }
      const uint32_t st = base + cs * C::STAGE;
#ifndef SK_NOCOMP
#pragma unroll
      for (int gi = 0; gi < G / KW; ++gi) {
        const int gk = kk + gi * KW;
        const uint32_t xs = st + gk * C::XB;
        const uint32_t wsl = st + C::XS + gk * C::WB + r * (proj_COMP ? proj_TILE_C : 2048);
        uint32_t xb[NT][4][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
          for (int ksp = 0; ksp < 2; ++ksp) {
            const int row = nt * 8 + (lane & 7);
            const int csel = 2 * (2 * ksp + (lane >> 4)) + ((lane >> 3) & 1);
            uint32_t rr[4];
            ldsm_x4(rr, xs + row * 128 + ((csel ^ (row & 7)) << 4));
            xb[nt][2 * ksp][0] = rr[0];
            xb[nt][2 * ksp][1] = rr[1];
            xb[nt][2 * ksp + 1][0] = rr[2];
            xb[nt][2 * ksp + 1][1] = rr[3];
          }
        }
        if constexpr (proj_COMP) {
          uint32_t a[4][4];
          comp_decode(wsl, lane, a);
#ifdef SK_DECONLY
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) sink ^= a[ks][0] ^ a[ks][1] ^ a[ks][2] ^ a[ks][3];
#else
#pragma unroll
          for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[ks & 1][nt], a[ks], xb[nt][ks][0], xb[nt][ks][1]);
#endif
        } else {
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[4];
            const int chunk = 2 * ks + (lane >> 4);
            ldsm_x4(a, wsl + arow * 128 + ((chunk ^ (arow & 7)) << 4));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[ks & 1][nt], a, xb[nt][ks][0], xb[nt][ks][1]);
            if (TWO) {
              uint32_t a2[4];
              ldsm_x4(a2, wsl + C::WSP + arow * 128 + ((chunk ^ (arow & 7)) << 4));
#pragma unroll
              for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[ks & 1][nt], a2, xb[nt][ks][0], xb[nt][ks][1]);
            }
          }
        }
      }
#endif
      __syncwarp();
      if (lane == 0) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        mbar_arrive(bar_empty + cs * 8);
      }
      if (++cs == S) {
        cs = 0;
        phase ^= 1;
      }
    }
    TRACE(2)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[0][nt][i] += acc[1][nt][i];
#ifdef SK_DECONLY
    if (sink == 0x12345678u) acc[0][0][0] += 1.f;
#endif

    if (KW > 1) {
      asm volatile("bar.sync 1, %0;\n" ::"r"(32 * C::CW) : "memory");
      float* red = reinterpret_cast<float*>(smem);
      if (kk > 0) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int i = 0; i < 4; ++i)
            red[((((kk - 1) * RW + r) * (NT * 4) + nt * 4 + i) << 5) + lane] = acc[0][nt][i];
      }
      asm volatile("bar.sync 1, %0;\n" ::"r"(32 * C::CW) : "memory");
      if (kk == 0) {
#pragma unroll
        for (int k2 = 0; k2 < KW - 1; ++k2)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
              acc[0][nt][i] += red[((((k2 * RW + r) * (NT * 4) + nt * 4 + i)) << 5) + lane];
      }
    }

    const size_t ncol = (size_t)cb * C::BN + r * 16 + g;
    if (kk == 0) {
      if (KS == 1) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int tok = 8 * nt + 2 * t;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (tok + h < M) {
              const size_t o0 = (size_t)(tok + h) * ldo + ncol, o1 = o0 + 8;
              if (out_f32) {
                reinterpret_cast<float*>(out)[o0] = acc[0][nt][h];
                reinterpret_cast<float*>(out)[o1] = acc[0][nt][2 + h];
              } else {
                reinterpret_cast<__nv_bfloat16*>(out)[o0] = __float2bfloat16(acc[0][nt][h]);
                reinterpret_cast<__nv_bfloat16*>(out)[o1] = __float2bfloat16(acc[0][nt][2 + h]);
              }
            }
          }
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int q = nt * 4 + t, owner = q % KS, slot = q / KS;
          const uint32_t dst = recv + ((((uint32_t)ksl * C::SLOTS + slot) * RW + r) * 8 + g) * 16;
          uint32_t rdst;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rdst) : "r"(dst), "r"(owner));
          asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(rdst), "f"(acc[0][nt][0]), "f"(acc[0][nt][1]),
                       "f"(acc[0][nt][2]), "f"(acc[0][nt][3])
                       : "memory");
        }
      }
    }
  }
  if (KS > 1) {
    __syncwarp();
    cg::this_cluster().sync();
    if (consumer && kk == 0) {
      const unsigned rank = ksl;
      for (int item = r * 32 + lane; item < C::SLOTS * RW * 8; item += 32 * RW) {
        const int sl = item / (RW * 8), wg = item % (RW * 8), wp = wg / 8, gg = wg % 8;
        const int q = sl * KS + rank;
        if (q < C::PAIRS && 2 * q < M) {
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
          for (int src = 0; src < KS; ++src) {
            float4 u;
            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                         : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w)
                         : "r"(recv + ((((uint32_t)src * C::SLOTS + sl) * RW + wp) * 8 + gg) * 16));
            v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
          }
          const size_t n0 = (size_t)cb * C::BN + wp * 16 + gg;
          const int tok = 2 * q;
          if (out_f32) {
            float* of = reinterpret_cast<float*>(out);
            of[(size_t)tok * ldo + n0] = v.x;
            of[(size_t)tok * ldo + n0 + 8] = v.z;
            if (tok + 1 < M) {
              of[(size_t)(tok + 1) * ldo + n0] = v.y;
              of[(size_t)(tok + 1) * ldo + n0 + 8] = v.w;
            }
          } else {
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out);
            ob[(size_t)tok * ldo + n0] = __float2bfloat16(v.x);
            ob[(size_t)tok * ldo + n0 + 8] = __float2bfloat16(v.z);
            if (tok + 1 < M) {
              ob[(size_t)(tok + 1) * ldo + n0] = __float2bfloat16(v.y);
              ob[(size_t)(tok + 1) * ldo + n0 + 8] = __float2bfloat16(v.w);
            }
          }
        }
      }
    }
  }
  TRACE(3)
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not available");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

static CUtensorMap make_xmap(const void* x, int64_t K, int64_t M, int rows, int G) {
  CUtensorMap map;
  cuuint64_t gdim[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  cuuint64_t gstride[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)rows, (cuuint32_t)G};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gdim, gstride, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return map;
}

static CUtensorMap make_wmap(const void* w, int64_t K, int64_t rows, int bn, int G) {
  CUtensorMap map;
  cuuint64_t gdim[3] = {64, (cuuint64_t)rows, (cuuint64_t)(K / 64)};
  cuuint64_t gstride[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)bn, (cuuint32_t)G};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(w), gdim, gstride, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (weights) failed: ", (int)r);
  return map;
}

template <int NT, int RW, int KW, int KS, int S, int G, bool TWO, bool proj_COMP>
void launch_skinny(const at::Tensor& x, const at::Tensor& w, const at::Tensor& w2, at::Tensor& out, int64_t M, int64_t N,
                   int64_t K, bool pdl) {
  using C = SkCfg<NT, RW, KW, KS, S, G, TWO, proj_COMP>;
  const CUtensorMap map = make_xmap(x.data_ptr(), K, M, C::XROWS, G);
  const CUtensorMap wmap = (SK_WTMA && !proj_COMP && !TWO) ? make_wmap(w.data_ptr(), K, w.size(0), C::BN, G) : map;
  auto kfn = skinny_kernel<NT, RW, KW, KS, S, G, TWO, proj_COMP>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    if (KS > 8) cudaFuncSetAttribute(kfn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, g_carveout);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(N / C::BN), KS, 1);
  cfg.blockDim = dim3(32 * (C::CW + 1), 1, 1);
  cfg.dynamicSmemBytes = g_sk_min_smem > C::SMEM ? g_sk_min_smem : C::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = KS;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 2 : 1;
  cudaLaunchKernelEx(&cfg, kfn, map, wmap, reinterpret_cast<const uint8_t*>(w.data_ptr()),
                     TWO ? reinterpret_cast<const uint8_t*>(w2.data_ptr()) : nullptr, out.data_ptr(), (int)M, (int)N, (int)K,
                     out.scalar_type() == at::kFloat ? 1 : 0, pdl ? 1 : 0, (int)out.stride(0),
                     g_pf_segs, g_pf_n);
}

#define SKCASE(NT_, RW_, KW_, KS_, S_, G_, TWO_, COMP_)                                                                \
  if (nt == NT_ && rw == RW_ && kw == KW_ && ks == KS_ && stages == S_ && gk == G_ && two == (TWO_) && comp == (COMP_)) { \
    launch_skinny<NT_, RW_, KW_, KS_, S_, G_, TWO_, COMP_>(x, w, w2, out, M, N, K, pdl);                               \
    return;                                                                                                            \
  }


#ifndef SK_ONLY
__device__ __forceinline__ void wgmma_m64n32(float (&d)[16], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n64(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n96(float (&d)[48], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n128(float (&d)[64], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d));
}

template <int BN>
__device__ __forceinline__ void wgmma_n(float (&d)[BN / 2], uint64_t da, uint64_t db, int scale_d) {
  if constexpr (BN == 32) wgmma_m64n32(d, da, db, scale_d);
  else if constexpr (BN == 64) wgmma_m64n64(d, da, db, scale_d);
  else if constexpr (BN == 96) wgmma_m64n96(d, da, db, scale_d);
  else wgmma_m64n128(d, da, db, scale_d);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t smem_addr) {
  uint64_t d = (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }

template <int CW, int BN, int KS, int S, int G, bool TWO>
struct MmCfg {
  static constexpr int XB = 64 * CW * 128;
  static constexpr int WB = BN * 128;
  static constexpr int XS = G * XB, WS = G * WB;
  static constexpr int STAGE = XS + (TWO ? 2 : 1) * WS;
#if defined(MM_NOX)
  static constexpr int TXB = STAGE - XS;
#elif defined(MM_NOW)
  static constexpr int TXB = XS;
#else
  static constexpr int TXB = STAGE;
#endif
  static constexpr int RING = S * STAGE;
  static constexpr int MP = 64 * CW;
  static constexpr int PP = BN + 4;
  static constexpr int OWN = (MP + KS - 1) / KS;
  static constexpr int STG = KS > 1 ? MP * PP * 4 : 0;
  static constexpr int RCV = KS > 1 ? KS * OWN * PP * 4 : 0;
  static_assert(STG + RCV <= RING || KS == 1, "the partial tiles must fit in the ring");
  static constexpr int SMEM = RING + 3 * S * 8 + 1024;
};

template <int CW, int BN, int KS, int S, int G, bool TWO>
__global__ void __launch_bounds__(128 * CW + 32, 1)
mm_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ w, const uint8_t* __restrict__ w2,
          void* __restrict__ out, int M, int N, int K, int out_f32) {
  using C = MmCfg<CW, BN, KS, S, G, TWO>;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (base - raw);
  const uint32_t bar_full = base + C::RING;
  const uint32_t bar_empty = bar_full + S * 8;
  const uint32_t bar_red = bar_empty + S * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cb = blockIdx.x, ksl = blockIdx.y;
  TRACE(0)
  const int kb_total = K >> 6, st_total = kb_total / G;
  const int st_base = st_total / KS, st_rem = st_total % KS;
  const int nst = st_base + (ksl < st_rem ? 1 : 0);
  const int kb0 = (ksl * st_base + (ksl < st_rem ? ksl : st_rem)) * G;
  if (warp == 4 * CW && lane == 0) {
    for (int s = 0; s < S; ++s) {
      mbar_init(bar_full + s * 8, 1);
      mbar_init(bar_empty + s * 8, 4 * CW);
    }
    mbar_init(bar_red, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(&xmap) : "memory");
    const size_t off = ((size_t)cb * kb_total + kb0) * C::WB;
    for (int j = 0; j < S && j < nst; ++j) {
      const uint32_t st = base + j * C::STAGE;
      mbar_expect_tx(bar_full + j * 8, C::TXB);
#ifndef MM_NOW
      bulk_g2s(st + C::XS, w + off + (size_t)j * C::WS, C::WS, bar_full + j * 8);
      if (TWO) bulk_g2s(st + C::XS + C::WS, w2 + off + (size_t)j * C::WS, C::WS, bar_full + j * 8);
#endif
#ifndef MM_NOX
      tma_load_3d(st, &xmap, 0, 0, kb0 + j * G, bar_full + j * 8);
#endif
    }
  }
  __syncthreads();

  if (warp >= 4 * CW) {
    if (lane == 0) {
      const size_t off = ((size_t)cb * kb_total + kb0) * C::WB;
      for (int j = S; j < nst; ++j) {
        const int s = j % S;
        mbar_wait(bar_empty + s * 8, ((j / S) - 1) & 1);
        mbar_expect_tx(bar_full + s * 8, C::TXB);
        const uint32_t st = base + s * C::STAGE;
#ifndef MM_NOW
        bulk_g2s(st + C::XS, w + off + (size_t)j * C::WS, C::WS, bar_full + s * 8);
        if (TWO) bulk_g2s(st + C::XS + C::WS, w2 + off + (size_t)j * C::WS, C::WS, bar_full + s * 8);
#endif
#ifndef MM_NOX
        tma_load_3d(st, &xmap, 0, 0, kb0 + j * G, bar_full + s * 8);
#endif
      }
    }
    if (KS > 1) {
      __syncwarp();
      cluster_arrive();
      cluster_wait();
    }
    return;
  }

  const int wg = warp >> 2, wq = warp & 3;
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) acc[i] = 0.f;
  int cs = 0, prev = -1;
  uint32_t phase = 0;
  for (int j = 0; j < nst; ++j) {
    mbar_wait(bar_full + cs * 8, phase);
    if (j == 0) { TRACE(1) }
    const uint32_t st = base + cs * C::STAGE;
    wgmma_fence();
#ifndef MM_NOCOMP
#pragma unroll
    for (int gk = 0; gk < G; ++gk) {
      const uint64_t da = wg_desc(st + gk * C::XB + wg * 8192);
      const uint64_t db = wg_desc(st + C::XS + gk * C::WB);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        wgmma_n<BN>(acc, da + 2 * ks, db + 2 * ks, 1);
        if (TWO) wgmma_n<BN>(acc, da + 2 * ks, wg_desc(st + C::XS + C::WS + gk * C::WB) + 2 * ks, 1);
      }
    }
#endif
    wgmma_commit();
    wgmma_wait<1>();
    if (prev >= 0) {
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_empty + prev * 8);
    }
    prev = cs;
    if (++cs == S) {
      cs = 0;
      phase ^= 1;
    }
  }
  wgmma_wait<0>();
  TRACE(2)
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) asm volatile("" : "+f"(acc[i])::"memory");

  const int r0 = 64 * wg + 16 * wq + (lane >> 2), cc = 2 * (lane & 3);
  const size_t n0 = (size_t)cb * BN;
  if (KS == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok = r0 + 8 * h;
        if (tok < M) {
          const size_t o = (size_t)tok * N + n0 + 8 * j + cc;
          if (out_f32) {
            *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + o) = make_float2(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
          } else {
            *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + o) =
                __floats2bfloat162_rn(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
          }
        }
      }
    }
    TRACE(3)
    return;
  }

  asm volatile("bar.sync 1, %0;\n" ::"r"(128 * CW) : "memory");
  float* stg = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      *reinterpret_cast<float2*>(stg + (size_t)(r0 + 8 * h) * C::PP + 8 * j + cc) = make_float2(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  cluster_arrive();
  asm volatile("bar.sync 1, %0;\n" ::"r"(128 * CW) : "memory");
  cluster_wait();
  const uint32_t stg_a = base, rcv_a = base + C::STG;
  if (tid == 0) {
    const int mine = min(C::OWN, C::MP - ksl * C::OWN);
    mbar_expect_tx(bar_red, (KS - 1) * (uint32_t)(mine * C::PP * 4));
#pragma unroll
    for (int d = 0; d < KS; ++d) {
      if (d == ksl) continue;
      const int rows = min(C::OWN, C::MP - d * C::OWN);
      if (rows <= 0) continue;
      uint32_t rbar, rdst;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbar) : "r"(bar_red), "r"(d));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rdst) : "r"(rcv_a + (uint32_t)(ksl * C::OWN * C::PP * 4)), "r"(d));
      asm volatile(
          "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(rdst),
          "r"(stg_a + (uint32_t)(d * C::OWN * C::PP * 4)), "r"((uint32_t)(rows * C::PP * 4)), "r"(rbar)
          : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }
  mbar_wait(bar_red, 0);
  {
    const int row0 = ksl * C::OWN, rows = min(C::OWN, C::MP - row0);
    const float* rcv = reinterpret_cast<const float*>(smem + C::STG);
    for (int idx = tid; idx < rows * (BN / 2); idx += 128 * CW) {
      const int rr = idx / (BN / 2), cp = idx % (BN / 2);
      const int tok = row0 + rr;
      if (tok >= M) continue;
      float2 v = *reinterpret_cast<const float2*>(stg + (size_t)tok * C::PP + 2 * cp);
#pragma unroll
      for (int src = 0; src < KS; ++src) {
        if (src == ksl) continue;
        const float2 u = *reinterpret_cast<const float2*>(rcv + ((size_t)src * C::OWN + rr) * C::PP + 2 * cp);
        v.x += u.x;
        v.y += u.y;
      }
      const size_t o = (size_t)tok * N + n0 + 2 * cp;
      if (out_f32) *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + o) = v;
      else *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + o) = __floats2bfloat162_rn(v.x, v.y);
    }
  }
  if (tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

template <int CW, int BN, int KS, int S, int G, bool TWO>
void launch_mm(const at::Tensor& x, const at::Tensor& w, const at::Tensor& w2, at::Tensor& out, int64_t M, int64_t N, int64_t K) {
  using C = MmCfg<CW, BN, KS, S, G, TWO>;
  const CUtensorMap map = make_xmap(x.data_ptr(), K, M, 64 * CW, G);
  auto kfn = mm_kernel<CW, BN, KS, S, G, TWO>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (KS > 8) cudaFuncSetAttribute(kfn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, g_carveout);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(N / BN), KS, 1);
  cfg.blockDim = dim3(128 * CW + 32, 1, 1);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = KS;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kfn, map, reinterpret_cast<const uint8_t*>(w.data_ptr()),
                     TWO ? reinterpret_cast<const uint8_t*>(w2.data_ptr()) : nullptr, out.data_ptr(), (int)M, (int)N, (int)K,
                     out.scalar_type() == at::kFloat ? 1 : 0);
}

#define MMCASE(CW_, BN_, KS_, S_, G_, TWO_)                                                                           \
  if (cw == CW_ && bn == BN_ && ks == KS_ && stages == S_ && gk == G_ && two == (TWO_)) {                           \
    launch_mm<CW_, BN_, KS_, S_, G_, TWO_>(x, w, w2, out, M, N, K);                                                  \
    return;                                                                                                          \
  }

#endif

}

#ifndef SK_ONLY
void gemv(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t M, int64_t N, int64_t K,
          bool two) {
  const int nt = M <= 8 ? 1 : M <= 16 ? 2 : 4;
  if (!two) {
    if (nt == 1) launch<1, false>(x, w, w2, out, M, N, K);
    else if (nt == 2) launch<2, false>(x, w, w2, out, M, N, K);
    else launch<4, false>(x, w, w2, out, M, N, K);
  } else {
    if (nt == 1) launch<1, true>(x, w, w2, out, M, N, K);
    else if (nt == 2) launch<2, true>(x, w, w2, out, M, N, K);
    else launch<4, true>(x, w, w2, out, M, N, K);
  }
}

#endif

void skinny(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t M, int64_t N, int64_t K, bool two,
            int64_t nt, int64_t rw, int64_t kw, int64_t ks, int64_t stages, int64_t gk, bool pdl, bool comp) {
  // __SKCASES__
  TORCH_CHECK(false, "unsupported skinny config");
}

#ifdef SK_TRACE
torch::Tensor sk_trace() {
  auto t = torch::empty({SK_NSLOT, 1024, 5}, torch::dtype(torch::kInt64).device(torch::kCPU));
  cudaMemcpyFromSymbol(t.data_ptr(), g_trace, sizeof(unsigned long long) * SK_NSLOT * 1024 * 5);
  return t;
}
#endif

#ifndef SK_ONLY
void mm(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t M, int64_t N, int64_t K, bool two,
        int64_t cw, int64_t bn, int64_t ks, int64_t stages, int64_t gk) {
  // __MMCASES__
  TORCH_CHECK(false, "unsupported mm config");
}
#endif

void set_carveout(int64_t percent) { g_carveout = (int)percent; }
void set_min_smem(int64_t bytes) { g_sk_min_smem = (int)bytes; }
void set_prefetch(torch::Tensor segs) {
  g_pf_segs = segs.numel() ? reinterpret_cast<const long long*>(segs.data_ptr()) : nullptr;
  g_pf_n = segs.numel() ? (int)(segs.size(0)) : 0;
}

'''
proj_USE_CUDA = os.environ.get("OKC_CUDA", "1" if proj_CUDA_SRC is not None else "0") == "1"
proj_MAX_M_CUDA = 32
proj_PLAN = {
    ("qkv_gate", 1): (1, 4, 1, 2, 16), ("qkv_gate", 2): (4, 1, 8, 3, 2), ("qkv_gate", 4): (4, 1, 4, 3, 2),
    ("o", 1): (2, 2, 1, 2, 8), ("o", 2): (4, 1, 1, 4, 2), ("o", 4): (4, 1, 1, 4, 2),
    ("pooler", 1): (1, 4, 1, 2, 16), ("pooler", 2): (4, 1, 2, 3, 4), ("pooler", 4): (4, 1, 2, 3, 4),
    ("unpooler", 1): (4, 1, 1, 3, 4), ("unpooler", 2): (4, 1, 1, 4, 2), ("unpooler", 4): (4, 1, 1, 4, 2),
    ("unpooler_s", 1): (4, 1, 8, 3, 2),
    ("router", 1): (1, 2, 16, 3, 2), ("router", 2): (2, 1, 16, 2, 2), ("router", 4): (2, 1, 16, 2, 2),
}
MMPLAN = {}
MM_EXTRA = []
proj_EXTRA_CONFIGS = [(e.split(",")[0],) + tuple(int(v) for v in e.split(",")[1:]) for e in os.environ.get("OKC_PROJ_EXTRA", "").split(";") if e]
proj_LIMIT = {"router": 32, "unpooler": 32, "qkv_gate": 32, "pooler": 32, "o": 32}
proj_ROUTE_CUDA = lambda layer, m: m <= proj_LIMIT[layer]
proj_DECL = ("void gemv(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t M, int64_t N,"
         " int64_t K, bool two);\n"
         "void skinny(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t M, int64_t N,"
         " int64_t K, bool two, int64_t nt, int64_t rw, int64_t kw, int64_t ks, int64_t stages, int64_t gk, bool pdl, bool comp);\n"
         "void mm(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t M, int64_t N, int64_t K,"
         " bool two, int64_t cw, int64_t bn, int64_t ks, int64_t stages, int64_t gk);\n"
         "void set_carveout(int64_t percent);\n"
         "void set_min_smem(int64_t bytes);\n"
         "void set_prefetch(torch::Tensor segs);")
proj_ROUTER_ONE_GEMM = True
proj_CARVEOUT = int(os.environ.get("OKC_CARVEOUT", "-1"))
proj_MINSMEM = {k: int(v) for k, v in (e.split(":") for e in os.environ.get("OKC_PROJ_MINSMEM", "").split(",") if e)}
proj_COMP = os.environ.get("OKC_COMP", "1") == "1"
proj_COMP_LAYERS = ("qkv_gate", "o", "pooler", "unpooler")
WTMA = os.environ.get("OKC_WTMA") == "1"
proj_PDL = False
proj_EXT = None
def proj_nt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4
def proj_plan_layer(layer):
    return "unpooler" if layer == "unpooler_s" else layer
def proj_plan_key(layer, n):
    return "unpooler_s" if layer == "unpooler" and n < 8192 else layer
def proj_skinny_cfg(layer, m, n):
    rw, kw, ks, stages, gk = proj_PLAN[(proj_plan_key(layer, n), proj_nt(m))]
    return proj_nt(m), rw, kw, ks, stages, gk, layer == "router"
def proj_cuda_ext():
    global proj_EXT
    if proj_EXT is None:
        import hashlib
        from torch.utils.cpp_extension import load_inline
        src = proj_CUDA_SRC
        if src is None or os.environ.get("OKC_DEV") == "1":
            src = (Path(__file__).resolve().parent.parent / "tools" / "proj_gemv.cu").read_text()
        cl = lambda l: proj_COMP and proj_plan_layer(l) in proj_COMP_LAYERS
        configs = sorted({(nt, rw, kw, ks, st, gk, l == "router", False) for (l, nt), (rw, kw, ks, st, gk) in proj_PLAN.items()} |
                         {(nt, rw, kw, ks, st, gk, False, True) for (l, nt), (rw, kw, ks, st, gk) in proj_PLAN.items() if cl(l)} |
                         {(nt, rw, kw, ks, st, gk, l == "router", cl(l)) for (l, nt, rw, kw, ks, st, gk) in proj_EXTRA_CONFIGS})
        cases = "\n  ".join("SKCASE(%d, %d, %d, %d, %d, %d, %s, %s)" % (nt, rw, kw, ks, st, gk, "true" if two else "false",
                                                                     "true" if comp else "false")
                            for (nt, rw, kw, ks, st, gk, two, comp) in configs)
        src = src.replace("// __SKCASES__", cases)
        mm_cfgs = sorted({(cw, bn, ks, st, gk, l == "router") for (l, cw), (bn, ks, st, gk) in MMPLAN.items()} |
                         {(cw, bn, ks, st, gk, l == "router") for (l, cw, bn, ks, st, gk) in MM_EXTRA})
        mm_cases = "\n  ".join("MMCASE(%d, %d, %d, %d, %d, %s)" % (cw, bn, ks, st, gk, "true" if two else "false")
                               for (cw, bn, ks, st, gk, two) in mm_cfgs)
        src = src.replace("// __MMCASES__", mm_cases)
        cases += mm_cases
        flags = os.environ.get("OKC_PROJ_FLAGS", "").split() + (["-DPROJ_WTMA"] if WTMA else [])
        tag = hashlib.md5((cases + " ".join(flags) + src).encode()).hexdigest()[:8]
        trace = "-DSK_TRACE" in flags
        proj_EXT = load_inline(name="okc_proj_gemv_" + tag, cpp_sources=proj_DECL + ("\ntorch::Tensor sk_trace();" if trace else ""),
                           cuda_sources=src, functions=["gemv", "skinny", "mm", "set_carveout", "set_min_smem", "set_prefetch"] + (["sk_trace"] if trace else []),
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + flags,
                           verbose=os.environ.get("OKC_VERBOSE") == "1")
    return proj_EXT
proj_TILE_C = 1680
def proj_comp_idx(device):
    lane = torch.arange(32, device=device)
    g, t = lane // 4, lane % 4
    ks = torch.arange(4, device=device)
    j = torch.arange(8, device=device)
    row = g[:, None, None] + 8 * ((j[None, None, :] >> 1) & 1)
    col = 16 * ks[None, :, None] + 2 * t[:, None, None] + (j[None, None, :] & 1) + 8 * (j[None, None, :] >> 2)
    return row.expand(32, 4, 8), col.expand(32, 4, 8)
def proj_compress_tiles(w: torch.Tensor, rw: int):
    """w bf16 [N, K] (N % (16 rw) == 0, K % 64 == 0) -> uint8 [N / (16 rw), K / 64, rw, 1680], or None if some tile has no valid window."""
    n, k = w.shape
    dev = w.device
    row, col = proj_comp_idx(dev)
    wt = w.reshape(n // 16, 16, k // 64, 64).permute(0, 2, 1, 3)
    bits = wt[:, :, row, col].view(torch.int16).to(torch.int32) & 0xFFFF
    lo = bits & 0xFF
    hi = bits >> 8
    sign = hi >> 7
    pair = hi & 0x7F
    zero = pair == 0
    has_zero = zero.any(dim=(2, 3, 4))
    maxp = torch.where(zero, torch.zeros_like(pair), pair).amax(dim=(2, 3, 4))
    base = torch.where(has_zero, (maxp - 14).clamp(min=1), (maxp - 15).clamp(min=0))
    off = torch.where(has_zero[:, :, None, None, None], torch.where(zero, torch.zeros_like(pair), pair - base[:, :, None, None, None] + 1),
                      pair - base[:, :, None, None, None])
    if float(has_zero.float().mean()) > 0.005:
        return None
    if int(off.min()) < 0 or int(off.max()) > 15:
        return None
    if int(torch.where(has_zero[:, :, None, None, None] & ~zero, off, torch.ones_like(off)).min()) < 1:
        return None
    nt_, kt_ = bits.shape[0], bits.shape[1]
    lo_plane = lo.reshape(nt_, kt_, 32, 2, 16).permute(0, 1, 3, 2, 4).to(torch.uint8)
    o4 = off.reshape(nt_, kt_, 32, 4, 2, 4)
    nib = (o4[..., 0, :] | (o4[..., 1, :] << 4)).to(torch.uint8).reshape(nt_, kt_, 32, 16)
    s4 = sign.reshape(nt_, kt_, 32, 4, 2, 4)
    ks_i = torch.arange(4, device=dev)[:, None, None]
    hh_i = torch.arange(2, device=dev)[None, :, None]
    i_i = torch.arange(4, device=dev)[None, None, :]
    shift = 8 * i_i + 7 - (2 * ks_i + hh_i)
    sw = (s4 << shift).sum(dim=(3, 4, 5))
    sg = torch.stack([(sw >> (8 * b)) & 0xFF for b in range(4)], dim=-1).to(torch.uint8)
    hdr = torch.zeros((nt_, kt_, 16), dtype=torch.uint8, device=dev)
    hdr[:, :, 0] = base.to(torch.uint8)
    hdr[:, :, 1] = has_zero.to(torch.uint8)
    tiles = torch.cat([lo_plane.reshape(nt_, kt_, 1024), nib.reshape(nt_, kt_, 512), sg.reshape(nt_, kt_, 128), hdr], dim=-1)
    return tiles.reshape(n // (16 * rw), rw, kt_, proj_TILE_C).permute(0, 2, 1, 3).contiguous()
def proj_decompress_tiles(packed: torch.Tensor, n: int, k: int, rw: int):
    """Inverse of proj_compress_tiles (torch reference of the kernel's decoder): bf16 [n, k]."""
    dev = packed.device
    cb, kt_, _, _ = packed.shape
    tiles = packed.permute(0, 2, 1, 3).reshape(n // 16, kt_, proj_TILE_C).to(torch.int64)
    nt_ = n // 16
    lo = tiles[:, :, :1024].reshape(nt_, kt_, 2, 32, 16).permute(0, 1, 3, 2, 4).reshape(nt_, kt_, 32, 4, 8)
    nib = tiles[:, :, 1024:1536].reshape(nt_, kt_, 32, 4, 4)
    off = torch.stack([nib & 0xF, nib >> 4], dim=4).reshape(nt_, kt_, 32, 4, 8)
    sgb = tiles[:, :, 1536:1664].reshape(nt_, kt_, 32, 4)
    sw = sgb[..., 0] | (sgb[..., 1] << 8) | (sgb[..., 2] << 16) | (sgb[..., 3] << 24)
    ks_i = torch.arange(4, device=dev)[:, None, None]
    hh_i = torch.arange(2, device=dev)[None, :, None]
    i_i = torch.arange(4, device=dev)[None, None, :]
    shift = (8 * i_i + 7 - (2 * ks_i + hh_i)).reshape(1, 1, 1, 4, 8)
    sign = (sw[..., None, None] >> shift) & 1
    base = tiles[:, :, 1664][:, :, None, None, None]
    mode = tiles[:, :, 1665][:, :, None, None, None]
    pair = torch.where(mode == 1, torch.where(off == 0, torch.zeros_like(off), base + off - 1), base + off)
    hi = (sign << 7) | pair
    val = ((hi << 8) | lo) & 0xFFFF
    val = torch.where(val >= 32768, val - 65536, val).to(torch.int16)
    row, col = proj_comp_idx(dev)
    out = torch.empty((nt_, kt_, 16, 64), dtype=torch.int16, device=dev)
    out[:, :, row, col] = val
    return out.permute(0, 2, 1, 3).reshape(n, k).view(torch.bfloat16)
def proj_pack(w: torch.Tensor, bn: int) -> torch.Tensor:
    """bf16 [N, K] -> uint8 tiles of bn rows x 64 columns (bn * 128 bytes), each in its shared-memory layout: row r is
    128 bytes, 16-byte chunk c stored at position c ^ (r & 7) (r = row within its 16-row group). Tile order: [N/bn][K/64]."""
    n, k = w.shape
    t = w.reshape(n // bn, bn // 16, 16, k // 64, 8, 8).permute(0, 3, 1, 2, 4, 5)
    pos = torch.arange(8, device=w.device)[None, :] ^ (torch.arange(16, device=w.device)[:, None] & 7)
    idx = pos[None, None, None, :, :, None].expand(t.shape[0], t.shape[1], t.shape[2], 16, 8, 8)
    return torch.gather(t, 4, idx).contiguous().view(torch.uint8)
def proj_prepare(weights):
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state = {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler", "router")}
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    state["router_cat_t"] = torch.cat([hi, lo], dim=0).t().contiguous()
    rws = {}
    for (layer, _), (rw, *_) in list(proj_PLAN.items()) + [((l, nt), (rw,)) for (l, nt, rw, *_) in proj_EXTRA_CONFIGS]:
        rws.setdefault("unpooler" if layer == "unpooler_s" else layer, set()).add(rw)
    mm_rws = set()
    for (layer, _), (bn, *_) in list(MMPLAN.items()) + [((l, cw), (bn,)) for (l, cw, bn, *_) in MM_EXTRA]:
        rws.setdefault(layer, set()).add(bn // 16)
        mm_rws.add((layer, bn // 16))
    pk, pc = {}, {}
    for name, rw_set in rws.items():
        for rw in sorted(rw_set):
            if name == "router":
                pk[("router_hi", rw)] = proj_pack(hi.contiguous(), 16 * rw)
                pk[("router_lo", rw)] = proj_pack(lo.contiguous(), 16 * rw)
                continue
            if WTMA and name in proj_COMP_LAYERS:
                continue
            if proj_COMP and name in proj_COMP_LAYERS and (name, rw) not in mm_rws:
                c = proj_compress_tiles(state[name], rw)
                if c is not None and torch.equal(proj_decompress_tiles(c, *state[name].shape, rw).view(torch.int16), state[name].view(torch.int16)):
                    pc[(name, rw)] = c
                    continue
            pk[(name, rw)] = proj_pack(state[name], 16 * rw)
    state["packed"] = pk
    state["packed_c"] = pc
    state["pf"] = proj_pf_tables(state, pk, pc)
    return state
proj_PF_POOLER_H = (0, 1, 2, 3, 4, 6, 8)
def proj_segs(ranges):
    """(address, bytes) ranges -> int64 [n, 2] device tensor of pieces of at most 32 KB (what skinny_kernel's prefetch hook takes)."""
    out = []
    for a, n in ranges:
        while n > 0:
            c = min(n, 32768)
            out.append((a, c))
            a, n = a + c, n - c
    return torch.tensor(out, dtype=torch.int64).view(-1, 2).cuda()
def proj_pf_tables(state, pk, pc):
    """Ranges of weights that launches ahead of the router / the pooler request into L2 (built here: nothing may be allocated or copied inside the graph)."""
    pf = {"router": {}, "pooler": {}, "none": proj_segs([])}
    for (name, rw), hi in pk.items():
        if name == "router_hi":
            lo = pk[("router_lo", rw)]
            pf["router"][rw] = proj_segs([(hi.data_ptr(), hi.numel() * hi.element_size()), (lo.data_ptr(), lo.numel() * lo.element_size())])
    n, k = state["pooler"].shape
    for nt in (1, 2, 4):
        rw, kw, ks, stages, gk = proj_PLAN[("pooler", nt)]
        base = pc.get(("pooler", rw))
        comp = base is not None
        if base is None:
            base = pk[("pooler", rw)]
        wb = rw * proj_TILE_C if comp else 16 * rw * 128
        kb_total, ws = k >> 6, gk * wb
        st_total = kb_total // gk
        st_base, st_rem = st_total // ks, st_total % ks
        for h in proj_PF_POOLER_H:
            ranges = []
            for ksl in range(ks):
                nst = st_base + (1 if ksl < st_rem else 0)
                kb0 = (ksl * st_base + (ksl if ksl < st_rem else st_rem)) * gk
                cnt = min(h, nst - stages)
                if cnt <= 0:
                    continue
                for cb in range(n // (16 * rw)):
                    off = (cb * kb_total + kb0) * wb
                    ranges.append((base.data_ptr() + off + stages * ws, cnt * ws))
            pf["pooler"][(nt, h)] = proj_segs(ranges)
    return pf
def proj_baseline(x, state, layer, n):
    import torch.nn.functional as F
    from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
    if layer != "router":
        return _bf16_gemm_dispatch_impl(x, state[layer][:n], None)
    if x.shape[0] <= 8:
        return F.linear(x.float(), state["router"])
    if proj_ROUTER_ONE_GEMM:
        o = torch.mm(x, state["router_cat_t"], out_dtype=torch.float32)
        return o[:, :n] + o[:, n:2 * n]
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc
def proj_skinny(x, state, layer, n, out=None, prefetch=None):
    m, k = x.shape
    pk = state["packed"]
    proj_cuda_ext().set_carveout(proj_CARVEOUT)
    proj_cuda_ext().set_min_smem(proj_MINSMEM.get(layer, 0))
    if prefetch is not None:
        pf = state["pf"]
        proj_cuda_ext().set_prefetch(pf["router"][proj_skinny_cfg("router", m, 256)[1]] if prefetch == "router" else pf["pooler"][(proj_nt(m), prefetch[1])])
    nt, rw, kw, ks, stages, gk, two = proj_skinny_cfg(layer, m, n)
    if layer == "router":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        proj_cuda_ext().skinny(x, pk[("router_hi", rw)], pk[("router_lo", rw)], out, m, n, k, True, nt, rw, kw, ks, stages, gk, proj_PDL, False)
    else:
        if out is None:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        wc = state["packed_c"].get((layer, rw))
        w = state[layer] if WTMA else wc if wc is not None else pk[(layer, rw)]
        proj_cuda_ext().skinny(x, w, w, out, m, n, k, False, nt, rw, kw, ks, stages, gk, proj_PDL, wc is not None)
    if prefetch is not None:
        proj_cuda_ext().set_prefetch(state["pf"]["none"])
    return out
def _mm(x, state, layer, n):
    m, k = x.shape
    cw = (m + 63) // 64
    bn, ks, stages, gk = MMPLAN[(layer, cw)]
    pk = state["packed"]
    if layer == "router":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        proj_cuda_ext().mm(x, pk[("router_hi", bn // 16)], pk[("router_lo", bn // 16)], out, m, n, k, True, cw, bn, ks, stages, gk)
    else:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        proj_cuda_ext().mm(x, pk[(layer, bn // 16)], pk[(layer, bn // 16)], out, m, n, k, False, cw, bn, ks, stages, gk)
    return out
def proj_forward(x, layer, n, state, out=None, prefetch=None):
    """x @ W[:n].T for one of the projections (router: float32 out). Skinny kernel where it wins, else cuBLAS.
    out: optional bf16 [m, n] destination (a column slice of a wider buffer is fine); returned as the result.
    prefetch: "router" or ("pooler", h): the skinny launch also requests those weights into L2 (the layer's o projection ahead of the router, its qkv projection ahead of the pooler)."""
    m = x.shape[0]
    if proj_USE_CUDA and 32 < m <= 256 and (layer, (m + 63) // 64) in MMPLAN and x.shape[1] % 256 == 0 and \
            n % MMPLAN[(layer, (m + 63) // 64)][0] == 0:
        res = _mm(x, state, layer, n)
        if out is not None:
            out.copy_(res)
            return out
        return res
    if proj_USE_CUDA and m <= proj_MAX_M_CUDA and proj_ROUTE_CUDA(layer, m) and x.shape[1] % 256 == 0 and \
            n % (16 * proj_PLAN[(proj_plan_key(layer, n), proj_nt(m))][0]) == 0:
        return proj_skinny(x, state, layer, n, out, prefetch)
    res = proj_baseline(x, state, layer, n)
    if out is not None:
        out.copy_(res)
        return out
    return res
import os
from pathlib import Path
import torch
proj_PDL = True
proj_PLAN = {**proj_PLAN, ("router", 4): (2, 1, 8, 2, 2)}
proj_PLAN = {**proj_PLAN, ("unpooler", 4): (4, 1, 1, 4, 4), ("unpooler", 2): (4, 1, 1, 5, 4), ("qkv_gate", 4): (4, 1, 6, 3, 2), ("pooler", 2): (4, 1, 2, 4, 2),
             ("qkv_gate", 1): (1, 4, 1, 4, 8), ("pooler", 1): (1, 4, 1, 4, 8), ("unpooler_s", 1): (4, 1, 8, 4, 2)}
proj_PLAN = {**proj_PLAN, ("pooler", 1): (1, 8, 1, 4, 8)}
RD_STAMP = False
import hashlib as _rd_hashlib
_RD_SRC = r'''// Register-direct swap-AB GEMV for the skinny BF16 projections: out[m, N] = x[m, K] @ W[N, K]^T, m <= 8 MT, bf16 out.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <type_traits>
namespace cg = cooperative_groups;
#define RD __device__ __forceinline__

RD int4 rd_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RD uint4 rd_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
RD void rd_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
RD uint32_t rd_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
RD uint32_t rd_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
RD void rd_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = rd_prmt(T0, T1, cm);
  const uint32_t hhi = rd_prmt(T0, T1, cm >> 16);
  a[0] = rd_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = rd_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = rd_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = rd_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
template <int NR>
RD void rd_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
RD uint32_t rd_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD uint32_t rd_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
RD void rd_st_async(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
RD bool rd_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}
__device__ __noinline__ void rd_never(void* p) { asm volatile("trap;"); }
RD void rd_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) rd_never(p);
}

template <int FMT, int MT, int RT, int ST, int WK, int S, int NC = 0, int KC = 0, int WR = 1, int QO = 0, int LATE = 0>
__global__ void __launch_bounds__(32 * WK * WR) rd_gemv(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp, const uint32_t* __restrict__ esc,
                                                   uint32_t T0, uint32_t T1, uint32_t U0, uint32_t U1, int m, int N, int K, int ldo, int pf, const float* pnw, float* pnss) {
  constexpr int NA = FMT >= 2 ? 2 : 1;
  constexpr int NL = FMT == 0 ? 4 : FMT == 1 ? 3 : FMT == 2 ? 8 : 6;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  using OutT = typename std::conditional<FMT >= 2, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int NW = WK * WR;
  const int wr = warp % WR, wkk = warp / WR;
  const int GX = NC ? NC / (WR * RT * 16) : (int)gridDim.x, KU = (KC ? KC : K) / (64 * S * WK);
  const int G = GX * S * NW;
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int row0 = blockIdx.x * WR * RT * 16;
  const int c0 = (blockIdx.y * WK + wkk) * KU;
  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  const size_t sstride = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  int4 w[ST][RT][NL];
  uint4 xv[ST][MT][2];
  auto load_w = [&](int slot, int s) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int l = 0; l < NL; ++l) w[slot][j][l] = rd_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
  };
  auto load_x = [&](int slot, int s) {
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * (KC ? KC : K) + (size_t)s * 64;
      xv[slot][n][0] = rd_ldx(xp);
      xv[slot][n][1] = rd_ldx(xp + 8);
    }
  };
  auto load = [&](int slot, int s) {
    load_w(slot, s);
    load_x(slot, s);
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load_w(s, s);
  if (pf > 0 && tid == 0) {
    const int4* cta = wp + (size_t)((blockIdx.y * GX + blockIdx.x) * NW) * (RT * NL * 32);
    for (int s = ST; s < min(KU, ST + pf); ++s)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(cta + (size_t)s * sstride), "r"((uint32_t)(NW * RT * NL * 512)) : "memory");
  }
  if constexpr (LATE != 4) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  rd_order_point(m, out);
  float pwv[RT][2];
  if constexpr (LATE == 2) {
    const float* pw_ = pnw;
#pragma unroll
    for (int j = 0; j < RT; ++j) { pwv[j][0] = pw_[row0 + j * 16 + (lane >> 2)]; pwv[j][1] = pw_[row0 + j * 16 + (lane >> 2) + 8]; }
  }
  if constexpr (LATE != 1 && LATE != 3 && LATE != 4 && LATE != 5 && LATE != 6) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (LATE == 2) rd_order_point(m, out);
#pragma unroll
  for (int s = 0; s < ST; ++s) load_x(s, s);
  float acc[NA][RT][MT][4];
#pragma unroll
  for (int h = 0; h < NA; ++h)
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
  __shared__ __align__(8) uint64_t s_bar;
  const uint32_t bar = rd_smem(&s_bar);
  if constexpr (S > 1) {
    if (blockIdx.y == 0 && tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((uint32_t)((S - 1) * NW * RT * MT * 512)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  uint32_t my_e = 0xFFFFFFFFu, nxt = 0xFFFFFFFFu;
  int ep = 0;
  if constexpr (C12) {
    my_e = rd_lde(esc + (size_t)gw * 32 + lane);
    nxt = __shfl_sync(0xffffffffu, my_e, 0);
  }
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
        b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
      }
      uint32_t A[RT][NA * 16];
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        if constexpr (!C12) {
#pragma unroll
          for (int l = 0; l < NL; ++l) {
            A[j][4 * l + 0] = (uint32_t)w[s][j][l].x; A[j][4 * l + 1] = (uint32_t)w[s][j][l].y;
            A[j][4 * l + 2] = (uint32_t)w[s][j][l].z; A[j][4 * l + 3] = (uint32_t)w[s][j][l].w;
          }
        } else {
#pragma unroll
          for (int h = 0; h < NA; ++h) {
            const int4* u = &w[s][j][3 * h];
            const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
            rd_dec((uint32_t)u[0].x, (uint32_t)u[0].y, (uint32_t)u[2].x, t0, t1, A[j] + 16 * h + 0);
            rd_dec((uint32_t)u[0].z, (uint32_t)u[0].w, (uint32_t)u[2].y, t0, t1, A[j] + 16 * h + 4);
            rd_dec((uint32_t)u[1].x, (uint32_t)u[1].y, (uint32_t)u[2].z, t0, t1, A[j] + 16 * h + 8);
            rd_dec((uint32_t)u[1].z, (uint32_t)u[1].w, (uint32_t)u[2].w, t0, t1, A[j] + 16 * h + 12);
          }
        }
      }
      if (si + ST < KU) load(s, si + ST);
      rd_order_point(m, out);
      if constexpr (C12) {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const uint32_t useq = (uint32_t)(si * RT + j);
          if ((nxt >> 18) == useq) {
            do {
              if (lane == (int)((nxt >> 13) & 31u)) rd_patch<NA * 16>(A[j], nxt);
              ++ep;
              nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
            } while ((nxt >> 18) == useq);
          }
        }
      }
      if constexpr (QO) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int h = 0; h < NA; ++h)
                rd_mma(acc[h][j][n], A[j][16 * h + 4 * q], A[j][16 * h + 4 * q + 1], A[j][16 * h + 4 * q + 2], A[j][16 * h + 4 * q + 3], b[n][2 * q], b[n][2 * q + 1]);
      } else {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int h = 0; h < NA; ++h)
                rd_mma(acc[h][j][n], A[j][16 * h + 4 * q], A[j][16 * h + 4 * q + 1], A[j][16 * h + 4 * q + 2], A[j][16 * h + 4 * q + 3], b[n][2 * q], b[n][2 * q + 1]);
            }
      }
    }
  }
  if constexpr (LATE == 4) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if constexpr (LATE == 1) {
    if (tid == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  [[maybe_unused]] __shared__ float pn_s[LATE == 2 ? 8 : 1];
  float pq0 = 0.f, pq1 = 0.f;
  if constexpr (LATE == 2) { if (tid < 8) pn_s[tid] = 0.f; }
  constexpr int NI1 = RT * MT * 32;
  constexpr int NI = WR * NI1;
  float4* part = reinterpret_cast<float4*>(smem);
  auto partial = [&](int j, int n) {
    float4 r4 = make_float4(acc[0][j][n][0], acc[0][j][n][1], acc[0][j][n][2], acc[0][j][n][3]);
    if constexpr (NA == 2) { r4.x += acc[1][j][n][0]; r4.y += acc[1][j][n][1]; r4.z += acc[1][j][n][2]; r4.w += acc[1][j][n][3]; }
    return r4;
  };
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) {
        if constexpr (FMT >= 2) out[(size_t)tok * ldo + row] = vv[c];
        else if constexpr (LATE == 3 || LATE == 4 || LATE == 6) {
          const float zb = __bfloat162float(__float2bfloat16_rn(vv[c]));
          out[(size_t)tok * ldo + row] = __float2bfloat16_rn(pnw[(size_t)tok * ldo + row] / (1.f + __expf(-zb)));
        }
        else if constexpr (LATE == 2) {
          const float zb = __bfloat162float(__float2bfloat16_rn(vv[c]));
          out[(size_t)tok * ldo + row] = __float2bfloat16_rn(zb * pwv[tile][c >> 1]);
          if (c & 1) pq1 += zb * zb; else pq0 += zb * zb;
        } else out[(size_t)tok * ldo + row] = __float2bfloat16_rn(vv[c]);
      }
    }
  };
  if constexpr (S == 1) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n) part[(size_t)warp * NI1 + (j * MT + n) * 32 + lane] = partial(j, n);
    __syncthreads();
    if constexpr (LATE == 3 || LATE == 4 || LATE == 5) {
      if (tid == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
      __syncthreads();
    }
    if constexpr (LATE == 6) {
      if (tid == 0) { const unsigned* dn_ = reinterpret_cast<const unsigned*>(pnss); unsigned v_; do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v_) : "l"(dn_) : "memory"); if (v_ < 32u) __nanosleep(32); } while (v_ < 32u); }
      __syncthreads();
    }
    for (int idx = tid; idx < NI; idx += 32 * NW) {
      const int o = idx / NI1 + 0, i1 = idx % NI1;
      float4 v = part[(size_t)o * NI1 + i1];
#pragma unroll
      for (int p = 1; p < WK; ++p) {
        const float4 u = part[(size_t)(p * WR + o) * NI1 + i1];
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      emit(idx, v);
    }
  } else {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    const int rank = blockIdx.y;
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const size_t slot = ((size_t)(rank * NW + warp) * NI1) + (j * MT + n) * 32 + lane;
        const float4 v = partial(j, n);
        if (rank == 0) part[slot] = v;
        else rd_st_async(rd_mapa(rd_smem(part + slot), 0), v, rd_mapa(bar, 0));
      }
    if (rank != 0) return;
    __syncthreads();
    while (!rd_mbar_try(bar)) {}
    if constexpr (LATE == 3 || LATE == 4 || LATE == 5) {
      if (tid == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
      __syncthreads();
    }
    if constexpr (LATE == 6) {
      if (tid == 0) { const unsigned* dn_ = reinterpret_cast<const unsigned*>(pnss); unsigned v_; do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v_) : "l"(dn_) : "memory"); if (v_ < 32u) __nanosleep(32); } while (v_ < 32u); }
      __syncthreads();
    }
    for (int idx = tid; idx < NI; idx += 32 * NW) {
      const int o = idx / NI1, i1 = idx % NI1;
      float4 v = part[(size_t)o * NI1 + i1];
      for (int p = 1; p < S * WK; ++p) {
        const float4 u = part[(size_t)(p * WR + o) * NI1 + i1];
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      emit(idx, v);
    }
  }
  if constexpr (LATE == 2) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      pq0 += __shfl_xor_sync(0xffffffffu, pq0, o);
      pq1 += __shfl_xor_sync(0xffffffffu, pq1, o);
    }
    if (lane < 4) {
      if (2 * lane < m) atomicAdd(&pn_s[2 * lane], pq0);
      if (2 * lane + 1 < m) atomicAdd(&pn_s[2 * lane + 1], pq1);
    }
    __syncthreads();
    if (tid < m) atomicAdd(pnss + tid * 16 + (blockIdx.x & 15), pn_s[tid]);
  }
  if constexpr (LATE == 6) {
    __syncthreads();
    if (tid == 0) {
      unsigned* ctr_ = reinterpret_cast<unsigned*>(pnss);
      if (atomicAdd(ctr_ + 1, 1u) == gridDim.x - 1) {
        ctr_[0] = 0u;
        ctr_[1] = 0u;
        __threadfence();
      }
    }
  }
}

template <int FMT, int MT, int RT, int ST, int WK, int S, int NC = 0, int KC = 0, int WR = 1, int QO = 0, int LATE = 0>
static int rd_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t01, int64_t u01, int m, int N, int K, int ldo, int pdl_pf, int minsmem, int64_t pnw, int64_t pnss) {
  const int pdl = pdl_pf & 1, pf = pdl_pf >> 8;
  auto kern = rd_gemv<FMT, MT, RT, ST, WK, S, NC, KC, WR, QO, LATE>;
  if ((NC && N != NC) || (KC && K != KC)) return -4;
  if (N % (WR * RT * 16) || K % (64 * S * WK) || (K / (64 * S * WK)) % ST || m < 1 || m > 8 * MT) return -2;
  size_t sm = (size_t)(S > 1 ? S * WK * WR : WK * WR) * RT * MT * 32 * sizeof(float4);
  if (minsmem > 0 && (size_t)minsmem > sm) sm = minsmem;
  if (sm > 200 * 1024) return -3;
  if (sm > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
  if (minsmem > 0) cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  int nat = 0;
  lc.gridDim = dim3(N / (WR * RT * 16), S, 1);
  lc.blockDim = dim3(32 * WK * WR, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = at::cuda::getCurrentCUDAStream();
  if (S > 1) {
    at[nat].id = cudaLaunchAttributeClusterDimension;
    at[nat].val.clusterDim.x = 1;
    at[nat].val.clusterDim.y = S;
    at[nat].val.clusterDim.z = 1;
    ++nat;
  }
  if (pdl) {
    at[nat].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[nat].val.programmaticStreamSerializationAllowed = 1;
    ++nat;
  }
  lc.attrs = at;
  lc.numAttrs = nat;
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc),
                     (uint32_t)((uint64_t)t01 & 0xffffffffu), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)((uint64_t)u01 & 0xffffffffu), (uint32_t)((uint64_t)u01 >> 32), m, N, K, ldo, pf, reinterpret_cast<const float*>(pnw), reinterpret_cast<float*>(pnss));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int64_t rd_launch(int64_t id, int64_t wp, int64_t x, int64_t out, int64_t esc, int64_t t01, int64_t u01, int64_t m, int64_t N, int64_t K, int64_t ldo, int64_t pdl, int64_t minsmem, int64_t pnw, int64_t pnss) {
  switch (id) {
// __RDCASES__
    default: return -99;
  }
}
'''
_RD_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
RD_ON = os.environ.get("OKC_RD_LAYER", "1") == "1"
RD_USE = set(os.environ.get("OKC_RD_USE", "qkv_gate,o,pooler,unpooler,router").split(","))
RD_BUCKETS = set(int(v) for v in os.environ.get("OKC_RD_BUCKETS", "8,16").split(","))
RD_USE16 = set(os.environ.get("OKC_RD_USE16", "o,unpooler").split(","))
RD_MINSMEM = {k: int(v) for k, v in (e.split(":") for e in os.environ.get("OKC_RD_MINSMEM", "").split(",") if e)}
RD_LAYER_PLAN = {
    ("qkv_gate", 2304, 8): (1, 1, 2, 4, 4),
    ("o", 8192, 8): (1, 1, 2, 2, 2), ("o", 8192, 16): (1, 1, 2, 2, 2),
    ("pooler", 4096, 8): (1, 1, 2, 4, 2), ("pooler", 4096, 16): (1, 1, 2, 8, 1),
    ("unpooler", 1024, 8): (0, 1, 2, 16, 2), ("unpooler", 8192, 16): (1, 1, 2, 2, 2),
    ("router", 256, 8): (2, 1, 4, 4, 8), ("router", 256, 16): (2, 1, 2, 8, 4),
}
RD_PF = {k: int(v) for k, v in (e.split("=") for e in os.environ.get("OKC_RD_PF", "").split(",") if e)}
_RD_MT = {7: 1, 8: 1, 16: 2}
_RD_EXT = None
RD_ALTS = [(1, 1, 4, 4, 2), (1, 1, 4, 2, 4), (1, 1, 4, 8, 1), (1, 1, 2, 2, 8), (1, 1, 2, 4, 1), (1, 1, 4, 2, 1), (1, 1, 2, 2, 1), (1, 1, 2, 4, 2), (1, 1, 4, 4, 2),
           (1, 1, 2, 16, 2), (0, 1, 2, 16, 2), (1, 1, 2, 8, 2), (2, 1, 2, 4, 8), (2, 1, 4, 4, 8), (2, 1, 2, 8, 4)]
GATE_SPLIT = os.environ.get("OKC_GATE_SPLIT", "1") == "1"
RD_B7 = True  # the 8-token plan (bucket 7) of the sliced unpooler: lossless 12-bit weights (the 1-token plan keeps raw bf16); verify 1: -1.0% of the load (5 seeds, exp_cl7), bit-identical output
RD_LAYER_PLAN[("unpooler", 1024, 7)] = (1, 1, 2, 16, 2)
RD_LAYER_PLAN[("qkv_gate", 1280, 8)] = RD_LAYER_PLAN[("qkv_gate", 2304, 8)]
RD_LAYER_PLAN[("gate", 1024, 8)] = RD_LAYER_PLAN[("qkv_gate", 2304, 8)]
def _rd_units(w):
    """bf16 [N, K] -> int16-pair words [R, C, 4 q, 32 lanes, 4] in mma A-fragment order (R = N / 16 row tiles, C = K / 64 chunks): lane (g, t) holds rows g, g + 8 and columns 16 t .. 16 t + 15 of its chunk."""
    n, k = w.shape
    r_tiles, chunks = n // 16, k // 64
    wp = w.contiguous().view(r_tiles, 16, chunks, 64).permute(0, 2, 1, 3)
    ar = lambda size, shape: torch.arange(size, device=w.device).view(shape)
    g, t, q, aa, e = ar(8, (8, 1, 1, 1, 1)), ar(4, (1, 4, 1, 1, 1)), ar(4, (1, 1, 4, 1, 1)), ar(4, (1, 1, 1, 4, 1)), ar(2, (1, 1, 1, 1, 2))
    rows = g + 8 * (aa & 1)
    cols = 16 * t + 4 * q + 2 * (aa >> 1) + e
    return wp[:, :, rows, cols].reshape(r_tiles, chunks, 32, 4, 8).permute(0, 1, 3, 2, 4).contiguous()
def _rd_stream_index(n, k, rt, wk, s, dev, wr=1):
    """[stage][warp gw = (by * GX + bx) * NW + warp][row tile j] -> (row tile, 64-column chunk); NW = WR * WK warps per CTA, warp = wk_i * WR + wr_i"""
    r_tiles, chunks = n // 16, k // 64
    ku = chunks // (s * wk)
    nw = wk * wr
    gx = r_tiles // (rt * wr)
    g_total = gx * s * nw
    gw = torch.arange(g_total, device=dev)
    grp, warp = gw // nw, gw % nw
    bx, by = grp % gx, grp // gx
    wk_i, wr_i = warp // wr, warp % wr
    st, jj = torch.arange(ku, device=dev), torch.arange(rt, device=dev)
    r_idx = ((bx * wr + wr_i) * rt).view(1, -1, 1) + jj.view(1, 1, -1) + 0 * st.view(-1, 1, 1)
    c_idx = (by * wk + wk_i).view(1, -1, 1) * ku + st.view(-1, 1, 1) + 0 * jj.view(1, 1, -1)
    return r_idx, c_idx, ku, gx, g_total
def _rd_c12(units):
    v = units.view(torch.int16).to(torch.int32) & 0xFFFF
    lo, sign, eh = v & 255, v >> 15, (v >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    base = int(max(range(121), key=lambda b: int(hist[b:b + 8].sum())))
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    pos = torch.tensor(_RD_SIGN_POS, device=v.device)
    code = ((d << (4 * torch.arange(8, device=v.device))) + (sign << pos)).sum(-1)
    lw = (lo.view(*lo.shape[:4], 2, 4) << (8 * torch.arange(4, device=v.device))).sum(-1)
    planes = [lw[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(*lw.shape[:2], 32, 4), lw[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(*lw.shape[:2], 32, 4), code.permute(0, 1, 3, 2)]
    er, ec, eq, el, ei = (~inwin).nonzero().unbind(1)
    return torch.stack(planes, dim=2).to(torch.int32), base, (er, ec, eq, el, ei, eh[er, ec, eq, el, ei] ^ base)
def _rd_pack(wl, fmt, rt, wk, s, wr=1):
    """Weight stream of one launch geometry (stage, warp, row tile, load, lane order): dict(wp, esc, t01), or None when fmt 1 cannot hold every weight exactly (escape list overflow).
    wl = [w] (fmt 0, 1) or [hi, lo] (fmt 2, the router's FP32 weights as two bf16 matrices)."""
    n, k = wl[0].shape
    units = [_rd_units(w) for w in wl]
    r_idx, c_idx, ku, gx, g_total = _rd_stream_index(n, k, rt, wk, s, wl[0].device, wr)
    if fmt != 1:
        return {"wp": torch.cat([u.view(torch.int32) for u in units], dim=2)[r_idx, c_idx].contiguous(), "esc": None, "t01": 0}
    data, base, (er, ec, eq, el, ei, xor7) = _rd_c12(units[0])
    esc = torch.full((g_total, 32), -1, dtype=torch.int32, device=wl[0].device)
    if er.numel():
        rtile, j = er // rt, er % rt
        bx, wr_i = rtile // wr, rtile % wr
        by, rem = ec // (wk * ku), ec % (wk * ku)
        wk_i, st = rem // ku, rem % ku
        gw = (by * gx + bx) * (wk * wr) + wk_i * wr + wr_i
        seq = st * rt + j
        if int(seq.max()) >= (1 << 14) - 1 or int(torch.bincount(gw, minlength=g_total).max()) > 32:
            return None
        order = torch.argsort(gw * (1 << 14) + seq)
        gs, ss = gw[order], seq[order]
        rank = torch.arange(len(gs), device=wl[0].device) - torch.searchsorted(gs, gs)
        reg = eq[order] * 4 + ei[order] // 2
        entry = (ss.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | ((ei[order] % 2).long() << 7) | xor7[order].long()
        esc[gs, rank] = torch.where(entry >= 2**31, entry - 2**32, entry).to(torch.int32)
    t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    return {"wp": data[r_idx, c_idx].contiguous(), "esc": esc, "t01": t0 | (t1 << 32)}
def _rd_layer_prepare(weights):
    global _RD_EXT
    from torch.utils.cpp_extension import load_inline
    c7 = lambda c: tuple(c) + (1, 0)[len(c) - 5:]
    cfgs = sorted({(c7(c)[0], _RD_MT[b], *c7(c)[1:], {"gate": 1, "gatez": 3, "gatey": 4, "gatex": 6, "gate5": 5}.get(layer, 0)) for (layer, _, b), c in RD_LAYER_PLAN.items()} | {(c7(c)[0], 1, *c7(c)[1:], 0) for c in RD_ALTS}
                  | {(f_, _RD_MT[b], *c7(c)[1:], 2) for (layer, _, b), c in RD_LAYER_PLAN.items() if layer == "pooler" and b == 8 for f_ in {c7(c)[0], 0}})
    cases = "\n".join(f"    case {i}: return rd_launch_t<{f}, {mt}, {rt}, {st}, {wk}, {sp}, 0, 0, {wr}, {qo}, {late}>(wp, x, out, esc, t01, u01, m, N, K, ldo, pdl, minsmem, pnw, pnss);" for i, (f, mt, rt, st, wk, sp, wr, qo, late) in enumerate(cfgs))
    src = _RD_SRC.replace("// __RDCASES__", cases)
    cpp_decl = "int64_t rd_launch(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);"
    rd_funcs = ["rd_launch"]
    cpp_decl = cpp_decl.replace("int64_t, int64_t);", "int64_t, int64_t, int64_t, int64_t);", 1)
    if RD_STAMP:  # (probe builds only) every rd grid records the time its last leader thread 0 finishes: __device__ g_rd_end[16] (atomicMax) keyed by the launch geometry
        kend = "  }\n}\n\ntemplate <int FMT, int MT, int RT, int ST, int WK, int S, int NC = 0, int KC = 0, int WR = 1, int QO = 0, int LATE = 0>\nstatic int rd_launch_t"
        kst = "__global__ void __launch_bounds__(32 * WK * WR) rd_gemv("
        assert src.count(kend) == 1 and src.count(kst) == 1
        src = src.replace(kend, "  }\n  if (tid == 0) { unsigned long long t_; asm volatile(\"mov.u64 %0, %globaltimer;\" : \"=l\"(t_)); const unsigned sl_ = (gridDim.x * 131u + blockDim.x * 17u + gridDim.y * 5u) % 61u; atomicMax(&g_rd_end[sl_], t_); g_rd_key[sl_] = (unsigned long long)gridDim.x * 100000ull + blockDim.x; }\n}\n\ntemplate <int FMT, int MT, int RT, int ST, int WK, int S, int NC = 0, int KC = 0, int WR = 1, int QO = 0, int LATE = 0>\nstatic int rd_launch_t", 1)
        src = src.replace("template <int FMT, int MT, int RT, int ST, int WK, int S, int NC = 0, int KC = 0, int WR = 1, int QO = 0, int LATE = 0>\n__global__", "__device__ unsigned long long g_rd_end[64], g_rd_key[64];\ntemplate <int FMT, int MT, int RT, int ST, int WK, int S, int NC = 0, int KC = 0, int WR = 1, int QO = 0, int LATE = 0>\n__global__", 1) if "template <int FMT, int MT, int RT, int ST, int WK, int S, int NC = 0, int KC = 0, int WR = 1, int QO = 0, int LATE = 0>\n__global__" in src else src.replace(kst, "__device__ unsigned long long g_rd_end[64], g_rd_key[64];\n" + kst, 1)
        src += "\nint64_t rd_stamps(int64_t out) { cudaMemcpyFromSymbol(reinterpret_cast<void*>(out), g_rd_end, 512, 0, cudaMemcpyDeviceToDevice); cudaMemcpyFromSymbol(reinterpret_cast<char*>(out) + 512, g_rd_key, 512, 0, cudaMemcpyDeviceToDevice); return 0; }\n"
        cpp_decl += " int64_t rd_stamps(int64_t);"
        rd_funcs.append("rd_stamps")
    _RD_EXT = load_inline(name="okc_layer_rd_" + _rd_hashlib.md5(src.encode()).hexdigest()[:8],
                          cpp_sources=cpp_decl,
                          cuda_sources=src, functions=rd_funcs, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    cfg_id = {c: i for i, c in enumerate(cfgs)}
    plans = {}
    for (layer, n, b), cfg in RD_LAYER_PLAN.items():
        fmt, rt, st, wk, sp, wr, qo = c7(cfg)
        src_layer, row0 = ("qkv_gate", 1280) if layer in ("gate", "gatez", "gatey", "gatex", "gate5") else ("o", 0) if layer in ("oz", "oy") else (layer, 0)
        w = weights[src_layer][row0:row0 + n]
        if layer == "router":
            hi = w.to(torch.bfloat16)
            wl = [hi.contiguous(), (w - hi.float()).to(torch.bfloat16).contiguous()]
        else:
            wl = [w]
        pk = _rd_pack(wl, fmt, rt, wk, sp, wr)
        if pk is None:
            pk, fmt = _rd_pack(wl, 0, rt, wk, sp, wr), 0
            if (0, _RD_MT[b], rt, st, wk, sp, wr, qo, {"gate": 1, "gatez": 3, "gatey": 4, "gatex": 6, "gate5": 5}.get(layer, 0)) not in cfg_id:
                continue
        cid = cfg_id[(fmt, _RD_MT[b], rt, st, wk, sp, wr, qo, {"gate": 1, "gatez": 3, "gatey": 4, "gatex": 6, "gate5": 5}.get(layer, 0))]
        cid_pn = cfg_id.get((fmt, _RD_MT[b], rt, st, wk, sp, wr, qo, 2)) if layer == "pooler" and b == 8 else None
        k = weights[src_layer].shape[1]
        esc = pk["esc"].data_ptr() if pk["esc"] is not None else 0
        out_dtype = torch.float32 if layer == "router" else torch.bfloat16
        def run(x, out, cid=cid, pk=pk, esc=esc, n=n, k=k, out_dtype=out_dtype, layer=layer, b=b, cid_pn=cid_pn):
            m = x.shape[0]
            if out is None:
                out = torch.empty((m, n), dtype=out_dtype, device=x.device)
            pn_ = cid_pn is not None and _PN_CTX["on"] and _PN_CTX["w"] is not None and _PN_CTX["ss"] is not None and m <= 8
            if pn_:
                _PN_CTX["used"] = True
            pnw_p, pnss_p = (_PN_CTX["w"].data_ptr(), _PN_CTX["ss"].data_ptr()) if pn_ else ((_ZH["gin"].data_ptr(), _ZH["ctr"].data_ptr()) if layer == "gatex" else (_ZH["gin"].data_ptr(), 0) if layer in ("gatez", "gatey") else (0, 0))
            rc = _RD_EXT.rd_launch(cid_pn if pn_ else cid, pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), esc, pk["t01"], 0, m, n, k, out.stride(0), (1 if proj_PDL else 0) | (RD_PF.get(layer, 0) << 8), RD_MINSMEM.get(layer, 0) if b == 16 else 0, pnw_p, pnss_p)
            if rc:
                raise RuntimeError(f"register-direct launch failed ({rc})")
            return out
        plans[(layer, n, b)] = run
    return plans
_LT_SRC = r'''// cublasLt candidates for out[m, n] = x[m, k] @ W[n, k]^T: the first `max_algos` algorithms of cublasLtMatmulAlgoGetHeuristic for two operand arrangements,
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <vector>

struct LtCfg {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t A, B, C;
  std::vector<cublasLtMatmulHeuristicResult_t> res;
  void* ws;
  size_t ws_bytes;
  cublasLtMatmulAlgo_t base;
  bool has_base = false;
};
static std::vector<LtCfg*> g_lt;
#define LTCK(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "cublasLt error ", (int)(x), " at ", #x)

int64_t lt_make(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t max_algos, int64_t ws_bytes) {
  auto* c = new LtCfg();
  c->ws_bytes = ws_bytes;
  cudaMalloc(&c->ws, ws_bytes);
  LTCK(cublasLtMatmulDescCreate(&c->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const bool is_row = layout % 2 == 1, is_packed = layout >= 2;
  cublasOperation_t ta = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N, tb = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
  LTCK(cublasLtMatmulDescSetAttribute(c->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LTCK(cublasLtMatmulDescSetAttribute(c->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (is_row) {
    LTCK(cublasLtMatrixLayoutCreate(&c->A, CUDA_R_16BF, m, k, k));
    LTCK(cublasLtMatrixLayoutCreate(&c->B, CUDA_R_16BF, is_packed ? k : n, is_packed ? n : k, is_packed ? n : k));
    LTCK(cublasLtMatrixLayoutCreate(&c->C, CUDA_R_16BF, m, n, n));
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    for (auto d : {c->A, c->B, c->C}) LTCK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
  } else {
    LTCK(cublasLtMatrixLayoutCreate(&c->A, CUDA_R_16BF, is_packed ? n : k, is_packed ? k : n, is_packed ? n : k));
    LTCK(cublasLtMatrixLayoutCreate(&c->B, CUDA_R_16BF, k, m, k));
    LTCK(cublasLtMatrixLayoutCreate(&c->C, CUDA_R_16BF, n, m, n));
  }
  cublasLtMatmulPreference_t pref;
  LTCK(cublasLtMatmulPreferenceCreate(&pref));
  LTCK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
  c->res.resize(max_algos);
  int got = 0;
  cublasLtHandle_t h = (cublasLtHandle_t)at::cuda::getCurrentCUDABlasLtHandle();
  LTCK(cublasLtMatmulAlgoGetHeuristic(h, c->op, c->A, c->B, c->C, c->C, pref, (int)max_algos, c->res.data(), &got));
  c->res.resize(got);
  g_lt.push_back(c);
  return (int64_t)g_lt.size() - 1;
}


static const cublasLtMatmulAlgoConfigAttributes_t kCfgAttr[9] = {CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                                  CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                                  CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};

std::vector<int64_t> lt_cfg(int64_t id, int64_t idx) {
  const cublasLtMatmulAlgo_t* a = &g_lt[id]->res[idx].algo;
  std::vector<int64_t> out;
  size_t sz;
  for (int i = 0; i < 9; ++i) {
    uint32_t v = 0;
    uint16_t v16 = 0;
    if (i >= 7) {
      v = cublasLtMatmulAlgoConfigGetAttribute(a, kCfgAttr[i], &v16, sizeof(v16), &sz) == CUBLAS_STATUS_SUCCESS ? v16 : 0xFFFFFFFFu;
    } else if (cublasLtMatmulAlgoConfigGetAttribute(a, kCfgAttr[i], &v, sizeof(v), &sz) != CUBLAS_STATUS_SUCCESS) {
      v = 0xFFFFFFFFu;
    }
    out.push_back((int64_t)v);
  }
  return out;
}

std::vector<int64_t> lt_tiles(int64_t id) {
  std::vector<int64_t> out;
  size_t s = 0;
  const cublasLtMatmulAlgo_t* a = g_lt[id]->has_base ? &g_lt[id]->base : &g_lt[id]->res[0].algo;
  if (cublasLtMatmulAlgoCapGetAttribute(a, CUBLASLT_ALGO_CAP_TILE_IDS, nullptr, 0, &s) != CUBLAS_STATUS_SUCCESS || s == 0) return out;
  std::vector<uint32_t> t(s / 4);
  cublasLtMatmulAlgoCapGetAttribute(a, CUBLASLT_ALGO_CAP_TILE_IDS, t.data(), s, &s);
  for (auto v : t) out.push_back(v);
  return out;
}

std::vector<int64_t> lt_apply(int64_t id, const std::vector<int64_t>& cfgs, int64_t max_keep) {
  LtCfg* c = g_lt[id];
  cublasLtHandle_t h = (cublasLtHandle_t)at::cuda::getCurrentCUDABlasLtHandle();
  if (!c->has_base) {
    c->base = c->res[0].algo;
    c->has_base = true;
  }
  const cublasLtMatmulAlgo_t base = c->base;
  std::vector<cublasLtMatmulHeuristicResult_t> kept;
  std::vector<int64_t> keep;
  for (size_t i = 0; i + 9 <= cfgs.size() && (int64_t)kept.size() < max_keep; i += 9) {
    cublasLtMatmulAlgo_t a = base;
    bool ok = true;
    for (int j = 1; j < 9 && ok; ++j) {
      uint32_t v = (uint32_t)cfgs[i + j];
      if (v == 0xFFFFFFFFu) continue;
      uint16_t v16 = (uint16_t)v;
      ok = j >= 7 ? cublasLtMatmulAlgoConfigSetAttribute(&a, kCfgAttr[j], &v16, sizeof(v16)) == CUBLAS_STATUS_SUCCESS : cublasLtMatmulAlgoConfigSetAttribute(&a, kCfgAttr[j], &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
    }
    if (!ok) continue;
    cublasLtMatmulHeuristicResult_t hr;
    if (cublasLtMatmulAlgoCheck(h, c->op, c->A, c->B, c->C, c->C, &a, &hr) != CUBLAS_STATUS_SUCCESS || hr.workspaceSize > c->ws_bytes) continue;
    kept.push_back(hr);
    keep.push_back((int64_t)(i / 9));
  }
  c->res = kept;
  return keep;
}

int64_t lt_count(int64_t id) { return (int64_t)g_lt[id]->res.size(); }

void lt_run(int64_t id, int64_t algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t layout) {
  LtCfg* c = g_lt[id];
  float alpha = 1.f, beta = 0.f;
  cublasLtHandle_t h = (cublasLtHandle_t)at::cuda::getCurrentCUDABlasLtHandle();
  const bool is_row = layout % 2 == 1;
  const void* a = is_row ? x.data_ptr() : w.data_ptr();
  const void* b = is_row ? w.data_ptr() : x.data_ptr();
  LTCK(cublasLtMatmul(h, c->op, &alpha, a, c->A, b, c->B, &beta, out.data_ptr(), c->C, out.data_ptr(), c->C, &c->res[algo].algo, c->ws, c->ws_bytes, at::cuda::getCurrentCUDAStream()));
}
'''
_LT_EXT = None
LT_ON = os.environ.get("OKC_LT_LAYER", "1") == "1"
_U = 0xFFFFFFFF
LT_LAYER_PLAN = {("qkv_gate", 128): [(1, [66, 92, 1, 0, 0, 0, 35, _U, _U]), (0, [66, 92, 1, 0, 0, 2, 35, _U, _U])],
                 ("qkv_gate", 256): [(1, [66, 134, 1, 0, 0, 2, 35, _U, _U]), (1, [66, 134, 1, 0, 0, 0, 35, _U, _U])]}
def _lt_cold_us(fn, flush, reps=15):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        flush.sum()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2], y
def _lt_layer_prepare(weights, ps):
    global _LT_EXT
    if not LT_LAYER_PLAN:
        return {}
    from torch.utils.cpp_extension import load_inline
    _LT_EXT = load_inline(name="okc_layer_lt_" + _rd_hashlib.md5(_LT_SRC.encode()).hexdigest()[:8], cpp_sources=_LT_SRC, functions=["lt_make", "lt_count", "lt_run", "lt_apply"],
                          extra_include_paths=["/usr/local/cuda/include"], extra_ldflags=["-L/usr/local/cuda/lib64", "-lcublasLt", "-lcudart"])
    flush = torch.ones(256 << 20 >> 2, dtype=torch.int32, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(321)
    plans = {}
    for (layer, m), cands in LT_LAYER_PLAN.items():
        w = weights[layer].contiguous()
        n, k = w.shape
        x = torch.randn((m, k), generator=gen, device="cuda").to(torch.bfloat16)
        exact = (x.double() @ w.double().T).float()
        t_old, _ = _lt_cold_us(lambda: _rd_prev_proj_forward(x, layer, n, ps), flush)
        best = None
        for layout, cfg in cands:
            cid = _LT_EXT.lt_make(m, n, k, layout, 1, 8 << 20)
            if not _LT_EXT.lt_apply(cid, [int(v) for v in cfg], 1):
                continue
            def run(x_, cid=cid, w=w, layout=layout, m=m, n=n):
                y = torch.empty((m, n), dtype=torch.bfloat16, device=x_.device)
                _LT_EXT.lt_run(cid, 0, x_, w, y, layout)
                return y
            try:
                t_new, y = _lt_cold_us(lambda: run(x), flush)
            except Exception:
                continue
            if ((y.float() - exact).norm() / exact.norm()).item() < 6e-3 and (best is None or t_new < best[0]):
                best = (t_new, run)
        print(f"[layer lt] {layer} m={m}: existing dispatch {t_old:.2f} us, pinned best {best[0] if best else float('nan'):.2f} us" + (" -> pinned" if best and best[0] < 0.98 * t_old else " -> existing"), file=__import__("sys").stderr, flush=True)
        if best is not None and (best[0] < 0.98 * t_old or (layer, m) in LT_FORCE):
            plans[(layer, m, n)] = best[1]
    return plans
_rd_prev_proj_forward = proj_forward
_GATE_PENDING = []
DEV_SKIP = ()
_DEV_BUF = {}
def proj_forward(x, layer, n, ps, out=None, prefetch=None):
    if (BP_TOKENS and x.shape[0] in BP_TOKENS and layer in BP_LAYERS and out is None and prefetch is None and ps.get('bp') is not None
            and (x.shape[0] > 8 or not _RO_CTX.get('sliding'))
            and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0):
        return bp_proj(x, layer, n, ps['bp'])
    if DEV_SKIP and layer in DEV_SKIP:
        key = (layer, n, str(x.dtype))
        if key not in _DEV_BUF:
            _DEV_BUF[key] = (0.5 * torch.randn((256, n), device=x.device)).to(torch.float32 if layer == "router" else torch.bfloat16)
        return _DEV_BUF[key][: x.shape[0]]
    rd = ps.get("rd")
    if (GATE_SPLIT and _RO_CTX.get("sliding") and rd and layer == "qkv_gate" and n == 2304 and out is None and prefetch is None and x.shape[0] <= 8 and "qkv_gate" in RD_USE and 8 in RD_BUCKETS
            and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0):
        run_qkv, run_gate = rd.get(("qkv_gate", 1280, 8)), rd.get(("gate", 1024, 8))
        if run_qkv is not None and run_gate is not None:
            qkv = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
            run_qkv(x, qkv[:, :1280])
            _GATE_PENDING.append((run_gate, x, qkv[:, 1280:]))
            return qkv
    lt = ps.get("lt") if LT_ON else None
    if lt and out is None and prefetch is None and x.dtype == torch.bfloat16 and x.is_contiguous():
        run = lt.get((layer, x.shape[0], n))
        if run is not None:
            return run(x)
    rd = ps.get("rd")
    if rd and prefetch is None and layer in RD_USE and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        m = x.shape[0]
        b = 8 if m <= 8 else 16 if m <= 16 else 0
        run = rd.get((layer, n, b)) if b in RD_BUCKETS and (b == 8 or layer in RD_USE16) else None
        if RD_B7 and m == 8 and layer == "unpooler" and rd.get((layer, n, 7)) is not None and 8 in RD_BUCKETS:
            run = rd[(layer, n, 7)]
        if run is not None and (out is None or (out.dtype == (torch.float32 if layer == "router" else torch.bfloat16) and out.stride(1) == 1)):
            return run(x, out)
    return _rd_prev_proj_forward(x, layer, n, ps, out, prefetch)
_RO_CTX = {}
from torch.utils.cpp_extension import load_inline
import torch
import torch.nn.functional as F
import sys
from torch.utils.cpp_extension import load_inline
import os as _os
bfp__SK2_DELAY = int(_os.environ.get("SK2_DELAY_ESC", "0"))
bfp_CUDA_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
#if __CUDA_ARCH__ >= 800
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
  return r;
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}
template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
@@MBAR@@
__device__ __noinline__ void okc_spin_trap() { asm volatile("trap;"); }
__device__ __forceinline__ void okc_spin_ge(const int* p, int target, int ns) {
  for (unsigned it = 0;; ++it) {
    if (*((volatile const int*)p) - target >= 0) return;
    if (ns > 0) __nanosleep(ns);
    if (it >= (1u << 24)) okc_spin_trap();
  }
}
@@BODY@@
"""
bfp_MBAR_HELPERS = r"""
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
#if __CUDA_ARCH__ >= 900
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
#else
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
#endif
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
#if __CUDA_ARCH__ >= 900
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
#else
  mbar_wait(bar, parity);
#endif
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(l2_pol_ef()) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}
#endif
"""
bfp_WG_HELPERS = r"""
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
"""
def bfp_wgmma_defs(bns):
    """Generate wgmma_call overloads for m64nBNk16 bf16 with A from registers."""
    out = []
    for bn in bns:
        nacc = bn // 2
        regs = ", ".join(f"%{i}" for i in range(nacc))
        a0 = nacc
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
        pi = a0 + 5
        out.append(f"""
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
  asm volatile("{{\\n"
      ".reg .pred p;\\n"
      "setp.ne.b32 p, %{pi}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "
      "{{{regs}}}, {{%{a0}, %{a0+1}, %{a0+2}, %{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n"
      "}}\\n"
      : {cons}
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}}""")
    return "\n".join(out)
bfp_TMA_SRC = r"""
template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
__global__ void __launch_bounds__((RG * WS + 1) * 32, 1)
skinny_tma_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                  OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
                  const int2* __restrict__ ptab, int pmax, uint32_t base4,
                  int M, int N, int Kp, int Kx, int splits, int nrg, int dist, int dg) {
  constexpr int NW = RG * WS;
  constexpr int NC = NW * 32;
  constexpr int TOK = MT * 8;
  constexpr int TOKP = TOK + 1;
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  constexpr int SLOT = NW * CHUNK;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  constexpr int XP = 4;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t full0 = sb, empty0 = sb + NSTAGE * 8, xbar0 = sb + 2 * NSTAGE * 8;
  const uint32_t ring = sb + 256;
  const int Kc = Kp / splits;
  const int XS = Kc + 8;
  const size_t x_off = WGM ? (size_t)((((sb + 256u + (uint32_t)(NSTAGE * SLOT)) + 1023u) & ~1023u) - sb)
                           : (size_t)256 + NSTAGE * SLOT;
  const size_t x_bytes = WGM ? (size_t)Kc * TOK * 2 : (((size_t)M * XS * 2 + 16 + 15) & ~(size_t)15);
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw + x_off);
  float* red = reinterpret_cast<float*>(smem_raw + x_off + x_bytes);
  int2* ptab_s = reinterpret_cast<int2*>(red + NW * 16 * TOKP + ((NW * 16 * TOKP) & 1));
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rb = blockIdx.x;
  const int sp = blockIdx.y;
  const int k0 = sp * Kc;
  const int S = Kp >> 4;
  const int NS = Kc / (16 * WS);
  const int nst = NS / KS;
  const char* wsrc = reinterpret_cast<const char*>(Wp) +
      (WS == 1 ? ((size_t)blockIdx.x * (S / KS) + (size_t)blockIdx.y * nst) : (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * nst) * SLOT;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NSTAGE; ++i) {
#if __CUDA_ARCH__ >= 900
      mbar_init(full0 + 8 * i, 1);
#else
      mbar_init(full0 + 8 * i, 32);
#endif
      mbar_init(empty0 + 8 * i, NW);
    }
    for (int i = 0; i < XP; ++i) mbar_init(xbar0 + 8 * i, NC);
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < NSTAGE && st < nst; ++st) {
      mbar_expect_tx(full0 + 8 * st, SLOT);
      bulk_g2s(ring + st * SLOT, wsrc + (size_t)st * SLOT, SLOT, full0 + 8 * st);
    }
#endif
  }
  if (!WGM && threadIdx.x < 4) reinterpret_cast<uint32_t*>(xs + M * XS)[threadIdx.x] = 0u;
  __syncthreads();
  if (warp == NW) {
#if __CUDA_ARCH__ >= 900
    const int st0 = NSTAGE < nst ? NSTAGE : nst;
#else
    const int st0 = 0;
#endif
    for (int st = st0; st < nst; ++st) {
      const int slot = st % NSTAGE;
      if (st >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
      const uint32_t dst = ring + slot * SLOT;
      const char* src = wsrc + (size_t)st * SLOT;
#if __CUDA_ARCH__ >= 900
      if (lane == 0) {
        mbar_expect_tx(full0 + 8 * slot, SLOT);
        bulk_g2s(dst, src, SLOT, full0 + 8 * slot);
      }
#else
      for (int off = lane * 16; off < SLOT; off += 512)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + off), "l"(src + off) : "memory");
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(full0 + 8 * slot) : "memory");
#endif
    }
    return;
  }
  const int rg = rb * RG + warp % RG;
  const int wsub = warp / RG;
  if (threadIdx.x == 0 && splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  if (COMP && dg < 2) {
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    const char* src = reinterpret_cast<const char*>(ptab + (size_t)cta * pmax);
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(ptab_s);
    for (int i = threadIdx.x; i < pmax / 2; i += NC)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + i * 16), "l"(src + i * 16) : "memory");
  }
  if (dg < 2) {
    const int kx0 = k0 % Kx;
    const int pch = Kc / 8 / XP;
    const uint32_t xs_s = (uint32_t)__cvta_generic_to_shared(xs);
    for (int p = 0; p < XP; ++p) {
      if constexpr (WGM) {
        for (int idx = threadIdx.x; idx < TOK * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);
          const uint32_t dst = xs_s + (uint32_t)((((c >> 3) * TOK + t) << 7) + ((((c & 7) ^ (t & 7))) << 4));
          const __nv_bfloat16* src = x + (size_t)(t < M ? t : 0) * Kx + kx0 + c * 8;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < M ? 16 : 0) : "memory");
        }
      } else {
        for (int idx = threadIdx.x; idx < M * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                       "r"(xs_s + (uint32_t)((t * XS + c * 8) * 2)), "l"(x + (size_t)t * Kx + kx0 + c * 8) : "memory");
        }
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(xbar0 + 8 * p) : "memory");
    }
  }
  int xp_ready = -1;
  const int kpart = Kc / XP;
  float acc[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float wacc[WGM ? TOK / 2 : 1];
#pragma unroll
  for (int q = 0; q < (WGM ? TOK / 2 : 1); ++q) wacc[q] = 0.f;
  uint32_t afrag[2][4];
  const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(xs);
  const int lrow = lane & 7, lmat = lane >> 3;
  const int kw0 = wsub * NS * 16;
  const uint32_t zero_row = xs_base + (uint32_t)(M * XS * 2);
  uint32_t xs_row[MT];
  uint32_t xs_adv[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int t = j * 8 + lrow;
    xs_row[j] = t < M ? xs_base + (uint32_t)((t * XS + kw0 + lmat * 8) * 2) : zero_row;
    xs_adv[j] = t < M ? 32u : 0u;
  }
  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    {
      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;
      if (need > xp_ready && dg < 2) {
        mbar_wait(xbar0 + 8 * need, 0);
        xp_ready = need;
#if __CUDA_ARCH__ >= 900
        if constexpr (WGM) fence_async_smem();
#endif
      }
    }
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    constexpr int NL = CHUNK / 512;
    uint4 wr[NL];
    {
      const uint32_t src = ring + slot * SLOT + warp * CHUNK + lane * 16;
#pragma unroll
      for (int q = 0; q < NL; ++q)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wr[q].x), "=r"(wr[q].y), "=r"(wr[q].z), "=r"(wr[q].w) : "r"(src + q * 512));
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    if (dg == 3) {
      if (wr[0].x == 0x9e3779b9u && wr[NL - 1].w == 0x7f4a7c15u) acc[0][0] += 1.f;
      continue;
    }
    if constexpr (!COMP && HL) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 h0 = wr[2 * j2], l0 = wr[2 * j2 + 1], h1 = wr[2 * j2 + 2], l1 = wr[2 * j2 + 3];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], h0.x, h0.y, h0.z, h0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], l0.x, l0.y, l0.z, l0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], h1.x, h1.y, h1.z, h1.w, b[j][2], b[j][3]);
          mma_bf16(acc[j], l1.x, l1.y, l1.z, l1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (!COMP) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 a0 = wr[j2], a1 = wr[j2 + 1];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], a0.x, a0.y, a0.z, a0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], a1.x, a1.y, a1.z, a1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (WGM) {
#if __CUDA_ARCH__ >= 900
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        const int kl = kw0 + (st * KS + u * 4) * 16;
        const uint32_t xt = xs_base + (uint32_t)((kl >> 6) * TOK * 128);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t* af = afrag[j & 1];
          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),
                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),
                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);
#pragma unroll
          for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
          wg_fence();
          wgmma_bn<TOK>(wacc, af[0], af[1], af[2], af[3], make_desc_sw128(xt + j * 32));
          wg_commit();
          wg_wait<1>();
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
        }
      }
#else
      const int g8 = lane >> 2, t8 = lane & 3;
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        const int kl = kw0 + (st * KS + u * 4) * 16;
        const unsigned char* tile = reinterpret_cast<const unsigned char*>(xs) + (kl >> 6) * TOK * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t af[4];
          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),
                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),
                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);
#pragma unroll
          for (int jj = 0; jj < MT; ++jj) {
            const int tok = jj * 8 + g8;
            const unsigned char* row = tile + tok * 128;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (((2 * j) ^ (tok & 7)) << 4) + 4 * t8);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (((2 * j + 1) ^ (tok & 7)) << 4) + 4 * t8);
            mma_bf16(wacc + 4 * jj, af[0], af[1], af[2], af[3], b0, b1);
          }
        }
      }
#endif
    } else {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        uint32_t a[16];
        decode8(L0.x, L0.y, C.x, base4, a + 0);
        decode8(L0.z, L0.w, C.y, base4, a + 4);
        decode8(L1.x, L1.y, C.z, base4, a + 8);
        decode8(L1.z, L1.w, C.w, base4, a + 12);
        const int s = st * KS + u * 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t b[MT][4];
#pragma unroll
          for (int j = 0; j < MT; ++j)
            ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)(s + 2 * h), b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            const uint32_t* a0 = a + 8 * h;
            mma_bf16(acc[j], a0[0], a0[1], a0[2], a0[3], b[j][0], b[j][1]);
            mma_bf16(acc[j], a0[4], a0[5], a0[6], a0[7], b[j][2], b[j][3]);
          }
        }
      }
    }
  }
#if __CUDA_ARCH__ >= 900
  if constexpr (WGM) {
    wg_wait<0>();
#pragma unroll
    for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
  }
#endif
  if constexpr (WGM) {
#pragma unroll
    for (int j = 0; j < MT; ++j) { acc[j][0] = wacc[4 * j]; acc[j][1] = wacc[4 * j + 1]; acc[j][2] = wacc[4 * j + 2]; acc[j][3] = wacc[4 * j + 3]; }
  }
  if (dg >= 1) {
    if (acc[0][0] == 1.2345e-30f) out[threadIdx.x] = cvt_out<OutT>(acc[0][1]);
    return;
  }
  {
    const int g = lane >> 2, t = lane & 3;
    float* r = red + warp * 16 * TOKP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      r[g * TOKP + j * 8 + 2 * t] = acc[j][0];
      r[g * TOKP + j * 8 + 2 * t + 1] = acc[j][1];
      r[(g + 8) * TOKP + j * 8 + 2 * t] = acc[j][2];
      r[(g + 8) * TOKP + j * 8 + 2 * t + 1] = acc[j][3];
    }
  }
  if constexpr (COMP) {
    mbar_wait(xbar0 + 8 * (XP - 1), 0);
    named_bar(1, NC);
    const int cnt = ptab_s[0].x;
    for (int p = 1 + warp; p <= cnt; p += NW) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16, kl = e.x & 0xFFFF;
      const float d = __int_as_float(e.y);
      float* r = red + ((rl >> 4) * 16 + (rl & 15)) * TOKP;
      for (int t = lane; t < M; t += 32) {
        float xv;
        if constexpr (WGM) {
          const int c = kl >> 3;
          xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              reinterpret_cast<const unsigned char*>(xs) + (((c >> 3) * TOK + t) << 7) + (((c & 7) ^ (t & 7)) << 4) + (kl & 7) * 2));
        } else {
          xv = __bfloat162float(xs[t * XS + kl]);
        }
        atomicAdd(r + t, xv * d);
      }
    }
  }
  named_bar(1, NC);
  const int rows = RG * 16;
  const int row0 = rb * rows;
  if (splits == 1) {
    for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
      int t = idx / rows, rr = idx - t * rows;
      int grp = rr >> 4, r16 = rr & 15;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
      out[(size_t)t * N + row0 + rr] = cvt_out<OutT>(v);
    }
    return;
  }
  for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
    int t = idx / rows, rr = idx - t * rows;
    int grp = rr >> 4, r16 = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
    __stcg(ws + ((size_t)sp * M + t) * N + row0 + rr, v);
  }
  __threadfence();
  named_bar(1, NC);
  __shared__ int s_last;
  if (threadIdx.x == 0) {
    const int old = atomicAdd(counters + rb, 1);
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      okc_spin_ge(counters + rb, target, 20);
    }
  }
  named_bar(1, NC);
  if (dist || s_last) {
  __threadfence();
  {
    const int r4n = rows / 4;
    const int nch = M * r4n;
    const int c_lo = dist ? (int)(((long long)sp * nch) / splits) : 0;
    const int c_hi = dist ? (int)(((long long)(sp + 1) * nch) / splits) : nch;
    for (int c0 = c_lo + threadIdx.x; c0 < c_hi; c0 += 2 * NC) {
      float4 acc4[2];
      int tt[2], rr[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = c0 + u * NC;
        tt[u] = c / r4n; rr[u] = (c - tt[u] * r4n) * 4;
        acc4[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      for (int q = 0; q < splits; q += 4) {
        float4 v[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            v[u][qq] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c0 + u * NC < c_hi && q + qq < splits)
              v[u][qq] = __ldcg(reinterpret_cast<const float4*>(ws + ((size_t)(q + qq) * M + tt[u]) * N + row0 + rr[u]));
          }
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            acc4[u].x += v[u][qq].x; acc4[u].y += v[u][qq].y; acc4[u].z += v[u][qq].z; acc4[u].w += v[u][qq].w;
          }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (c0 + u * NC < c_hi) {
          OutT* o = out + (size_t)tt[u] * N + row0 + rr[u];
          o[0] = cvt_out<OutT>(acc4[u].x); o[1] = cvt_out<OutT>(acc4[u].y);
          o[2] = cvt_out<OutT>(acc4[u].z); o[3] = cvt_out<OutT>(acc4[u].w);
        }
      }
    }
  }
  }
}
template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
static void launch_tma(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out,
                       at::Tensor& ws, at::Tensor& counters, const at::Tensor& ptab, int64_t pmax,
                       int64_t base4, int M, int N, int Kp, int Kx, int splits, int nrg, int dg) {
  constexpr int NW = RG * WS;
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  int Kc = Kp / splits;
  size_t x_bytes = WGM ? (size_t)Kc * MT * 8 * 2 + 1024 : (((size_t)M * (Kc + 8) * 2 + 16 + 15) & ~(size_t)15);
  size_t smem = 256 + (size_t)NSTAGE * NW * CHUNK + x_bytes + (size_t)NW * 16 * (MT * 8 + 1) * 4 + 8 + (size_t)pmax * 8;
  auto kern = skinny_tma_kernel<MT, RG, WS, KS, NSTAGE, COMP, HL, WGM, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  dim3 grid(N / (RG * 16), splits);
  int dev = 0, nsm = 0, per_sm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NW + 1) * 32, smem);
  const int dist = (int)(grid.x * grid.y) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, (NW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4,
      M, N, Kp, Kx, splits, nrg, dist, dg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void @@TMA_NAME@@(at::Tensor Wp, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
                at::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@TMA_DISPATCH@@
  TORCH_CHECK(false, "skinny_tma: no config");
}
"""
bfp_MAP_SRC = r"""
#include <cudaTypedefs.h>
#include <cstring>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(l2_pol_el()) : "memory");
}
#endif
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
  return mp;
}
static CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
"""
bfp_GEMM_SRC = r"""
@@WGMMA_SS_DEFS@@
template <int NWG, int BN, int STAGES, bool AS, typename OutT>
__global__ void __launch_bounds__(NWG * 128 + 128, 1)
gemm90_kernel(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
              const uint8_t* __restrict__ Wst,
              OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
              int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  constexpr int NT = NWG * 128;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t bars = sbase + STAGES * ST_BYTES;
  const uint32_t full0 = bars, empty0 = bars + 8 * STAGES;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y;
  const int nkb_all = Kp >> 6;
  const int kb0 = (int)(((long long)sp * nkb_all) / splits);
  const int kb1 = (int)(((long long)(sp + 1) * nkb_all) / splits);
  const int nkb = kb1 - kb0;
  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  }
  __syncthreads();
  if (warp >= NWG * 4) {
    if (warp == NWG * 4 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
      for (int i = 0; i < nkb; ++i) {
        const int slot = i % STAGES;
        if (i >= STAGES) mbar_wait(empty0 + 8 * slot, ((i / STAGES) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
        const int kg = (kb0 + i) * 64;
        if constexpr (AS)
          bulk_g2s(sbase + slot * ST_BYTES, Wst + ((size_t)rb * nkb_all + kb0 + i) * A_BYTES, A_BYTES, full0 + 8 * slot);
        else
          tma_load_2d_ef(sbase + slot * ST_BYTES, &mapA, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST_BYTES + A_BYTES, &mapB, full0 + 8 * slot, kg % Kx, 0);
      }
    }
    return;
  }
  const int wg = warp >> 2;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t a_st = sbase + slot * ST_BYTES + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST_BYTES + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j)
      wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
  const int g = lane >> 2, t4 = lane & 3;
  const int row_w = rb * BM + (warp & 3) * 16 + wg * 64;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < M) {
        out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < M) {
        out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + (size_t)(rb * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  __threadfence();
  named_bar(1, NT);
  if (tid == 0) {
    int old = atomicAdd(counters + rb, 1);
    int target = (old / splits + 1) * splits;
    okc_spin_ge(counters + rb, target, 32);
  }
  named_bar(1, NT);
  __threadfence();
  const int j0 = (int)(((long long)sp * (NACC / 4)) / splits);
  const int j1 = (int)(((long long)(sp + 1) * (NACC / 4)) / splits);
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)rb * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s.x += v0.x + v1.x + v2.x + v3.x; s.y += v0.y + v1.y + v2.y + v3.y;
      s.z += v0.z + v1.z + v2.z + v3.z; s.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < M) {
      out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(s.x);
      out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(s.z);
    }
    if (t0 + 1 < M) {
      out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(s.y);
      out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s.w);
    }
  }
}
template <int NWG, int BN, int STAGES, bool AS, typename OutT>
static void launch_gemm90(const at::Tensor& W, const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                          at::Tensor& counters, int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  size_t smem = 1024 + (size_t)STAGES * (BM * 128 + BN * 128) + 16 * STAGES + 64;
  auto kern = gemm90_kernel<NWG, BN, STAGES, AS, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr_done = true;
  }
  CUtensorMap mA = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)Kx, BN);
  dim3 grid(N / BM, splits);
  kern<<<grid, NWG * 128 + 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mA, mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      M, N, Kp, Kx, splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gemm90(at::Tensor W, at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@GEMM_DISPATCH@@
  TORCH_CHECK(false, "gemm90: no config");
}
"""
bfp_SK2_SRC = r"""
#ifndef SK2_DELAY_ESC
#define SK2_DELAY_ESC 0
#endif
#if SK2_DELAY_ESC
__device__ __forceinline__ void sk2_wait_dbg(uint32_t bar, uint32_t parity) {
  unsigned long long t0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  uint32_t ok = 0;
  for (;;) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(1000u) : "memory");
    if (ok) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (t - t0 > 2000000000ull) {
      printf("sk2 ring wedged: block %d warp %d bar 0x%x parity %u\n", (int)blockIdx.x, (int)(threadIdx.x >> 5), bar, parity);
      __trap();
    }
  }
}
#define SK2_WAIT(bar, par) sk2_wait_dbg((bar), (par))
#else
#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#endif
#ifndef SK2_NESC
#define SK2_NESC 3
#endif
static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
#ifndef SK2_DIAG
#define SK2_DIAG 0
#endif
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK, bool FUSE>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg, const uint8_t* __restrict__ Wsr, float* __restrict__ outr,
           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {
#if __CUDA_ARCH__ >= 900
  const int dgv = SK2_DIAG ? dg : 0;
  auto gtime = []() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; };
  const unsigned other_cta = CL > 1 ? 1u : gridDim.x / 2;
  const bool trace = (dgv & 32) && dbg != nullptr && (blockIdx.x == 0 || blockIdx.x == other_cta);
  unsigned long long* tr = trace ? dbg + (blockIdx.x == 0 ? 0 : 4096) : nullptr;
  const unsigned long long t_start = (dgv & 32) ? gtime() : 0ull;
  if (trace && threadIdx.x == 0) tr[0] = t_start;
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);
  const int gs0 = (crank * tst) / CL;
  const int nst = ((crank + 1) * tst) / CL - gs0;
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;
  constexpr int NSTR = FUSE ? 4 : 0;
  constexpr int WBYR = NW * 2048;
  static_assert(!FUSE || (COMP && CL == 1 && UPW == 1 && UPS == 8 && WBYR <= WBY), "sk2 fused: pooler-like config only");
  const int rt = cta >> 2, rq = cta & 3;
  const uint8_t* wsr = FUSE ? Wsr + (size_t)rt * WBYR : nullptr;
  const int nstt = nst + NSTR;
  const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL == 1)
      for (int i = 1; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!(dgv & 4))
      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
    if (COMP) {
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) {
        if (i >= P) mbar_init(full0 + 8 * i, 1);
        mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0));
      }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NW) {
    if (lane == 0) {
      for (int st = P; st < nstt; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        if (trace) tr[16 + 3 * st] = gtime();
        const uint32_t s0 = sbase + slot * SST;
        if (!FUSE || st < nst) {
          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
        } else {
          const int gsr = rq * NSTR + (st - nst);
          mbar_expect_tx(full0 + 8 * slot, XBYr + WBYR);
          bulk_g2s(s0 + XBY, wsr + (size_t)gsr * (32 * WBYR), WBYR, full0 + 8 * slot);
          tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, gsr * UPS);
        }
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      int pe = 1;
      for (int st = 0; st < nstt; ++st) {
        const int slot = st % NSTAGE;
        if (FUSE && st >= nst) {
          SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
#if SK2_DELAY_ESC
        if (ew == 0 && st == 0) {
          const unsigned long long t0 = gtime();
          while (gtime() - t0 < (unsigned long long)SK2_DELAY_ESC) __nanosleep(500);
        }
#endif
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 1] = gtime();
    const uint32_t s0 = sbase + slot * SST;
    if (dgv & 2) { __syncwarp(); if (lane == 0) mbar_arrive(empty0 + 8 * slot); continue; }
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
        } else {
          const uint32_t a0 = wb + nt * TU + lane * 32;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
          if constexpr (HL) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
          }
        }
      }
      uint32_t a[4][MT][4];
      if (dgv & 16) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) a[j][mt][0] = a[j][mt][1] = a[j][mt][2] = a[j][mt][3] = 0x3f803f80u;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
      }
      if (dgv & 8) {
        const int nh = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (j < nh) mma_bf16(acc[j % NACC][0][nt], a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3], b[nt][2 * j], b[nt][2 * j + 1]);
            else acc[j % NACC][0][nt][0] += __uint_as_float((b[nt][2 * j] ^ b[nt][2 * j + 1]) & a[j][0][0] & 0x007fffffu);
          }
        continue;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
            if constexpr (HL)
              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
          }
    }
    if (UPW > 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
    if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 2] = gtime();
  }
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if constexpr (FUSE) {
    float accr[2][MT][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) accr[h][mt][0] = accr[h][mt][1] = accr[h][mt][2] = accr[h][mt][3] = 0.f;
    for (int st = nst; st < nstt; ++st) {
      const int slot = st % NSTAGE;
      mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
      const uint32_t s0 = sbase + slot * SST;
      const int ui = wk;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t a0 = s0 + XBY + warp * 2048 + lane * 32;
      uint32_t bh[8], bo[8];
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[0]), "=r"(bh[1]), "=r"(bh[2]), "=r"(bh[3]) : "r"(a0));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[4]), "=r"(bh[5]), "=r"(bh[6]), "=r"(bh[7]) : "r"(a0 + 16));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[0]), "=r"(bo[1]), "=r"(bo[2]), "=r"(bo[3]) : "r"(a0 + 1024));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[4]), "=r"(bo[5]), "=r"(bo[6]), "=r"(bo[7]) : "r"(a0 + 1040));
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldsm_x4((PK && trow[mt] >= M) ? zrow
                      : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                  a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma_bf16(accr[0][mt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bh[2 * j], bh[2 * j + 1]);
          mma_bf16(accr[1][mt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bo[2 * j], bo[2 * j + 1]);
        }
    }
    if constexpr (COMP) mbar_wait(cbar, 0);
    named_bar(1, NC);
    float* redr = reinterpret_cast<float*>(gbase);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = 2 * t4, tok = mt * 16 + g;
      redr[(wk * TOKS + tok) * 8 + row] = accr[0][mt][0] + accr[1][mt][0];
      redr[(wk * TOKS + tok) * 8 + row + 1] = accr[0][mt][1] + accr[1][mt][1];
      redr[(wk * TOKS + tok + 8) * 8 + row] = accr[0][mt][2] + accr[1][mt][2];
      redr[(wk * TOKS + tok + 8) * 8 + row + 1] = accr[0][mt][3] + accr[1][mt][3];
    }
    named_bar(1, NC);
    float* pp = part + ((size_t)rt * 4 + rq) * 32 * 8;
    for (int i = tid; i < TOKS * 8; i += NC) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WSK; ++w) v += redr[(w * TOKS + (i >> 3)) * 8 + (i & 7)];
      __stcg(pp + i, v);
    }
    named_bar(1, NC);
    __shared__ int s_rlast;
    if (tid == 0) {
      int old;
      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + rt) : "memory");
      s_rlast = (old & 3) == 3;
      if (s_rlast) asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    named_bar(1, NC);
    if (s_rlast) {
      const float* pr = part + (size_t)rt * 4 * 32 * 8;
      for (int i = tid; i < M * 8; i += NC) {
        const float v = __ldcg(pr + i) + __ldcg(pr + 256 + i) + __ldcg(pr + 512 + i) + __ldcg(pr + 768 + i);
        outr[(size_t)(i >> 3) * 256 + rt * 8 + (i & 7)] = v;
      }
    }
    named_bar(1, NC);
  }
  if (trace && lane == 0) tr[1 + warp] = gtime();
  if (dgv & 1) {
    if (acc[0][0][0][0] == 1.2345e-30f) out[tid] = cvt_out<OutT>(acc[NACC - 1][0][0][1]);
    return;
  }
  if constexpr (COMP) mbar_wait(cbar, 0);
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);
    uint32_t peer_r, qbar_r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int row = (wr * NT + nt) * 8 + 2 * t4;
        const int tok = mt * 16 + g;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = acc[0][mt][nt][e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
        }
        if (COMP && wk == 0) {
          v[0] += corr[tok * CP + row];
          v[1] += corr[tok * CP + row + 1];
          if (tok + 8 < 32) {
            v[2] += corr[(tok + 8) * CP + row];
            v[3] += corr[(tok + 8) * CP + row + 1];
          }
        }
        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");
      }
    if (trace && tid == 0) tr[15] = gtime();
    return;
  }
  named_bar(1, NC);
  if (trace && tid == 0) tr[9] = gtime();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      if (trace && mt == 0 && nt == 0) {
        asm volatile("" :: "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]));
        if (tid == 0) tr[12] = gtime();
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  if (trace && tid == 0) tr[11] = gtime();
  named_bar(1, NC);
  if (trace && tid == 0) tr[10] = gtime();
  if (trace && tid == 0) tr[13] = gtime();
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
  if (trace && tid == 0) tr[14] = gtime();
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (COMP) {
#pragma unroll
      for (int c = 0; c < NESC; ++c) {
        v.x += corr[c * CSZ + tt * CP + row];
        v.y += corr[c * CSZ + tt * CP + row + 1];
        v.z += corr[c * CSZ + tt * CP + row + 2];
        v.w += corr[c * CSZ + tt * CP + row + 3];
      }
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    if constexpr (sizeof(OutT) == 4) {
      *reinterpret_cast<float4*>(o) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
  if (trace && tid == 0) tr[15] = gtime();
  if ((dgv & 32) && dbg != nullptr && tid == 0) {
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    dbg[8192 + 3 * cta] = smid; dbg[8192 + 3 * cta + 1] = t_start; dbg[8192 + 3 * cta + 2] = gtime();
  }
#endif
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool FUSE = false>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg,
                       const uint8_t* wsr = nullptr, float* outr = nullptr, float* part = nullptr, int* rcnt = nullptr) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE>;
    static bool attr_done = false;
    if (!attr_done) {
      int dev = 0, optin = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa;
      cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
      attr_done = true;
    }
    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
    const int pdl = g_sk2_pdl;
    if (CL > 1 || pdl > 0) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R * CL);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[2];
      int na = 0;
      if (CL > 1) {
        at_[na].id = cudaLaunchAttributeClusterDimension;
        at_[na].val.clusterDim.x = CL;
        at_[na].val.clusterDim.y = 1;
        at_[na].val.clusterDim.z = 1;
        ++na;
      }
      if (pdl > 0) {
        at_[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at_[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
      }
      lc.attrs = at_;
      lc.numAttrs = na;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg,
                                        wsr, outr, part, rcnt, pdl));
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg,
                                                                               wsr, outr, part, rcnt, 0);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}
void sk2f(at::Tensor Ws, at::Tensor Wsr, at::Tensor x, at::Tensor out, at::Tensor outr, at::Tensor ptab, int64_t pmax,
          int64_t base4, at::Tensor part, at::Tensor rcnt, int64_t M, int64_t tokr) {
  @@SK2F_DISPATCH@@
  TORCH_CHECK(false, "sk2f: no config");
}
void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  @@SK2_DISPATCH@@
  TORCH_CHECK(false, "sk2: no config");
}
"""
bfp_WIDE_SRC = r"""
template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
__global__ void __launch_bounds__(NWG * 128, 1)
wide_kernel(const __grid_constant__ CUtensorMap mapB, const uint8_t* __restrict__ Wst,
            const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, float* __restrict__ ws,
            int* __restrict__ counters, const int2* __restrict__ ptab, int pmax, uint32_t base4,
            int M, int N, int K, int splits, int dist) {
  constexpr int NWARP = NWG * 4;
  constexpr int NT = NWG * 128;
  constexpr int WB = HLW ? 4096 : 1536;
  constexpr int A_BYTES = NWARP * WB;
  constexpr int B_BYTES = TOK * 128;
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = TOK / 2;
  static_assert(ST_BYTES % 1024 == 0, "stage alignment");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ int s_last;
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t full0 = sbase + STAGES * ST_BYTES, empty0 = full0 + 8 * STAGES;
  int2* ptab_s = reinterpret_cast<int2*>(gbase + STAGES * ST_BYTES + 16 * STAGES);
  __nv_bfloat16* xpatch = reinterpret_cast<__nv_bfloat16*>(ptab_s + pmax);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y, nrb = gridDim.x;
  const int zh = blockIdx.z;
  const int t0z = zh * TOK;
  const int Mz = min(TOK, M - t0z);
  const int U = K >> 6;
  const int u0 = (int)(((long long)sp * U) / splits);
  const int u1 = (int)(((long long)(sp + 1) * U) / splits);
  const int nst = u1 - u0;
  const int cta = sp * nrb + rb;
  const uint8_t* wsrc = Wst + ((size_t)rb * U + u0) * A_BYTES;
  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) {
#if __CUDA_ARCH__ >= 900
      mbar_init(full0 + 8 * i, 1);
#else
      mbar_init(full0 + 8 * i, 32);
#endif
      mbar_init(empty0 + 8 * i, NWG);
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + zh * nrb + rb));
  }
  auto issue = [&](int i) {
    const int slot = i % STAGES;
    const uint32_t st = sbase + slot * ST_BYTES;
#if __CUDA_ARCH__ >= 900
    mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
    tma_load_2d_el(st, &mapB, full0 + 8 * slot, (u0 + i) * 64, t0z);
    bulk_g2s(st + B_BYTES, wsrc + (size_t)i * A_BYTES, A_BYTES, full0 + 8 * slot);
#else
    for (int idx = lane; idx < TOK * 8; idx += 32) {
      const int t = idx >> 3, c = idx & 7;
      const uint32_t dst = st + t * 128 + ((c ^ (t & 7)) << 4);
      const __nv_bfloat16* src = x + (size_t)(t0z + (t < Mz ? t : 0)) * K + (u0 + i) * 64 + c * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < Mz ? 16 : 0) : "memory");
    }
    const char* wa = reinterpret_cast<const char*>(wsrc) + (size_t)i * A_BYTES;
    for (int off = lane * 16; off < A_BYTES; off += 512)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(st + B_BYTES + off), "l"(wa + off) : "memory");
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(full0 + 8 * slot) : "memory");
#endif
  };
#if __CUDA_ARCH__ >= 900
  const bool producer = tid == 0;
#else
  const bool producer = warp == 0;
#endif
#if __CUDA_ARCH__ >= 900
  if (producer) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);
  }
  __syncthreads();
#else
  __syncthreads();
  if (producer)
    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);
#endif
  {
    const int2* tab = ptab + (size_t)cta * pmax;
    const int cnt = pmax ? tab[0].x : 0;
    if (pmax) for (int p = tid; p <= cnt; p += NT) ptab_s[p] = tab[p];
    for (int idx = tid; idx < cnt * TOK; idx += NT) {
      const int p = idx / TOK + 1, t = idx - (p - 1) * TOK;
      const int kl = tab[p].x & 0xFFFF;
      xpatch[p * TOK + t] = t < Mz ? x[(size_t)(t0z + t) * K + u0 * 64 + kl] : __float2bfloat16(0.f);
    }
  }
  const int g = lane >> 2, t4 = lane & 3;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  uint32_t afrag[2][4];
  for (int i = 0; i < nst; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t st = sbase + slot * ST_BYTES;
    const uint32_t wa = st + B_BYTES + warp * WB + lane * 16;
    if constexpr (HLW) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t* af = afrag[h];
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3])
                       : "r"(wa + h * 2048 + j * 512));
#if __CUDA_ARCH__ >= 900
#pragma unroll
          for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
          wg_fence();
          wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));
          wg_commit();
          wg_wait<1>();
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
#else
          const unsigned char* tile = gbase + slot * ST_BYTES;
#pragma unroll
          for (int jj = 0; jj < TOK / 8; ++jj) {
            const int tok = jj * 8 + g;
            const unsigned char* row = tile + tok * 128;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (((2 * j) ^ (tok & 7)) << 4) + 4 * t4);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (((2 * j + 1) ^ (tok & 7)) << 4) + 4 * t4);
            mma_bf16(acc + 4 * jj, af[0], af[1], af[2], af[3], b0, b1);
          }
#endif
        }
      }
    } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t lw0, lw1, cw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lw0), "=r"(lw1) : "r"(wa + (j >> 1) * 512 + (j & 1) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw) : "r"(wa + 1024 + 4 * j));
      uint32_t* af = afrag[j & 1];
      decode8(lw0, lw1, cw, base4, af);
#if __CUDA_ARCH__ >= 900
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
      wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
#else
      const unsigned char* tile = gbase + slot * ST_BYTES;
#pragma unroll
      for (int jj = 0; jj < TOK / 8; ++jj) {
        const int tok = jj * 8 + g;
        const unsigned char* row = tile + tok * 128;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + (((2 * j) ^ (tok & 7)) << 4) + 4 * t4);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + (((2 * j + 1) ^ (tok & 7)) << 4) + 4 * t4);
        mma_bf16(acc + 4 * jj, af[0], af[1], af[2], af[3], b0, b1);
      }
#endif
    }
    }
#if __CUDA_ARCH__ >= 900
    if (i > 0) {
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
      if (producer && i - 1 + STAGES < nst) {
        mbar_wait(empty0 + 8 * ((i - 1) % STAGES), ((i - 1) / STAGES) & 1);
        issue(i - 1 + STAGES);
      }
    }
#else
    named_bar(1, NT);
    if (producer && i + STAGES < nst) issue(i + STAGES);
#endif
  }
#if __CUDA_ARCH__ >= 900
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
#endif
  named_bar(1, NT);
  {
    const int cnt = pmax ? ptab_s[0].x : 0;
    for (int p = 1; p <= cnt; ++p) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16;
      if ((rl >> 4) != warp) continue;
      const int r16 = rl & 15;
      if (g != (r16 & 7)) continue;
      const float d = __int_as_float(e.y);
      const __nv_bfloat16* xv = xpatch + p * TOK;
      const bool hi = r16 >= 8;
#pragma unroll
      for (int jj = 0; jj < TOK / 8; ++jj) {
        const float v0 = d * __bfloat162float(xv[8 * jj + 2 * t4]);
        const float v1 = d * __bfloat162float(xv[8 * jj + 2 * t4 + 1]);
        if (hi) { acc[4 * jj + 2] += v0; acc[4 * jj + 3] += v1; }
        else { acc[4 * jj] += v0; acc[4 * jj + 1] += v1; }
      }
    }
  }
  const int row_w = rb * (NWARP * 16) + warp * 16;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < TOK / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < Mz) {
        out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < Mz) {
        out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + ((size_t)(zh * nrb + rb) * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  __threadfence();
  named_bar(1, NT);
  if (tid == 0) {
    const int old = atomicAdd(counters + zh * nrb + rb, 1);
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      okc_spin_ge(counters + zh * nrb + rb, target, 32);
    }
  }
  named_bar(1, NT);
  if (!dist && !s_last) return;
  __threadfence();
  const int j0 = dist ? (int)(((long long)sp * (NACC / 4)) / splits) : 0;
  const int j1 = dist ? (int)(((long long)(sp + 1) * (NACC / 4)) / splits) : NACC / 4;
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)(zh * nrb + rb) * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      const float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      const float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      const float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      const float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s4.x += v0.x + v1.x + v2.x + v3.x; s4.y += v0.y + v1.y + v2.y + v3.y;
      s4.z += v0.z + v1.z + v2.z + v3.z; s4.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      const float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < Mz) {
      out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(s4.x);
      out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(s4.z);
    }
    if (t0 + 1 < Mz) {
      out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(s4.y);
      out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s4.w);
    }
  }
}
template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
static void launch_wide(const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                        at::Tensor& counters, const at::Tensor& ptab, int64_t pmax, int64_t base4,
                        int M, int N, int K, int splits) {
  constexpr int ST_BYTES = NWG * 4 * (HLW ? 4096 : 1536) + TOK * 128;
  const int nz = (M + TOK - 1) / TOK;
  const size_t smem = 1024 + (size_t)STAGES * ST_BYTES + 16 * STAGES + (size_t)pmax * 8 + (size_t)pmax * TOK * 2 + 64;
  auto kern = wide_kernel<NWG, TOK, STAGES, HLW, OutT>;
  int dev = 0;
  cudaGetDevice(&dev);
  static bool attr_done = false;
  if (!attr_done) {
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  CUtensorMap mB;
  memset(&mB, 0, sizeof(mB));
  if (major >= 9) mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, TOK);
  dim3 grid(N / (NWG * 64), splits, nz);
  int nsm = 0, per_sm = 0;
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NWG * 128, smem);
  const int dist = (int)(grid.x * grid.y * grid.z) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, NWG * 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4, M, N, K, splits, dist);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void wide(at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters, at::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok) {
  const int hl = out.scalar_type() == at::kFloat ? 1 : 0;
  @@WIDE_DISPATCH@@
  TORCH_CHECK(false, "wide: no config");
}
"""
def bfp_wgmma_ss_defs(bns):
    out = []
    for bn in bns:
        nacc = bn // 2
        regs = ", ".join(f"%{i}" for i in range(nacc))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
        a, b, p = nacc, nacc + 1, nacc + 2
        out.append(f"""
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n"
      ".reg .pred p;\\n"
      "setp.ne.b32 p, %{p}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "
      "{{{regs}}}, %{a}, %{b}, p, 1, 1, 0, 0;\\n"
      "}}\\n"
      : {cons}
      : "l"(da), "l"(db), "r"(1));
}}""")
    return "\n".join(out)
bfp_CPP_SRC = """
void skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
                torch::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg);
void gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as);
void wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, torch::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok);
void gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage);
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
void sk2f(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr, torch::Tensor ptab,
          int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M, int64_t tokr);
void sk2_set_pdl(int64_t n);
"""
bfp_w_rows = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
bfp_COMPRESS = {"qkv_gate", "o", "pooler", "unpooler"}
bfp__ext = None
bfp_TMA_CONFIGS = {
    ("pooler", 0): (1, 2, 8, 4), ("pooler", 1): (2, 4, 4, 4), ("pooler", 2): (4, 8, 2, 4), ("pooler", 4): (8, 16, 1, 4),
    ("unpooler", 0): (2, 1, 8, 4), ("unpooler", 1): (2, 1, 8, 4), ("unpooler", 2): (2, 8, 2, 4), ("unpooler", 4): (4, 16, 1, 4),
    ("qkv_gate", 0): (8, 9, 2, 4), ("qkv_gate", 1): (8, 9, 2, 4), ("qkv_gate", 2): (8, 9, 2, 4), ("qkv_gate", 4): (8, 9, 1, 8),
    ("o", 0): (1, 4, 4, 4), ("o", 1): (1, 4, 4, 4), ("o", 2): (1, 4, 4, 4), ("o", 4): (1, 4, 4, 4),
    ("router", 0): (8, 1, 8, 4), ("router", 1): (8, 1, 8, 4), ("router", 2): (8, 1, 8, 4), ("router", 4): (8, 1, 8, 4),
}
bfp_USE_WGM = True
bfp_WGM_SM80_TEST = False
def bfp__tma_nstage(nw, comp, sm90, ks, hl=False):
    chunk = (ks // 4) * 1536 if comp else ks * 512 * (2 if hl else 1)
    budget = (112 if sm90 else 40) * 1024
    return max(2, min(8, budget // (nw * chunk)))
bfp_TMA_TU = {}
bfp_TMA_ALT = {("pooler", 8): (8, 16, 1, 4), ("pooler", 16): (8, 16, 1, 4), ("unpooler", 1): (8, 4, 1, 4),
           ("unpooler", 8): (8, 4, 1, 4), ("unpooler", 16): (4, 16, 1, 4), ("o", 16): (4, 16, 1, 4),
           ("o", 32): (4, 16, 1, 4)}
def bfp__tma_cfg_items():
    items = [((layer, mtk), cfg) for (layer, mtk), cfg in sorted(bfp_TMA_CONFIGS.items())]
    items += [(("alt", layer, m), cfg) for (layer, m), cfg in sorted(bfp_TMA_ALT.items())]
    return items
def bfp__tma_srcs(sm90):
    lines = {}
    for key, (splits, rg, wsn, ks) in bfp__tma_cfg_items():
        if key[0] == "alt":
            layer, mtk = key[1], bfp__mt_key(key[2])
        else:
            layer, mtk = key
        mt = max(mtk, 1)
        f32 = layer == "router"
        ot = "float" if f32 else "__nv_bfloat16"
        comp = 0 if f32 else 1
        hl = f32
        ns = bfp__tma_nstage(rg * wsn, comp, sm90, ks, hl)
        if f32 and mt >= 4:
            ns = min(ns, 3)
        n_cfg = 1024 if (layer == "unpooler" and mtk <= 1) else bfp_w_rows[layer]
        wgm = bool((sm90 or bfp_WGM_SM80_TEST) and comp and bfp_USE_WGM and rg % 4 == 0 and mtk >= 2)
        line = (f"if (mt == {mt} && rg == {rg} && wsn == {wsn} && ks == {ks} && comp == {comp} && out_f32 == {str(f32).lower()}) "
                f"{{ launch_tma<{mt}, {rg}, {wsn}, {ks}, {ns}, {str(bool(comp)).lower()}, {str(hl).lower()}, {str(wgm).lower()}, {ot}>(Wp, x, out, ws, "
                f"counters, ptab, pmax, base4, M, N, Kp, Kx, splits, nrg, (int)dg); return; }}")
        lines.setdefault(line, []).append(key)
    keys = list(lines)
    for ln in keys:
        for cfg in lines[ln]:
            bfp_TMA_TU[cfg] = 0
    return bfp_TMA_SRC.replace("@@TMA_DISPATCH@@", "\n  ".join(keys)).replace("@@TMA_NAME@@", "skinny_tma_a")
bfp_GEMM_CONFIGS = {
    ("pooler", 64): (2, 4, 8), ("unpooler", 64): (2, 2, 8), ("qkv_gate", 64): (2, 7, 8), ("o", 64): (2, 2, 8),
    ("router", 64): (2, 32, 8),
    ("pooler", 128): (2, 4, 6), ("unpooler", 128): (2, 2, 6), ("qkv_gate", 128): (2, 7, 6), ("o", 128): (2, 2, 6),
    ("router", 128): (2, 32, 6),
    ("pooler", 256): (2, 4, 4), ("unpooler", 256): (2, 2, 4), ("qkv_gate", 256): (2, 7, 4), ("o", 256): (2, 2, 4),
    ("router", 256): (2, 32, 4),
}
bfp_DIAG_LAYERS = ()
bfp_GEMM_DIAG = False
def bfp_swizzle_tiles(w, bm):
    """W [N, K] -> [N/bm][K/64][bm rows x 128 B] with the 128B swizzle (16-byte chunk c of row r at c ^ (r % 8))."""
    n, k = w.shape
    t = w.view(n // bm, bm, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(bm, device=w.device).view(bm, 1)
    p = torch.arange(8, device=w.device).view(1, 8)
    src_c = (p ^ (r % 8)).view(1, 1, bm, 8, 1).expand(t.shape[0], t.shape[1], bm, 8, 8)
    return torch.gather(t, 3, src_c).contiguous()
def bfp__gemm_src(sm90):
    if not sm90:
        return ('void gemm90(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, '
                'int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) { TORCH_CHECK(false, "gemm90 needs sm_90"); }')
    lines = []
    for (layer, bn), (nwg, splits, stages) in sorted(bfp_GEMM_CONFIGS.items()):
        f32 = layer == "router"
        ot = "float" if f32 else "__nv_bfloat16"
        for a_s in ((0, 1) if (not f32 and bfp_GEMM_DIAG) else (0,)):
            lines.append(f"if (nwg == {nwg} && bn == {bn} && out_f32 == {str(f32).lower()} && as == {a_s}) "
                         f"{{ launch_gemm90<{nwg}, {bn}, {stages}, {str(bool(a_s)).lower()}, {ot}>(W, Wst, x, out, ws, counters, M, N, Kp, Kx, splits); return; }}")
    bns = sorted({bn for (_, bn) in bfp_GEMM_CONFIGS})
    return (bfp_GEMM_SRC.replace("@@WGMMA_SS_DEFS@@", bfp_wgmma_ss_defs(bns))
            .replace("@@GEMM_DISPATCH@@", "\n  ".join(dict.fromkeys(lines))))
bfp_GQ_SRC = r"""
template <int BN, int NWG, int NSTAGE, int CL>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
gq_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
          __nv_bfloat16* __restrict__ out, int M, int N, int K) {
#if __CUDA_ARCH__ >= 900
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * ST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, qbar = bars + 16 * NSTAGE;
  float* peer = reinterpret_cast<float*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int U = K >> 6;
  const int u0 = (crank * U) / CL, u1 = ((crank + 1) * U) / CL;
  const int nkb = u1 - u0;
  const int xrows = min(M, BN);
  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    mbar_init(qbar, 1);
    if (CL == 2) mbar_expect_tx(qbar, NWG * 64 * NACC * 4);
    else if (CL > 1 && crank == 0) mbar_expect_tx(qbar, (CL - 1) * NWG * NACC * 128 * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < NSTAGE && i < nkb; ++i) {
      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
      const int kg = (u0 + i) * 64;
      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
    }
  }
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NWG * 4) {
    if (lane == 0) {
      for (int i = NSTAGE; i < nkb; ++i) {
        const int slot = i % NSTAGE;
        if (i >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
        const int kg = (u0 + i) * 64;
        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  const int wg = warp >> 2, t = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % NSTAGE;
    mbar_wait_sleep(full0 + 8 * slot, (i / NSTAGE) & 1);
    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
  if constexpr (CL <= 2) {
    constexpr int RS = NACC + 4;
    constexpr int KR = CL == 2 ? 32 : 64;
    const int q = warp & 3;
    const int keep_lo = CL == 2 ? 2 * crank : 0;
    const bool keep = CL == 1 || (q >> 1) == crank;
    if (CL == 2 && !keep) {
      const int ql = q & 1;
      const uint32_t rl = (uint32_t)__cvta_generic_to_shared(peer + ((wg * 2 + ql) * 32 + lane) * RS);
      uint32_t rr, qb;
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rl), "r"(crank ^ 1));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(qb) : "r"(qbar), "r"(crank ^ 1));
#pragma unroll
      for (int i = 0; i < NACC; i += 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(rr + i * 4), "r"(__float_as_uint(acc[i])), "r"(__float_as_uint(acc[i + 1])),
                        "r"(__float_as_uint(acc[i + 2])), "r"(__float_as_uint(acc[i + 3])), "r"(qb) : "memory");
      return;
    }
    if constexpr (CL == 2) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      mbar_wait_cluster(qbar, 0);
      const float* rv = peer + ((wg * 2 + (q & 1)) * 32 + lane) * RS;
#pragma unroll
      for (int i = 0; i < NACC; i += 4) {
        const float4 p4 = *reinterpret_cast<const float4*>(rv + i);
        acc[i] += p4.x; acc[i + 1] += p4.y; acc[i + 2] += p4.z; acc[i + 3] += p4.w;
      }
    }
    if constexpr (NWG > 1) named_bar(1, NWG * (CL == 2 ? 64 : 128));
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);
    {
      const int g = lane >> 2, t4 = lane & 3;
      const int rk = (q - keep_lo) * 16;
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const int t0 = 8 * j + 2 * t4;
        __nv_bfloat16* s0 = stg + ((size_t)wg * BN + t0) * KR + rk + g;
        s0[0] = __float2bfloat16_rn(acc[4 * j]);
        s0[8] = __float2bfloat16_rn(acc[4 * j + 2]);
        s0[KR] = __float2bfloat16_rn(acc[4 * j + 1]);
        s0[KR + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
      }
    }
    named_bar(2, NWG * (CL == 2 ? 64 : 128));
    {
      constexpr int CH = KR / 8;
      const int nkt = NWG * (CL == 2 ? 64 : 128);
      const int kt = (q - keep_lo) * 32 + lane + wg * (CL == 2 ? 64 : 128);
      for (int idx = kt; idx < NWG * BN * CH; idx += nkt) {
        const int c = idx % CH, tt = (idx / CH) % BN, w2 = idx / (CH * BN);
        if (tt < M) {
          const uint4 v = *reinterpret_cast<const uint4*>(stg + ((size_t)w2 * BN + tt) * KR + c * 8);
          *reinterpret_cast<uint4*>(out + (size_t)tt * N + rb * BM + w2 * 64 + (CL == 2 ? crank * 32 : 0) + c * 8) = v;
        }
      }
    }
    return;
  }
  if (CL > 1 && crank > 0) {
    float* mine = reinterpret_cast<float*>(gbase);
    if constexpr (NWG > 1) named_bar(1, NWG * 128);
#pragma unroll
    for (int q = 0; q < NACC; ++q) mine[(wg * NACC + q) * 128 + t] = acc[q];
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, NWG * 128);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (tid == 0) {
      const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * NWG * NACC * 128);
      uint32_t peer_r, qbar_r;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(peer_r), "r"((uint32_t)__cvta_generic_to_shared(mine)), "r"(NWG * NACC * 128 * 4), "r"(qbar_r)
                   : "memory");
      asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    return;
  }
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
#pragma unroll
    for (int r = 0; r < CL - 1; ++r)
#pragma unroll
      for (int q = 0; q < NACC; ++q) acc[q] += peer[((r * NWG + wg) * NACC + q) * 128 + t];
  }
  const int g = lane >> 2, t4 = lane & 3;
  const int row_w = rb * BM + wg * 64 + (warp & 3) * 16;
#pragma unroll
  for (int j = 0; j < BN / 8; ++j) {
    const int t0 = 8 * j + 2 * t4;
    if (t0 < M) {
      out[(size_t)t0 * N + row_w + g] = __float2bfloat16_rn(acc[4 * j]);
      out[(size_t)t0 * N + row_w + g + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
    }
    if (t0 + 1 < M) {
      out[(size_t)(t0 + 1) * N + row_w + g] = __float2bfloat16_rn(acc[4 * j + 1]);
      out[(size_t)(t0 + 1) * N + row_w + g + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
    }
  }
#endif
}
template <int BN, int NWG, int NSTAGE, int CL>
static void launch_gq(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int ST = BM * 128 + BN * 128;
  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 +
                      (CL == 2 ? (size_t)NWG * 64 * (BN / 2 + 4) * 4 : (size_t)(CL - 1) * NWG * (BN / 2) * 128 * 4);
  auto kern = gq_kernel<BN, NWG, NSTAGE, CL>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr_done = true;
  }
  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if constexpr (CL > 1) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / BM * CL);
    lc.blockDim = dim3(NWG * 128 + 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at_[1];
    at_[0].id = cudaLaunchAttributeClusterDimension;
    at_[0].val.clusterDim.x = CL;
    at_[0].val.clusterDim.y = 1;
    at_[0].val.clusterDim.z = 1;
    lc.attrs = at_;
    lc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));
  } else {
    kern<<<N / BM, NWG * 128 + 32, smem, at::cuda::getCurrentCUDAStream()>>>(mW, mX, op, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}
void gq(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage) {
  @@GQ_DISPATCH@@
  TORCH_CHECK(false, "gq: no config");
}
"""
bfp_GQ_CONFIGS = {
    ("pooler", 64): (1, 2, 10), ("pooler", 128): (1, 2, 7),
}
bfp_USE_GQ = True
def bfp__gq_src(sm90):
    if not sm90:
        return ('void gq(at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, '
                'int64_t) { TORCH_CHECK(false, "gq needs sm_90"); }')
    lines = []
    for (layer, bn), (nwg, cl, ns) in sorted(bfp_GQ_CONFIGS.items()):
        lines.append(f"if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) "
                     f"{{ launch_gq<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}")
    return bfp_GQ_SRC.replace("@@GQ_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))
def bfp__gq_bn(m):
    return 64 if m <= 64 else 128 if m <= 128 else 256
def bfp__run_gq(x, layer, m, n, k, state):
    nwg, cl, ns = bfp_GQ_CONFIGS[(layer, bfp__gq_bn(m))]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    bfp__get_ext().gq(state["raw"][layer], x, out, m, n, k, bfp__gq_bn(m), nwg, cl, ns)
    return out
bfp_WIDE_CONFIGS = {
    ("pooler", 64, 1): (1, 2, 8), ("unpooler", 64, 1): (1, 1, 8), ("qkv_gate", 64, 1): (1, 3, 8), ("o", 64, 1): (1, 1, 8),
    ("pooler", 128, 1): (1, 2, 7), ("unpooler", 128, 1): (1, 1, 7), ("qkv_gate", 128, 1): (1, 3, 7), ("o", 128, 1): (1, 1, 7),
    ("pooler", 128, 2): (2, 1, 5), ("unpooler", 128, 2): (4, 1, 4), ("qkv_gate", 128, 2): (1, 1, 7), ("o", 128, 2): (4, 1, 4),
    ("router", 64, 1): (1, 32, 4), ("router", 128, 1): (1, 32, 4), ("router", 128, 2): (1, 16, 4),
}
def bfp__wide_key(m):
    return (64, 1) if m <= 64 else (128, 1) if m <= 128 else (128, 2)
def bfp__wide_src(sm90):
    lines = []
    for (layer, tok, nz), (nwg, splits, stages) in sorted(bfp_WIDE_CONFIGS.items()):
        hl = layer == "router"
        if not sm90:
            stages = min(stages, 3 if not hl else 2)
        ot = "float" if hl else "__nv_bfloat16"
        lines.append(f"if (nwg == {nwg} && tok == {tok} && hl == {int(hl)}) "
                     f"{{ launch_wide<{nwg}, {tok}, {stages}, {str(hl).lower()}, {ot}>(Wst, x, out, ws, counters, ptab, pmax, base4, "
                     f"M, N, K, splits); return; }}")
    return bfp_WIDE_SRC.replace("@@WIDE_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))
def bfp__get_ext():
    """Compile everything as one CUDA translation unit with load_inline.  no_implicit_headers: the CUDA file includes
    only the ATen headers it needs (torch/types.h alone costs ~45 s of nvcc time)."""
    global bfp__ext
    if bfp__ext is None:
        major, minor = torch.cuda.get_device_capability()
        sm90 = major >= 9
        arch = f"{major}{minor}a" if sm90 else f"{major}{minor}"
        common = bfp_CUDA_SRC.replace("@@MBAR@@", bfp_MBAR_HELPERS).replace("@@BODY@@", bfp_WG_HELPERS if sm90 else "")
        defs = bfp_wgmma_defs([8, 16, 32, 64, 128]) if sm90 else ""
        cuda_src = (common + defs + bfp__tma_srcs(sm90) + bfp_MAP_SRC + bfp__gemm_src(sm90) + bfp__wide_src(sm90) + bfp__sk2_src(sm90)
                    + bfp__gq_src(sm90))
        bfp__ext = load_inline(
            name=f"dl_okc_bf16proj_v86y4_{arch}" + (f"_dly{bfp__SK2_DELAY}" if bfp__SK2_DELAY else ""),
            cpp_sources="#include <torch/extension.h>\n" + bfp_CPP_SRC,
            cuda_sources=cuda_src,
            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([f"-DSK2_DELAY_ESC={bfp__SK2_DELAY}"] if bfp__SK2_DELAY else []),
            no_implicit_headers=True,
            verbose=False,
        )
    return bfp__ext
def bfp_pack_fragments(w: torch.Tensor) -> torch.Tensor:
    """W [N, K] bf16 -> [N/16, K/16, 32 lanes, 8] in mma.m16n8k16 A-fragment order."""
    n, k = w.shape
    t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)
    t = t.permute(0, 3, 2, 5, 4, 1, 6)
    return t.contiguous().view(n // 16, k // 16, 32, 8)
def bfp_pack_compressed(w: torch.Tensor):
    """Lossless 12-bit packing of BF16 W [N, K].  Returns None if the matrix doesn't suit it."""
    n, k = w.shape
    if n % 16 or k % 64:
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    e71 = hi & 0x7F
    hist = torch.bincount(e71.flatten(), minlength=128)
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    o = (e71 - base).clamp(0, 7)
    code = ((hi >> 7) << 3) | o
    dec_hi = ((hi >> 7) << 7) | (base + o)
    dec = ((dec_hi << 8) | (bits & 0xFF)).to(torch.int16).view(torch.bfloat16)
    esc = (e71 < base) | (e71 > base + 7)
    n_esc = int(esc.sum())
    if n_esc > n * k // 200:
        return None
    rows, cols = esc.nonzero(as_tuple=True)
    wtrue = w[rows, cols].float()
    wdec = dec[rows, cols].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lo_f = bfp_pack_fragments((bits & 0xFF).to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xFF
    cd_f = bfp_pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xF
    nrg, S = n // 16, k // 16
    lo_f = lo_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
    cd_f = cd_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
    lo_p = lo_f.view(nrg, S // 4, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrg, S // 4, 2, 32, 16)
    cw = (cd_f[..., 0:4] | (cd_f[..., 4:8] << 4))
    cw = cw.permute(0, 1, 3, 2, 4).reshape(nrg, S // 4, 1, 32, 16)
    packed = torch.cat([lo_p, cw], dim=2).transpose(0, 1).contiguous()
    order = torch.argsort(rows * k + cols)
    rows, cols, delta = rows[order], cols[order], delta[order]
    rg_idx = rows // 16
    poff = torch.zeros(nrg + 1, dtype=torch.int32, device=w.device)
    poff[1:] = torch.cumsum(torch.bincount(rg_idx, minlength=nrg), 0).to(torch.int32)
    return {
        "packed": packed,
        "base4": base * 0x01010101,
        "poff": poff,
        "pk": cols.to(torch.int32).contiguous(),
        "pr": (rows % 16).to(torch.int32).contiguous(),
        "pd": delta.to(torch.float32).contiguous(),
        "n_esc": n_esc,
    }
def bfp_build_patch_table(c, n_cfg, k, splits, rg):
    """Per-CTA exact-correction table for a (splits, RG) decomposition over the first n_cfg rows:
    int2 [num_ctas][pmax]; entry 0 = (count, 0); entries = ((row_local << 16) | k_local, delta bits)."""
    dev = c["pk"].device
    rows_cta = rg * 16
    nrb = n_cfg // rows_cta
    nunits = k // 64
    poff = c["poff"].long()
    nrg_all = poff.numel() - 1
    rgi = torch.repeat_interleave(torch.arange(nrg_all, device=dev), poff[1:] - poff[:-1])
    rows = rgi * 16 + c["pr"].long()
    cols = c["pk"].long()
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], c["pd"][keep]
    unit = cols // 64
    spl = ((unit + 1) * splits + nunits - 1) // nunits - 1
    k_start = (spl * nunits // splits) * 64
    cta = spl * nrb + rows // rows_cta
    ncta = nrb * splits
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta, stable=True)
    cta, rows, cols, delta, k_start = cta[order], rows[order], cols[order], delta[order], k_start[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % rows_cta) << 16) | (cols - k_start)).to(torch.int32)
    tab[cta, slot, 1] = delta.contiguous().view(torch.int32)
    return tab.contiguous(), pmax
def bfp_build_stream(src, comp, n_cfg, k, splits, rg, wsn, ks):
    """Per-CTA contiguous weight stream for a (splits, RG, WS, KS) decomposition of the first n_cfg rows.
    WS > 1: [cta = sp * nrb + rb][stage][warp][chunk].  WS == 1: [rb][stage over all K][warp][chunk] (independent of
    splits; a CTA reads its contiguous stage range).  src: compressed [nrg, K/64, 3, 32, 16] uint8 or uncompressed
    fragments [nrg, K/16, 32, 8] bf16."""
    dev = src.device
    nw = rg * wsn
    nrb = (n_cfg // 16) // rg
    ar = lambda n: torch.arange(n, device=dev)
    if wsn == 1:
        s_all = (k // 16) // ks
        rb = ar(nrb).view(-1, 1, 1, 1)
        st = ar(s_all).view(1, -1, 1, 1)
        w = ar(nw).view(1, 1, -1, 1)
        rg_idx = rb * rg + w
        if comp:
            u_idx = st * (ks // 4) + ar(ks // 4).view(1, 1, 1, -1)
            return src[rg_idx, u_idx].contiguous()
        s_idx = st * ks + ar(ks).view(1, 1, 1, -1)
        return src[rg_idx, s_idx].contiguous()
    kc = k // splits
    ns = kc // (16 * wsn)
    nst = ns // ks
    sp = ar(splits).view(-1, 1, 1, 1, 1)
    rb = ar(nrb).view(1, -1, 1, 1, 1)
    st = ar(nst).view(1, 1, -1, 1, 1)
    w = ar(nw).view(1, 1, 1, -1, 1)
    rg_idx = rb * rg + w % rg
    if comp:
        ku = ar(ks // 4).view(1, 1, 1, 1, -1)
        u_idx = sp * (kc // 64) + (w // rg) * (ns // 4) + st * (ks // 4) + ku
        out = src[rg_idx, u_idx]
    else:
        j = ar(ks).view(1, 1, 1, 1, -1)
        s_idx = sp * (kc // 16) + (w // rg) * ns + st * ks + j
        out = src[rg_idx, s_idx]
    return out.contiguous()
bfp_SK2_CONFIGS = [
    ('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
    ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
    ('pooler', 'pooler', 4096, 32, 4, 1, 8, 1, 2, 1),
    ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
    ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1),
    ('qkv16_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('qkv8_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
    ('slice8_r192', 'unpooler', 1024, 8, 1, 1, 8, 2, 2, 1),
    ('unpooler16h_r100', 'unpooler', 8192, 32, 4, 1, 4, 1, 2, 1),
    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
]
bfp_SK2_PICK = {
    ('o', 8): 'o8h_r88',
    ('o', 16): 'o8h_r88',
    ('o', 32): 'o32h_r100',
    ('pooler', 8): 'pooler8h_r72',
    ('pooler', 16): 'pooler',
    ('pooler', 32): 'pooler32_r144',
    ('qkv_gate', 8): 'qkv8_r176',
    ('qkv_gate', 16): 'qkv16_r176',
    ('qkv_gate', 32): 'qkv32_r208',
    ('router', 8): 'router',
    ('router', 16): 'router',
    ('router', 32): 'router',
    ('unpooler', 8): 'slice8_r192',
    ('unpooler', 16): 'unpooler16h_r100',
    ('unpooler', 32): 'unpooler32_r144',
}
bfp_SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}
bfp_USE_SK2 = True
bfp_WIDE_BF16 = False
def bfp__sk2_name(layer, m):
    return bfp_SK2_PICK[(layer, bfp__sk2_tokr(m))]
def bfp__sk2_tokr(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32
def bfp__sk2_geom(cfg, tokr):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    hl = layer == "router"
    tu = 2048 if hl else 768
    ups = WSK * UPW
    wby = NWR * WSK * UPW * NT * tu
    xby = ups * tokr * 128
    sst = (xby + wby + 1023) // 1024 * 1024
    nst = -(-(bfp_SK2_K[layer] // (ups * 64)) // CL)
    mt = 2 if tokr == 32 else 1
    toks = 16 * mt
    cp = R + 1
    nesc = 4 if not hl else 1
    rp = R + ((40 - (R % 32)) % 32)
    extra = (1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0)
             + 64 * 8 + 128)
    cap = 200
    tail = name.rsplit("_r", 1)
    if len(tail) == 2 and tail[1].isdigit():
        cap = int(tail[1])
    ring = min(cap * 1024, 232448 - extra)
    nstage = max(2, min(16, nst, ring // sst))
    return hl, nstage
def bfp__sk2_src(sm90):
    if not sm90:
        return ('void sk2(at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, '
                'int64_t, int64_t, int64_t, at::Tensor) { TORCH_CHECK(false, "sk2 needs sm_90"); }\n'
                'void sk2f(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, '
                'at::Tensor, at::Tensor, int64_t, int64_t) { TORCH_CHECK(false, "sk2f needs sm_90"); }\n'
                'void sk2_set_pdl(int64_t) {}')
    lines = []
    for ci, cfg in enumerate(bfp_SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        for tokr in (8, 16, 32):
            if bfp_SK2_PICK.get((layer, tokr)) != name:
                continue
            hl, nstage = bfp__sk2_geom(cfg, tokr)
            mt = 2 if tokr == 32 else 1
            ot = "float" if hl else "__nv_bfloat16"
            lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
                         f"{str(not hl).lower()}, {str(hl).lower()}, {1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
    flines = []
    for ci, cfg in enumerate(bfp_SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        if name != "pooler":
            continue
        for tokr in (8, 16, 32):
            hl, nstage = bfp__sk2_geom(cfg, tokr)
            mt = 2 if tokr == 32 else 1
            nacc = 1 if (mt == 2 and nstage >= 4 and NT == 4) else NACC
            flines.append(f"if (tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, "
                          f"{nacc}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, "
                          f"reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), "
                          f"rcnt.data_ptr<int>()); return; }}")
    return (bfp_SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))
            .replace("@@SK2F_DISPATCH@@", "\n  ".join(flines)))
def bfp_sk2_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)
def bfp_sk2_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,
    then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if unsuitable."""
    n, k = w.shape
    tu = bfp_sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    hist = torch.bincount(e71.flatten(), minlength=128)
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    o = (e71 - base).clamp(0, 7)
    code = (sign << 3) | o
    esc = (e71 < base) | (e71 > base + 7)
    if int(esc.sum()) > n * k // 200:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
    w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
    codes = torch.cat([w0, w1], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    return {"packed": packed, "base4": base * 0x01010101, "rows": rows, "cols": cols, "delta": delta.contiguous()}
def bfp_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_cfg rows."""
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + (w // WSK) * NT + nt
    unit = s * ups + (w % WSK) * UPW + uu
    return tub[tile, unit].contiguous()
def bfp_sk2_table(comp, n_cfg, R):
    """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, delta bits)."""
    dev = comp["rows"].device
    rows, cols, delta = comp["rows"], comp["cols"], comp["delta"]
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], delta[keep]
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.view(torch.int32)
    return tab.contiguous(), pmax
def bfp_sk2_prepare(weights, state):
    state["sk2"] = {}
    if not (bfp_USE_SK2 and state["sm90"]):
        return
    dev = weights["o"].device
    shared = {}
    for ci, cfg in enumerate(bfp_SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        w = weights[layer]
        if layer == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            T, U = w.shape[0] // 8, w.shape[1] // 64
            tub = torch.cat([bfp_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024),
                             bfp_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
            stream = bfp_sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
            tab, pmax, b4 = state["dummy"], 0, 0
        else:
            comp = state.setdefault("sk2_comp", {}).get(layer)
            if comp is None:
                comp = bfp_sk2_compress(w.contiguous())
                state["sk2_comp"][layer] = comp
            if comp is None:
                continue
            lkey = (layer, n_rows, R, NT, NWR, WSK, UPW)
            if lkey not in shared:
                shared[lkey] = (bfp_sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW),) + tuple(bfp_sk2_table(comp, n_rows, R))
            stream, tab, pmax = shared[lkey]
            b4 = comp["base4"]
        state["sk2"][name] = (ci, stream, tab, pmax, b4, n_rows)
    state.pop("sk2_comp", None)
def bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    name = bfp__sk2_name(layer, m)
    ci, stream, tab, pmax, b4, n_rows = state["sk2"][name]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    ext = bfp__get_ext()
    ext.sk2_set_pdl(bfp_SK2_PDL)
    ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg)
    return out
bfp_SK2_PDL = 0
def bfp__mt_key(m):
    return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8
def bfp_prepare(weights):
    ext = bfp__get_ext()
    dev = weights["qkv_gate"].device
    sm90_ = torch.cuda.get_device_capability()[0] >= 9
    old_paths = not (sm90_ and bfp_USE_SK2)
    state = {"raw": {}, "cnt": {}, "comp": {}, "mid_cnt": {}, "streams": {}, "tabs": {}, "base4": {}}
    state["dummy"] = torch.zeros(2, dtype=torch.int32, device=dev)
    ws_floats = 0
    for (lname, mtk), (splits, rgc, wsn, ks) in bfp_TMA_CONFIGS.items():
        mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
        ws_floats = max(ws_floats, splits * mmax * bfp_w_rows[lname])
    for (lname, mm), (splits, rgc, wsn, ks) in bfp_TMA_ALT.items():
        ws_floats = max(ws_floats, splits * mm * bfp_w_rows[lname])
    state["ws_shared"] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
    gemm_floats = 0
    for (lname, bn), (nwg, splits, stages) in bfp_GEMM_CONFIGS.items():
        gemm_floats = max(gemm_floats, (bfp_w_rows[lname] // (64 * nwg)) * splits * (nwg * 128) * (bn // 2))
    for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
        gemm_floats = max(gemm_floats, nz * (bfp_w_rows[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
    state["mid_ws_shared"] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
    if bfp_GEMM_DIAG:
        state["ws_shared_diag"] = torch.empty(4 * 1024 * 1024, dtype=torch.float32, device=dev)
    for name, w in weights.items():
        if name == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["router_hi_t"] = hi.t().contiguous()
            state["router_lo_t"] = lo.t().contiguous()
            state["router_cat"] = torch.cat([hi, lo], dim=1).contiguous()
            src = torch.stack([bfp_pack_fragments(hi), bfp_pack_fragments(lo)], dim=2).contiguous()
            comp, kk = False, w.shape[1]
            c = None
            nrg_r = w.shape[0] // 16
            u_all = w.shape[1] // 64
            t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()
            nwg_r = bfp_WIDE_CONFIGS[("router", 128, 1)][0]
            t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
            state["streams"][("router", 0, 4 * nwg_r, 1, 4, w.shape[0])] = t
            for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
                if lname == "router":
                    state["cnt"][("router", "wide", tok, nz)] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
        else:
            w = w.contiguous()
            state["raw"][name] = w
            c = bfp_pack_compressed(w) if name in bfp_COMPRESS else None
            if c is not None:
                src, comp = c["packed"].transpose(0, 1).contiguous(), True
                state["base4"][name] = c["base4"]
                del c["packed"]
            else:
                src, comp = bfp_pack_fragments(w), False
            kk = w.shape[1]
        n = w.shape[0]
        state["comp"][name] = comp
        for (lname, mtk), (splits, rgc, wsn, ks) in bfp_TMA_CONFIGS.items():
            if lname != name or not old_paths:
                continue
            n_cfg = 1024 if (name == "unpooler" and mtk <= 1) else n
            key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
            if key not in state["streams"]:
                state["streams"][key] = bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
            ckey = (name, splits, rgc, wsn, ks, n_cfg)
            if ckey not in state["cnt"]:
                state["cnt"][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
            if comp and (name, splits, rgc, n_cfg) not in state["tabs"]:
                state["tabs"][(name, splits, rgc, n_cfg)] = bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
        if comp and old_paths:
            for (lname, mm), (splits, rgc, wsn, ks) in bfp_TMA_ALT.items():
                if lname != name:
                    continue
                n_cfg = 1024 if (name == "unpooler" and mm <= 8) else n
                key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
                if key not in state["streams"]:
                    state["streams"][key] = bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
                ckey = (name, splits, rgc, wsn, ks, n_cfg)
                if ckey not in state["cnt"]:
                    state["cnt"][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
                if (name, splits, rgc, n_cfg) not in state["tabs"]:
                    state["tabs"][(name, splits, rgc, n_cfg)] = bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
        for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
            if lname != name or not comp:
                continue
            rgc = 4 * nwg
            key = (name, 0, rgc, 1, 4, n)
            if key not in state["streams"]:
                state["streams"][key] = bfp_build_stream(src, comp, n, kk, splits, rgc, 1, 4)
            if (name, splits, rgc, n) not in state["tabs"]:
                state["tabs"][(name, splits, rgc, n)] = bfp_build_patch_table(c, n, kk, splits, rgc)
            state["cnt"][(name, "wide", tok, nz)] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        del src
        state["mid_cnt"][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
    state["sm90"] = sm90_
    state["old_paths"] = old_paths
    bfp_sk2_prepare(weights, state)
    if bfp_GEMM_DIAG and state["sm90"]:
        state["wtile"], state["diag_cnt"] = {}, {}
        for layer in bfp_DIAG_LAYERS:
            state["wtile"][layer] = bfp_swizzle_tiles(state["raw"][layer], 128)
            for a_s in (0, 1):
                for sp_ in sorted({bfp_GEMM_CONFIGS[(layer, 128)][1], bfp_GEMM_CONFIGS[(layer, 256)][1], 1}):
                    state["diag_cnt"][(layer, a_s, sp_)] = torch.zeros(bfp_w_rows[layer] // 16, dtype=torch.int32, device=dev)
    bfp__selftest(weights, state)
    bfp__autotune(weights, state)
    torch.cuda.empty_cache()
    return state
bfp_ROUTE_BF16 = [(32, "skinny"), (256, "wide")]
bfp_WIDE_SM80_TEST = False
bfp_ROUTE_ROUTER = [(32, "skinny"), (256, "wide")]
def bfp__route(layer, m, sm90):
    for mmax, r in (bfp_ROUTE_ROUTER if layer == "router" else bfp_ROUTE_BF16):
        if m <= mmax:
            if r == "gemm" and not sm90:
                return "torch"
            if r == "wide" and not (sm90 or bfp_WIDE_SM80_TEST):
                return "torch"
            return r
    return "torch"
def bfp__route_key(layer, m, route):
    if route == "sk2":
        return (layer, route, bfp__sk2_name(layer, m), bfp__sk2_tokr(m))
    if route == "skinny":
        return (layer, route, bfp__mt_key(m))
    if route == "wide":
        return (layer, route) + bfp__wide_key(m)
    return (layer, route, 64 if m <= 64 else 128 if m <= 128 else 256)
bfp_SELFTEST_M = (1, 8, 16, 32, 33, 128, 200, 256)
def bfp__selftest(weights, state):
    """Run every custom path once on a random input against an FP64 reference; disable (-> cuBLAS) any path that
    does not match.  Guards against a kernel that misbehaves on a GPU this file was not tested on."""
    state["disabled"] = set()
    g = torch.Generator(device=weights["o"].device)
    g.manual_seed(1234)
    for layer, w in weights.items():
        n, k = w.shape
        for m in bfp_SELFTEST_M:
            nn = 1024 if (layer == "unpooler" and m <= 8) else n
            x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
            ref = x.double() @ w[:nn].double().T
            if layer != "router":
                ref = ref.to(torch.bfloat16).double()
            tol = 2e-5 if layer == "router" else 5e-3
            for ch in bfp__candidates(layer, m, state):
                if ch[0] == "torch":
                    continue
                key = (("skinny_alt", layer, m) if (ch[0] == "skinny" and ch[2][0] == "alt")
                       else bfp__route_key(layer, m, ch[0]))
                try:
                    out = bfp__run(ch, x, layer, m, nn, k, state).double()
                    torch.cuda.synchronize()
                    err = ((out - ref).norm() / ref.norm()).item()
                except RuntimeError as e:
                    err = float("inf")
                    if False: print(f"[okc] selftest {layer} m={m} {ch[0]}: {e}", file=sys.stderr)
                if not err < tol:
                    state["disabled"].add(key)
                    if False: print(f"[okc] selftest {layer} m={m} {ch[0]}: rel err {err:.3e} -> disabled", file=sys.stderr)
def bfp__run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
    splits, rg, wsn, ks = cfg
    mtk = bfp__mt_key(m)
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    stream = state["streams"][(layer, 0 if wsn == 1 else splits, rg, wsn, ks, n)]
    cnt = state["cnt"][(layer, splits, rg, wsn, ks, n)]
    fn = bfp__get_ext().skinny_tma_a
    if state["comp"][layer]:
        tab, pmax = state["tabs"][(layer, splits, rg, n)]
        fn(stream, x, out, state["ws_shared"], cnt, tab, pmax, state["base4"][layer], m, n, k, k, splits,
           max(mtk, 1), rg, wsn, 1, bfp_w_rows[layer] // 16, ks, dg)
    else:
        fn(stream, x, out, state["ws_shared"], cnt, state["dummy"], 2, 0, m, n, k, k, splits,
           max(mtk, 1), rg, wsn, 0, bfp_w_rows[layer] // 16, ks, dg)
    return out
def bfp__run_wide(x, layer, m, n, k, state):
    tok, nz = bfp__wide_key(m)
    nwg, splits, _ = bfp_WIDE_CONFIGS[(layer, tok, nz)]
    rgc = 4 * nwg
    if layer == "router":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        tab, pmax, b4 = state["dummy"], 0, 0
    else:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        (tab, pmax), b4 = state["tabs"][(layer, splits, rgc, n)], state["base4"][layer]
    bfp__get_ext().wide(state["streams"][(layer, 0, rgc, 1, 4, n)], x, out, state["mid_ws_shared"],
                    state["cnt"][(layer, "wide", tok, nz)], tab, pmax, b4, m, n, k, splits, nwg, tok)
    return out
def bfp__run_gemm(x, layer, m, n, k, state):
    bn = 64 if m <= 64 else 128 if m <= 128 else 256
    nwg, splits, _ = bfp_GEMM_CONFIGS[(layer, bn)]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    w = state["router_cat"] if layer == "router" else state["raw"][layer]
    bfp__get_ext().gemm90(w, state["dummy"], x, out, state["mid_ws_shared"], state["mid_cnt"][layer], m, n, w.shape[1], k,
                      splits, nwg, bn, 0)
    return out
def bfp__run_torch(x, layer, m, n, k, state):
    if layer == "router":
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    return F.linear(x, state["raw"][layer][:n])
def bfp__run(choice, x, layer, m, n, k, state):
    kind = choice[0]
    if kind == "skinny":
        return bfp__run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
    if kind == "wide":
        return bfp__run_wide(x, layer, m, n, k, state)
    if kind == "sk2":
        return bfp__run_sk2(x, layer, m, n, k, state)
    if kind == "gemm":
        return bfp__run_gemm(x, layer, m, n, k, state)
    if kind == "gq":
        return bfp__run_gq(x, layer, m, n, k, state)
    return bfp__run_torch(x, layer, m, n, k, state)
def bfp__static_choice(layer, m, state):
    route = bfp__route(layer, m, state["sm90"])
    if not state.get("old_paths", True):
        if route == "skinny":
            route = "sk2" if (bfp__sk2_name(layer, m) in state.get("sk2", {})
                              and bfp__route_key(layer, m, "sk2") not in state.get("disabled", ())) else "torch"
        elif route == "wide" and layer != "router" and not bfp_WIDE_BF16:
            route = "torch"
    if route != "torch" and bfp__route_key(layer, m, route) in state.get("disabled", ()):
        route = "gemm" if (layer == "router" and route == "wide" and state["sm90"]
                           and bfp__route_key(layer, m, "gemm") not in state["disabled"]) else "torch"
    if route == "skinny":
        mtk = bfp__mt_key(m)
        return ("skinny", bfp_TMA_CONFIGS[(layer, mtk)], (layer, mtk))
    return (route,)
def bfp__candidates(layer, m, state):
    """Implementations worth timing for (layer, m): the static choice, alternative skinny configs, cuBLAS."""
    c = [bfp__static_choice(layer, m, state)]
    if c[0][0] == "skinny" and (layer, m) in bfp_TMA_ALT and ("skinny_alt", layer, m) not in state["disabled"]:
        c.append(("skinny", bfp_TMA_ALT[(layer, m)], ("alt", layer, m)))
    if (c[0][0] == "wide" and layer == "router" and state["sm90"]
            and bfp__route_key(layer, m, "gemm") not in state["disabled"]):
        c.append(("gemm",))
    if (m <= 32 and c[0][0] != "sk2" and bfp__sk2_name(layer, m) in state.get("sk2", {})
            and bfp__route_key(layer, m, "sk2") not in state["disabled"]):
        c.insert(0, ("sk2",))
    if (bfp_USE_GQ and state["sm90"] and 32 < m <= 256 and layer != "router" and (layer, bfp__gq_bn(m)) in bfp_GQ_CONFIGS
            and bfp__route_key(layer, m, "gq") not in state["disabled"]):
        c.insert(0, ("gq",))
    if c[-1][0] != "torch" and all(ch[0] != "torch" for ch in c):
        c.append(("torch",))
    return c
bfp_AUTOTUNE = True
bfp_TUNE_M = (1, 16, 32, 8, 128, 256)
def bfp__autotune(weights, state):
    """Time each candidate as a CUDA graph replay from a cold L2 (a read sweep larger than L2 before every replay,
    per-replay events, candidates interleaved), on synthetic activations (reads only the weights), and keep the
    fastest per (layer, m)."""
    state["choice"] = {}
    if not bfp_AUTOTUNE:
        return
    dev = weights["o"].device
    flush = torch.ones(64 * 1024 * 1024 // 1024, 1024, dtype=torch.float32, device=dev)
    sink = torch.empty(1024, dtype=torch.float32, device=dev)
    g = torch.Generator(device=dev)
    g.manual_seed(4321)
    reps = 24
    for m in bfp_TUNE_M:
        for layer, w in weights.items():
            n = 1024 if (layer == "unpooler" and m <= 8) else w.shape[0]
            k = w.shape[1]
            cands = bfp__candidates(layer, m, state)
            if len(cands) < 2:
                continue
            x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
            graphs = []
            for ch in cands:
                bfp__run(ch, x, layer, m, n, k, state)
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    bfp__run(ch, x, layer, m, n, k, state)
                graphs.append(gr)
            evs = []
            for r in range(reps):
                order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
                for i in order:
                    torch.sum(flush, dim=0, out=sink)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    graphs[i].replay()
                    e1.record()
                    evs.append((i, e0, e1))
            torch.cuda.synchronize()
            per = [[] for _ in cands]
            for i, e0, e1 in evs:
                per[i].append(e0.elapsed_time(e1))
            med = [sorted(v)[len(v) // 2] for v in per]
            best = min(range(len(cands)), key=lambda i: med[i])
            state["choice"][(layer, m)] = cands[best]
            state.setdefault("tune_log", []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
            del graphs
    del flush
    torch.cuda.synchronize()
    for layer, m, tl in state.get("tune_log", []):
        ch = state["choice"][(layer, m)]
        desc = " ".join(f"{name}{'/' + 'x'.join(map(str, c[1])) if c[0] == 'skinny' else ''}={t}"
                        for (name, t), c in zip(tl, bfp__candidates(layer, m, state)))
        pick = ch[0] + ("/" + "x".join(map(str, ch[1])) if ch[0] == "skinny" else "")
        if False: print(f"[okc] tune {layer} m={m}: {desc} -> {pick}", file=sys.stderr)
    if False: print(f"[okc] disabled: {sorted(state['disabled'])}", file=sys.stderr)
def bfp__nearby_choice(layer, m, state):
    """An untuned m takes the choice tuned for the scored m of its bucket (1 | 2-8 | 9-16 | 17-32 | 33-128 |
    129-256): every implementation handles any m of its bucket."""
    tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
    if not tm:
        return None
    ch = state.get("choice", {}).get((layer, tm))
    if ch is None:
        return None
    if ch[0] == "gq" and (layer, bfp__gq_bn(m)) not in bfp_GQ_CONFIGS:
        return None
    return ch
BP_TOKENS = tuple(int(v) for v in os.environ.get("OKC_BP_TOKENS", "16,32").split(",") if v)
BP_LAYERS = tuple(v for v in os.environ.get("OKC_BP_LAYERS", "qkv_gate,o,pooler,unpooler,router").split(",") if v)
BP_PDL_N = int(os.environ.get("OKC_BP_PDL", "2"))
def bp_warm():
    bfp__get_ext()
def bp_prepare_layer(weights):
    """Their prepare() on the five dense matrices (packing, self-test against an FP64 reference, per-(layer, m) autotune on this GPU)."""
    return bfp_prepare({k: weights[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
def bp_proj(x, layer, n, st):
    global bfp_SK2_PDL
    m, k = x.shape
    bfp_SK2_PDL = BP_PDL_N
    choice = st.get("choice", {}).get((layer, m)) or bfp__nearby_choice(layer, m, st) or bfp__static_choice(layer, m, st)
    return bfp__run(choice, x, layer, m, n, k, st)
LT_LAYER_PLAN[('pooler', 128)] = [(0, [66, 134, 1, 0, 0, 0, 35, 0, 5])]
LT_LAYER_PLAN[('pooler', 256)] = [(0, [66, 125, 1, 0, 0, 4, 35, 0, 5])]
LT_FORCE = {('pooler', 256), ('pooler', 128)}
_PN_CTX = {"on": False, "used": False, "w": None, "ss": None}
LT_LAYER_PLAN[("unpooler", 256)] = [(1, [66, 20, 1, 0, 0, 4, 35, 0, 2])]
LT_LAYER_PLAN[("o", 256)] = [(1, [66, 20, 1, 0, 0, 4, 35, 0, 3])]
LT_LAYER_PLAN[("qkv_gate", 256)] = [(0, [66, 134, 1, 0, 0, 2, 35, 0, 9])]
LT_FORCE = set(LT_FORCE) | {("unpooler", 256), ("o", 256), ("qkv_gate", 256)}
RD_LAYER_PLAN[("gatez", 1024, 8)] = RD_LAYER_PLAN[("gate", 1024, 8)]  # tools/make_zhattn.py --gatez: the gate projection with the gating epilogue (rd_gemv LATE == 3)
_ZH = {}
_zh_prev_proj_forward = proj_forward
def proj_forward(x, layer, n, ps, out=None, prefetch=None):
    if layer == "o" and "o_swap" in _ZH:
        key = _ZH.pop("o_swap")
        rd = ps.get("rd")
        run = rd.get((key, n, 8)) if rd else None
        if run is not None and out is None and prefetch is None and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[0] == 8 and x.data_ptr() % 16 == 0:
            return run(x, None)
    return _zh_prev_proj_forward(x, layer, n, ps, out, prefetch)
if "_ZH" not in globals():
    _ZH = {}


# ---- standalone entry points (tools/make_proj_standalone.py) ----
class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor
_PROJ_LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
def prepare(weights):
    from concurrent.futures import ThreadPoolExecutor
    w5 = {k: weights[k] for k in _PROJ_LAYERS}
    pool = ThreadPoolExecutor(max_workers=3)
    f_bp = pool.submit(bp_warm) if ("bp_warm" in globals() and BP_TOKENS) else None  # the vendored kernels' nvcc builds beside this file's own
    f_rd = pool.submit(_rd_layer_prepare, w5) if RD_ON else None
    ps = proj_prepare(w5)
    if f_bp is not None:
        f_bp.result()
        ps["bp"] = bp_prepare_layer(weights)
    if f_rd is not None:
        ps["rd"] = f_rd.result()
        ps["lt"] = _lt_layer_prepare(weights, ps)
    pool.shutdown()
    torch.cuda.synchronize()
    return ps
def kernel_fn(data, state):
    cfg = data["config"]
    return proj_forward(data["x"], cfg["layer"], cfg["n"], state)

# draw s1d05 e
