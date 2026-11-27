# okc: problem=muse_bf16_proj
"""Dense projections out = x @ W[:n].T on H200.

m <= 32: swap-AB mma.sync (weights as MMA-M), weights repacked in prepare() into the m16n8k16
A-fragment order so each warp streams 512 contiguous bytes per 16x16 tile straight into registers.
Work is split stream-K over one CTA per SM along the linear tile stream; partial output tiles are
reduced in-kernel (fp32 atomics into a self-resetting workspace + per-tile unit counter).
The router runs on a BF16 hi + lo split of its FP32 weight with FP32 accumulation.
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define NWARPS 16
#define NTHREADS (NWARPS * 32)

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ uint2 ldg_lo(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg_nb(const uint32_t* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
// 12-bit weights: lo = the 8 low bf16 bytes of a lane's 8 weights (exponent lsb + mantissa); nb = 8 nibbles
// (sign << 3 | (exponent >> 1) - base), byte i holding weights i and i + 4. Rebuilds the 16-byte A fragment.
__device__ __forceinline__ uint4 decode12(uint2 lo, uint32_t nb, uint32_t B4) {
  uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
  uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
  uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
  uint4 r;
  r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
  r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
  return r;
}

__device__ __forceinline__ void mma16816(float4& c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void f4add(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

// Fragment-order entry e = f*32 + lane of a 16-row tile holds (row g / g+8, token 8f+2t / +1).
template <bool OUTF32>
__device__ __forceinline__ void write_tile(void* out, int N, int m, int T, int e, float4 v) {
  int f = e >> 5, ln = e & 31, gg = ln >> 2, tt = ln & 3;
  float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int r = 0; r < 4; r++) {
    int row = gg + 8 * (r >> 1), tok = 8 * f + 2 * tt + (r & 1);
    if (tok < m) {
      size_t o = (size_t)tok * N + T * 16 + row;
      if (OUTF32) reinterpret_cast<float*>(out)[o] = vv[r];
      else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16(vv[r]);
    }
  }
}

// Block decomposition: CTA (g, p) = n-tiles [g*NTC, +NTC) x k-tiles [p*Kt/SK, (p+1)*Kt/SK).
// Warp (wn, wk): n-tiles [wn*NTW, +NTW) of the CTA x its wk-th share of the CTA's k-tiles.
// W is packed [g][p][wn][wk][kt][nt] in 512-byte (TPU x 512 for hi+lo) mma A-fragment tiles.
template <int MF, int NTW, int DK, int TPU, bool OUTF32>
__global__ void __launch_bounds__(NTHREADS, 1)
bgemv_kernel(const uint2* __restrict__ Wlo, const uint32_t* __restrict__ Wnb, uint32_t B4a, uint32_t B4b,
             const int* __restrict__ eoff, const int2* __restrict__ esc,
             const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
             float4* __restrict__ ws, int* __restrict__ cnt, int m, int N, int K, int NTC, int SK, int WK) {
  constexpr int PER = MF * 32;
  constexpr int D = NTW * DK;
  extern __shared__ __align__(16) unsigned char smem[];
  const int Kt = K >> 4;
  const int g = blockIdx.x / SK, p = blockIdx.x - g * SK;
  const int kb = (p * Kt) / SK, KTC = ((p + 1) * Kt) / SK - kb;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wn = warp / WK, wk = warp - wn * WK;
  const int kw0 = (wk * KTC) / WK, KW = ((wk + 1) * KTC) / WK - kw0;
  const int xstride = KTC * 16 + 8;
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);

  // 1) x[:, kb*16 : (kb+KTC)*16] -> smem (cp.async), issued before the weight stream.
  {
    const int cpr = KTC * 2;
    const int items = m * cpr;
    const __nv_bfloat16* xb = x + kb * 16;
    for (int it = tid; it < items; it += NTHREADS) {
      int row = it / cpr, ch = it - row * cpr;
      uint32_t dst = (uint32_t)__cvta_generic_to_shared(xs + row * xstride + ch * 8);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(xb + (size_t)row * K + ch * 8) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }

  // 2) weight stream: D tiles in flight; loads unconditional (clamped) so they land in place.
  const int n = KW * NTW;
  const size_t t0 = ((size_t)(g * Kt + kb) * NTC + (size_t)(wn * KTC + kw0) * NTW) * TPU;  // first tile
  const uint2* wlp = Wlo + t0 * 32 + lane;
  const uint32_t* wnp = Wnb + t0 * 32 + lane;
  const int last = n - 1;
  uint2 blo[D][TPU];
  uint32_t bnb[D][TPU];
#pragma unroll
  for (int d = 0; d < D; d++)
#pragma unroll
    for (int q = 0; q < TPU; q++) {
      const size_t o = ((size_t)min(d, last) * TPU + q) * 32;
      blo[d][q] = ldg_lo(wlp + o);
      bnb[d][q] = ldg_nb(wnp + o);
    }
  // this warp's escape list (weights outside the exponent window), consumed after the main loop
  const int wid = blockIdx.x * NWARPS + warp;
  const int e0 = __ldg(eoff + wid), ne = __ldg(eoff + wid + 1) - e0;
  int2 ent = make_int2(0, 0);
  if (lane < ne) ent = __ldg(esc + e0 + lane);

  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();

  float4 acc[NTW][MF];
#pragma unroll
  for (int i = 0; i < NTW; i++)
#pragma unroll
    for (int f = 0; f < MF; f++) acc[i][f] = make_float4(0.f, 0.f, 0.f, 0.f);

  const int gq = lane >> 2, tq = lane & 3;
  const __nv_bfloat16* xl = xs + gq * xstride + kw0 * 16 + 2 * tq;
  auto bfrag = [&](int kt, uint32_t* b0, uint32_t* b1) {
#pragma unroll
    for (int f = 0; f < MF; f++) {
      b0[f] = 0u; b1[f] = 0u;
      if (f * 8 + gq < m) {
        const __nv_bfloat16* px = xl + f * 8 * xstride + kt * 16;
        b0[f] = *reinterpret_cast<const uint32_t*>(px);
        b1[f] = *reinterpret_cast<const uint32_t*>(px + 8);
      }
    }
  };

  auto bfrag1 = [&](int kt, int f, uint32_t& b0, uint32_t& b1) {
    b0 = 0u; b1 = 0u;
    if (f * 8 + gq < m) {
      const __nv_bfloat16* px = xl + f * 8 * xstride + kt * 16;
      b0 = *reinterpret_cast<const uint32_t*>(px);
      b1 = *reinterpret_cast<const uint32_t*>(px + 8);
    }
  };
  int kt = 0;
#pragma unroll 1
  for (; kt + DK <= KW; kt += DK) {
#pragma unroll
    for (int dk = 0; dk < DK; dk++) {
      uint4 wt[NTW][TPU];
#pragma unroll
      for (int i = 0; i < NTW; i++) {
        const int d = dk * NTW + i;
#pragma unroll
        for (int q = 0; q < TPU; q++) {
          wt[i][q] = decode12(blo[d][q], bnb[d][q], q == 0 ? B4a : B4b);
          const size_t o = ((size_t)min((kt + DK) * NTW + d, last) * TPU + q) * 32;
          blo[d][q] = ldg_lo(wlp + o);
          bnb[d][q] = ldg_nb(wnp + o);
        }
      }
#pragma unroll
      for (int f = 0; f < MF; f++) {
        uint32_t b0, b1;
        bfrag1(kt + dk, f, b0, b1);
#pragma unroll
        for (int i = 0; i < NTW; i++)
#pragma unroll
          for (int q = 0; q < TPU; q++) mma16816(acc[i][f], wt[i][q], b0, b1);
      }
    }
  }
#pragma unroll
  for (int dk = 0; dk < DK - 1; dk++) {
    if (kt + dk < KW) {
      uint4 wt[NTW][TPU];
#pragma unroll
      for (int i = 0; i < NTW; i++)
#pragma unroll
        for (int q = 0; q < TPU; q++) wt[i][q] = decode12(blo[dk * NTW + i][q], bnb[dk * NTW + i][q], q == 0 ? B4a : B4b);
#pragma unroll
      for (int f = 0; f < MF; f++) {
        uint32_t b0, b1;
        bfrag1(kt + dk, f, b0, b1);
#pragma unroll
        for (int i = 0; i < NTW; i++)
#pragma unroll
          for (int q = 0; q < TPU; q++) mma16816(acc[i][f], wt[i][q], b0, b1);
      }
    }
  }
  // escapes: acc += (w - coded) * x for each weight outside the window (exact products, fp32 adds)
#pragma unroll 1
  for (int bi = 0; bi < ne; bi += 32) {
    if (bi > 0) ent = (bi + lane < ne) ? __ldg(esc + e0 + bi + lane) : make_int2(0, 0);
    const int cb = min(32, ne - bi);
#pragma unroll 1
    for (int q2 = 0; q2 < cb; q2++) {
      const int pos = __shfl_sync(0xffffffffu, ent.x, q2);
      const float dl = __int_as_float(__shfl_sync(0xffffffffu, ent.y, q2));
      const int ti = pos >> 8, pe = pos & 255;
      const int u = ti / TPU, jj = u / NTW, nt = u - jj * NTW;
      const int le = pe >> 3, el = pe & 7;
      const int rh = (el >> 1) & 1, kcol = 8 * (el >> 2) + 2 * (le & 3) + (el & 1);
      if ((le >> 2) == gq) {
        const __nv_bfloat16* xc = xs + (kw0 + jj) * 16 + kcol;
#pragma unroll
        for (int f = 0; f < MF; f++) {
          const int tk = 8 * f + 2 * tq;
          const float x0 = tk < m ? __bfloat162float(xc[tk * xstride]) : 0.f;
          const float x1 = tk + 1 < m ? __bfloat162float(xc[(tk + 1) * xstride]) : 0.f;
#pragma unroll
          for (int i = 0; i < NTW; i++) {
            if (i == nt) {
              if (rh == 0) { acc[i][f].x += dl * x0; acc[i][f].y += dl * x1; }
              else { acc[i][f].z += dl * x0; acc[i][f].w += dl * x1; }
            }
          }
        }
      }
    }
  }
  __syncthreads();                                   // x no longer needed: reuse smem for the reduce

  // 3) reduce over the WK warps sharing each n-tile (fixed order)
  float4* red = reinterpret_cast<float4*>(smem);     // [WK][NTC][PER]
#pragma unroll
  for (int i = 0; i < NTW; i++)
#pragma unroll
    for (int f = 0; f < MF; f++) red[(wk * NTC + wn * NTW + i) * PER + f * 32 + lane] = acc[i][f];
  __syncthreads();
  const int tot = NTC * PER;
  for (int e = tid; e < tot; e += NTHREADS) {
    float4 s = red[e];
    for (int w = 1; w < WK; w++) f4add(s, red[w * tot + e]);
    if (SK == 1) write_tile<OUTF32>(out, N, m, g * NTC + e / PER, e % PER, s);
    else __stcg(ws + (size_t)blockIdx.x * tot + e, s);
  }
  if (SK == 1) return;

  // 4) split-K across the SK CTAs of group g (co-resident: cooperative launch). Each arrives on an epoch
  //    counter (never reset: every call adds exactly SK), waits for the rest, then reduces its 1/SK share
  //    of the group's partials in a fixed order.
  __syncthreads();
  if (tid == 0) {
    int old, v;
    asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
    const int target = (old / SK + 1) * SK;
    do {
      asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
    } while (v - target < 0);
  }
  __syncthreads();
  const float4* src = ws + (size_t)g * SK * tot;
  const int ebeg = (p * tot) / SK, eend = ((p + 1) * tot) / SK;
  for (int e = ebeg + tid; e < eend; e += NTHREADS) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int q0 = 0; q0 < SK; q0 += 16) {
      float4 v[16];
#pragma unroll
      for (int q = 0; q < 16; q++)
        if (q0 + q < SK) v[q] = __ldcg(src + (size_t)(q0 + q) * tot + e);
#pragma unroll
      for (int q = 0; q < 16; q++)
        if (q0 + q < SK) f4add(s, v[q]);
    }
    write_tile<OUTF32>(out, N, m, g * NTC + e / PER, e % PER, s);
  }
}

template <int MF, int NTW, int DK, int TPU, bool OUTF32>
void launch_b(const torch::Tensor& Wlo, const torch::Tensor& Wnb, int64_t B4a, int64_t B4b, const torch::Tensor& eoff,
              const torch::Tensor& esc, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws,
              torch::Tensor& cnt, int N, int K, int NTC, int SK, int WN, int WK) {
  int m = x.size(0);
  int NT = N / 16, Kt = K / 16, G = (NT / NTC) * SK;
  int maxktc = (Kt + SK - 1) / SK;
  size_t xbytes = (size_t)m * (maxktc * 16 + 8) * 2;
  size_t rbytes = (size_t)WK * NTC * MF * 32 * 16;
  size_t smem = std::max(xbytes, rbytes);
  TORCH_CHECK(smem <= 200 * 1024, "smem too large");
  TORCH_CHECK(WN * WK == NWARPS && NTC == WN * NTW && NT % NTC == 0 && SK <= 64, "bad config");
  TORCH_CHECK(SK == 1 || (size_t)G * NTC * MF * 32 * 4 <= (size_t)ws.numel(), "workspace too small");
  auto kern = bgemv_kernel<MF, NTW, DK, TPU, OUTF32>;
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
    attr_set = true;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(G);
  lc.blockDim = dim3(NTHREADS);
  lc.dynamicSmemBytes = smem;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeCooperative;
  la[0].val.cooperative = 1;
  lc.attrs = la;
  lc.numAttrs = SK > 1 ? 1 : 0;
  cudaError_t err = cudaLaunchKernelEx(&lc, kern,
      reinterpret_cast<const uint2*>(Wlo.data_ptr()), reinterpret_cast<const uint32_t*>(Wnb.data_ptr()),
      (uint32_t)B4a, (uint32_t)B4b, eoff.data_ptr<int>(), reinterpret_cast<const int2*>(esc.data_ptr<int>()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      out.data_ptr(), reinterpret_cast<float4*>(ws.data_ptr<float>()), cnt.data_ptr<int>(), m, N, K, NTC, SK, WK);
  TORCH_CHECK(err == cudaSuccess, "launch failed: ", cudaGetErrorString(err));
}

void bgemv(torch::Tensor Wlo, torch::Tensor Wnb, int64_t B4a, int64_t B4b, torch::Tensor eoff, torch::Tensor esc, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
           int64_t N, int64_t K, int64_t NTC, int64_t SK, int64_t WN, int64_t WK, int64_t tpu) {
  int m = x.size(0);
  int MF = m <= 8 ? 1 : (m <= 16 ? 2 : (m <= 32 ? 4 : 16));
  int NTW = NTC / WN;
#define B_CASE(MFV, NTWV, DKV, TPUV, F32)                                                     \
  if (MF == MFV && NTW == NTWV && tpu == TPUV && (out.scalar_type() == torch::kFloat32) == F32) { \
    launch_b<MFV, NTWV, DKV, TPUV, F32>(Wlo, Wnb, B4a, B4b, eoff, esc, x, out, ws, cnt, N, K, NTC, SK, WN, WK);            \
    return;                                                                                   \
  }
  B_CASE(1, 1, 8, 1, false) B_CASE(1, 2, 4, 1, false) B_CASE(1, 3, 3, 1, false) B_CASE(1, 4, 2, 1, false)
  B_CASE(2, 1, 8, 1, false) B_CASE(2, 2, 4, 1, false) B_CASE(2, 3, 3, 1, false) B_CASE(2, 4, 2, 1, false)
  B_CASE(4, 1, 8, 1, false) B_CASE(4, 2, 4, 1, false) B_CASE(4, 3, 3, 1, false) B_CASE(4, 4, 2, 1, false)
  B_CASE(1, 1, 4, 2, true) B_CASE(2, 1, 4, 2, true) B_CASE(4, 1, 4, 2, true) B_CASE(16, 1, 2, 2, true)
  TORCH_CHECK(false, "no kernel instance for this config");
}
"""

CPP_SRC = "void bgemv(torch::Tensor Wlo, torch::Tensor Wnb, int64_t B4a, int64_t B4b, torch::Tensor eoff, torch::Tensor esc, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t K, int64_t NTC, int64_t SK, int64_t WN, int64_t WK, int64_t tpu);"

_ext = None
_wg = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="muse_bf16_proj_bgemv_v21",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["bgemv"],
            extra_cuda_cflags=["-O3", "-lineinfo", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"],
            verbose=False,
        )
    return _ext


def _wgmma_fn(n):
    nr = n // 2
    regs = ", ".join(f"%{i}" for i in range(nr))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return f"""
__device__ __forceinline__ void wgmma_n{n}(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
    "{{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;\\n"
    "}}\\n"
    : {cons}
    : "l"(da), "l"(db));
}}
"""


def _wgmma_rs_fn(n):
    nr = n // 2
    regs = ", ".join(f"%{i}" for i in range(nr))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return f"""
__device__ __forceinline__ void wgmma_rs_n{n}(float* d, const uint4& a, uint64_t db) {{
  asm volatile("{{\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
    "{{{regs}}}, {{%{nr}, %{nr + 1}, %{nr + 2}, %{nr + 3}}}, %{nr + 4}, 1, 1, 1, 0;\\n"
    "}}\\n"
    : {cons}
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
}}
"""


WG_SRC = r"""
#ifndef WG_ZP0
#define WG_ZP0 0
#endif
#ifndef WG_ZSL
#define WG_ZSL 0
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
#ifndef WG_FB
#define WG_FB 16
#endif
#ifndef WG_WARM
#define WG_WARM 0
#endif
#ifndef WG_NOMC
#define WG_NOMC 0
#endif
#ifndef WG_COOP
#define WG_COOP 1
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c));
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
  asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
               "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(smem_u32(dst)), "l"((uint64_t)tm), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d_mc(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
               " [%0], [%1, {%4, %5}], [%2], %3, %6;"
               :: "r"(smem_u32(dst)), "l"((uint64_t)tm), "r"(smem_u32(bar)), "h"((uint16_t)3), "r"(c0), "r"(c1), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint64_t gdesc(const void* p) {
  return (uint64_t)((smem_u32(p) & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int r) {
  uint32_t o;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r));
  return o;
}
__device__ __forceinline__ void st_dsmem(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ float4 ld_dsmem(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float4 upk(float4 v) { return v; }
__device__ __forceinline__ float4 upk(uint2 v) {
  float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
  float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void st_cg(float4* p, float4 v) { __stcg(p, v); }
__device__ __forceinline__ void st_cg(uint2* p, uint2 v) { __stcg(p, v); }
__device__ __forceinline__ void f4add(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

WGMMA_FNS

template <int BN>
__device__ __forceinline__ void wgmma_rs_bn(float* d, const uint4& a, uint64_t db) {
  if constexpr (BN == 256) wgmma_rs_n256(d, a, db);
  else if constexpr (BN == 128) wgmma_rs_n128(d, a, db);
  else if constexpr (BN == 64) wgmma_rs_n64(d, a, db);
  else wgmma_rs_n32(d, a, db);
}
// 12-bit weights: lo = the 8 low bf16 bytes of a lane's 8 weights (exponent lsb + mantissa); nb = 8 nibbles
// (sign << 3 | (exponent >> 1) - base), byte i holding weights i and i + 4. Rebuilds the 16-byte A fragment.
__device__ __forceinline__ uint4 decode12(uint2 lo, uint32_t nb, uint32_t B4) {
  uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
  uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
  uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
  uint4 r;
  r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
  r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
  return r;
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, int bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_g2s_mc(void* dst, const void* src, int bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1], %2, [%3], %4, %5;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "h"((uint16_t)3), "l"(pol) : "memory");
}
struct CP {
  const uint8_t* wlo; const uint8_t* wnb; const uint2* esc; const int* eoff; uint32_t B4;
};
constexpr int ESC_CAP = 64;

template <int BN>
__device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db) {
  if constexpr (BN == 256) wgmma_n256(d, da, db);
  else if constexpr (BN == 128) wgmma_n128(d, da, db);
  else if constexpr (BN == 64) wgmma_n64(d, da, db);
  else wgmma_n32(d, da, db);
}

__device__ __forceinline__ int fdivi(int a, int b) {
  int q = __float2int_rz(__fdividef((float)a, (float)b));
  if ((q + 1) * b <= a) q++;
  if (q * b > a) q--;
  return q;
}
template <int BN, int ST, bool OUTF32, int CL, bool CMP, int BM>
__global__ void __launch_bounds__(384, 1)
wg_kernel(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, void* __restrict__ out,
          float4* __restrict__ ws, int* __restrict__ cnt, int m, int N, int KA, int Kx, int NTN, int SK, long long* tsb,
          const CP cp, int la_arg) {
  const int la = 2; (void)la_arg;   // every split-K config runs the RA epilogue (SK 1 / CL 2 pairs need no finalize)
#ifdef WG_DBG
#define STAMP(k) do { if (threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_)); tsb[blockIdx.x * 8 + (k)] = t_; } } while (0)
#else
#define STAMP(k) do {} while (0)
#endif
  STAMP(0);
  // BM = weight rows per CTA: 128 (warpgroup wg owns rows 64*wg..) or 64 (both warpgroups share the rows and take
  // alternate k tiles; their partial tiles are added through smem after the main loop)
  static_assert(BM == 128 || (BM == 64 && CL == 1 && !CMP), "BM 64 only without clusters / compression");
  constexpr int ABYTES = CMP ? 12288 : BM * 128, BBYTES = BN * 128, STB = ABYTES + BBYTES;
  constexpr int NR = BN / 2;          // accumulator regs per thread
  constexpr int NJ = BN / 8;          // float4 groups per thread
  extern __shared__ __align__(1024) unsigned char smraw[];
  unsigned char* sm = (unsigned char*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  __shared__ uint64_t full[ST], empty[ST], rbar, zbar;
  const int SKz = CL == 2 ? SK / 2 : SK;
  const bool raz = la == 2 && SKz > 1;   // reduce-add split-K: the group zeroes its output tile in-kernel
  const int tid = threadIdx.x;
  // CL: 1 = no cluster, 2 = cluster pair over K (DSMEM reduce), 3 = cluster pair over n tiles (x multicast)
  int g, p, nt, tt;
  if constexpr (CL == 3) {
    nt = blockIdx.x % NTN; const int r_ = blockIdx.x / NTN; p = r_ % SK; tt = r_ / SK; g = tt * NTN + nt;
  } else if constexpr (CL == 6) {
    // cluster pair = two token blocks of one weight tile (the weight tile is multicast, half by each rank)
    const int pr = blockIdx.x >> 1; nt = pr % NTN; const int r_ = pr / NTN; p = r_ % SK; tt = (r_ / SK) * 2 + (blockIdx.x & 1);
    g = tt * NTN + nt;
  } else {
    g = fdivi(blockIdx.x, SK); p = blockIdx.x - g * SK; tt = fdivi(g, NTN); nt = g - tt * NTN;
  }
  const int KT = KA >> 6;
  const int kb = fdivi(p * KT, SK), ke = fdivi((p + 1) * KT, SK), nk = ke - kb;
  // stage i -> slot s: expect the bytes, then A (bulk copy of the pre-swizzled tile) and B (x tile, TMA)
  auto issue = [&](int i, int s, uint64_t pa, uint64_t pb) {
    mbar_expect(&full[s], STB);
    const int k = (kb + i) * 64;
    if constexpr (CMP) {
      const size_t blk = (size_t)nt * KT + kb + i;
      bulk_g2s(sm + s * STB, cp.wlo + blk * 8192, 8192, &full[s], pa);
      bulk_g2s(sm + s * STB + 8192, cp.wnb + blk * 4096, 4096, &full[s], pa);
    } else {
      // weights pre-swizzled in prepare(): [n tile][k tile][BM rows][8 chunks, chunk c at c ^ (row & 7)], one bulk copy
      const uint8_t* ab = cp.wlo + ((size_t)nt * KT + kb + i) * (BM * 128);
      if constexpr (CL == 6) {
        const int h = (blockIdx.x & 1) * (BM / 2);
        bulk_g2s_mc(sm + s * STB + h * 128, ab + h * 128, BM / 2 * 128, &full[s], pa);
      } else {
        bulk_g2s(sm + s * STB, ab, BM * 128, &full[s], pa);
      }
    }
    if constexpr (CL == 3 && !WG_NOMC) {
      const int h = (nt & 1) * (BN / 2);
      tma2d_mc(sm + s * STB + ABYTES + h * 128, &tmB, &full[s], k % Kx, tt * BN + h, pb);
    } else {
      tma2d(sm + s * STB + ABYTES, &tmB, &full[s], k % Kx, tt * BN, pb);
    }
  };
  // CL 1/2 (no multicast): thread 0 initialised the barriers itself, so it issues the first ring of stages before the
  // CTA-wide sync (saves the sync on the cold-start critical path)
  constexpr bool EARLY = (CL == 1 || CL == 2) && (OUTF32 || BN == 256);
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmA) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmB) : "memory");
    for (int s = 0; s < ST; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], BM == 64 ? 4 : ((CL == 3 || CL == 6) ? 16 : 8)); }
    mbar_init(&rbar, 1);
    mbar_init(&zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (EARLY) {
      uint64_t pa, pb;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
      for (int i = 0; i < min(ST, nk); i++) issue(i, i, pa, pb);
    }
  }
  if constexpr (CL == 3 || CL == 6) cluster_sync(); else __syncthreads();
  if (tid < 128) {
    // register reallocation: the producer warpgroup gives registers to the two consumer warpgroups
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (tid == 0) {
      uint64_t pa, pb;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
      for (int i = EARLY ? min(ST, nk) : 0; i < nk; i++) {
        const int s = i % ST, r = i / ST;
        if (r > 0) mbar_wait(&empty[s], (r - 1) & 1);
        issue(i, s, pa, pb);
      }
    }
    if (raz && tid >= 32) {
      // producer warps 1-3 zero 1/SK of the group's output tile (tokens [tt*BN, +BN) < m, features [nt*BM, +BM)),
      // arrive on the group counter and wait for the whole group (the consumers wait on zbar before adding)
      constexpr int ESZ = OUTF32 ? 4 : 2, CPZ = BM * ESZ / 16;
      const int tb0 = tt * BN, nrow = min(BN, m - tb0), tot = nrow * CPZ;
      const int e1 = WG_ZP0 ? (p == 0 ? tot : 0) : ((p + 1) * tot) / SK;
      for (int e = (p * tot) / SK + tid - 32; e < e1; e += 96) {
        const int c = e / CPZ, q = e - c * CPZ;
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16) =
            make_uint4(0u, 0u, 0u, 0u);
      }
      asm volatile("bar.sync 2, 96;" ::: "memory");
      if (tid == 32) {
        int old, v;
        asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
#if WG_ZP0
        const int ep = old / SK + 1;
        if (p == 0) asm volatile("st.release.gpu.s32 [%0], %1;" :: "l"(cnt + 512 + g), "r"(ep) : "memory");
        else while (true) {
          asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + 512 + g) : "memory");
          if (v - ep >= 0) break;
          if (WG_ZSL) __nanosleep(WG_ZSL);
        }
#else
        const int target = (old / SK + 1) * SK;
        while (true) {
          asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
          if (v - target >= 0) break;
          if (WG_ZSL) __nanosleep(WG_ZSL);
        }
#endif
        mbar_arrive(&zbar);
      }
    }
    if constexpr (CL == 2) { cluster_sync(); cluster_arrive(); cluster_wait(); }
    if constexpr (CL == 3 || CL == 6) { cluster_arrive(); cluster_wait(); }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
  const int ct = tid - 128, wg = ct >> 7, w = ct >> 5, lane = ct & 31;
#if WG_WARM
  // warm the address translation of the split-K workspace and the output early (cold TLB after an L2 flush)
  if (SK > 1 && ct < 32) {
    const unsigned char* wsb = reinterpret_cast<const unsigned char*>(ws);
    const size_t gb = (size_t)g * SK * BN * 128 * (OUTF32 ? 4 : 2);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(wsb + gb + (size_t)ct * (SK * BN * 128 * (OUTF32 ? 4 : 2) / 32)));
  }
  if (ct == 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const unsigned char*>(out) + ((size_t)min(tt * BN, m - 1) * N + nt * 128) * (OUTF32 ? 4 : 2)));
  if (ct == 33) asm volatile("prefetch.global.L2 [%0];" :: "l"(cnt + g));
#endif
  float d[NR];
#pragma unroll
  for (int i = 0; i < NR; i++) d[i] = 0.f;
  if constexpr (CMP) {
    // this warp's escapes (weights outside the 12-bit window) in its k range, patched into the decoded fragments
    // fixed 64-entry list per (n tile, warp), sorted by key, padded with key 0xFFFFFFFF; two entries per lane
    const uint2* eg = cp.esc + (size_t)(nt * 8 + w) * ESC_CAP;
    const uint2 E0 = __ldg(eg + lane), E1 = __ldg(eg + 32 + lane);
    int ep = 0;
    uint32_t key = 0xFFFFFFFFu;
    auto ekey = [&](int e) -> uint32_t {
      const uint32_t k0 = __shfl_sync(0xFFFFFFFFu, e < 32 ? E0.x : E1.x, e & 31);
      return e < ESC_CAP ? k0 : 0xFFFFFFFFu;
    };
    uint4 aA[4], aB[4];
    auto step = [&](int i, uint4 (&a)[4], uint4 (&ap)[4]) {
      const int s = i % ST;
      mbar_wait(&full[s], (i / ST) & 1);
      if (i == 0) STAMP(1);
      const unsigned char* As = sm + s * STB;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const int o = (w * 4 + kk) * 32 + lane;
        a[kk] = decode12(*reinterpret_cast<const uint2*>(As + o * 8), *reinterpret_cast<const uint32_t*>(As + 8192 + o * 4), cp.B4);
      }
      const uint32_t kt = kb + i;
      if (i == 0) {
        ep = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)kb)) +
             __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)kb));
        key = ekey(ep);
      }
      while ((key >> 10) == kt) {
        const uint32_t val = __shfl_sync(0xFFFFFFFFu, ep < 32 ? E0.y : E1.y, ep & 31);
        if (((key >> 3) & 31) == (uint32_t)lane) {
          const int q = ((key >> 8) & 3) * 4 + ((key >> 1) & 3), hi = key & 1;
#pragma unroll
          for (int qq = 0; qq < 16; qq++) {
            if (qq == q) {
              uint32_t& r = (qq & 3) == 0 ? a[qq >> 2].x : (qq & 3) == 1 ? a[qq >> 2].y : (qq & 3) == 2 ? a[qq >> 2].z : a[qq >> 2].w;
              r = hi ? ((r & 0xFFFFu) | (val << 16)) : ((r & 0xFFFF0000u) | val);
            }
          }
        }
        ep++;
        key = ekey(ep);
      }
      const uint64_t db = gdesc(sm + s * STB + ABYTES);
#pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < 4; kk++) wgmma_rs_bn<BN>(d, a[kk], db + 2 * kk);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
      if (i > 0) {
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
        for (int kk = 0; kk < 4; kk++) asm volatile("" : "+r"(ap[kk].x), "+r"(ap[kk].y), "+r"(ap[kk].z), "+r"(ap[kk].w) :: "memory");
        if (lane == 0) mbar_arrive(&empty[(i - 1) % ST]);
      }
    };
    for (int i = 0; i < nk; i += 2) {
      step(i, aA, aB);
      if (i + 1 < nk) step(i + 1, aB, aA);
    }
  } else if constexpr (BM == 64) {
    for (int i = wg; i < nk; i += 2) {
      const int s = i % ST;
      mbar_wait(&full[s], (i / ST) & 1);
      if (i == 0) STAMP(1);
      const uint64_t da = gdesc(sm + s * STB), db = gdesc(sm + s * STB + ABYTES);
#pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_bn<BN>(d, da + 2 * k, db + 2 * k);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
      if (i >= 2) {
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        if (lane == 0) mbar_arrive(&empty[(i - 2) % ST]);
      }
    }
  } else
  for (int i = 0; i < nk; i++) {
    const int s = i % ST;
    mbar_wait(&full[s], (i / ST) & 1);
    if (i == 0) STAMP(1);
    const uint64_t da = gdesc(sm + s * STB + wg * 8192), db = gdesc(sm + s * STB + ABYTES);
#pragma unroll
    for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) wgmma_bn<BN>(d, da + 2 * k, db + 2 * k);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    // keep DW wgmma groups in flight (small per-stage groups are latency-bound); release the stage DW back
    constexpr int DW = BN <= 32 ? 4 : (ST >= 6 ? 2 : 1);
    static_assert(DW <= ST - 2, "DW");
    if (i >= DW) {
      asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(DW) : "memory");
      if (lane == 0) {
        mbar_arrive(&empty[(i - DW) % ST]);
        if constexpr (CL == 3) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (nt & 1) ^ 1));
        if constexpr (CL == 6) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (blockIdx.x & 1) ^ 1));
      }
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
  STAMP(2);
  if constexpr (CL == 3 || CL == 6) cluster_arrive();          // no more remote traffic from me (wait before exit)
  asm volatile("bar.sync 1, 256;" ::: "memory");   // all consumers done with the pipeline smem

  // epilogue tile in smem: T[token][row], row stride RS elements
  constexpr int RS = BM + (OUTF32 ? 4 : 8);
  constexpr int TOFF = (CL == 2 || BM == 64) ? NJ * 256 * 16 : 0;
  constexpr int NJS = BM == 64 ? NJ / 2 : NJ;     // j groups per thread after the BM 64 exchange
  const int wr = BM == 64 ? (w & 3) : (w & 7);    // 16-row slab of this warp
  const int r0 = wr * 16 + (lane >> 2), c0 = (lane & 3) * 2;
  auto jmap = [&](int jl) { return BM == 64 ? jl + wg * NJS : jl; };
  auto put = [&](int j, float4 v) {
    const int c = j * 8 + c0;
    if constexpr (OUTF32) {
      float* T = reinterpret_cast<float*>(sm + TOFF);
      T[c * RS + r0] = v.x; T[(c + 1) * RS + r0] = v.y; T[c * RS + r0 + 8] = v.z; T[(c + 1) * RS + r0 + 8] = v.w;
    } else {
      // stmatrix .trans: 8x8 blocks (features x tokens) land as token rows of 8 features
      __nv_bfloat16* T = reinterpret_cast<__nv_bfloat16*>(sm + TOFF);
      const uint32_t addr = smem_u32(T + (j * 8 + (lane & 7)) * RS + wr * 16 + ((lane >> 3) & 1) * 8);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(addr), "r"(pack_bf2(v.x, v.y)), "r"(pack_bf2(v.z, v.w)) : "memory");
    }
  };
  // split-K partials: fp32 for the fp32 (router) output, bf16 (4 per thread per j) for bf16 outputs
  using PT = typename std::conditional<OUTF32, float4, uint2>::type;
  auto pk = [](float4 v) -> PT {
    if constexpr (OUTF32) return v;
    else return make_uint2(pack_bf2(v.x, v.y), pack_bf2(v.z, v.w));
  };
  constexpr int PSZ = sizeof(PT);
  PT* wsp = reinterpret_cast<PT*>(ws);
  const int SKg = CL == 2 ? SK / 2 : SK, pg = CL == 2 ? p / 2 : p;
  int jb = 0, je = NJS;
  if constexpr (BM == 64) {
    // WG0 keeps j in [0, NJ/2), WG1 keeps [NJ/2, NJ); the other half goes through smem. Sum = WG0 part + WG1 part.
    float4* X = reinterpret_cast<float4*>(sm);
    const int lt = ct & 127;
#pragma unroll
    for (int u = 0; u < NJS; u++) {
      const int j = wg == 0 ? NJS + u : u;
      X[(u * 2 + (wg ^ 1)) * 128 + lt] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    PT* slot = wsp + (size_t)(g * SK + p) * NJS * 256 + ct;
#pragma unroll
    for (int u = 0; u < NJS; u++) {
      const int j = wg == 0 ? u : NJS + u;
      const float4 o = X[(u * 2 + wg) * 128 + lt];
      float4 a = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
      if (wg == 0) f4add(a, o); else { float4 t = o; f4add(t, a); a = t; }
      if (SK == 1) put(j, a); else st_cg(slot + u * 256, pk(a));
    }
  } else if constexpr (CL == 2) {
    // cluster pair = the two K-halves of one split: reduce through DSMEM, rank r owns j in [r*NJ/2, (r+1)*NJ/2)
    // each rank pushes the half of the tile its peer owns straight into the peer's smem (remote stores),
    // then adds the received half to its own registers: p0 + p1 in a fixed order.
    constexpr int H = NJ / 2;
    PT* S = reinterpret_cast<PT*>(sm);                         // my partial of the peer's half
    PT* R = reinterpret_cast<PT*>(sm + H * 256 * PSZ);         // the peer's partial of my half
    const int rank = p & 1;
    PT* slot = wsp + ((size_t)(g * SKg + pg) * NJ) * 256 + ct;
    jb = rank * H; je = jb + H;
    if (ct == 0) mbar_expect(&rbar, H * 256 * PSZ);
    cluster_sync();   // the peer is out of its main loop (its smem is free) and expects my bytes
    STAMP(3);
    if (rank == 0) {
#pragma unroll
      for (int u = 0; u < H; u++) S[u * 256 + ct] = pk(make_float4(d[4 * (H + u)], d[4 * (H + u) + 1], d[4 * (H + u) + 2], d[4 * (H + u) + 3]));
    } else {
#pragma unroll
      for (int u = 0; u < H; u++) S[u * 256 + ct] = pk(make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]));
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (ct == 0)
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(mapa(smem_u32(R), rank ^ 1)), "r"(smem_u32(S)), "r"(H * 256 * PSZ), "r"(mapa(smem_u32(&rbar), rank ^ 1))
                   : "memory");
    mbar_wait(&rbar, 0);
    cluster_arrive();  // my peer's copy into me is done; (wait before exit: my copy into the peer is done)
    STAMP(4);
    if (rank == 0) {
#pragma unroll
      for (int u = 0; u < H; u++) {
        float4 a = make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]);
        f4add(a, upk(R[u * 256 + ct]));
        if (SKg == 1 || la == 2) put(u, a); else st_cg(slot + u * 256, pk(a));
      }
    } else {
#pragma unroll
      for (int u = 0; u < H; u++) {
        float4 a = upk(R[u * 256 + ct]);
        f4add(a, make_float4(d[4 * (H + u)], d[4 * (H + u) + 1], d[4 * (H + u) + 2], d[4 * (H + u) + 3]));
        if (SKg == 1 || la == 2) put(H + u, a); else st_cg(slot + (H + u) * 256, pk(a));
      }
    }
  } else if (SK == 1 || la == 2) {
#pragma unroll
    for (int j = 0; j < NJ; j++) put(j, make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]));
  } else {
    PT* slot = wsp + (size_t)(g * SK + p) * NJS * 256;
#pragma unroll
    for (int j = 0; j < NJ; j++) st_cg(slot + j * 256 + ct, pk(make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3])));
  }
  if (SKg > 1 && la != 2) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
    STAMP(3);
    if (ct == 0) {
      int old, v;
      asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
      const int target = (old / SK + 1) * SK;
      do {
        asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
      } while (v - target < 0);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    STAMP(4);
    jb = (p * NJS) / SK; je = ((p + 1) * NJS) / SK;
    const PT* src = wsp + (size_t)g * SKg * NJS * 256 + ct;
    const int tot = (je - jb) * SKg;   // items (j-major, split-minor): fixed summation order
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    constexpr int FB = WG_FB;
#pragma unroll 1
    for (int b0 = 0; b0 < tot; b0 += FB) {
      PT v[FB];
#pragma unroll
      for (int u = 0; u < FB; u++) {
        const int idx = min(b0 + u, tot - 1);
        const int j = jb + idx / SKg, q = idx - (idx / SKg) * SKg;
        v[u] = __ldcg(src + (q * NJS + j) * 256);
      }
#pragma unroll
      for (int u = 0; u < FB; u++) {
        const int idx = b0 + u;
        if (idx < tot) {
          f4add(s, upk(v[u]));
          if (idx % SKg == SKg - 1) { put(jmap(jb + idx / SKg), s); s = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
      if (b0 == 0) STAMP(6);
    }
  }
  const bool ra = la == 2 && SKg > 1;
  asm volatile("bar.sync 1, 256;" ::: "memory");
  STAMP(7);
  if (ra) {
    // split-K by reduction into the zeroed output (generic-proxy reds: no proxy fences needed)
    mbar_wait(&zbar, 0);
    const int tb0 = tt * BN;
    {
      // thread-issued 16-byte vector reductions: faster than per-row TMA bulk reduce ops (the per-SM bulk path is slow)
      constexpr int ESZ = OUTF32 ? 4 : 2, CPR = BM * ESZ / 16;
      const int c0r = jb * 8, nrow = min(je * 8, m - tb0) - c0r;
      for (int e = ct; e < nrow * CPR; e += 256) {
        const int c = c0r + e / CPR, q = e % CPR;
        const uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * ESZ + q * 16);
        unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16;
        if constexpr (OUTF32)
          asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};" :: "l"(o), "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
                       "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w)) : "memory");
        else
          asm volatile("red.global.v4.bf16x2.add.noftz [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      if constexpr (CL >= 2) cluster_wait();
      return;
    }
    for (int c = jb * 8 + ct; c < je * 8; c += 256) {
      if (tb0 + c >= m) continue;
      unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * (OUTF32 ? 4 : 2);
      const uint32_t s_ = smem_u32(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2));
      if constexpr (OUTF32)
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * 4) : "memory");
      else
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * 2) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
    if constexpr (CL >= 2) cluster_wait();
    return;
  }
  // coalesced copy of the tokens of j groups [jb, je) (both halves for BM 64): BM rows per token
  constexpr int CPT = BM * (OUTF32 ? 4 : 2) / 16;  // 16-byte chunks per token
  constexpr int JW = BM == 64 ? 2 : 1;
  const int tbase = tt * BN;
  for (int e = ct; e < (je - jb) * JW * 8 * CPT; e += 256) {
    const int q = e % CPT, tk = (e / CPT) % 8, r = e / (CPT * 8);
    const int c = (jb + r / JW + (r % JW) * NJS) * 8 + tk;
    if (tbase + c >= m) continue;
    uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2) + q * 16);
    unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tbase + c) * N + nt * BM) * (OUTF32 ? 4 : 2) + q * 16;
    *reinterpret_cast<uint4*>(o) = v;
  }
  STAMP(5);
  if constexpr (CL >= 2) cluster_wait();
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
  static EncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p,
                "no cuTensorMapEncodeTiled");
    fn = (EncodeFn)p;
  }
  return fn;
}
static CUtensorMap make_map(const void* ptr, int rows, int cols, int box_rows) {
  CUtensorMap tm;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return tm;
}

template <int BN, int ST, bool OUTF32, int CL, bool CMP = false, int BM = 128>
void launch_wg(const torch::Tensor& A, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt,
               int N, int SK, CP cp = CP{}, int KAc = 0, int LA_ARG = 0) {
  const int m = x.size(0), Kx = x.size(1), KA = CMP ? KAc : A.size(1);
  const int NTN = N / BM, TT = (m + BN - 1) / BN, G = NTN * TT * SK;
  if (!CMP) cp.wlo = reinterpret_cast<const uint8_t*>(A.data_ptr());
  TORCH_CHECK(N % BM == 0 && KA % 64 == 0 && Kx % 64 == 0 && KA % Kx == 0, "bad shape");
  TORCH_CHECK(SK == 1 || (G <= 132 && (size_t)G * BN * 128 * 4 <= (size_t)ws.numel() * 4 && NTN * TT <= cnt.numel()), "bad split");
  CUtensorMap tb = make_map(x.data_ptr(), m, Kx, (CL == 3 && !WG_NOMC) ? BN / 2 : BN);
  CUtensorMap ta = CMP ? tb : make_map(A.data_ptr(), A.size(0), KA, CL == 6 ? BM / 2 : BM);
  TORCH_CHECK(CL != 6 || TT % 2 == 0, "weight multicast needs an even number of token blocks");
  TORCH_CHECK(CL != 3 || NTN % 2 == 0, "multicast needs an even number of n tiles");
  constexpr int STB = (CMP ? 96 + BN : BM + BN) * 128;
  constexpr int EPI = BN * (BM + (OUTF32 ? 4 : 8)) * (OUTF32 ? 4 : 2);
  constexpr int EPI2 = EPI + ((CL == 2 || BM == 64) ? BN / 8 * 256 * 16 : 0);
  constexpr int SMEM = (ST * STB > EPI2 ? ST * STB : EPI2) + 1024;
  static_assert(SMEM <= 227 * 1024, "smem");
  TORCH_CHECK(CL != 2 || SK % 2 == 0, "SK % CL");
  auto kern = wg_kernel<BN, ST, OUTF32, CL, CMP, BM>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(G);
  lc.blockDim = dim3(384);
  lc.dynamicSmemBytes = SMEM;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[2];
  int na = 0;
  if (CL > 1) {
    la[na].id = cudaLaunchAttributeClusterDimension;
    la[na].val.clusterDim.x = 2; la[na].val.clusterDim.y = 1; la[na].val.clusterDim.z = 1;
    na++;
  }
  if (SK > (CL == 2 ? 2 : 1) && WG_COOP && LA_ARG != 1) { la[na].id = cudaLaunchAttributeCooperative; la[na].val.cooperative = 1; na++; }
  lc.attrs = la;
  lc.numAttrs = na;
  cudaError_t err = cudaLaunchKernelEx(&lc, kern, ta, tb, out.data_ptr(), reinterpret_cast<float4*>(ws.data_ptr<float>()),
                                       cnt.data_ptr<int>(), m, N, KA, Kx, NTN, SK,
                                       reinterpret_cast<long long*>(ws.data_ptr<float>() + ws.numel() - 4096), cp, LA_ARG);
  TORCH_CHECK(err == cudaSuccess, "wg launch failed: ", cudaGetErrorString(err));
}

void wg_gemm(torch::Tensor A, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK,
             int64_t BN, int64_t CLa) {
  const bool f32 = out.scalar_type() == torch::kFloat32;
  const int CL = CLa & 15, la = CLa >> 4;
  if (CL == 6) {   // weight tile multicast over a token-block pair
    if (BN == 64 && !f32) return launch_wg<64, 8, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 64 && f32) return launch_wg<64, 8, true, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  }
  if (CL == 2) {
    if (BN == 256 && !f32) return launch_wg<256, 4, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 128 && !f32) return launch_wg<128, 6, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 128 && f32) return launch_wg<128, 6, true, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 32 && !f32) return launch_wg<32, 10, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 64 && !f32) return launch_wg<64, 8, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  }
  if (BN == 256 && !f32) return launch_wg<256, 4, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 128 && !f32) return launch_wg<128, 6, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 64 && !f32) return launch_wg<64, 8, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 32 && !f32) return launch_wg<32, 10, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 32 && f32) return launch_wg<32, 10, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 256 && f32) return launch_wg<256, 4, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 128 && f32) return launch_wg<128, 6, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 64 && f32) return launch_wg<64, 8, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  TORCH_CHECK(false, "no wg instance");
}


""".replace("WGMMA_FNS", "".join(_wgmma_fn(n) + _wgmma_rs_fn(n) for n in (32, 64, 128, 256)))

WG_CPP = "void wg_gemm(torch::Tensor A, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK, int64_t BN, int64_t CL);"


# router at m = 1: exact fp32 GEMV on the CUDA cores straight from the FP32 weights (no hi/lo split)
RG_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
__device__ __forceinline__ float4 ldg_f4(const float* p) {
  float4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ float bl(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bh(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
// out[t][r] = sum_k x[t][k] * W[r][k] in fp32; CTA = RPC rows, 16 warps split K, lane = 16 consecutive k
template <int MT, int RPC>
__global__ void __launch_bounds__(512, 1) rgemv(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                float* __restrict__ out, int m, int N, int K) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * RPC;
  const int kw = K / 16, k0 = w * kw + lane * 16;
  float acc[RPC][MT];
#pragma unroll
  for (int r = 0; r < RPC; r++)
#pragma unroll
    for (int t = 0; t < MT; t++) acc[r][t] = 0.f;
  for (int kc = 0; kc < kw; kc += 512) {
    float4 wv[RPC][4];
#pragma unroll
    for (int r = 0; r < RPC; r++)
#pragma unroll
      for (int q = 0; q < 4; q++) wv[r][q] = ldg_f4(W + (size_t)(r0 + r) * K + k0 + kc + 4 * q);
    uint4 xv[MT][2];
#pragma unroll
    for (int t = 0; t < MT; t++) {
      const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)min(t, m - 1) * K + k0 + kc);
      xv[t][0] = __ldg(xp); xv[t][1] = __ldg(xp + 1);
    }
#pragma unroll
    for (int t = 0; t < MT; t++) {
      const uint32_t u[8] = {xv[t][0].x, xv[t][0].y, xv[t][0].z, xv[t][0].w, xv[t][1].x, xv[t][1].y, xv[t][1].z, xv[t][1].w};
#pragma unroll
      for (int r = 0; r < RPC; r++) {
        const float* wf = reinterpret_cast<const float*>(&wv[r][0]);
        float a = acc[r][t];
#pragma unroll
        for (int e = 0; e < 8; e++) { a = fmaf(bl(u[e]), wf[2 * e], a); a = fmaf(bh(u[e]), wf[2 * e + 1], a); }
        acc[r][t] = a;
      }
    }
  }
  __shared__ float red[16][RPC * MT];
#pragma unroll
  for (int r = 0; r < RPC; r++)
#pragma unroll
    for (int t = 0; t < MT; t++) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
      if (lane == 0) red[w][r * MT + t] = v;
    }
  __syncthreads();
  if (threadIdx.x < RPC * MT) {
    const int r = threadIdx.x / MT, t = threadIdx.x % MT;
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < 16; q++) s += red[q][threadIdx.x];
    if (t < m) out[(size_t)t * N + r0 + r] = s;
  }
}
void rg(torch::Tensor W, torch::Tensor x, torch::Tensor out) {
  const int m = x.size(0), K = x.size(1), N = W.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
  auto* wp = W.data_ptr<float>(); auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); auto* op = out.data_ptr<float>();
  TORCH_CHECK(m == 1 && N % 2 == 0 && K % 8192 == 0, "rg: m == 1 only");
  rgemv<1, 1><<<N, 512, 0, st>>>(wp, xp, op, m, N, K);
}
"""
_rg = None
_cg = None
_fk = None

# 2 <= m <= 16 BF16 layers: full-K mma.sync GEMV from the 12-bit weights (no split-K across CTAs).
# (layer, m class) -> tiles of 16 rows per CTA; 16 warps split K
# router 2 <= m <= 32: hi + lo 12-bit streams, CTA = 16 rows x 1/_FKR_SK of K, atomics into a zeroed fp32 output
_FKR_SK = 8
FKR_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint4 dec12(uint2 lo, uint32_t nb, uint32_t B4) {
  uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
  uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
  uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
  uint4 r;
  r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
  r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
  return r;
}
__device__ __forceinline__ void mma2(float4& c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// router (fp32 W as bf16 hi + lo, both 12-bit): CTA (tile, p) = 16 rows x k range p of SK; virtual warp vw = p*16 + w
// streams [tile][vw][step][lane] for hi and lo; partial sums are atomically added into a zeroed fp32 output.
template <int MF, int NS>
__global__ void __launch_bounds__(544, 1) fkr(const uint2* __restrict__ loh, const uint32_t* __restrict__ nbh,
                                              const uint2* __restrict__ lol, const uint32_t* __restrict__ nbl,
                                              const int2* __restrict__ esch, const int2* __restrict__ escl,
                                              uint32_t B4h, uint32_t B4l, const __nv_bfloat16* __restrict__ x,
                                              float* __restrict__ out, int* __restrict__ cnt, int m, int N, int K, int SK) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x / SK, p = blockIdx.x % SK;
  __shared__ float4 red[16][MF][32];
  if (w == 16) {
    // service warp: zero 1/SK of the tile's output, then wait until the whole group has zeroed (epoch counter)
    const int tot = m * 4, e1 = ((p + 1) * tot) / SK;
    for (int e = (p * tot) / SK + lane; e < e1; e += 32)
      reinterpret_cast<float4*>(out + (size_t)(e >> 2) * N + tile * 16)[e & 3] = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();
    __syncwarp();
    if (lane == 0) {
      int old, v;
      asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + tile) : "memory");
      const int target = (old / SK + 1) * SK;
      while (true) {
        asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + tile) : "memory");
        if (v - target >= 0) break;
        __nanosleep(128);
      }
    }
    __syncwarp();
  } else {
  const int vw = p * 16 + w, NVW = SK * 16;
  const int g = lane >> 2, t = lane & 3;
  const size_t wb = ((size_t)tile * NVW + vw) * NS * 32 + lane;
  const int k0 = vw * NS * 16;
  const int2 eh = esch[((size_t)tile * NVW + vw) * 32 + lane];
  const int2 el = escl[((size_t)tile * NVW + vw) * 32 + lane];
  const uint4* xr[MF];
#pragma unroll
  for (int f = 0; f < MF; f++)
    xr[f] = reinterpret_cast<const uint4*>(x + (size_t)min(f * 8 + g, m - 1) * K + k0 + 8 * t);
  float4 acc[MF];
#pragma unroll
  for (int f = 0; f < MF; f++) acc[f] = make_float4(0.f, 0.f, 0.f, 0.f);
  // escapes of the hi and lo lists: one extra 16-slot mma block each (entry {r << 20 | k, exact | -clamped << 16});
  // lane t takes slots 2t, 2t+1, 2t+8, 2t+9 by shuffles, builds A itself, B = x at the slot's k
  auto ebuild = [&](const int2 e, int ob, uint4& AE, uint4& AC, int* kc) {
    uint32_t ye[4];
    int rc[4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int sl = ob + 2 * t + (c & 1) + (c >> 1) * 8;
      const int ex = __shfl_sync(0xFFFFFFFFu, e.x, sl);
      ye[c] = (uint32_t)__shfl_sync(0xFFFFFFFFu, e.y, sl);
      rc[c] = (int)((uint32_t)ex >> 20);
      kc[c] = ex & 0xFFFFF;
    }
    auto pk = [&](int c0, int row, int sh) -> uint32_t {
      const uint32_t l0 = rc[c0] == row ? ((ye[c0] >> sh) & 0xFFFFu) : 0u;
      const uint32_t h0 = rc[c0 + 1] == row ? ((ye[c0 + 1] >> sh) & 0xFFFFu) : 0u;
      return l0 | (h0 << 16);
    };
    AE = make_uint4(pk(0, g, 0), pk(0, g + 8, 0), pk(2, g, 0), pk(2, g + 8, 0));
    AC = make_uint4(pk(0, g, 16), pk(0, g + 8, 16), pk(2, g, 16), pk(2, g + 8, 16));
  };
  const unsigned short* xu = reinterpret_cast<const unsigned short*>(x);
  auto eapply = [&](const int2 e, int ob, const unsigned short* xs) {
    uint4 aE, aC;
    int kc[4];
    ebuild(e, ob, aE, aC, kc);
#pragma unroll
    for (int f = 0; f < MF; f++) {
      const unsigned short* xb = xu + (size_t)min(f * 8 + g, m - 1) * K;
      uint32_t b0, b1;
      if (xs) {
        b0 = (uint32_t)xs[4 * f] | ((uint32_t)xs[4 * f + 1] << 16);
        b1 = (uint32_t)xs[4 * f + 2] | ((uint32_t)xs[4 * f + 3] << 16);
      } else {
        b0 = (uint32_t)__ldg(xb + kc[0]) | ((uint32_t)__ldg(xb + kc[1]) << 16);
        b1 = (uint32_t)__ldg(xb + kc[2]) | ((uint32_t)__ldg(xb + kc[3]) << 16);
      }
      mma2(acc[f], aE, b0, b1);
      mma2(acc[f], aC, b0, b1);
    }
  };
  unsigned short xsh[MF * 4], xsl[MF * 4];
  auto epf = [&]() {
    int kh_[4], kl_[4];
    uint4 d0, d1;
    ebuild(eh, 0, d0, d1, kh_);
    ebuild(el, 0, d0, d1, kl_);
#pragma unroll
    for (int f = 0; f < MF; f++) {
      const unsigned short* xb = xu + (size_t)min(f * 8 + g, m - 1) * K;
#pragma unroll
      for (int c = 0; c < 4; c++) { xsh[4 * f + c] = __ldg(xb + kh_[c]); xsl[4 * f + c] = __ldg(xb + kl_[c]); }
    }
  };
#pragma unroll
  for (int j = 0; j < NS / 2; j++) {
    if (j == NS / 2 - 1) epf();
    uint4 xv[MF];
#pragma unroll
    for (int f = 0; f < MF; f++) xv[f] = __ldg(xr[f] + j * 4);
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int s = 2 * j + h;
      const uint4 ah = dec12(__ldcs(loh + wb + s * 32), __ldcs(nbh + wb + s * 32), B4h);
      const uint4 al = dec12(__ldcs(lol + wb + s * 32), __ldcs(nbl + wb + s * 32), B4l);
#pragma unroll
      for (int f = 0; f < MF; f++) {
        mma2(acc[f], ah, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
        mma2(acc[f], al, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
      }
    }
  }
  eapply(eh, 0, xsh);
  eapply(el, 0, xsl);
  if (((uint32_t)__shfl_sync(0xFFFFFFFFu, eh.x, 16) >> 20) < 16) eapply(eh, 16, nullptr);   // rare: > 16 escapes
  if (((uint32_t)__shfl_sync(0xFFFFFFFFu, el.x, 16) >> 20) < 16) eapply(el, 16, nullptr);
#pragma unroll
  for (int f = 0; f < MF; f++) red[w][f][lane] = acc[f];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < MF * 32; i += 512) {
    const int f = i / 32, l = i % 32;
    float4 s = red[0][f][l];
#pragma unroll
    for (int q = 1; q < 16; q++) { const float4 v = red[q][f][l]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
    const int row = tile * 16 + (l >> 2), t0 = f * 8 + 2 * (l & 3);
    if (t0 < m) { atomicAdd(out + (size_t)t0 * N + row, s.x); atomicAdd(out + (size_t)t0 * N + row + 8, s.z); }
    if (t0 + 1 < m) { atomicAdd(out + (size_t)(t0 + 1) * N + row, s.y); atomicAdd(out + (size_t)(t0 + 1) * N + row + 8, s.w); }
  }
}
void fkr_run(torch::Tensor loh, torch::Tensor nbh, torch::Tensor lol, torch::Tensor nbl, torch::Tensor esch, torch::Tensor escl,
             int64_t B4h, int64_t B4l, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t SK) {
  const int K = x.size(1), m = x.size(0), N = out.size(1);
  TORCH_CHECK(N / 16 <= cnt.numel() && N / 16 * SK <= 132, "fkr: bad split");
  const int MF = (m + 7) / 8;
  const int NS = K / 16 / (16 * SK);
  auto st = at::cuda::getCurrentCUDAStream();
#define FKR_CASE(MFV, NSV) \
  if (MF == MFV && NS == NSV) { \
      cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(N / 16 * SK); lc.blockDim = dim3(544); lc.stream = st; \
      lc.attrs = nullptr; lc.numAttrs = 0;  /* 128 CTAs of 544 threads on 132 SMs are all co-resident */ \
      cudaError_t err = cudaLaunchKernelEx(&lc, fkr<MFV, NSV>, \
      reinterpret_cast<const uint2*>(loh.data_ptr()), reinterpret_cast<const uint32_t*>(nbh.data_ptr()), \
      reinterpret_cast<const uint2*>(lol.data_ptr()), reinterpret_cast<const uint32_t*>(nbl.data_ptr()), \
      reinterpret_cast<const int2*>(esch.data_ptr()), reinterpret_cast<const int2*>(escl.data_ptr()), (uint32_t)B4h, (uint32_t)B4l, \
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), cnt.data_ptr<int>(), m, N, K, (int)SK); \
      TORCH_CHECK(err == cudaSuccess, "fkr launch failed: ", cudaGetErrorString(err)); return; }
  FKR_CASE(1, 4) FKR_CASE(2, 4) FKR_CASE(4, 4) FKR_CASE(1, 8) FKR_CASE(2, 8) FKR_CASE(4, 8) FKR_CASE(1, 2) FKR_CASE(2, 2) FKR_CASE(4, 2)
  TORCH_CHECK(false, "no fkr instance");
}
"""



# (TPC, NW, KSP): CTA = TPC 16-row tiles x K/KSP, NW warps; KSP = 2 runs the two K halves as a cluster pair (DSMEM reduce)
_FKCFG = {("qkv_gate", 8): (3, 24, 2), ("o", 8): (4, 16, 1), ("pooler", 8): (2, 16, 1), ("unpooler", 8): (1, 16, 2),
          ("qkv_gate", 16): (3, 12, 2), ("o", 16): (4, 16, 1), ("pooler", 16): (4, 16, 2), ("unpooler", 16): (4, 16, 1)}
FK2_SRC = r"""
#ifndef FK_SVCNS
#define FK_SVCNS 64
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint4 dec12(uint2 lo, uint32_t nb, uint32_t B4) {
  uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
  uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
  uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
  uint4 r;
  r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
  r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
  return r;
}
__device__ __forceinline__ void mma2(float4& c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// streams [cta][warp][step][lane]; esc [cta][warp][32] int2 {r << 20 | k, exact bits | -clamped bits << 16}, r = 0xFFF unused
// RT (router): W = [hi | lo * 2^S] along K (Kc = 2K); K parts in the lo half read x at k - K and scale by lsc = 2^-S;
// fp32 output
template <int MF, int TPC, int NW, int NS, int KSP, bool RT = false>
__global__ void __launch_bounds__(NW * 32 + (NS >= FK_SVCNS ? 32 : 0), NW <= 8 ? 2 : 1) fk2(const uint2* __restrict__ lo, const uint32_t* __restrict__ nb,
                                                  const int2* __restrict__ esc, uint32_t B4,
                                                  const __nv_bfloat16* __restrict__ x, void* __restrict__ outv,
                                                  int m, int N, int K, float lsc) {
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outv);
  constexpr int WKS = NW / TPC;
  static_assert(KSP == 1 || TPC * MF * 32 <= NW * 32, "one reduced element per thread");
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = w % TPC, ks = w / TPC;
  const int g = lane >> 2, t = lane & 3;
  // KSP > 1: cluster of KSP CTAs = the K parts of tile group blockIdx.x / KSP; streams are packed per CTA
  const int half = KSP > 1 ? (int)(blockIdx.x % KSP) : 0, grp = KSP > 1 ? (int)(blockIdx.x / KSP) : (int)blockIdx.x;
  const int Kc = RT ? 2 * K : K;
  const int kh0 = half * (Kc / KSP), kh = RT ? half * (K / KSP) : kh0;   // kh: x column of this K part (RT: virtual k interleaves hi/lo per 32)
  __shared__ __align__(8) uint64_t xbar_;
  if constexpr (KSP > 1) {
    if (threadIdx.x == 0) {
      constexpr int TOT_ = TPC * MF * 32;
      const int own_ = (TOT_ - half + KSP - 1) / KSP;   // elements i < TOT_ with i % KSP == half
      const uint32_t xb_ = (uint32_t)__cvta_generic_to_shared(&xbar_);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(xb_) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb_), "r"((KSP - 1) * own_ * 16) : "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  constexpr bool SVC = NS >= FK_SVCNS;
  const size_t wb = ((size_t)blockIdx.x * NW + w) * NS * 32 + lane;
  const int k0 = kh + ks * NS * 16 / (RT ? 2 : 1);
  constexpr int ECAP = 256;
  __shared__ float4 red[NW][MF][32];
  __shared__ float4 xch[KSP > 1 ? KSP : 1][KSP > 1 ? TPC * MF * 32 : 1];
  __shared__ float corr[TPC][16][MF * 8];
  __shared__ int2 elist[ECAP];
  if constexpr (!SVC) {
  const size_t wb = ((size_t)blockIdx.x * NW + w) * NS * 32 + lane;
  const int k0 = kh + ks * NS * 16 / (RT ? 2 : 1);
  const int2 e = esc[((size_t)blockIdx.x * NW + w) * 32 + lane];
  const uint4* xr[MF];
#pragma unroll
  for (int f = 0; f < MF; f++)
    xr[f] = reinterpret_cast<const uint4*>(x + (size_t)min(f * 8 + g, m - 1) * K + k0 + 8 * t);
  float4 acc[MF], accl[MF];
#pragma unroll
  for (int f = 0; f < MF; f++) { acc[f] = make_float4(0.f, 0.f, 0.f, 0.f); accl[f] = acc[f]; }
  // escapes: one extra 16-slot mma block per warp. esc entry {r << 20 | k, exact bits | (-clamped bits) << 16};
  // lane t takes slots 2t, 2t+1, 2t+8, 2t+9 by shuffles and builds the A fragments (exact, -clamped) itself; B = x at
  // the slot's k, gathered mid-loop and not consumed until after the loop
  unsigned short xs0[MF * 4];
  uint4 aE, aC;
  auto ebuild = [&](int ob, uint4& AE, uint4& AC, int* kc) {
    uint32_t ye[4];
    int rc[4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const int sl = ob + 2 * t + (c & 1) + (c >> 1) * 8;
      const int ex = __shfl_sync(0xFFFFFFFFu, e.x, sl);
      ye[c] = (uint32_t)__shfl_sync(0xFFFFFFFFu, e.y, sl);
      rc[c] = (int)((uint32_t)ex >> 20);
      kc[c] = (ex & 0xFFFFF) + kh;
    }
    auto pk = [&](int c0, int row, int sh) -> uint32_t {
      const uint32_t l0 = rc[c0] == row ? ((ye[c0] >> sh) & 0xFFFFu) : 0u;
      const uint32_t h0 = rc[c0 + 1] == row ? ((ye[c0 + 1] >> sh) & 0xFFFFu) : 0u;
      return l0 | (h0 << 16);
    };
    AE = make_uint4(pk(0, g, 0), pk(0, g + 8, 0), pk(2, g, 0), pk(2, g + 8, 0));
    AC = make_uint4(pk(0, g, 16), pk(0, g + 8, 16), pk(2, g, 16), pk(2, g + 8, 16));
  };
  auto epf = [&]() {
    int kc[4];
    ebuild(0, aE, aC, kc);
    // slots 8..15 (lane components 2, 3) exist only if the warp has more than 8 escapes (warp-uniform)
    const bool hi8 = ((uint32_t)__shfl_sync(0xFFFFFFFFu, e.x, 8) >> 20) < 16;
    const unsigned short* xu = reinterpret_cast<const unsigned short*>(x);
#pragma unroll
    for (int f = 0; f < MF; f++) {
      const unsigned short* xb = xu + (size_t)min(f * 8 + g, m - 1) * K;
#pragma unroll
      for (int c = 0; c < 4; c++) xs0[4 * f + c] = (c < 2 || hi8) ? __ldg(xb + kc[c]) : (unsigned short)0;
    }
  };
  uint4 xv[MF];
#pragma unroll
  for (int j = 0; j < NS / 2; j++) {
    if (j == (NS / 2 > 8 ? 8 : 0)) epf();
    if (!RT || (j & 1) == 0) {
#pragma unroll
      for (int f = 0; f < MF; f++) xv[f] = __ldg(xr[f] + (RT ? j / 2 : j) * 4);       // 32 k per j: lane t holds k 8t..8t+7
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int s = 2 * j + h;
      const uint4 a = dec12(__ldcs(lo + wb + s * 32), __ldcs(nb + wb + s * 32), B4);
#pragma unroll
      for (int f = 0; f < MF; f++) {
        if (RT && (j & 1)) mma2(accl[f], a, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
        else mma2(acc[f], a, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
      }
    }
  }
  {
#pragma unroll
    for (int f = 0; f < MF; f++) {
      const uint32_t b0 = (uint32_t)xs0[4 * f] | ((uint32_t)xs0[4 * f + 1] << 16);
      const uint32_t b1 = (uint32_t)xs0[4 * f + 2] | ((uint32_t)xs0[4 * f + 3] << 16);
      mma2(acc[f], aE, b0, b1);
      mma2(acc[f], aC, b0, b1);
    }
    if (((uint32_t)__shfl_sync(0xFFFFFFFFu, e.x, 16) >> 20) < 16) {   // rare: more than 16 escapes in this warp
      uint4 a1, c1;
      int kc[4];
      ebuild(16, a1, c1, kc);
      const unsigned short* xu = reinterpret_cast<const unsigned short*>(x);
#pragma unroll
      for (int f = 0; f < MF; f++) {
        const unsigned short* xb = xu + (size_t)min(f * 8 + g, m - 1) * K;
        const uint32_t b0 = (uint32_t)__ldg(xb + kc[0]) | ((uint32_t)__ldg(xb + kc[1]) << 16);
        const uint32_t b1 = (uint32_t)__ldg(xb + kc[2]) | ((uint32_t)__ldg(xb + kc[3]) << 16);
        mma2(acc[f], a1, b0, b1);
        mma2(acc[f], c1, b0, b1);
      }
    }
  }
  if (RT) {
#pragma unroll
    for (int f = 0; f < MF; f++) { acc[f].x += lsc * accl[f].x; acc[f].y += lsc * accl[f].y; acc[f].z += lsc * accl[f].z; acc[f].w += lsc * accl[f].w; }
  }
#pragma unroll
  for (int f = 0; f < MF; f++) red[w][f][lane] = acc[f];
  } else
  if (w < NW) {
    const uint4* xr[MF];
#pragma unroll
    for (int f = 0; f < MF; f++)
      xr[f] = reinterpret_cast<const uint4*>(x + (size_t)min(f * 8 + g, m - 1) * K + k0 + 8 * t);
    float4 acc[MF];
#pragma unroll
    for (int f = 0; f < MF; f++) acc[f] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int j = 0; j < NS / 2; j++) {
      uint4 xv[MF];
#pragma unroll
      for (int f = 0; f < MF; f++) xv[f] = __ldg(xr[f] + j * 4);       // 32 k per j: lane t holds k 8t..8t+7
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int s = 2 * j + h;
        const uint4 a = dec12(__ldcs(lo + wb + s * 32), __ldcs(nb + wb + s * 32), B4);
#pragma unroll
        for (int f = 0; f < MF; f++) mma2(acc[f], a, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
      }
    }
    static_assert(!RT, "RT (router) uses the in-warp escape path");
#pragma unroll
    for (int f = 0; f < MF; f++) red[w][f][lane] = acc[f];
  } else {
    // service warp: exact escape corrections (exact - clamped) * x into corr[tile][row][token]
    float* cz = &corr[0][0][0];
    for (int i = lane; i < TPC * 16 * MF * 8; i += 32) cz[i] = 0.f;
    int2 ev[NW];
#pragma unroll
    for (int q = 0; q < NW; q++) ev[q] = __ldg(esc + ((size_t)blockIdx.x * NW + q) * 32 + lane);
    int n = 0;
#pragma unroll
    for (int q = 0; q < NW; q++) {
      const bool v = ((uint32_t)ev[q].x >> 20) < 16;
      const unsigned msk = __ballot_sync(0xFFFFFFFFu, v);
      if (v) {
        const int pos = n + __popc(msk & ((1u << lane) - 1u));
        const uint32_t ye = (uint32_t)ev[q].y;
        float d = __uint_as_float(ye << 16) + __uint_as_float(ye & 0xFFFF0000u);
        if (pos < ECAP) elist[pos] = make_int2(((q % TPC) << 24) | (ev[q].x & 0xF00000) | ((ev[q].x & 0xFFFFF) + kh), __float_as_int(d));
      }
      n += __popc(msk);
    }
    n = min(n, ECAP);
    __syncwarp();
    const unsigned short* xu = reinterpret_cast<const unsigned short*>(x);
    const int tot = n * m;
    for (int p0 = 0; p0 < tot; p0 += 32 * 8) {
      float xs[8], ds[8];
      int ix[8];
#pragma unroll
      for (int u = 0; u < 8; u++) {
        const int p = p0 + u * 32 + lane;
        const int pc = p < tot ? p : tot - 1;
        const int ei = pc / m, tk = pc - ei * m;
        const int2 en = elist[ei];
        const int kc = en.x & 0xFFFFF;
        ix[u] = p < tot ? ((((en.x >> 24) * 16 + ((en.x >> 20) & 15)) * (MF * 8)) + tk) : -1;
        ds[u] = __int_as_float(en.y);
        xs[u] = __uint_as_float((uint32_t)__ldg(xu + (size_t)tk * K + kc) << 16);
      }
#pragma unroll
      for (int u = 0; u < 8; u++) if (ix[u] >= 0) atomicAdd(cz + ix[u], ds[u] * xs[u]);
    }
  }
  __syncthreads();
  if constexpr (KSP > 1) {
    // reduce the CTA's partial, send the elements other ranks own (owner i % KSP) into their smem, sum the received ones
    const int i = threadIdx.x;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    const int ti = i / (MF * 32), f = (i / 32) % MF, l = i % 32;
    if (i < TPC * MF * 32) {
      s = red[ti][f][l];
#pragma unroll
      for (int q = 1; q < WKS; q++) { const float4 v = red[q * TPC + ti][f][l]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
      const int gr = l >> 2, tc = f * 8 + 2 * (l & 3);
      if constexpr (SVC) { s.x += corr[ti][gr][tc]; s.y += corr[ti][gr][tc + 1]; s.z += corr[ti][gr + 8][tc]; s.w += corr[ti][gr + 8][tc + 1]; }
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (i < TPC * MF * 32 && (i % KSP) != half) {
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(&xch[half][i])), "r"(i % KSP));
      uint32_t rb_;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb_) : "r"((uint32_t)__cvta_generic_to_shared(&xbar_)), "r"(i % KSP));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(rb_) : "memory");
    }
    if (i < TPC * MF * 32 && (i % KSP) == half) {
      asm volatile("{\n\t.reg .pred P1;\n\tXW_LAB:\n\t"
                   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n\t"
                   "@P1 bra XW_DONE;\n\tbra XW_LAB;\n\tXW_DONE:\n\t}" :: "r"((uint32_t)__cvta_generic_to_shared(&xbar_)) : "memory");
#pragma unroll
      for (int q = 0; q < KSP; q++) {
        if (q == half) continue;
        const float4 v = xch[q][i];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
      }
      const int row = (grp * TPC + ti) * 16 + (l >> 2), t0 = f * 8 + 2 * (l & 3);
      if constexpr (RT) {
        float* of = reinterpret_cast<float*>(outv);
        if (t0 < m) { of[(size_t)t0 * N + row] = s.x; of[(size_t)t0 * N + row + 8] = s.z; }
        if (t0 + 1 < m) { of[(size_t)(t0 + 1) * N + row] = s.y; of[(size_t)(t0 + 1) * N + row + 8] = s.w; }
      } else {
        if (t0 < m) { out[(size_t)t0 * N + row] = __float2bfloat16(s.x); out[(size_t)t0 * N + row + 8] = __float2bfloat16(s.z); }
        if (t0 + 1 < m) { out[(size_t)(t0 + 1) * N + row] = __float2bfloat16(s.y); out[(size_t)(t0 + 1) * N + row + 8] = __float2bfloat16(s.w); }
      }
    }
    return;
  }
  for (int i = threadIdx.x; i < TPC * MF * 32 && threadIdx.x < NW * 32; i += NW * 32) {
    const int ti = i / (MF * 32), f = (i / 32) % MF, l = i % 32;
    float4 s = red[ti][f][l];
#pragma unroll
    for (int q = 1; q < WKS; q++) { const float4 v = red[q * TPC + ti][f][l]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
    if constexpr (SVC) {
      const int gr = l >> 2, tc = f * 8 + 2 * (l & 3);
      s.x += corr[ti][gr][tc]; s.y += corr[ti][gr][tc + 1]; s.z += corr[ti][gr + 8][tc]; s.w += corr[ti][gr + 8][tc + 1];
    }
    const int row = (grp * TPC + ti) * 16 + (l >> 2), t0 = f * 8 + 2 * (l & 3);
    if (t0 < m) { out[(size_t)t0 * N + row] = __float2bfloat16(s.x); out[(size_t)t0 * N + row + 8] = __float2bfloat16(s.z); }
    if (t0 + 1 < m) { out[(size_t)(t0 + 1) * N + row] = __float2bfloat16(s.y); out[(size_t)(t0 + 1) * N + row + 8] = __float2bfloat16(s.w); }
  }
}
void fk2_run(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out,
             int64_t N, int64_t TPC, int64_t NW, int64_t KSP, double lsc) {
  const int K = x.size(1), m = x.size(0);
  const bool RT = lsc > 0;
  const int MF = (m + 7) / 8;
  const int NS = (RT ? 2 * K : K) / KSP / 16 / (NW / TPC);
  auto st = at::cuda::getCurrentCUDAStream();
  auto* lp = reinterpret_cast<const uint2*>(lo.data_ptr());
  auto* np = reinterpret_cast<const uint32_t*>(nb.data_ptr());
  auto* ep = reinterpret_cast<const int2*>(esc.data_ptr());
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  void* op = out.data_ptr();
#define FK2_CASE(MFV, TPCV, NWV, NSV) \
  if (KSP == 1 && MF == MFV && TPC == TPCV && NW == NWV && NS == NSV) { fk2<MFV, TPCV, NWV, NSV, 1><<<N / 16 / TPCV, NWV * 32 + (NSV >= FK_SVCNS ? 32 : 0), 0, st>>>(lp, np, ep, (uint32_t)B4, xp, op, m, N, K, 1.f); return; }
#define FK2X_CASE(MFV, TPCV, NWV, NSV, KSPV, RTV) \
  if (KSP == KSPV && RT == RTV && MF == MFV && TPC == TPCV && NW == NWV && NS == NSV) { \
    cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(N / 16 / TPCV * KSPV); lc.blockDim = dim3(NWV * 32 + (NSV >= FK_SVCNS ? 32 : 0)); lc.stream = st; \
    cudaLaunchAttribute la[1]; la[0].id = cudaLaunchAttributeClusterDimension; \
    la[0].val.clusterDim.x = KSPV; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1; lc.attrs = la; lc.numAttrs = 1; \
    cudaError_t err = cudaLaunchKernelEx(&lc, fk2<MFV, TPCV, NWV, NSV, KSPV, RTV>, lp, np, ep, (uint32_t)B4, xp, op, m, N, K, (float)lsc); \
    TORCH_CHECK(err == cudaSuccess, "fk2c launch failed: ", cudaGetErrorString(err)); return; }
#define FK2_ALL(MFV) FK2_CASE(MFV, 2, 16, 64) FK2_CASE(MFV, 4, 16, 16) FK2_CASE(MFV, 1, 16, 16) FK2_CASE(MFV, 4, 16, 64) \
  FK2C_CASE(MFV, 3, 12, 64) FK2C_CASE(MFV, 3, 24, 32) FK2C_CASE(MFV, 4, 16, 64) FK2C_CASE(MFV, 8, 16, 64) \
  FK2X_CASE(MFV, 1, 16, 16, 4, true) FK2X_CASE(MFV, 1, 16, 32, 2, true) FK2X_CASE(MFV, 1, 16, 8, 8, true) FK2X_CASE(MFV, 1, 8, 16, 8, true) FK2X_CASE(MFV, 1, 8, 32, 4, true)
#define FK2C_CASE(MFV, TPCV, NWV, NSV) FK2X_CASE(MFV, TPCV, NWV, NSV, 2, false)
  FK2_ALL(1) FK2_ALL(2)
  FK2X_CASE(1, 1, 16, 8, 2, false)
  FK2X_CASE(4, 1, 8, 16, 8, true) FK2X_CASE(4, 1, 16, 8, 8, true) FK2X_CASE(4, 1, 16, 16, 4, true) FK2X_CASE(4, 1, 8, 32, 4, true)
  TORCH_CHECK(false, "no fk2 instance");
}
"""


def _rt_interleave(wcat: torch.Tensor) -> torch.Tensor:
    """[hi | lo*2^S] (K = 2 Kx) -> virtual K interleaving 32-k chunks: [hi c0, lo c0, hi c1, lo c1, ...]."""
    n, K2 = wcat.shape
    Kx = K2 // 2
    hi, lo = wcat[:, :Kx].reshape(n, Kx // 32, 1, 32), wcat[:, Kx:].reshape(n, Kx // 32, 1, 32)
    return torch.cat([hi, lo], 2).reshape(n, K2).contiguous()


def _rt_fix(packed, S: int):
    """escape entries of an interleaved router pack: virtual k -> real x column (part-relative), lo entries'
    exact / -clamped bf16 values back to the unscaled lo (exact: power-of-two scale)."""
    lo, nb, esc = packed
    e = esc.clone()
    x = e[:, 0]
    valid = ((x.view(torch.int32).long() & 0xFFFFFFFF) >> 20) < 16
    k = x & 0xFFFFF
    islo = valid & (((k // 32) % 2) == 1)
    kr = (k // 64) * 32 + (k % 32)
    e[:, 0] = torch.where(valid, (x & ~0xFFFFF) | kr, x)
    y = e[:, 1].long() & 0xFFFFFFFF
    ex = (y & 0xFFFF).to(torch.int32).to(torch.int16).view(torch.bfloat16).float()
    cl = (y >> 16).to(torch.int32).to(torch.int16).view(torch.bfloat16).float()
    ex2 = (ex * 2.0 ** -S).bfloat16()
    cl2 = (cl * 2.0 ** -S).bfloat16()
    assert torch.equal(ex2.float(), ex * 2.0 ** -S) and torch.equal(cl2.float(), cl * 2.0 ** -S)
    ny = (ex2.view(torch.int16).int() & 0xFFFF) | ((cl2.view(torch.int16).int() & 0xFFFF) << 16)
    e[:, 1] = torch.where(islo, ny, e[:, 1])
    return lo, nb, e.contiguous()


def fk2c_pack(w: torch.Tensor, n: int, TPC: int, NW: int, base: int, KSP: int, em: bool = True):
    """fk2_pack per K part (KSP parts), interleaved per CTA: CTA c*KSP + h holds K part h of tile group c."""
    if KSP == 1:
        return fk2_pack(w, n, TPC, NW, base, em)
    K = w.shape[1]
    C = n // 16 // TPC
    parts = [fk2_pack(w[:, h * K // KSP:(h + 1) * K // KSP], n, TPC, NW, base, em) for h in range(KSP)]
    out = []
    for q in range(3):
        a = torch.stack([pp[q].view(C, -1) for pp in parts], 1)    # [C, KSP, per-CTA]
        out.append(a.reshape(-1, 2) if q == 2 else a.reshape(-1))
    return out[0].contiguous(), out[1].contiguous(), out[2].contiguous()


def fk2_pack(w: torch.Tensor, n: int, TPC: int, NW: int, base: int, em: bool = False):
    """[N, K] bf16 (first n rows) -> 12-bit A-fragment streams [cta][warp][step][lane] (k permuted per 32-chunk)."""
    w = w[:n].contiguous()
    K = w.shape[1]
    WKS = NW // TPC
    NS = K // 16 // WKS
    C = n // 16 // TPC
    dev = w.device
    # fragment element (lane = g*4+t, i = ch*4 + rh*2 + e) of step s = 2j+h -> row g + 8rh, k = 32j + 8t + 4h + 2ch + e
    ln = torch.arange(32, device=dev)
    i = torch.arange(8, device=dev)
    gq, tq = (ln // 4)[:, None], (ln % 4)[:, None]
    ch, rh, ee = (i // 4)[None, :], ((i // 2) % 2)[None, :], (i % 2)[None, :]
    s = torch.arange(NS, device=dev)
    j, h = s // 2, s % 2
    rowi = (gq + 8 * rh).expand(32, 8)                                                   # [32, 8]
    kin = (32 * j[:, None, None] + 4 * h[:, None, None] + 8 * tq[None] + 2 * ch[None] + ee[None])  # [NS, 32, 8]
    # warp (cta, ks*TPC + tile): rows (cta*TPC + tile)*16 + rowi, k = ks*NS*16 + kin
    cta = torch.arange(C, device=dev)[:, None, None, None, None]
    wi = torch.arange(NW, device=dev)[None, :, None, None, None]
    tile, ks = wi % TPC, wi // TPC
    rows = (cta * TPC + tile) * 16 + rowi[None, None, None]
    ks_k = ks * NS * 16 + kin[None, None]
    v = w[rows.expand(C, NW, NS, 32, 8), ks_k.expand(C, NW, NS, 32, 8)].contiguous()   # [C, NW, NS, 32, 8]
    b = v.view(torch.int16).int() & 0xFFFF
    sgn, eh = b >> 15, (b >> 8) & 0x7F
    idx = eh - base
    escm = (idx < 0) | (idx > 7)
    idxc = idx.clamp(0, 7)
    nib = (sgn << 3) | idxc
    lo = (b & 0xFF).to(torch.uint8).reshape(-1).contiguous()
    nbw = (nib[..., :4] | (nib[..., 4:] << 4)).to(torch.uint8).reshape(-1).contiguous()
    coded = (sgn << 15) | ((base + idxc) << 8) | (b & 0xFF)
    coded = torch.where(coded >= 32768, coded - 65536, coded).to(torch.int16).view(torch.bfloat16)
    delta = (v.double() - coded.double()).float()
    ei = escm.nonzero()                                        # cta, warp, step, lane, i
    c_, w_, s_, l_, i_ = ei.unbind(1)
    r = rowi[l_, i_]
    k = (w_ // TPC) * NS * 16 + kin[s_, l_, i_]
    grp = c_ * NW + w_
    cnt = torch.bincount(grp, minlength=C * NW)
    assert int(cnt.max()) <= 32, "too many escapes for one warp"
    assert int(cnt.view(C, NW).sum(1).max()) <= 256, "too many escapes for one CTA"
    order = torch.argsort(grp)
    dv = delta[c_, w_, s_, l_, i_][order]
    grp, r, k = grp[order], r[order], k[order]
    gstart = torch.zeros(C * NW, dtype=torch.int64, device=dev)
    gstart[1:] = cnt.cumsum(0)[:-1]
    slot = torch.arange(len(grp), device=dev) - gstart[grp]
    esc = torch.zeros(C * NW, 32, 2, dtype=torch.int32, device=dev)
    esc[..., 0] = -(1 << 20)
    esc[grp, slot, 0] = ((r << 20) | k).int()
    if em:
        vex = v[c_, w_, s_, l_, i_][order].view(torch.int16).int() & 0xFFFF
        vcl = (-coded[c_, w_, s_, l_, i_][order].float()).bfloat16().view(torch.int16).int() & 0xFFFF
        esc[grp, slot, 1] = (vex | (vcl << 16)).int()
    else:
        esc[grp, slot, 1] = dv.view(torch.int32)
    return lo, nbw, esc.reshape(-1, 2).contiguous()




def _get_fk():
    global _fk
    if _fk is None:
        _fk = load_inline(name="muse_bf16_proj_fk_v21",
                          cpp_sources="void fk2_run(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out, int64_t N, int64_t TPC, int64_t NW);",
                          cuda_sources=FK2_SRC, functions=["fk2_run"],
                          extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
    return _fk

# m = 1 BF16 layers: CUDA-core GEMV from the 12-bit weights, full K per CTA, (rows per warp, k splits)
_CGR = (1, 16)
_FKX_KSP = 4
_FKXR = {16: (8, 8)}
_CGCFG = {"qkv_gate": (9, 8), "o": (4, 1), "pooler": (8, 4), "unpooler": (2, 8)}
CG_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint4 decode12(uint2 lo, uint32_t nb, uint32_t B4) {
  uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
  uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
  uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
  uint4 r;
  r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
  r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
  return r;
}
__device__ __forceinline__ float bl(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bh(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ float dot8(uint4 w, uint4 x, float a) {
  a = fmaf(bl(w.x), bl(x.x), a); a = fmaf(bh(w.x), bh(x.x), a);
  a = fmaf(bl(w.y), bl(x.y), a); a = fmaf(bh(w.y), bh(x.y), a);
  a = fmaf(bl(w.z), bl(x.z), a); a = fmaf(bh(w.z), bh(x.z), a);
  a = fmaf(bl(w.w), bl(x.w), a); a = fmaf(bh(w.w), bh(x.w), a);
  return a;
}
// lo/nb streams: [cta][warp][it = kb * RW + r][lane]; esc: [cta][warp][32] int2 {r << 20 | k, delta bits}, r = 0xFFF unused
// RT (router): W = [hi | lo * 2^S] along K (K = 2 * Kx); lo warps read x at k - Kx and scale their sum by lsc = 2^-S
template <int RW, int NKB, int WKS, bool RT = false>
__global__ void __launch_bounds__(512, 1) cgemv1(const uint2* __restrict__ lo, const uint32_t* __restrict__ nb,
                                                 const int2* __restrict__ esc, uint32_t B4,
                                                 const __nv_bfloat16* __restrict__ x, void* __restrict__ outv,
                                                 int Kx, float lsc) {
  constexpr int WR = 16 / WKS, R = WR * RW, IT = NKB * RW;
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wr = w / WKS, wk = w % WKS;
  const int kw0 = wk * (NKB * 256);
  const int xk0 = RT ? (kw0 & (Kx - 1)) : kw0;
  const float sc = (RT && kw0 >= Kx) ? lsc : 1.f;
  const size_t wbase = ((size_t)blockIdx.x * 16 + w) * IT * 32 + lane;
  const int2 e = esc[((size_t)blockIdx.x * 16 + w) * 32 + lane];
  uint4 xv[NKB];
#pragma unroll
  for (int kb = 0; kb < NKB; kb++) xv[kb] = __ldg(reinterpret_cast<const uint4*>(x + xk0 + kb * 256 + lane * 8));
  float acc[RW];
#pragma unroll
  for (int r = 0; r < RW; r++) acc[r] = 0.f;
#pragma unroll
  for (int kb = 0; kb < NKB; kb++) {
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int it = kb * RW + r;
      const uint4 wv = decode12(__ldcs(lo + wbase + it * 32), __ldcs(nb + wbase + it * 32), B4);
      acc[r] = dot8(wv, xv[kb], acc[r]);
    }
  }
  // escapes (weights outside the 12-bit window): exact fp32 corrections delta * x
  const int er = (uint32_t)e.x >> 20;
  float ec = 0.f;
  if (er < RW) ec = __int_as_float(e.y) * __bfloat162float(x[RT ? (e.x & (Kx - 1)) : (e.x & 0xFFFFF)]);
  __shared__ float red[16][RW];
#pragma unroll
  for (int r = 0; r < RW; r++) {
    float v = (acc[r] + (er == r ? ec : 0.f)) * sc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if (lane == 0) red[w][r] = v;
  }
  __syncthreads();
  if (threadIdx.x < R) {
    const int g = threadIdx.x / RW, r = threadIdx.x % RW;
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < WKS; q++) s += red[g * WKS + q][r];
    if (RT) reinterpret_cast<float*>(outv)[blockIdx.x * R + threadIdx.x] = s;
    else reinterpret_cast<__nv_bfloat16*>(outv)[blockIdx.x * R + threadIdx.x] = __float2bfloat16(s);
  }
}
void cg(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out,
        int64_t N, int64_t RW, int64_t WKS, double lsc) {
  const int Kx = x.size(1), K = lsc > 0 ? 2 * Kx : Kx;
  auto st = at::cuda::getCurrentCUDAStream();
  auto* lp = reinterpret_cast<const uint2*>(lo.data_ptr());
  auto* np = reinterpret_cast<const uint32_t*>(nb.data_ptr());
  auto* ep = reinterpret_cast<const int2*>(esc.data_ptr());
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  void* op = out.data_ptr();
  const int NKB = K / WKS / 256;
#define CG_CASE(RWV, NKBV, WKSV) \
  if (RW == RWV && NKB == NKBV && WKS == WKSV) { cgemv1<RWV, NKBV, WKSV><<<N / (16 / WKSV * RWV), 512, 0, st>>>(lp, np, ep, (uint32_t)B4, xp, op, Kx, 1.f); return; }
#define CGR_CASE(RWV, NKBV, WKSV) \
  if (RW == RWV && NKB == NKBV && WKS == WKSV) { cgemv1<RWV, NKBV, WKSV, true><<<N / (16 / WKSV * RWV), 512, 0, st>>>(lp, np, ep, (uint32_t)B4, xp, op, Kx, (float)lsc); return; }
  if (lsc > 0) {
    CGR_CASE(1, 4, 16) CGR_CASE(2, 4, 16) CGR_CASE(1, 8, 8) CGR_CASE(2, 8, 8)
    TORCH_CHECK(false, "no cg router instance");
  }
  CG_CASE(9, 4, 8) CG_CASE(4, 4, 1) CG_CASE(8, 8, 4) CG_CASE(2, 2, 8)
  TORCH_CHECK(false, "no cg instance");
}
"""


def cg_pack(w: torch.Tensor, n: int, RW: int, WKS: int, base: int):
    """w [N, K] bf16 (first n rows) -> lo uint8 [n*K], nb uint8 [n*K/2], esc int32 [CTAs*16*32, 2]."""
    w = w[:n].contiguous()
    K = w.shape[1]
    WR = 16 // WKS
    R = WR * RW
    C = n // R
    NKB = K // WKS // 256
    # element (cta, wr, r, wk, kb, lane, i) -> row = cta*R + wr*RW + r, k = wk*NKB*256 + kb*256 + lane*8 + i
    v = w.view(C, WR, RW, WKS, NKB, 32, 8).permute(0, 1, 3, 4, 2, 5, 6)     # cta wr wk kb r lane i
    v = v.reshape(C, 16, NKB * RW, 32, 8).contiguous()                       # [cta][warp][it][lane][i]
    b = v.view(torch.int16).int() & 0xFFFF
    sgn, eh = b >> 15, (b >> 8) & 0x7F
    idx = eh - base
    escm = (idx < 0) | (idx > 7)
    idxc = idx.clamp(0, 7)
    nib = (sgn << 3) | idxc
    lo = (b & 0xFF).to(torch.uint8).reshape(-1).contiguous()
    nbw = (nib[..., :4] | (nib[..., 4:] << 4)).to(torch.uint8).reshape(-1).contiguous()
    coded = (sgn << 15) | ((base + idxc) << 8) | (b & 0xFF)
    coded = torch.where(coded >= 32768, coded - 65536, coded).to(torch.int16).view(torch.bfloat16)
    delta = (v.double() - coded.double()).float()
    ei = escm.nonzero()                                                     # cta, warp, it, lane, i
    cta, warp, it, ln, i = ei.unbind(1)
    r = it % RW
    kb = it // RW
    wk = warp % WKS
    k = wk * NKB * 256 + kb * 256 + ln * 8 + i
    grp = cta * 16 + warp
    cnt = torch.bincount(grp, minlength=C * 16)
    assert int(cnt.max()) <= 32, "too many escapes for one warp"
    order = torch.argsort(grp)
    grp, r, k = grp[order], r[order], k[order]
    dv = delta[cta, warp, it, ln, i][order]
    gstart = torch.zeros(C * 16, dtype=torch.int64, device=w.device)
    gstart[1:] = cnt.cumsum(0)[:-1]
    slot = torch.arange(len(grp), device=w.device) - gstart[grp]
    esc = torch.zeros(C * 16, 32, 2, dtype=torch.int32, device=w.device)
    esc[..., 0] = -(1 << 20)  # 0xFFF00000: r = 0xFFF, unused
    esc[grp, slot, 0] = ((r << 20) | k).int()
    esc[grp, slot, 1] = dv.view(torch.int32)
    return lo, nbw, esc.reshape(-1, 2).contiguous()




def _get_cg():
    global _cg
    if _cg is None:
        _cg = load_inline(name="muse_bf16_proj_cg_v21",
                          cpp_sources="void cg(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out, int64_t N, int64_t RW, int64_t WKS);",
                          cuda_sources=CG_SRC, functions=["cg"],
                          extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
    return _cg


def _get_rg():
    global _rg
    if _rg is None:
        _rg = load_inline(name="muse_bf16_proj_rg_v21", cpp_sources="void rg(torch::Tensor W, torch::Tensor x, torch::Tensor out);",
                          cuda_sources=RG_SRC, functions=["rg"],
                          extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
    return _rg


def _get_wg():
    global _wg
    if _wg is None:
        _wg = load_inline(name="muse_bf16_proj_wg_v21", cpp_sources=WG_CPP, cuda_sources=WG_SRC, functions=["wg_gemm"],
                          extra_cuda_cflags=["-O3", "-lineinfo", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"],
                          verbose=False)
    return _wg


# m > 32: TMA + wgmma GEMM. (layer, m class) -> (BN tokens per CTA, split-K, cluster mode 1 none / 2 K-pair DSMEM)
_WGCFG = {
    ("o", 8): (32, 1, 1), ("o", 16): (32, 1, 1), ("o", 32): (32, 1, 1), ("router", 32): (32, 32, 34), ("unpooler", 16): (32, 2, 2),
    ("qkv_gate", 32): (32, 7, 33), ("pooler", 32): (32, 4, 33), ("unpooler", 32): (32, 1, 1),
    ("qkv_gate", 128): (128, 6, 33), ("o", 128): (64, 1, 6), ("pooler", 128): (128, 4, 33),
    ("unpooler", 128): (128, 2, 33), ("router", 128): (64, 16, 33),
    ("qkv_gate", 256): (256, 7, 33), ("o", 256): (128, 1, 1), ("pooler", 256): (256, 4, 33),
    ("unpooler", 256): (128, 1, 1), ("router", 256): (64, 16, 38),
}


def _wg_cfg(layer: str, n: int, m: int, K: int):
    mc = _mclass(m) if m <= 32 else (128 if m <= 128 else (256 if m <= 256 else 0))
    if mc:
        BN, SK, CL = _WGCFG[(layer, mc)]
    else:
        BN, SK, CL = (128 if layer == "router" else 256), 64, 33
    ntn, tt = n // 128, (m + BN - 1) // BN
    SK = max(1, min(SK, 132 // (ntn * tt), K // 64))
    if (CL & 15) == 2 and SK % 2:
        CL -= 1
    if (CL & 15) == 6 and tt % 2:
        CL -= 5
    return BN, SK, CL


# (layer -> m classes) run on cuBLAS (torch.matmul): measured faster than the hand-written path there
_CUBLAS = {"o": (128, 256), "unpooler": (256,)}


def _bclass(m: int) -> int:
    return 1 if m <= 1 else (8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else (128 if m <= 128 else (256 if m <= 256 else 0)))))


def _mclass(m: int) -> int:
    return 8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else 128))


# (layer, n, m class) -> (NTC, SK, WN, WK): CTA = NTC n-tiles x 1/SK of K; G = (n/16/NTC) * SK CTAs.
_CFG = {
    ("o", 8192, 8): (4, 1, 2, 8), ("pooler", 4096, 8): (2, 1, 1, 16), ("pooler", 4096, 16): (8, 4, 4, 4),
    ("unpooler", 1024, 8): (2, 4, 2, 8),
    ("unpooler", 8192, 8): (4, 2, 1, 16), 
    ("qkv_gate", 2304, 8): (12, 11, 4, 4), ("qkv_gate", 2304, 16): (12, 11, 4, 4),
    ("router", 256, 8): (2, 16, 2, 8), ("router", 256, 16): (2, 16, 2, 8), ("router", 256, 32): (2, 16, 2, 8),
}


def _tiles(w: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 -> [NT, Kt, 256]: each 16x16 tile in mma.sync m16n8k16 A-fragment lane order."""
    N, K = w.shape
    v = w.reshape(N // 16, 2, 8, K // 16, 2, 4, 2)      # [T, rh, g, j, ch, t, e]
    return v.permute(0, 3, 2, 5, 4, 1, 6).reshape(N // 16, K // 16, 256)


def _pack(tiles: torch.Tensor, NTC: int, SK: int, WN: int, WK: int):
    """Order tiles as [g][p][wn][wk][kt][nt] (see bgemv_kernel); also return each warp's tile count."""
    NT, Kt = tiles.shape[0], tiles.shape[1]
    NTW = NTC // WN
    nidx, kidx, counts = [], [], []
    for g in range(NT // NTC):
        for p in range(SK):
            kb, ke = p * Kt // SK, (p + 1) * Kt // SK
            ktc = ke - kb
            for wn in range(WN):
                for wk in range(WK):
                    k0, k1 = kb + wk * ktc // WK, kb + (wk + 1) * ktc // WK
                    kidx.append(torch.arange(k0, k1).repeat_interleave(NTW))
                    nidx.append((g * NTC + wn * NTW + torch.arange(NTW)).repeat(k1 - k0))
                    counts.append((k1 - k0) * NTW)
    nidx = torch.cat(nidx).to(tiles.device)
    kidx = torch.cat(kidx).to(tiles.device)
    return tiles[nidx, kidx].contiguous(), counts


def _window_base(w: torch.Tensor) -> int:
    """The 8 consecutive values of (bf16 exponent >> 1) covering the most weights."""
    eh = (w.contiguous().view(torch.int16).int() >> 8) & 0x7F
    h = torch.bincount(eh.flatten(), minlength=128).cpu()
    return max(range(121), key=lambda s: int(h[s:s + 8].sum()))


def _compress(stream: torch.Tensor, bases, counts, tpu: int):
    """Lossless 12-bit form of a packed stream [units, tpu*256] bf16 (sub-tile q uses bases[q]).
    Returns lo bytes [subtiles*256] u8, nibble words [subtiles*128] u8, per-warp escape offsets and entries."""
    dev = stream.device
    t = stream.reshape(-1, 256)                                   # sub-tiles in stream order
    nsub = t.shape[0]
    b = t.view(torch.int16).int() & 0xFFFF
    base = torch.tensor(bases, dtype=torch.int32, device=dev).repeat(nsub // tpu)[:, None]
    sgn = b >> 15
    eh = (b >> 8) & 0x7F
    idx = eh - base
    escm = (idx < 0) | (idx > 7)
    idxc = idx.clamp(0, 7)
    lo = b & 0xFF
    nib = ((sgn << 3) | idxc).reshape(nsub, 32, 8)
    nbw = (nib[..., :4] | (nib[..., 4:] << 4)).to(torch.uint8).reshape(-1)
    coded = ((sgn << 15) | ((base + idxc) << 8) | lo)
    coded = torch.where(coded >= 32768, coded - 65536, coded).to(torch.int16).view(torch.bfloat16)
    delta = (t.double() - coded.double()).float()                 # exact: both are bf16
    assert torch.equal((coded.double() + delta.double()).to(torch.bfloat16).view(torch.int16), t.view(torch.int16))
    # per-warp escape lists: position = (sub-tile index within the warp's stream) * 256 + element
    cs = torch.tensor([0] + counts, dtype=torch.int64).cumsum(0) * tpu
    ei = escm.reshape(-1).nonzero().flatten()
    sub = ei // 256
    warp = torch.searchsorted(cs.to(dev), sub, right=True) - 1
    pos = (sub - cs.to(dev)[warp]) * 256 + ei % 256
    eoff = torch.zeros(len(counts) + 1, dtype=torch.int64, device=dev)
    eoff[1:] = torch.bincount(warp, minlength=len(counts)).cumsum(0)
    ent = torch.stack([pos.int(), delta.reshape(-1)[ei].view(torch.int32)], 1)
    ent = torch.cat([ent, torch.zeros(1, 2, dtype=torch.int32, device=dev)])
    return lo.to(torch.uint8).reshape(-1).contiguous(), nbw.contiguous(), eoff.int().contiguous(), ent.contiguous()



def _wgc_wgmma_fn(n):
    nr = n // 2
    regs = ", ".join(f"%{i}" for i in range(nr))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return f"""
__device__ __forceinline__ void wgmma_n{n}(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
    "{{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;\\n"
    "}}\\n"
    : {cons}
    : "l"(da), "l"(db));
}}
"""


def _wgc_wgmma_rs_fn(n):
    nr = n // 2
    regs = ", ".join(f"%{i}" for i in range(nr))
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return f"""
__device__ __forceinline__ void wgmma_rs_n{n}(float* d, const uint4& a, uint64_t db) {{
  asm volatile("{{\\n"
    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
    "{{{regs}}}, {{%{nr}, %{nr + 1}, %{nr + 2}, %{nr + 3}}}, %{nr + 4}, 1, 1, 1, 0;\\n"
    "}}\\n"
    : {cons}
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
}}
"""


WGC_SRC = r"""
#ifndef WG_ZP0
#define WG_ZP0 0
#endif
#ifndef WG_ZSL
#define WG_ZSL 0
#endif

#ifndef WG_C13
#define WG_C13 0
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
#ifndef WG_TRACE
#define WG_TRACE 0
#endif
#define TRACE(slot) do { if (WG_TRACE && blockIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tsb[1100 + (slot)] = t_; } } while (0)
#ifndef WG_DR32
#define WG_DR32 6
#endif
#ifndef WG_CR32
#define WG_CR32 5
#endif
#ifndef WG_DR128
#define WG_DR128 3
#endif
#ifndef WG_CR128
#define WG_CR128 3
#endif
#ifndef WG_DECDW
#define WG_DECDW 1
#endif
#ifndef WG_DECX
#define WG_DECX 0
#endif
#ifndef WG_ST6C
#define WG_ST6C 6
#endif
#ifndef WG_ST1C
#define WG_ST1C 6
#endif
#ifndef WG_BSPLIT
#define WG_BSPLIT 1
#endif
#ifndef WG_PROMO
#define WG_PROMO CU_TENSOR_MAP_L2_PROMOTION_L2_256B
#endif
#ifndef WG_SMRD
#define WG_SMRD 40
#endif
#ifndef WG_SMRI
#define WG_SMRI 232
#endif
#ifndef WG_ARR1
#define WG_ARR1 0
#endif
#ifndef WG_SMR
#define WG_SMR 0
#endif
#ifndef WG_DUAL
#define WG_DUAL 0
#endif
#ifndef WG_NOLOAD
#define WG_NOLOAD 0
#endif
#ifndef WG_NOMMA
#define WG_NOMMA 0
#endif
#ifndef WG_ROT
#define WG_ROT 0
#endif
#ifndef WG_DW32
#define WG_DW32 4
#endif
#ifndef WG_HOG
#define WG_HOG 0
#endif
#ifndef WG_TWHINT
#define WG_TWHINT 0
#endif
#ifndef WG_NOWAIT
#define WG_NOWAIT 0
#endif
#ifndef WG_BPRE
#define WG_BPRE 0
#endif
#ifndef WG_CDEC
#define WG_CDEC 0
#endif
#ifndef WG_CDW
#define WG_CDW 1
#endif
#ifndef WG_CST32
#define WG_CST32 12
#endif
#ifndef WG_CST128
#define WG_CST128 10
#endif
#ifndef WG_CSB
#define WG_CSB 4
#endif
#ifndef WG_NDEC
#define WG_NDEC 6
#endif
#ifndef WG_DEC
#define WG_DEC 0
#endif
#ifndef WG_ACUT
#define WG_ACUT 0
#endif
#ifndef WG_POL
#define WG_POL 0
#endif
#ifndef WG_DW6
#define WG_DW6 2
#endif
#ifndef WG_BULKST
#define WG_BULKST 0
#endif
#ifndef WG_RT2
#define WG_RT2 0
#endif
#ifndef WG_SLOW0
#define WG_SLOW0 0
#endif
#ifndef WG_PF0
#define WG_PF0 0
#endif
#ifndef WG_RARED
#define WG_RARED 0
#endif
#ifndef WG_RATM
#define WG_RATM 0
#endif
#ifndef WG_RAX
#define WG_RAX 0
#endif
#ifndef WG_CMPNODEC
#define WG_CMPNODEC 0
#endif
// RWA: compressed (CMP) instances take the 12-bit A fragments straight from device memory into registers
// (WG_RWP k tiles prefetched in registers; the producer bulk-prefetches A WG_RWPD k tiles ahead into L2)
#ifndef WG_RSNB
#define WG_RSNB 2
#endif
#ifndef WG_ESCX
#define WG_ESCX 0
#endif
#ifndef WG_CSTN
#define WG_CSTN 12
#endif
#ifndef WG_ESCT
#define WG_ESCT 0
#endif
#ifndef WG_ESCTI
#define WG_ESCTI 0
#endif
#ifndef WG_ESCTQ
#define WG_ESCTQ 16
#endif
#ifndef WG_ESCC
#define WG_ESCC 0
#endif
#ifndef WG_MMAS
#define WG_MMAS 0
#endif
#ifndef WG_RWA
#define WG_RWA 0
#endif
#ifndef WG_RWP
#define WG_RWP 2
#endif
#ifndef WG_RWPD
#define WG_RWPD 4
#endif
#ifndef WG_CPA
#define WG_CPA 0
#endif
#ifndef WG_BULKA
#define WG_BULKA 0
#endif
#ifndef WG_NOB
#define WG_NOB 0
#endif
#ifndef WG_FB
#define WG_FB 16
#endif
#ifndef WG_WARM
#define WG_WARM 0
#endif
#ifndef WG_NOMC
#define WG_NOMC 0
#endif
#ifndef WG_COOP
#define WG_COOP 1
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c));
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
#if WG_TWHINT
  asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
               "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" :: "r"(smem_u32(b)), "r"(par), "n"(WG_TWHINT) : "memory");
  return;
#endif
  asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
               "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void mbar_spin(uint64_t* b, int par) {
  asm volatile("{\n\t.reg .pred P1;\n\tLAB_SPIN:\n\t"
               "mbarrier.test_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
               "@!P1 bra LAB_SPIN;\n\t}" :: "r"(smem_u32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(smem_u32(dst)), "l"((uint64_t)tm), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d_mc(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
               " [%0], [%1, {%4, %5}], [%2], %3, %6;"
               :: "r"(smem_u32(dst)), "l"((uint64_t)tm), "r"(smem_u32(bar)), "h"((uint16_t)3), "r"(c0), "r"(c1), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint64_t gdesc(const void* p) {
  return (uint64_t)((smem_u32(p) & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int r) {
  uint32_t o;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r));
  return o;
}
__device__ __forceinline__ void st_dsmem(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ float4 ld_dsmem(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float4 upk(float4 v) { return v; }
__device__ __forceinline__ float4 upk(uint2 v) {
  float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
  float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void st_cg(float4* p, float4 v) { __stcg(p, v); }
__device__ __forceinline__ void st_cg(uint2* p, uint2 v) { __stcg(p, v); }
__device__ __forceinline__ void f4add(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

WGMMA_FNS

template <int BN>
__device__ __forceinline__ void wgmma_rs_bn(float* d, const uint4& a, uint64_t db) {
  if constexpr (BN == 256) wgmma_rs_n256(d, a, db);
  else if constexpr (BN == 128) wgmma_rs_n128(d, a, db);
  else if constexpr (BN == 64) wgmma_rs_n64(d, a, db);
  else wgmma_rs_n32(d, a, db);
}
// 12-bit weights: lo = the 8 low bf16 bytes of a lane's 8 weights (exponent lsb + mantissa); nb = 8 nibbles
// (sign << 3 | (exponent >> 1) - base), byte i holding weights i and i + 4. Rebuilds the 16-byte A fragment.
__device__ __forceinline__ uint4 decode12(uint2 lo, uint32_t nb, uint32_t B4) {
  uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
  uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
  uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
  uint4 r;
  r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
  r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
  return r;
}
// 13-bit (sign plane): nibble = c = exp_hi - base; sign of weight i of half g at bit 8*i + 7 - g of the lane's sign word
__device__ __forceinline__ uint4 decode13s(uint2 lo, uint32_t nb, uint32_t sw, int kk, uint32_t B4) {
  const uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
  const uint32_t H0 = ((sw << (2 * kk)) & 0x80808080u) | X0 | B4;
  const uint32_t H1 = ((sw << (2 * kk + 1)) & 0x80808080u) | X1 | B4;
  uint4 r;
  r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
  r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
  return r;
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, int bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
struct CP {
  const uint8_t* wlo; const uint8_t* wnb; const uint2* esc; const int* eoff; uint32_t B4;
  const __nv_bfloat16* ap; const __nv_bfloat16* xp;
};
constexpr int ESC_CAP = 64;

template <int BN>
__device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db) {
  if constexpr (BN == 256) wgmma_n256(d, da, db);
  else if constexpr (BN == 128) wgmma_n128(d, da, db);
  else if constexpr (BN == 64) wgmma_n64(d, da, db);
  else if constexpr (BN == 16) wgmma_n16(d, da, db);
  else wgmma_n32(d, da, db);
}

// a / b for 0 <= a < 2^20, 0 < b < 2^12: float estimate, then an exact +-1 fix-up
__device__ __forceinline__ int fdivi(int a, int b) {
  int q = __float2int_rz(__fdividef((float)a, (float)b));
  if ((q + 1) * b <= a) q++;
  if (q * b > a) q--;
  return q;
}
template <int BN, int ST, bool OUTF32, int CL, bool CMP, int BM>
__global__ void __launch_bounds__((CMP && WG_DEC) ? 512 : 384, 1)
wg_kernel(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, void* __restrict__ out,
          float4* __restrict__ ws, int* __restrict__ cnt, int m, int N, int KA, int Kx, int NTN, int SK, long long* tsb,
          const CP cp, int la_arg) {
  const int la = CMP ? 2 : la_arg;   // compressed instances always run the RA split-K epilogue (smaller code)
#ifdef WG_DBG
#ifdef WG_GT
#define STAMP(k) do { if (threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tsb[blockIdx.x * 8 + (k)] = t_; } } while (0)
#else
#define STAMP(k) do { if (threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_)); tsb[blockIdx.x * 8 + (k)] = t_; } } while (0)
#endif
#else
#define STAMP(k) do {} while (0)
#endif
  STAMP(0);
  // BM = weight rows per CTA: 128 (warpgroup wg owns rows 64*wg..) or 64 (both warpgroups share the rows and take
  // alternate k tiles; their partial tiles are added through smem after the main loop)
  static_assert(BM == 128 || ((BM == 64 || BM == 256) && CL == 1 && (!CMP || (BM == 64 && WG_ESCT && !WG_DEC && !WG_CDEC && !WG_RWA && !WG_MMAS))), "BM 64/256 only without clusters / compression");
  // DEC (CMP with WG_DEC): stage = [decoded A, BM rows x 64 k bf16, swizzled][B][compressed A 12 KB]; a 4th warpgroup decodes
  constexpr bool DEC = CMP && WG_DEC;
  // CDEC (CMP with WG_CDEC): each consumer warpgroup decodes its own 64 rows of the 12-bit block into a small
  // swizzled bf16 buffer (CDS slots per warpgroup) and runs SS wgmma on it; B is read from the compressed stage
  constexpr bool CDEC = CMP && WG_CDEC && !WG_DEC;
  constexpr bool ARR1 = WG_ARR1 && !DEC && !CDEC && BM != 64;
  constexpr bool RWA = CMP && WG_RWA && !DEC && !CDEC;
  // RT2 (router, [hi | lo] along K): one stage = the hi block and the lo block of one k tile + ONE x tile (x read once for both)
  constexpr bool RT2 = WG_RT2 && OUTF32 && !CMP && WG_BULKA && BM == 128 && BN <= 128 && (CL == 1 || CL == 2);
  constexpr int ABYTES = RWA ? 0 : (CMP && !DEC) ? (BM == 64 ? 6144 : (WG_C13 ? 13312 : 12288)) : (RT2 ? 2 : 1) * BM * 128, BBYTES = BN * 128, STB = ABYTES + BBYTES;
  // DEC rings: decoded [DR][A | B] at 0, compressed [ST][12 KB A | B] at DRB (decoder copies B across)
  constexpr int DR = DEC ? (BN <= 32 ? WG_DR32 : WG_DR128) : 1, DSTB = BM * 128, CBLK = 12544, CBOFF = 13312, CSTB = CBOFF + BN * 128, DRB = DEC ? DR * DSTB : 0;
  // CDEC rings: compressed A [ST][12544] at 0, B [WG_CSB][BN x 64] at CBB (own barriers), decoded slots at CDOFF
  constexpr int CDW = WG_CDW, CDS = CDW + 1, CASTR = 12544, CBB = (ST * CASTR + 1023) / 1024 * 1024, CDOFF = CBB + WG_CSB * BN * 128;
  constexpr int NR = BN / 2;          // accumulator regs per thread
  constexpr int NJ = BN / 8;          // float4 groups per thread
  extern __shared__ __align__(1024) unsigned char smraw[];
  unsigned char* sm = (unsigned char*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  __shared__ uint64_t full[ST], empty[ST], rbar, zbar, dfull[8], dempty[8], fullB[8], emptyB[8];
  __shared__ int eo_s[DEC ? 132 : 1];
  __shared__ uint2 es_s[DEC ? 512 : 1];
  const int SKz = CL == 2 ? SK / 2 : SK;
  const bool raz = la == 2 && SKz > 1;   // reduce-add split-K: the group zeroes its output tile in-kernel
  const int tid = threadIdx.x;
  // CL: 1 = no cluster, 2 = cluster pair over K (DSMEM reduce), 3 = cluster pair over n tiles (x multicast)
  int g, p, nt, tt;
  if constexpr (CL == 3) {
    nt = blockIdx.x % NTN; const int r_ = blockIdx.x / NTN; p = r_ % SK; tt = r_ / SK; g = tt * NTN + nt;
  } else if constexpr (CL == 6) {
    // cluster pair = two token blocks of one weight tile (the weight tile is multicast, half by each rank)
    const int pr = blockIdx.x >> 1; nt = pr % NTN; const int r_ = pr / NTN; p = r_ % SK; tt = (r_ / SK) * 2 + (blockIdx.x & 1);
    g = tt * NTN + nt;
  } else {
    g = fdivi(blockIdx.x, SK); p = blockIdx.x - g * SK; tt = fdivi(g, NTN); nt = g - tt * NTN;
  }
  const int KTA = KA >> 6, KT = RT2 ? Kx >> 6 : KTA;
  const int kb = fdivi(p * KT, SK), ke = fdivi((p + 1) * KT, SK), nk = ke - kb;
  if constexpr (WG_PF0 > 0 && !CMP && WG_BULKA && (BM == 128)) {
    // pull the first stages (A blocks + x rows) toward L2 through the LSU path, whose cold first access is faster than TMA's
    const int npf = min(WG_PF0, nk), per = 128 + BN;
    for (int e = tid; e < npf * per; e += blockDim.x) {
      const int i = e / per, l = e % per;
      const unsigned char* a;
      if (l < 128) a = cp.wlo + ((size_t)nt * KT + kb + i) * (BM * 128) + l * 128;
      else {
        const int t = min(tt * BN + (l - 128), m - 1);
        a = reinterpret_cast<const unsigned char*>(cp.xp + (size_t)t * Kx + ((kb + i) * 64) % Kx);
      }
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
    }
  }
  // CMP: this warp's escape list is fetched before any pipeline traffic is queued (a load issued after the ring fill
  // waits behind it in the memory system for several us)
  uint2 E0p = make_uint2(0xFFFFFFFFu, 0u), E1p = E0p;
  if constexpr (CMP && !DEC && !CDEC && !((WG_DECX & 1) && C86BN)) if (tid >= 128) {
    const int eg8_ = BM == 64 ? (nt >> 1) * 8 + (nt & 1) * 4 + (((tid - 128) >> 5) & 3) : nt * 8 + ((tid - 128) >> 5);
    const uint2* eg_ = cp.esc + (size_t)eg8_ * ESC_CAP + (tid & 31);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(E0p.x), "=r"(E0p.y) : "l"(eg_));
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(E1p.x), "=r"(E1p.y) : "l"(eg_ + 32));
  }
  constexpr bool EARLYC = CMP && WG_C13 && BM == 128 && CL == 1 && !DEC && !CDEC && !RWA && !WG_NOB && !WG_NOLOAD;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmA) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmB) : "memory");
    if constexpr (EARLYC) {
      for (int s = 0; s < ST; s++) mbar_init(&full[s], 1);
    } else {
    for (int s = 0; s < ST; s++) { mbar_init(&full[s], (WG_CPA && !CMP && CL != 3) ? 128 : 1); mbar_init(&empty[s], DEC ? 9 : (BM == 64 ? 4 : (ARR1 ? ((CL == 3 || CL == 6) ? 4 : 2) : ((CL == 3 || CL == 6) ? 16 : 8)))); }
      mbar_init(&rbar, 1);
      mbar_init(&zbar, 1);
    }
    if constexpr (DEC) for (int s = 0; s < DR; s++) { mbar_init(&dfull[s], 1); mbar_init(&dempty[s], 8); }
    if constexpr (CDEC) for (int s = 0; s < WG_CSB; s++) { mbar_init(&fullB[s], 1); mbar_init(&emptyB[s], 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (EARLYC) {
      uint64_t pa_, pb_;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa_));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb_));
      const int ne_ = min(ST, nk);
      for (int i = 0; i < ne_; i++) {
        mbar_expect(&full[i], STB);
        bulk_g2s(sm + i * STB, cp.wlo + ((size_t)nt * KT + kb + i) * 13312, 13312, &full[i], pa_);
        tma2d(sm + i * STB + ABYTES, &tmB, &full[i], (kb + i) * 64, tt * BN, pb_);
      }
      for (int s = 0; s < ST; s++) mbar_init(&empty[s], 8);
      mbar_init(&rbar, 1);
      mbar_init(&zbar, 1);
    }
  }
  if constexpr (CL == 3 || CL == 6) cluster_sync(); else __syncthreads();
  // decoder warps (DEC): 12-bit blocks -> bf16 128B-swizzled tiles; warp dw owns stages i % WG_NDEC == dw
  auto dec_loop = [&](int dw) {
    const int lr = (tid & 31) >> 3, lc = tid & 7;
    const uint32_t oe = lr * 128 + ((lc ^ lr) << 4), oo = lr * 128 + ((lc ^ (lr + 4)) << 4);
      // each decoder warp owns whole stages (i % 4 == warp): four stages decode concurrently (one warp is latency-bound)
    const int ln = tid & 31;
    for (int i = dw; i < nk; i += WG_NDEC) {
      const int s = i % ST, dd = i % DR;
      mbar_wait(&full[s], (i / ST) & 1);
      if (i >= DR) mbar_wait(&dempty[dd], ((i / DR) - 1) & 1);
      if (ln == 0 && i < 128) TRACE(128 + i);
      unsigned char* D = sm + dd * DSTB;
      const uint32_t dbase = smem_u32(D);
      const unsigned char* C = sm + DRB + s * CSTB;
#pragma unroll 1
      for (int qb = 0; qb < 32; qb += 8) {
        uint2 Lq[8]; uint32_t Nq[8];
#pragma unroll
        for (int q = 0; q < 8; q++) {
          Lq[q] = reinterpret_cast<const uint2*>(C)[(qb + q) * 32 + ln];
          Nq[q] = reinterpret_cast<const uint32_t*>(C + 8192)[(qb + q) * 32 + ln];
        }
#pragma unroll
        for (int q = 0; q < 8; q++) {
#if WG_DECX & 2
          const uint4 v = make_uint4(Lq[q].x, Lq[q].y, Nq[q], 0u);
#else
          const uint4 v = decode12(Lq[q], Nq[q], cp.B4);
#endif
          asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(dbase + (qb + q) * 512 + ((q & 1) ? oo : oe)),
                       "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        }
      }
      // escapes travel inline with the block ({count, overflow offset} + 31 entries); the lane that wrote a chunk patches it
      if (!(WG_DECX & 1)) {
        const uint2* EA = reinterpret_cast<const uint2*>(C + 12288);
        const uint2 h = EA[0];
        const int n1 = min((int)h.x, 31);
        for (int j = 0; j < n1; j++) {
          const uint2 ev = EA[1 + j];
          if (((ev.x >> 3) & 31) == (uint32_t)ln) {
            const int r = ev.x >> 6, k = ev.x & 63, c = k >> 3;
            *reinterpret_cast<uint16_t*>(D + r * 128 + ((c ^ (r & 7)) << 4) + (k & 7) * 2) = (uint16_t)ev.y;
          }
        }
        for (int j = 31; j < (int)h.x; j++) {   // rare overflow: the block's list in device memory
          const uint2 ev = cp.esc[h.y + j];
          if (((ev.x >> 3) & 31) == (uint32_t)ln) {
            const int r = ev.x >> 6, k = ev.x & 63, c = k >> 3;
            *reinterpret_cast<uint16_t*>(D + r * 128 + ((c ^ (r & 7)) << 4) + (k & 7) * 2) = (uint16_t)ev.y;
          }
        }
      }
      if (!(WG_DECX & 8)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (ln == 0) { mbar_arrive(&dfull[dd]); mbar_arrive(&empty[s]); }
      if (ln == 0 && i < 128) TRACE(256 + i);
    }
  };
  if (tid < 128) {
    if constexpr (WG_SMR && !DEC) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(WG_SMRD) : "memory");
    if constexpr (WG_CPA && !CMP && CL != 3) {
      // producer warp: A and B tiles by 16-byte cp.async into the 128B-swizzled layout (no tensor-map fetch on the
      // first access); each lane arrives on full[s] when its copies land.
      {
        for (int i = 0; i < nk; i++) {
          const int s = i % ST, r = i / ST;
          if (r > 0) mbar_wait(&empty[s], (r - 1) & 1);
          const int k = (kb + i) * 64;
          unsigned char* sa = sm + s * STB;
#pragma unroll
          for (int u = 0; u < BM * 8 / 128; u++) {
            const int q = tid + 128 * u, rr = q >> 3, c = q & 7;
            const __nv_bfloat16* src = cp.ap + (size_t)(nt * BM + rr) * KA + k + c * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(sa + rr * 128 + ((c ^ (rr & 7)) << 4))), "l"(src) : "memory");
          }
          unsigned char* sb = sa + ABYTES;
          const int kx = k % Kx;
#pragma unroll
          for (int u = 0; u < (BN * 8 + 127) / 128; u++) {
            const int q = tid + 128 * u, rr = q >> 3, c = q & 7;
            if (q >= BN * 8) break;
            const int row = tt * BN + rr;
            const __nv_bfloat16* src = cp.xp + (size_t)min(row, m - 1) * Kx + kx + c * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32(sb + rr * 128 + ((c ^ (rr & 7)) << 4))), "l"(src), "r"(row < m ? 16 : 0) : "memory");
          }
          asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(&full[s])) : "memory");
        }
      }
      if constexpr (CL == 2) { cluster_sync(); cluster_arrive(); cluster_wait(); }
      return;
    }
    if constexpr (WG_BPRE > 0 && !CMP && CL != 3) {
      // first stages' B (x) tiles by 16-byte cp.async from warp 0 (no tensor-map fetch on the cold first access);
      // each lane's arrive bumps the pending count first, so full[s] still completes only after these copies land
      if (tid < 32) {
        const int np = min(WG_BPRE, nk);
        for (int i = 0; i < np; i++) {
          const int kx = ((kb + i) * 64) % Kx;
          unsigned char* sb = sm + i * STB + ABYTES;
#pragma unroll
          for (int u = 0; u < (BN * 8 + 31) / 32; u++) {
            const int q = tid + 32 * u, rr = q >> 3, c = q & 7;
            if (q >= BN * 8) break;
            const int row = tt * BN + rr;
            const __nv_bfloat16* src = cp.xp + (size_t)min(row, m - 1) * Kx + kx + c * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32(sb + rr * 128 + ((c ^ (rr & 7)) << 4))), "l"(src), "r"(row < m ? 16 : 0) : "memory");
          }
          asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];" :: "r"(smem_u32(&full[i])) : "memory");
        }
        __syncwarp();
      }
    }
    if (tid == 0) {
      uint64_t pa, pb;
      const int rot = (((CL == 3) ? (nt >> 1) : nt) * WG_ROT) % nk;
#if WG_POL == 1
      asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pa));
      asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pb));
#elif WG_POL == 2
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa));
      asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pb));
#elif WG_POL == 3
      asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pa));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
#elif WG_POL == 4
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pa));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
#else
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
#endif
      for (int i = EARLYC ? min(ST, nk) : 0; i < nk; i++) {
        const int ii = WG_ROT ? (i + rot) % nk : i;   // rotated k order: CTAs read different x slices at a time
        const int s = i % ST, r = i / ST;
        if (r > 0) mbar_wait(&empty[s], (r - 1) & 1);
        if (WG_SLOW0 > 0 && i == WG_SLOW0) mbar_wait(&full[0], 0);   // let the first stage(s) land before the rest of the ring
        if (WG_NOLOAD) { mbar_expect(&full[s], 0); continue; }
        const bool bpre = WG_BPRE > 0 && !CMP && CL != 3 && i < WG_BPRE;
        mbar_expect(&full[s], CDEC ? CBLK : DEC ? CBLK + BN * 128 : (((WG_NOB || bpre) ? ABYTES : STB) - (CMP ? 0 : WG_ACUT * 128)));
        const int k = (kb + ii) * 64;
        if constexpr (CDEC) {
          bulk_g2s(sm + s * CASTR, cp.wlo + ((size_t)nt * KT + kb + ii) * CBLK, CBLK, &full[s], pa);
        } else if constexpr (DEC) {
          const size_t blk = (size_t)nt * KT + kb + ii;
          bulk_g2s(sm + DRB + s * CSTB, cp.wlo + blk * CBLK, CBLK, &full[s], pa);
          if (i < 128) TRACE(i);
        } else if constexpr (RWA) {
          if (WG_RWPD > 0 && (i == 0 || ii + WG_RWPD < nk)) {
            for (int q = (i == 0 ? 0 : WG_RWPD); q <= WG_RWPD && ii + q < nk; q++) {
              const size_t blk = (size_t)nt * KT + kb + ii + q;
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;" :: "l"(cp.wlo + blk * 8192) : "memory");
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], 4096;" :: "l"(cp.wnb + blk * 4096) : "memory");
            }
          }
        } else if constexpr (CMP && BM == 64) {
          const size_t blk = (size_t)(nt >> 1) * KT + kb + ii;
          bulk_g2s(sm + s * STB, cp.wlo + blk * 8192 + (nt & 1) * 4096, 4096, &full[s], pa);
          bulk_g2s(sm + s * STB + 4096, cp.wnb + blk * 4096 + (nt & 1) * 2048, 2048, &full[s], pa);
        } else if constexpr (CMP && WG_C13) {
          bulk_g2s(sm + s * STB, cp.wlo + ((size_t)nt * KT + kb + ii) * 13312, 13312, &full[s], pa);
        } else if constexpr (CMP) {
          const size_t blk = (size_t)nt * KT + kb + ii;
          bulk_g2s(sm + s * STB, cp.wlo + blk * 8192, 8192, &full[s], pa);
          bulk_g2s(sm + s * STB + 8192, cp.wnb + blk * 4096, 4096, &full[s], pa);
        } else if constexpr (WG_BULKA && BM == 64) {
          bulk_g2s(sm + s * STB, cp.wlo + ((size_t)(nt >> 1) * KT + kb + ii) * 16384 + (nt & 1) * 8192, 8192, &full[s], pa);
        } else if constexpr (WG_BULKA && BM == 256) {
          bulk_g2s(sm + s * STB, cp.wlo + ((size_t)(2 * nt) * KT + kb + ii) * 16384, 16384, &full[s], pa);
          bulk_g2s(sm + s * STB + 16384, cp.wlo + ((size_t)(2 * nt + 1) * KT + kb + ii) * 16384, 16384, &full[s], pa);
        } else if constexpr (RT2) {
          bulk_g2s(sm + s * STB, cp.wlo + ((size_t)nt * KTA + kb + ii) * (BM * 128), BM * 128, &full[s], pa);
          bulk_g2s(sm + s * STB + BM * 128, cp.wlo + ((size_t)nt * KTA + KT + kb + ii) * (BM * 128), BM * 128, &full[s], pa);
        } else if constexpr (WG_BULKA) {
          bulk_g2s(sm + s * STB, cp.wlo + ((size_t)nt * KT + kb + ii) * (BM * 128), BM * 128, &full[s], pa);
        } else if constexpr (CL == 6) {
          const int h = (blockIdx.x & 1) * (BM / 2);
          tma2d_mc(sm + s * STB + h * 128, &tmA, &full[s], k, nt * BM + h, pa);
        } else {
          tma2d(sm + s * STB, &tmA, &full[s], k, nt * BM, pa);
        }
        if (WG_NOB || CDEC || bpre) {
        } else if constexpr (DEC) {
          tma2d(sm + DRB + s * CSTB + CBOFF, &tmB, &full[s], k % Kx, tt * BN, pb);
        } else if constexpr (CL == 3 && !WG_NOMC) {
          const int h = (nt & 1) * (BN / 2);
          tma2d_mc(sm + s * STB + ABYTES + h * 128, &tmB, &full[s], k % Kx, tt * BN + h, pb);
        } else if constexpr (WG_BSPLIT > 1) {
#pragma unroll
          for (int h = 0; h < WG_BSPLIT; h++)
            tma2d(sm + s * STB + ABYTES + h * (BN / WG_BSPLIT) * 128, &tmB, &full[s], k % Kx, tt * BN + h * (BN / WG_BSPLIT), pb);
        } else {
          tma2d(sm + s * STB + ABYTES, &tmB, &full[s], (CMP ? k : k % Kx), tt * BN, pb);
        }
        if (!DEC && i < 128) TRACE(i);
      }
    }
    if (CDEC && tid == 96) {
      // CDEC: B (x) tiles on their own shallow ring
      uint64_t pb;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
      for (int i = 0; i < nk; i++) {
        const int sb = i % WG_CSB, rb = i / WG_CSB;
        if (rb > 0) mbar_wait(&emptyB[sb], (rb - 1) & 1);
        mbar_expect(&fullB[sb], BN * 128);
        tma2d(sm + CBB + sb * BN * 128, &tmB, &fullB[sb], ((kb + i) * 64) % Kx, tt * BN, pb);
      }
    }
#if WG_HOG
    if (tid >= 32 && !raz) {
      // smem bandwidth probe: warps 1-3 re-read WG_HOG bytes of each landed stage (results discarded)
      float hs = 0.f;
      for (int i = 0; i < nk; i++) {
        const float4* q = reinterpret_cast<const float4*>(sm + (i % ST) * STB);
        for (int u = tid - 32; u < WG_HOG / 16; u += 96) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(smem_u32(q + u))); hs += v.x; }
      }
      if (hs == 12345.f) reinterpret_cast<int*>(out)[0] = 0;
    }
#endif
    if (raz && tid >= 32 && (!CDEC || tid < 96)) {
      // producer warps 1-3 zero 1/SK of the group's output tile (tokens [tt*BN, +BN) < m, features [nt*BM, +BM)),
      // arrive on the group counter and wait for the whole group (the consumers wait on zbar before adding)
      constexpr int ESZ = OUTF32 ? 4 : 2, CPZ = BM * ESZ / 16;
      const int tb0 = tt * BN, nrow = min(BN, m - tb0), tot = nrow * CPZ;
      const int e1 = WG_ZP0 ? (p == 0 ? tot : 0) : ((p + 1) * tot) / SK;
      for (int e = (p * tot) / SK + tid - 32; e < e1; e += CDEC ? 64 : 96) {
        const int c = e / CPZ, q = e - c * CPZ;
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16) =
            make_uint4(0u, 0u, 0u, 0u);
      }
      constexpr bool C86N = CMP && !OUTF32 && (WG_DECX & 1) && C86BN && !CDEC && BN < 128;
      if constexpr (!C86N) {
      float c86v[4] = {0.f, 0.f, 0.f, 0.f};
      int c86o[4] = {-1, -1, -1, -1};
      if constexpr (CMP && !OUTF32 && (WG_DECX & 1) && C86BN) {
        // this split's share of its row tile's (escape, token) pairs: delta * x, loaded before the zero epoch
        const int e0 = cp.eoff[nt], npt = (cp.eoff[nt + 1] - e0) * BN;
        const int qa = (p * npt) / SK, qe = ((p + 1) * npt) / SK;
        const int* L = cp.eoff + NTN + 1;
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int q = qa + tid - 32 + 96 * u, j = e0 + q / BN, tok = tt * BN + q % BN;
          if (q < qe && tok < m) { c86o[u] = tok * N + L[3 * j]; c86v[u] = __int_as_float(L[3 * j + 2]) * __bfloat162float(cp.xp[(size_t)tok * Kx + L[3 * j + 1]]); }
        }
      }
      if constexpr (CDEC) asm volatile("bar.sync 2, 64;" ::: "memory"); else asm volatile("bar.sync 2, 96;" ::: "memory");
      if (tid == 32) {
        int old, v;
        asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
#if WG_ZP0
        const int ep = old / SK + 1;
        if (p == 0) asm volatile("st.release.gpu.s32 [%0], %1;" :: "l"(cnt + 512 + g), "r"(ep) : "memory");
        else while (true) {
          asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + 512 + g) : "memory");
          if (v - ep >= 0) break;
          if (WG_ZSL) __nanosleep(WG_ZSL);
        }
#else
        const int target = (old / SK + 1) * SK;
        while (true) {
          asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
          if (v - target >= 0) break;
          if (WG_ZSL) __nanosleep(WG_ZSL);
        }
#endif
        mbar_arrive(&zbar);
      }
      if constexpr (CMP && !OUTF32 && (WG_DECX & 1) && C86BN) {
        // warps 1-3: wait until lane 0 of warp 1 has seen the group's zeroing, then add the prefetched corrections
        if constexpr (CDEC) asm volatile("bar.sync 2, 64;" ::: "memory"); else asm volatile("bar.sync 2, 96;" ::: "memory");
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
        for (int u = 0; u < 4; u++) if (c86o[u] >= 0) {
          const __nv_bfloat16 b_ = __float2bfloat16(c86v[u]);
          asm volatile("red.global.add.noftz.bf16 [%0], %1;" :: "l"(ob + c86o[u]), "h"(*reinterpret_cast<const unsigned short*>(&b_)) : "memory");
        }
      }
      } else if (tid < 64) {
        // warp 1: wait for warps 2-3 zero stores, publish the zeroing, then release warps 2-3
        asm volatile("bar.sync 2, 96;" ::: "memory");
      if (tid == 32) {
        int old, v;
        asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
#if WG_ZP0
        const int ep = old / SK + 1;
        if (p == 0) asm volatile("st.release.gpu.s32 [%0], %1;" :: "l"(cnt + 512 + g), "r"(ep) : "memory");
        else while (true) {
          asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + 512 + g) : "memory");
          if (v - ep >= 0) break;
          if (WG_ZSL) __nanosleep(WG_ZSL);
        }
#else
        const int target = (old / SK + 1) * SK;
        while (true) {
          asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
          if (v - target >= 0) break;
          if (WG_ZSL) __nanosleep(WG_ZSL);
        }
#endif
        mbar_arrive(&zbar);
      }
        __syncwarp();
        asm volatile("bar.arrive 5, 96;" ::: "memory");
      } else {
        asm volatile("bar.arrive 2, 96;" ::: "memory");
        // this split's share of its row tile's (escape, token) pairs: delta * x; loads overlap the epoch
        const int e0 = cp.eoff[nt], npt = (cp.eoff[nt + 1] - e0) * BN;
        const int qa = (p * npt) / SK, qe = ((p + 1) * npt) / SK;
        const int* L = cp.eoff + NTN + 1;
        int co[6]; float cd[6]; __nv_bfloat16 cx[6];
#pragma unroll
        for (int u = 0; u < 6; u++) {
          const int q = qa + tid - 64 + 64 * u, j = e0 + q / BN, tok = tt * BN + q % BN;
          co[u] = -1; cd[u] = 0.f; cx[u] = __float2bfloat16(0.f);
          if (q < qe && tok < m) { co[u] = tok * N + L[3 * j]; cd[u] = __int_as_float(L[3 * j + 2]); cx[u] = cp.xp[(size_t)tok * Kx + L[3 * j + 1]]; }
        }
        asm volatile("bar.sync 5, 96;" ::: "memory");
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
        for (int u = 0; u < 6; u++) if (co[u] >= 0) {
          const __nv_bfloat16 b_ = __float2bfloat16(cd[u] * __bfloat162float(cx[u]));
          asm volatile("red.global.add.noftz.bf16 [%0], %1;" :: "l"(ob + co[u]), "h"(*reinterpret_cast<const unsigned short*>(&b_)) : "memory");
        }
      }
    }
    if constexpr (DEC) { if (WG_NDEC > 4 && tid >= 128 - 32 * (WG_NDEC - 4)) dec_loop(4 + ((tid >> 5) - (4 - (WG_NDEC - 4)))); }
    if constexpr (CL == 2) { cluster_sync(); cluster_arrive(); cluster_wait(); }
    if constexpr (CL == 3 || CL == 6) { cluster_arrive(); cluster_wait(); }
    return;
  }
  if constexpr (DEC) {
    static_assert(!DEC || CL == 1, "DEC: no clusters");
    if (tid >= 384) {
      // decoder warpgroup: 12-bit block [lo 64 B per row][nibbles 32 B per row] -> bf16 swizzled tile, then exact escapes
      const int dt = tid - 384;
      dec_loop((tid - 384) >> 5);
      return;
    }
  }
  if constexpr (WG_SMR && !DEC) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(WG_SMRI) : "memory");
  const int ct = tid - 128, wg = ct >> 7, w = ct >> 5, lane = ct & 31;
#if WG_WARM
  // warm the address translation of the split-K workspace and the output early (cold TLB after an L2 flush)
  if (SK > 1 && ct < 32) {
    const unsigned char* wsb = reinterpret_cast<const unsigned char*>(ws);
    const size_t gb = (size_t)g * SK * BN * 128 * (OUTF32 ? 4 : 2);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(wsb + gb + (size_t)ct * (SK * BN * 128 * (OUTF32 ? 4 : 2) / 32)));
  }
  if (ct == 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const unsigned char*>(out) + ((size_t)min(tt * BN, m - 1) * N + nt * 128) * (OUTF32 ? 4 : 2)));
  if (ct == 33) asm volatile("prefetch.global.L2 [%0];" :: "l"(cnt + g));
#endif
  float d[NR];
#pragma unroll
  for (int i = 0; i < NR; i++) d[i] = 0.f;
  // BM 256: each consumer warpgroup also owns rows 128 + 64*wg.. (second accumulator)
  // DUAL: alternate two accumulators across k tiles (independent wgmma chains, like cuBLAS), summed at the end
  constexpr bool DUAL = WG_DUAL && BM == 128 && !CMP && BN <= 128;
  constexpr int NR2 = (BM == 256 || DUAL) ? NR : 1;
  float d2[NR2];
#pragma unroll
  for (int i = 0; i < NR2; i++) d2[i] = 0.f;
  // ESCT (CMP): escapes are not patched into the fragments; their corrections (exact - decoded) * x[t][k] are added to
  // the epilogue tile. x values for the first PQT escapes of this warp's k range are fetched now (lane = token).
  constexpr bool ESCT = CMP && !DEC && !CDEC && WG_ESCT && CL != 2;
  constexpr int TUT = BN >= 32 ? BN / 32 : 1, PQT = ESCT ? WG_ESCTQ : 1;
  unsigned short xT[PQT][TUT];
  int te0 = 0, te1 = 0;
  auto tkey = [&](int e) -> uint32_t {
    const uint32_t k0 = __shfl_sync(0xFFFFFFFFu, e < 32 ? E0p.x : E1p.x, e & 31);
    return e < ESC_CAP ? k0 : 0xFFFFFFFFu;
  };
  auto tkg = [&](uint32_t k0) -> int {
    const int L = (k0 >> 3) & 31, ri = (k0 >> 1) & 3, kk = (k0 >> 8) & 3;
    return (int)((k0 >> 10) & 0x3FFFFF) * 64 + kk * 16 + 2 * (L & 3) + (k0 & 1) + 8 * (ri >> 1);
  };
  auto tload = [&](int e, unsigned short (&h)[TUT]) {
    const int kg = tkg(tkey(min(e, ESC_CAP - 1)));
#pragma unroll
    for (int u = 0; u < TUT; u++) {
      const int t = tt * BN + lane + 32 * u;
      h[u] = 0;
      if (e < te1 && t < m && lane + 32 * u < BN)
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(h[u]) : "l"(cp.xp + (size_t)t * Kx + kg));
    }
  };
  auto tpref = [&]() {
    te0 = __popc(__ballot_sync(0xFFFFFFFFu, (E0p.x >> 10) < (uint32_t)kb)) +
          __popc(__ballot_sync(0xFFFFFFFFu, (E1p.x >> 10) < (uint32_t)kb));
    te1 = __popc(__ballot_sync(0xFFFFFFFFu, (E0p.x >> 10) < (uint32_t)(kb + nk))) +
          __popc(__ballot_sync(0xFFFFFFFFu, (E1p.x >> 10) < (uint32_t)(kb + nk)));
#pragma unroll
    for (int q = 0; q < PQT; q++) {
      if (te0 + q >= te1) break;   // warp-uniform
      tload(te0 + q, xT[q]);
    }
  };
  if constexpr (ESCT && WG_ESCTI == 0) tpref();
  if constexpr (CMP && !DEC && !CDEC) {
    // this warp's escapes (weights outside the 12-bit window) in its k range, patched into the decoded fragments
    // fixed 64-entry list per (n tile, warp), sorted by key, padded with key 0xFFFFFFFF; two entries per lane
    const uint2* eg = cp.esc + (size_t)(nt * 8 + w) * ESC_CAP;
    const uint2 E0 = E0p, E1 = E1p;
    (void)eg;
    int ep = 0;
    uint32_t key = 0xFFFFFFFFu;
    auto ekey = [&](int e) -> uint32_t {
      const uint32_t k0 = __shfl_sync(0xFFFFFFFFu, e < 32 ? E0.x : E1.x, e & 31);
      return e < ESC_CAP ? k0 : 0xFFFFFFFFu;
    };
    uint4 aA[4], aB[4];
    auto patch = [&](int i, uint4 (&a)[4]) {
      const uint32_t kt = kb + i;
      if (i == 0) {
        ep = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)kb)) +
             __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)kb));
        key = ekey(ep);
      }
      while (!((WG_DECX & 1) && C86BN) && !ESCT && (key >> 10) == kt) {
        const uint32_t val = __shfl_sync(0xFFFFFFFFu, ep < 32 ? E0.y : E1.y, ep & 31);
        if (((key >> 3) & 31) == (uint32_t)lane) {
          const int q = ((key >> 8) & 3) * 4 + ((key >> 1) & 3), hi = key & 1;
#pragma unroll
          for (int qq = 0; qq < 16; qq++) {
            if (qq == q) {
              uint32_t& r = (qq & 3) == 0 ? a[qq >> 2].x : (qq & 3) == 1 ? a[qq >> 2].y : (qq & 3) == 2 ? a[qq >> 2].z : a[qq >> 2].w;
              r = hi ? ((r & 0xFFFFu) | (val << 16)) : ((r & 0xFFFF0000u) | val);
            }
          }
        }
        ep++;
        key = ekey(ep);
      }
    };
    if constexpr (RWA) {
      constexpr int RP = WG_RWP;
      static_assert(RP % 2 == 0, "WG_RWP even");
      uint2 L[RP][4];
      uint32_t Q[RP][4];
      const uint2* lbase = reinterpret_cast<const uint2*>(cp.wlo) + (size_t)w * 128 + lane;
      const uint32_t* qbase = reinterpret_cast<const uint32_t*>(cp.wnb) + (size_t)w * 128 + lane;
      auto ldt = [&](int i, uint2 (&l)[4], uint32_t (&q)[4]) {
        const size_t blk = (size_t)nt * KT + kb + min(i, nk - 1);
#pragma unroll
        for (int kk = 0; kk < 4; kk++) { l[kk] = __ldcs(lbase + blk * 1024 + kk * 32); q[kk] = __ldcs(qbase + blk * 1024 + kk * 32); }
      };
#pragma unroll
      for (int r = 0; r < RP; r++) ldt(r, L[r], Q[r]);
      auto stepr = [&](int i, uint2 (&l)[4], uint32_t (&q)[4], uint4 (&a)[4], uint4 (&ap)[4]) {
#pragma unroll
        for (int kk = 0; kk < 4; kk++) a[kk] = decode12(l[kk], q[kk], cp.B4);
        ldt(i + RP, l, q);
        patch(i, a);
        const int s = i % ST;
        mbar_wait(&full[s], (i / ST) & 1);
        if (i == 0) STAMP(1);
        const uint64_t db = gdesc(sm + s * STB);
#pragma unroll
        for (int q2 = 0; q2 < NR; q2++) asm volatile("" : "+f"(d[q2]) :: "memory");
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
        for (int kk = 0; kk < 4; kk++) wgmma_rs_bn<BN>(d, a[kk], db + 2 * kk);
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
        for (int q2 = 0; q2 < NR; q2++) asm volatile("" : "+f"(d[q2]) :: "memory");
        if (i > 0) {
          asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
          for (int kk = 0; kk < 4; kk++) asm volatile("" : "+r"(ap[kk].x), "+r"(ap[kk].y), "+r"(ap[kk].z), "+r"(ap[kk].w) :: "memory");
          if (lane == 0) mbar_arrive(&empty[(i - 1) % ST]);
        }
      };
      for (int i = 0; i < nk; i += RP) {
#pragma unroll
        for (int r = 0; r < RP; r++) {
          if (i + r < nk) {
            if (r & 1) stepr(i + r, L[r], Q[r], aB, aA);
            else stepr(i + r, L[r], Q[r], aA, aB);
          }
        }
      }
    } else {
    // ESCC: escapes (weights outside the 12-bit window) as fp32 corrections of the accumulators after the loop:
    // d[row][t] += (exact - decoded) * x[t][k]. x values of the first PQ escapes are loaded now (lane = token), so
    // their latency hides behind the main loop; any further escapes (rare) are loaded after the loop.
    constexpr bool ESCC = (WG_DECX & 1) && WG_ESCC;
    constexpr int TU = BN >= 32 ? BN / 32 : 1, PQ = ESCC ? (BN <= 32 ? 16 : 8) : 1;
    int e0 = 0, e1 = 0;
    unsigned short xh[PQ][TU];
    auto ekg = [&](uint32_t k0) -> int {
      const int L = (k0 >> 3) & 31, ri = (k0 >> 1) & 3, kk = (k0 >> 8) & 3;
      return (int)((k0 >> 10) & 0x3FFFFF) * 64 + kk * 16 + 2 * (L & 3) + (k0 & 1) + 8 * (ri >> 1);
    };
    auto xload = [&](int e, unsigned short (&h)[TU]) {
      const uint32_t k0 = ekey(min(e, ESC_CAP - 1));
      const int kg = ekg(k0);
#pragma unroll
      for (int u = 0; u < TU; u++) {
        const int t = tt * BN + lane + 32 * u;
        h[u] = 0;
        if (e < e1 && t < m && lane + 32 * u < BN)
          asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(h[u]) : "l"(cp.xp + (size_t)t * Kx + kg));
      }
    };
    auto eapply = [&](int e, const unsigned short (&h)[TU]) {
      const uint32_t base = cp.B4 & 0xFFu;
      const uint32_t k0 = ekey(e);
      const uint32_t ex = __shfl_sync(0xFFFFFFFFu, e < 32 ? E0.y : E1.y, e & 31) & 0xFFFFu;
      const int L = (k0 >> 3) & 31, ri = (k0 >> 1) & 3;
      const int r16 = (L >> 2) + 8 * (ri & 1);
      const uint32_t eh = (ex >> 8) & 0x7Fu, ec = min(max(eh, base), base + 7u);
      const uint32_t dec = (ex & 0x80FFu) | (ec << 8);
      const float dl = __uint_as_float(ex << 16) - __uint_as_float(dec << 16);
      const bool own = (lane >> 2) == (r16 & 7), hf = r16 >> 3;
#pragma unroll
      for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int e2 = 0; e2 < 2; e2++) {
          const int tok = 8 * j + 2 * (lane & 3) + e2;
          float v = 0.f;
#pragma unroll
          for (int u = 0; u < TU; u++) {
            const float vu = __shfl_sync(0xFFFFFFFFu, __uint_as_float((uint32_t)h[u] << 16), tok & 31);
            if ((tok >> 5) == u) v = vu;
          }
          if (own) { if (hf) d[4 * j + 2 + e2] += dl * v; else d[4 * j + e2] += dl * v; }
        }
    };
    if constexpr (ESCC) {
      e0 = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)kb)) +
           __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)kb));
      e1 = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)(kb + nk))) +
           __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)(kb + nk)));
      if (WG_ESCX & 4) e1 = e0;
      if (WG_ESCX & 8) e1 = min(e1, e0 + 1);
      if (WG_ESCX & 16) e1 = min(e1, e0 + 4);
#pragma unroll
      for (int q = 0; q < PQ; q++) if (!(WG_ESCX & 1)) xload(e0 + q, xh[q]); else for (int u = 0; u < TU; u++) xh[q][u] = 0;
    }
    constexpr int RNB = (WG_RSNB >= 4 && ST >= 5) ? 4 : (WG_RSNB >= 3 && ST >= 4 && BN >= 128) ? 3 : 2;
    auto step = [&](int i, uint4 (&a)[4], uint4 (&ap)[4]) {
      const int s = i % ST;
      if constexpr (ESCT && WG_ESCTI > 0) if (i == min(WG_ESCTI, nk - 1)) tpref();
      mbar_wait(&full[s], (i / ST) & 1);
      if (i == 0) STAMP(1);
      const unsigned char* As = sm + s * STB;
      uint32_t xe13 = 0;
      if constexpr (WG_C13 && BM != 64) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(xe13) : "r"(smem_u32(As + 12288 + (w * 32 + lane) * 4)));
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const int o = ((BM == 64 ? (w & 3) : w) * 4 + kk) * 32 + lane;
#if WG_CMPNODEC == 1
        { const uint2 l_ = *reinterpret_cast<const uint2*>(As + o * 8); a[kk] = make_uint4(l_.x, l_.y, l_.x, l_.y); }
#elif WG_CMPNODEC == 2
        a[kk] = make_uint4(0x3F803F80u + kk, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u + i);
#else
        {
          uint2 l_; uint32_t n_;
          asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(l_.x), "=r"(l_.y) : "r"(smem_u32(As + o * 8)));
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(n_) : "r"(smem_u32(As + (BM == 64 ? 4096 : 8192) + o * 4)));
          a[kk] = WG_C13 ? decode13s(l_, n_, xe13, kk, cp.B4) : decode12(l_, n_, cp.B4);
        }
#endif
      }
      const uint32_t kt = kb + i;
      if (i == 0) {
        ep = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)kb)) +
             __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)kb));
        key = ekey(ep);
      }
      while (!((WG_DECX & 1) && C86BN) && !ESCT && (key >> 10) == kt) {
        const uint32_t val = __shfl_sync(0xFFFFFFFFu, ep < 32 ? E0.y : E1.y, ep & 31);
        if (((key >> 3) & 31) == (uint32_t)lane) {
          const int q = ((key >> 8) & 3) * 4 + ((key >> 1) & 3), hi = key & 1;
#pragma unroll
          for (int qq = 0; qq < 16; qq++) {
            if (qq == q) {
              uint32_t& r = (qq & 3) == 0 ? a[qq >> 2].x : (qq & 3) == 1 ? a[qq >> 2].y : (qq & 3) == 2 ? a[qq >> 2].z : a[qq >> 2].w;
              r = hi ? ((r & 0xFFFFu) | (val << 16)) : ((r & 0xFFFF0000u) | val);
            }
          }
        }
        ep++;
        key = ekey(ep);
      }
      if constexpr (WG_MMAS) {
        // mma.sync per warp: A = this warp's decoded 16-row fragments, B = x tile (128B-swizzled) via ldmatrix
        const uint32_t xb = smem_u32(sm + s * STB + ABYTES);
        constexpr int NPB = BN / 16 * 4 <= 16 ? BN / 16 : 1;   // batch all x fragments of the stage when few
        uint32_t bf[4][NPB][4];
        if constexpr (NPB == BN / 16) {
#pragma unroll
          for (int kk = 0; kk < 4; kk++)
#pragma unroll
            for (int np = 0; np < NPB; np++) {
              const int t = (lane & 7) + ((lane >> 4) << 3) + 16 * np;
              const int c = 2 * kk + ((lane >> 3) & 1);
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                           : "=r"(bf[kk][np][0]), "=r"(bf[kk][np][1]), "=r"(bf[kk][np][2]), "=r"(bf[kk][np][3])
                           : "r"(xb + t * 128 + ((c ^ (t & 7)) << 4)));
            }
        }
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
#pragma unroll
          for (int np = 0; np < BN / 16; np++) {
            const int t = (lane & 7) + ((lane >> 4) << 3) + 16 * np;
            const int c = 2 * kk + ((lane >> 3) & 1);
            uint32_t b0, b1, b2, b3;
            if constexpr (NPB == BN / 16) { b0 = bf[kk][np][0]; b1 = bf[kk][np][1]; b2 = bf[kk][np][2]; b3 = bf[kk][np][3]; }
            else
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(xb + t * 128 + ((c ^ (t & 7)) << 4)));
            if (!WG_NOMMA) {
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                           : "+f"(d[8 * np]), "+f"(d[8 * np + 1]), "+f"(d[8 * np + 2]), "+f"(d[8 * np + 3])
                           : "r"(a[kk].x), "r"(a[kk].y), "r"(a[kk].z), "r"(a[kk].w), "r"(b0), "r"(b1));
              asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                           : "+f"(d[8 * np + 4]), "+f"(d[8 * np + 5]), "+f"(d[8 * np + 6]), "+f"(d[8 * np + 7])
                           : "r"(a[kk].x), "r"(a[kk].y), "r"(a[kk].z), "r"(a[kk].w), "r"(b2), "r"(b3));
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[s]);
        if constexpr (CL == 3) if (lane == 0) mbar_arrive_remote(mapa(smem_u32(&empty[s]), (nt & 1) ^ 1));
        return;
      }
      const uint64_t db = gdesc(sm + s * STB + ABYTES);
#pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < 4; kk++) if (!WG_NOMMA) wgmma_rs_bn<BN>(d, a[kk], db + 2 * kk);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
      constexpr int SD = BM == 64 ? 2 : 1;      // BM 64: this warpgroup's stages are i = wg, wg + 2, ...
      if (i >= (BM == 64 ? wg : 0) + SD * (RNB - 1)) {
        asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(RNB - 1) : "memory");
#pragma unroll
        for (int kk = 0; kk < 4; kk++) asm volatile("" : "+r"(ap[kk].x), "+r"(ap[kk].y), "+r"(ap[kk].z), "+r"(ap[kk].w) :: "memory");
        if (lane == 0) mbar_arrive(&empty[(i - SD * (RNB - 1)) % ST]);
        if constexpr (CL == 3) if (lane == 0) mbar_arrive_remote(mapa(smem_u32(&empty[(i - RNB + 1) % ST]), (nt & 1) ^ 1));
      }
    };
    if constexpr (RNB == 4) {
      uint4 aC[4], aD[4];
      for (int i = 0; i < nk; i += 4) {
        step(i, aA, aB);
        if (i + 1 < nk) step(i + 1, aB, aC);
        if (i + 2 < nk) step(i + 2, aC, aD);
        if (i + 3 < nk) step(i + 3, aD, aA);
      }
    } else if constexpr (RNB == 3) {
      uint4 aC[4];
      for (int i = 0; i < nk; i += 3) {
        step(i, aA, aB);
        if (i + 1 < nk) step(i + 1, aB, aC);
        if (i + 2 < nk) step(i + 2, aC, aA);
      }
    } else if constexpr (BM == 64) {
      static_assert(BM != 64 || RNB == 2, "BM 64 compressed: RSNB 2 only");
      for (int i = wg; i < nk; i += 4) {
        step(i, aA, aB);
        if (i + 2 < nk) step(i + 2, aB, aA);
      }
    } else {
      for (int i = 0; i < nk; i += 2) {
        step(i, aA, aB);
        if (i + 1 < nk) step(i + 1, aB, aA);
      }
    }
    if constexpr (ESCC) {
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
#pragma unroll
      if (!(WG_ESCX & 2)) {
#pragma unroll
      for (int q = 0; q < PQ; q++) if (e0 + q < e1) eapply(e0 + q, xh[q]);
      for (int e = e0 + PQ; e < e1; e++) { unsigned short h[TU]; xload(e, h); eapply(e, h); }
      }
    }

    }
  } else if constexpr (BM == 64) {
    for (int i = wg; i < nk; i += 2) {
      const int s = i % ST;
      mbar_wait(&full[s], (i / ST) & 1);
      if (i == 0) STAMP(1);
      if constexpr (WG_CPA) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      const uint64_t da = gdesc(sm + s * STB), db = gdesc(sm + s * STB + ABYTES);
#pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_bn<BN>(d, da + 2 * k, db + 2 * k);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
      if (i >= 2) {
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        if (lane == 0) mbar_arrive(&empty[(i - 2) % ST]);
      }
    }
  } else
  for (int i = 0; i < nk; i++) {
    const int s = DEC ? i % DR : i % ST;
    if constexpr (DEC) mbar_wait(&dfull[s], (i / DR) & 1); else if (!WG_NOWAIT) mbar_wait(&full[s], (i / ST) & 1); else if (i >= 2) mbar_wait(&full[(i - 2) % ST], ((i - 2) / ST) & 1);
    if (ct == 0 && i < 128) TRACE(384 + i);
    if constexpr (WG_CPA) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (WG_BPRE > 0 && !CMP && CL != 3 && i < WG_BPRE) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (i == 0) STAMP(1);
    unsigned char* const SB = DEC ? sm + s * DSTB : sm + s * STB;
    unsigned char* const DS = sm + CDOFF + (wg * CDS + i % CDS) * 8192;   // CDEC: this warpgroup's decoded slot
    if constexpr (CDEC) {
      const unsigned char* C = sm + s * CASTR;
      const int t = ct & 127;
      const uint32_t dsb = smem_u32(DS) + (t >> 3) * 128 + (((t & 7) ^ ((t >> 3) & 7)) << 4);
      uint2 Lq[4]; uint32_t Nq[4];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        Lq[q] = reinterpret_cast<const uint2*>(C)[wg * 512 + q * 128 + t];
        Nq[q] = reinterpret_cast<const uint32_t*>(C + 8192)[wg * 512 + q * 128 + t];
      }
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const uint4 v = (WG_DECX & 2) ? make_uint4(Lq[q].x, Lq[q].y, Nq[q], 0u) : decode12(Lq[q], Nq[q], cp.B4);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(dsb + q * 2048), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      // exact escapes, patched by the thread that wrote the chunk (inline list of the block, rare global overflow)
      const uint2* EA = reinterpret_cast<const uint2*>(C + 12288);
      const uint2 h = EA[0];
      const int n1 = min((int)h.x, 31);
      auto patch = [&](uint2 ev) {
        const int e = ev.x >> 3;
        if ((e >> 9) == wg && (e & 127) == t) {
          const int r = (ev.x >> 6) - wg * 64, k = ev.x & 63, c = k >> 3;
          *reinterpret_cast<uint16_t*>(DS + r * 128 + ((c ^ (r & 7)) << 4) + (k & 7) * 2) = (uint16_t)ev.y;
        }
      };
      if (!(WG_DECX & 1)) {
        for (int j = 0; j < n1; j++) patch(EA[1 + j]);
        for (int j = 31; j < (int)h.x; j++) patch(cp.esc[h.y + j]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);    // the compressed block is consumed: release it now
      if (!(WG_DECX & 8)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
      mbar_wait(&fullB[i % WG_CSB], (i / WG_CSB) & 1);
    }
    const uint64_t da = gdesc(CDEC ? DS : SB + wg * 8192), db = gdesc(CDEC ? sm + CBB + (i % WG_CSB) * BN * 128 : DEC ? sm + DRB + (i % ST) * CSTB + CBOFF : SB + ABYTES);
#pragma unroll
    for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
#pragma unroll
    for (int q = 0; q < NR2; q++) asm volatile("" : "+f"(d2[q]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    if (DUAL && (i & 1)) {
#pragma unroll
      for (int k = 0; k < 4; k++) if (!WG_NOMMA) wgmma_bn<BN>(d2, da + 2 * k, db + 2 * k);
    } else {
#pragma unroll
      for (int k = 0; k < 4; k++) if (!WG_NOMMA) wgmma_bn<BN>(d, da + 2 * k, db + 2 * k);
    }
    if constexpr (RT2) {
      const uint64_t dl = gdesc(SB + BM * 128 + wg * 8192);
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_bn<BN>(d, dl + 2 * k, db + 2 * k);
    }
    if constexpr (BM == 256) {
      const uint64_t da2 = gdesc(sm + s * STB + 16384 + wg * 8192);
#pragma unroll
      for (int q = 0; q < NR2; q++) asm volatile("" : "+f"(d2[q]) :: "memory");
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_bn<BN>(d2, da2 + 2 * k, db + 2 * k);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
    for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
#pragma unroll
    for (int q = 0; q < NR2; q++) asm volatile("" : "+f"(d2[q]) :: "memory");
    // keep DW wgmma groups in flight (small per-stage groups are latency-bound); release the stage DW back
    constexpr int DW = DEC ? WG_DECDW : CDEC ? CDW : (BN <= 32 ? WG_DW32 : (ST >= 6 ? WG_DW6 : 1));
    static_assert(DEC ? DW <= DR - 1 : CDEC ? DW <= WG_CSB - 2 : DW <= ST - 2, "DW");
    if (i >= DW) {
      asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(DW) : "memory");
      if (ARR1) {
        // one signalling thread per consumer warpgroup and destination CTA (wgmma completion is warpgroup-wide)
        const int wq = (ct >> 5) & 3;
        if (lane == 0 && wq == 0) mbar_arrive(&empty[(i - DW) % ST]);
        if constexpr (CL == 3) if (lane == 0 && wq == 1) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (nt & 1) ^ 1));
        if constexpr (CL == 6) if (lane == 0 && wq == 1) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (blockIdx.x & 1) ^ 1));
      } else
      if (lane == 0) {
        if constexpr (DEC) mbar_arrive(&dempty[(i - DW) % DR]);
        if constexpr (CDEC) mbar_arrive(&emptyB[(i - DW) % WG_CSB]); else
        mbar_arrive(&empty[(i - DW) % ST]);
        if (!DEC && ct == 0 && i - DW < 128) TRACE(128 + i - DW);
        if constexpr (CL == 3) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (nt & 1) ^ 1));
        if constexpr (CL == 6) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (blockIdx.x & 1) ^ 1));
      }
    }
  }
  if (WG_NOWAIT) for (int i = max(nk - 2, 0); i < nk; i++) mbar_wait(&full[i % ST], (i / ST) & 1);
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
#pragma unroll
  for (int q = 0; q < NR2; q++) asm volatile("" : "+f"(d2[q]) :: "memory");
  if constexpr (DUAL) {
#pragma unroll
    for (int q = 0; q < NR; q++) d[q] += d2[q];
  }
  STAMP(2);
  if constexpr (CL == 3 || CL == 6) cluster_arrive();          // no more remote traffic from me (wait before exit)
  asm volatile("bar.sync 1, 256;" ::: "memory");   // all consumers done with the pipeline smem

  // epilogue tile in smem: T[token][row], row stride RS elements
  constexpr bool RATM = WG_RATM && WG_BULKA && CL == 1 && !CMP && BM == 128;
  constexpr int RS = RATM ? BM : BM + (OUTF32 ? 4 : 8);
  constexpr int TOFF = (CL == 2 || BM == 64) ? NJ * 256 * 16 : 0;
  constexpr int NJS = BM == 64 ? NJ / 2 : NJ;     // j groups per thread after the BM 64 exchange
  const int wr = BM == 64 ? (w & 3) : (w & 7);    // 16-row slab of this warp
  const int r0 = wr * 16 + (lane >> 2), c0 = (lane & 3) * 2;
  auto jmap = [&](int jl) { return BM == 64 ? jl + wg * NJS : jl; };
  auto put = [&](int j, float4 v, int ro = 0) {
    const int c = j * 8 + c0;
    if constexpr (OUTF32) {
      float* T = reinterpret_cast<float*>(sm + TOFF);
      T[c * RS + r0 + ro] = v.x; T[(c + 1) * RS + r0 + ro] = v.y; T[c * RS + r0 + ro + 8] = v.z; T[(c + 1) * RS + r0 + ro + 8] = v.w;
    } else {
      // stmatrix .trans: 8x8 blocks (features x tokens) land as token rows of 8 features
      __nv_bfloat16* T = reinterpret_cast<__nv_bfloat16*>(sm + TOFF);
      const uint32_t addr = smem_u32(T + (j * 8 + (lane & 7)) * RS + wr * 16 + ro + ((lane >> 3) & 1) * 8);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(addr), "r"(pack_bf2(v.x, v.y)), "r"(pack_bf2(v.z, v.w)) : "memory");
    }
  };
  // split-K partials: fp32 for the fp32 (router) output, bf16 (4 per thread per j) for bf16 outputs
  using PT = typename std::conditional<OUTF32, float4, uint2>::type;
  auto pk = [](float4 v) -> PT {
    if constexpr (OUTF32) return v;
    else return make_uint2(pack_bf2(v.x, v.y), pack_bf2(v.z, v.w));
  };
  constexpr int PSZ = sizeof(PT);
  PT* wsp = reinterpret_cast<PT*>(ws);
  const int SKg = CL == 2 ? SK / 2 : SK, pg = CL == 2 ? p / 2 : p;
  int jb = 0, je = NJS;
  if constexpr (BM == 64) {
    // WG0 keeps j in [0, NJ/2), WG1 keeps [NJ/2, NJ); the other half goes through smem. Sum = WG0 part + WG1 part.
    float4* X = reinterpret_cast<float4*>(sm);
    const int lt = ct & 127;
#pragma unroll
    for (int u = 0; u < NJS; u++) {
      const int j = wg == 0 ? NJS + u : u;
      X[(u * 2 + (wg ^ 1)) * 128 + lt] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    PT* slot = wsp + (size_t)(g * SK + p) * NJS * 256 + ct;
#pragma unroll
    for (int u = 0; u < NJS; u++) {
      const int j = wg == 0 ? u : NJS + u;
      const float4 o = X[(u * 2 + wg) * 128 + lt];
      float4 a = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
      if (wg == 0) f4add(a, o); else { float4 t = o; f4add(t, a); a = t; }
      if (SK == 1 || la == 2) put(j, a); else st_cg(slot + u * 256, pk(a));
    }
    if (la == 2) je = NJ;   // RA: every token group of the tile is in T now
  } else if constexpr (CL == 2) {
    // cluster pair = the two K-halves of one split: reduce through DSMEM, rank r owns j in [r*NJ/2, (r+1)*NJ/2)
    // each rank pushes the half of the tile its peer owns straight into the peer's smem (remote stores),
    // then adds the received half to its own registers: p0 + p1 in a fixed order.
    constexpr int H = NJ / 2;
    PT* S = reinterpret_cast<PT*>(sm);                         // my partial of the peer's half
    PT* R = reinterpret_cast<PT*>(sm + H * 256 * PSZ);         // the peer's partial of my half
    const int rank = p & 1;
    PT* slot = wsp + ((size_t)(g * SKg + pg) * NJ) * 256 + ct;
    jb = rank * H; je = jb + H;
    if (ct == 0) mbar_expect(&rbar, H * 256 * PSZ);
    cluster_sync();   // the peer is out of its main loop (its smem is free) and expects my bytes
    STAMP(3);
    if (rank == 0) {
#pragma unroll
      for (int u = 0; u < H; u++) S[u * 256 + ct] = pk(make_float4(d[4 * (H + u)], d[4 * (H + u) + 1], d[4 * (H + u) + 2], d[4 * (H + u) + 3]));
    } else {
#pragma unroll
      for (int u = 0; u < H; u++) S[u * 256 + ct] = pk(make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]));
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (ct == 0)
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(mapa(smem_u32(R), rank ^ 1)), "r"(smem_u32(S)), "r"(H * 256 * PSZ), "r"(mapa(smem_u32(&rbar), rank ^ 1))
                   : "memory");
    mbar_wait(&rbar, 0);
    cluster_arrive();  // my peer's copy into me is done; (wait before exit: my copy into the peer is done)
    STAMP(4);
    if (rank == 0) {
#pragma unroll
      for (int u = 0; u < H; u++) {
        float4 a = make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]);
        f4add(a, upk(R[u * 256 + ct]));
        if (SKg == 1 || la == 2) put(u, a); else st_cg(slot + u * 256, pk(a));
      }
    } else {
#pragma unroll
      for (int u = 0; u < H; u++) {
        float4 a = upk(R[u * 256 + ct]);
        f4add(a, make_float4(d[4 * (H + u)], d[4 * (H + u) + 1], d[4 * (H + u) + 2], d[4 * (H + u) + 3]));
        if (SKg == 1 || la == 2) put(H + u, a); else st_cg(slot + (H + u) * 256, pk(a));
      }
    }
  } else if (SK == 1 || la == 2) {
#pragma unroll
    for (int j = 0; j < NJ; j++) put(j, make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]));
    if constexpr (BM == 256) {
#pragma unroll
      for (int j = 0; j < NJ; j++) put(j, make_float4(d2[4 * j], d2[4 * j + 1], d2[4 * j + 2], d2[4 * j + 3]), 128);
    }
  } else if constexpr (BM != 256) {
    PT* slot = wsp + (size_t)(g * SK + p) * NJS * 256;
#pragma unroll
    for (int j = 0; j < NJ; j++) st_cg(slot + j * 256 + ct, pk(make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3])));
  }
  if (SKg > 1 && la != 2) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
    STAMP(3);
    __shared__ int la_last;
    if (ct == 0) {
      int old, v;
      asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
      if (la) {
        // last arriver of the group reduces the whole tile; the others are done
        la_last = (old % SK) == SK - 1;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
      } else {
        const int target = (old / SK + 1) * SK;
        do {
          asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
        } while (v - target < 0);
      }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    STAMP(4);
    if (la) {
      if (!la_last) {
        if constexpr (CL >= 2) cluster_wait();
        return;
      }
      jb = 0; je = NJS;
    } else {
      jb = (p * NJS) / SK; je = ((p + 1) * NJS) / SK;
    }
    const PT* src = wsp + (size_t)g * SKg * NJS * 256 + ct;
    const int tot = (je - jb) * SKg;   // items (j-major, split-minor): fixed summation order
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    constexpr int FB = WG_FB;
#pragma unroll 1
    for (int b0 = 0; b0 < tot; b0 += FB) {
      PT v[FB];
#pragma unroll
      for (int u = 0; u < FB; u++) {
        const int idx = min(b0 + u, tot - 1);
        const int j = jb + idx / SKg, q = idx - (idx / SKg) * SKg;
        v[u] = __ldcg(src + (q * NJS + j) * 256);
      }
#pragma unroll
      for (int u = 0; u < FB; u++) {
        const int idx = b0 + u;
        if (idx < tot) {
          f4add(s, upk(v[u]));
          if (idx % SKg == SKg - 1) { put(jmap(jb + idx / SKg), s); s = make_float4(0.f, 0.f, 0.f, 0.f); }
        }
      }
      if (b0 == 0) STAMP(6);
    }
  }
  const bool ra = la == 2 && SKg > 1;
  if ((ra && !WG_RARED) || (WG_BULKST && BM != 64)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if constexpr (ESCT) {
    // add the escape corrections of this warp's rows (its own 16-row slab: no other warp touches them)
    __nv_bfloat16* T = reinterpret_cast<__nv_bfloat16*>(sm + TOFF);
    const uint32_t base = cp.B4 & 0xFFu;
    auto tapply = [&](int e, const unsigned short (&h)[TUT], bool v) {
      const int ec_ = min(e, ESC_CAP - 1);
      const uint32_t k0 = tkey(ec_);
      const uint32_t ex = __shfl_sync(0xFFFFFFFFu, ec_ < 32 ? E0p.y : E1p.y, ec_ & 31) & 0xFFFFu;
      const int L = (k0 >> 3) & 31, ri = (k0 >> 1) & 3;
      const int R = wr * 16 + (L >> 2) + 8 * (ri & 1);
      const uint32_t eh = (ex >> 8) & 0x7Fu, ecl = min(max(eh, base), base + (WG_C13 ? 15u : 7u));
      const uint32_t dec = (ex & 0x80FFu) | (ecl << 8);
      const float dl = v ? __uint_as_float(ex << 16) - __uint_as_float(dec << 16) : 0.f;
#pragma unroll
      for (int u = 0; u < TUT; u++) {
        const int t = lane + 32 * u;
        if (v && t < BN) {
          __nv_bfloat16* q = T + (size_t)t * RS + R;
          *q = __float2bfloat16(__bfloat162float(*q) + dl * __uint_as_float((uint32_t)h[u] << 16));
        }
      }
    };
#pragma unroll
    for (int q = 0; q < PQT; q++) {
      if (te0 + q >= te1) break;   // warp-uniform: only this warp's actual escapes
      tapply(te0 + q, xT[q], BM != 64 || wg == 0);
    }
    if (BM != 64 || wg == 0) for (int e = te0 + PQT; e < te1; e++) { unsigned short h[TUT]; tload(e, h); tapply(e, h, true); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  STAMP(7);
  if (ra) {
    // split-K by reduction into the zeroed output: one bulk add per token row of BM features
    mbar_wait(&zbar, 0);
    if constexpr (!WG_RARED) asm volatile("fence.proxy.async.global;" ::: "memory");
    if constexpr (RATM) {
      // the whole partial tile [BN tokens][BM features] in one tensor reduce-add (rows past m are clipped)
      if (ct == 0) {
        if constexpr (OUTF32)
          asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"((uint64_t)&tmA), "r"(nt * BM), "r"(tt * BN), "r"(smem_u32(sm + TOFF)) : "memory");
        else
          asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"((uint64_t)&tmA), "r"(nt * BM), "r"(tt * BN), "r"(smem_u32(sm + TOFF)) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
      }
      return;
    }
    const int tb0 = tt * BN;
    if constexpr (WG_RARED) {
      // thread-issued vector reductions (16 B each) instead of TMA bulk ops: the per-SM bulk write path is slow
      constexpr int ESZ = OUTF32 ? 4 : 2, CPR = BM * ESZ / 16;
      const int c0r = jb * 8, nrow = min(je * 8, m - tb0) - c0r;
      for (int e = ct; e < nrow * CPR; e += 256) {
        const int c = c0r + e / CPR, q = e % CPR;
        const uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * ESZ + q * 16);
        unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16;
        if constexpr (OUTF32)
          asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};" :: "l"(o), "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
                       "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w)) : "memory");
        else
          asm volatile("red.global.v4.bf16x2.add.noftz [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      if constexpr (CL >= 2) cluster_wait();
      return;
    }
    for (int c = jb * 8 + ct; c < je * 8; c += 256) {
      if (tb0 + c >= m) continue;
      unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * (OUTF32 ? 4 : 2);
      const uint32_t s_ = smem_u32(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2));
      if (WG_RAX == 2) continue;
      if (WG_RAX == 1)
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * (OUTF32 ? 4 : 2)) : "memory");
      else if constexpr (OUTF32)
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * 4) : "memory");
      else
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * 2) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
    if constexpr (CL >= 2) cluster_wait();
    return;
  }
#if WG_BULKST
  if constexpr (BM != 64) {
    // one bulk store per token row of BM features
    const int tb0 = tt * BN;
    if constexpr (WG_RARED && !CMP) {
      // thread-issued vector reductions (16 B each) instead of TMA bulk ops: the per-SM bulk write path is slow
      constexpr int ESZ = OUTF32 ? 4 : 2, CPR = BM * ESZ / 16;
      const int c0r = jb * 8, nrow = min(je * 8, m - tb0) - c0r;
      for (int e = ct; e < nrow * CPR; e += 256) {
        const int c = c0r + e / CPR, q = e % CPR;
        const uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * ESZ + q * 16);
        unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16;
        if constexpr (OUTF32)
          asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};" :: "l"(o), "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
                       "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w)) : "memory");
        else
          asm volatile("red.global.v4.bf16x2.add.noftz [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      if constexpr (CL >= 2) cluster_wait();
      return;
    }
    for (int c = jb * 8 + ct; c < je * 8; c += 256) {
      if (tb0 + c >= m) continue;
      unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * (OUTF32 ? 4 : 2);
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                   :: "l"(o), "r"(smem_u32(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2))), "n"(BM * (OUTF32 ? 4 : 2)) : "memory");
    }
    asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
    STAMP(5);
    if constexpr (CL >= 2) cluster_wait();
    return;
  }
#endif
  // coalesced copy of the tokens of j groups [jb, je) (both halves for BM 64): BM rows per token
  constexpr int CPT = BM * (OUTF32 ? 4 : 2) / 16;  // 16-byte chunks per token
  constexpr int JW = BM == 64 ? 2 : 1;
  const int tbase = tt * BN;
  for (int e = ct; e < (je - jb) * JW * 8 * CPT; e += 256) {
    const int q = e % CPT, tk = (e / CPT) % 8, r = e / (CPT * 8);
    const int c = (jb + r / JW + (r % JW) * NJS) * 8 + tk;
    if (tbase + c >= m) continue;
    uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2) + q * 16);
    unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tbase + c) * N + nt * BM) * (OUTF32 ? 4 : 2) + q * 16;
    *reinterpret_cast<uint4*>(o) = v;
  }
  STAMP(5);
  if constexpr (CL >= 2) cluster_wait();
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
  static EncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p,
                "no cuTensorMapEncodeTiled");
    fn = (EncodeFn)p;
  }
  return fn;
}
static CUtensorMap make_omap(const void* ptr, int rows, int cols, int box_cols, int box_rows, bool f32) {
  CUtensorMap tm;
  const int es = f32 ? 4 : 2;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * es};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t ess[2] = {1, 1};
  CUresult r = get_encode()(&tm, f32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims,
                            strides, box, ess, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "out tensor map encode failed ", (int)r);
  return tm;
}
static CUtensorMap make_map(const void* ptr, int rows, int cols, int box_rows) {
  CUtensorMap tm;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, WG_PROMO,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return tm;
}

template <int BN, int ST, bool OUTF32, int CL, bool CMP = false, int BM = 128>
void launch_wg(const torch::Tensor& A, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt,
               int N, int SK, CP cp = CP{}, int KAc = 0, int LA_ARG = 0) {
  if (!CMP && WG_BULKA) cp.wlo = reinterpret_cast<const uint8_t*>(A.data_ptr());
  if (!CMP) cp.ap = reinterpret_cast<const __nv_bfloat16*>(A.data_ptr());
  cp.xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const int m = x.size(0), Kx = x.size(1), KA = CMP ? KAc : A.size(1);
  const int NTN = N / BM, TT = (m + BN - 1) / BN, G = NTN * TT * SK;
  TORCH_CHECK(N % BM == 0 && KA % 64 == 0 && Kx % 64 == 0 && KA % Kx == 0, "bad shape");
  TORCH_CHECK(SK == 1 || (G <= 132 && (size_t)G * BN * 128 * 4 <= (size_t)ws.numel() * 4 && NTN * TT <= cnt.numel()), "bad split");
  CUtensorMap tb = make_map(x.data_ptr(), m, Kx, ((CL == 3 && !WG_NOMC) || (WG_BSPLIT > 1 && CL != 3)) ? BN / (CL == 3 ? 2 : WG_BSPLIT) : BN);
  CUtensorMap ta = CMP ? tb : (WG_RATM && WG_BULKA && CL == 1 && BM == 128 && LA_ARG == 2 && SK > 1)
      ? make_omap(out.data_ptr(), m, N, BM, BN, OUTF32) : make_map(A.data_ptr(), A.size(0), KA, CL == 6 ? BM / 2 : BM - WG_ACUT);
  TORCH_CHECK(CL != 6 || TT % 2 == 0, "weight multicast needs an even number of token blocks");
  TORCH_CHECK(CL != 3 || NTN % 2 == 0, "multicast needs an even number of n tiles");
  constexpr bool RT2H = WG_RT2 && OUTF32 && !CMP && WG_BULKA && BM == 128 && BN <= 128 && (CL == 1 || CL == 2);
  constexpr int STB = (CMP ? (WG_RWA ? BN : ((WG_DEC || WG_CDEC || (WG_C13 && BM != 64)) ? 104 + BN : (BM == 64 ? 48 : 96) + BN)) : (RT2H ? 2 : 1) * BM + BN) * 128;
  constexpr int EPI = BN * (BM + (OUTF32 ? 4 : 8)) * (OUTF32 ? 4 : 2);
  constexpr int EPI2 = EPI + ((CL == 2 || BM == 64) ? BN / 8 * 256 * 16 : 0);
  constexpr int RINGS = (CMP && WG_DEC) ? (BN <= 32 ? WG_DR32 : WG_DR128) * BM * 128 + ST * STB : (CMP && WG_CDEC) ? (ST * 12544 + 1023) / 1024 * 1024 + WG_CSB * BN * 128 + 2 * (WG_CDW + 1) * 8192 : ST * STB;
  constexpr int SMEM = (RINGS > EPI2 ? RINGS : EPI2) + 1024;
  static_assert(SMEM <= 227 * 1024, "smem");
  TORCH_CHECK(CL != 2 || SK % 2 == 0, "SK % CL");
  auto kern = wg_kernel<BN, ST, OUTF32, CL, CMP, BM>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(G);
  lc.blockDim = dim3((CMP && WG_DEC) ? 512 : 384);
  lc.dynamicSmemBytes = SMEM;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[2];
  int na = 0;
  if (CL > 1) {
    la[na].id = cudaLaunchAttributeClusterDimension;
    la[na].val.clusterDim.x = 2; la[na].val.clusterDim.y = 1; la[na].val.clusterDim.z = 1;
    na++;
  }
  if (SK > (CL == 2 ? 2 : 1) && WG_COOP && LA_ARG != 1) { la[na].id = cudaLaunchAttributeCooperative; la[na].val.cooperative = 1; na++; }
  lc.attrs = la;
  lc.numAttrs = na;
  cudaError_t err = cudaLaunchKernelEx(&lc, kern, ta, tb, out.data_ptr(), reinterpret_cast<float4*>(ws.data_ptr<float>()),
                                       cnt.data_ptr<int>(), m, N, KA, Kx, NTN, SK,
                                       reinterpret_cast<long long*>(ws.data_ptr<float>() + ws.numel() - 4096), cp, LA_ARG);
  TORCH_CHECK(err == cudaSuccess, "wg launch failed: ", cudaGetErrorString(err));
}

void wg_gemm(torch::Tensor A, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK,
             int64_t BN, int64_t CLa) {
  const bool f32 = out.scalar_type() == torch::kFloat32;
  const int CL = CLa & 15, la = CLa >> 4;
  if (CL == 3) {
    if (BN == 128 && !f32) return launch_wg<128, 6, false, 3>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  }
  if (CL == 6) {
    if (BN == 128 && !f32) return launch_wg<128, WG_ST6C, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 64 && !f32) return launch_wg<64, 8, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 64 && f32) return launch_wg<64, 8, true, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 32 && f32) return launch_wg<32, 10, true, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 16 && !f32) return launch_wg<16, 12, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 32 && !f32) return launch_wg<32, 10, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  }
  if (CL == 5) {   // BM = 256 (split-K only by reduce-add)
    TORCH_CHECK(SK == 1 || la == 2, "BM 256 needs SK 1 or reduce-add");
    if (BN == 128 && !f32) return launch_wg<128, 4, false, 1, false, 256>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 64 && !f32) return launch_wg<64, 5, false, 1, false, 256>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  }
  if (CL == 4) {   // BM = 64
    if (BN == 32 && !f32) return launch_wg<32, 12, false, 1, false, 64>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 128 && !f32) return launch_wg<128, 7, false, 1, false, 64>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 256 && !f32) return launch_wg<256, 4, false, 1, false, 64>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  }
  if (CL == 2) {
    if (BN == 256 && !f32) return launch_wg<256, 4, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 128 && !f32) return launch_wg<128, 6, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 128 && f32) return launch_wg<128, WG_RT2 ? 4 : 6, true, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 32 && !f32) return launch_wg<32, 10, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
    if (BN == 64 && !f32) return launch_wg<64, 8, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  }
  if (BN == 256 && !f32) return launch_wg<256, 4, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 128 && !f32) return launch_wg<128, WG_ST1C, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 64 && !f32) return launch_wg<64, 8, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 32 && !f32) return launch_wg<32, 10, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 32 && f32) return launch_wg<32, WG_RT2 ? 6 : 10, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 256 && f32) return launch_wg<256, 4, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 128 && f32) return launch_wg<128, WG_RT2 ? 4 : 6, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  if (BN == 64 && f32) return launch_wg<64, WG_RT2 ? 5 : 8, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
  TORCH_CHECK(false, "no wg instance");
}

void wgc_gemm(torch::Tensor wlo, torch::Tensor wnb, torch::Tensor esc, torch::Tensor eoff, int64_t B4, int64_t KA,
              torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK, int64_t BN, int64_t CLa) {
  const int CL = CLa & 15, la = (CLa >> 4) & 3;
  CP cp{wlo.data_ptr<uint8_t>(), wnb.data_ptr<uint8_t>(), reinterpret_cast<const uint2*>(esc.data_ptr<int>()), eoff.data_ptr<int>(),
        (uint32_t)B4};
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "wgc: bf16 out only");
#if WG_CDEC
  if (CL == 2 && BN == 32) return launch_wg<32, WG_CST32, false, 2, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
  if (CL == 1 && BN == 32) return launch_wg<32, WG_CST32, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
  if (CL == 1 && BN == 128) return launch_wg<128, WG_CST128, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
  TORCH_CHECK(false, "no CDEC instance");
#else
#if !WG_DEC
#if WG_ESCT
  if (CL == 4 && BN == 32) return launch_wg<32, 16, false, 1, true, 64>(x, x, out, ws, cnt, N, SK, cp, KA, la);
#endif
  if (CL == 3 && BN == 128) return launch_wg<128, 7, false, 3, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
  if (CL == 2) {
    if (BN == 256) return launch_wg<256, 4, false, 2, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
    if (BN == 128) return launch_wg<128, 7, false, 2, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
    if (BN == 32) return launch_wg<32, 12, false, 2, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
  }
#endif
#if WG_DEC
  TORCH_CHECK(CL == 1, "DEC: CL 1 only");
  if (BN == 128) return launch_wg<128, WG_CR128, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
  if (BN == 32) return launch_wg<32, WG_CR32, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
#else
  if (BN == 256) return launch_wg<256, 4, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
  if (BN == 128) return launch_wg<128, 6, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
  if (BN == 32 && (CLa & 64)) return launch_wg<32, 5, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
  if (BN == 32) return launch_wg<32, WG_CSTN, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
#endif
#endif
  TORCH_CHECK(false, "no wgc instance");
}
""".replace("WGMMA_FNS", _wgc_wgmma_fn(16) + "".join(_wgc_wgmma_fn(n) + _wgc_wgmma_rs_fn(n) for n in (32, 64, 128, 256)))
WGC_SRC = '#undef WG_ACUT\n#undef WG_ARR1\n#undef WG_BPRE\n#undef WG_BSPLIT\n#undef WG_BULKA\n#undef WG_BULKST\n#undef WG_CDEC\n#undef WG_CDW\n#undef WG_CMPNODEC\n#undef WG_COOP\n#undef WG_CPA\n#undef WG_CR128\n#undef WG_CR32\n#undef WG_CSB\n#undef WG_CST128\n#undef WG_CST32\n#undef WG_CSTN\n#undef WG_DEC\n#undef WG_DECDW\n#undef WG_DECX\n#undef WG_DR128\n#undef WG_DR32\n#undef WG_DUAL\n#undef WG_DW32\n#undef WG_DW6\n#undef WG_ESCC\n#undef WG_ESCT\n#undef WG_ESCTI\n#undef WG_ESCTQ\n#undef WG_ESCX\n#undef WG_FB\n#undef WG_HOG\n#undef WG_MMAS\n#undef WG_NDEC\n#undef WG_NOB\n#undef WG_NOLOAD\n#undef WG_NOMC\n#undef WG_NOMMA\n#undef WG_NOWAIT\n#undef WG_PF0\n#undef WG_POL\n#undef WG_PROMO\n#undef WG_RARED\n#undef WG_RATM\n#undef WG_RAX\n#undef WG_ROT\n#undef WG_RSNB\n#undef WG_RT2\n#undef WG_RWA\n#undef WG_RWP\n#undef WG_RWPD\n#undef WG_SLOW0\n#undef WG_SMR\n#undef WG_SMRD\n#undef WG_SMRI\n#undef WG_ST1C\n#undef WG_ST6C\n#undef WG_TRACE\n#undef WG_TWHINT\n#undef WG_WARM\n#define WG_BULKA 1\n#define WG_SMR 1\n#define WG_RARED 1\n#define WG_CSTN 6\n#undef WG_C13\n#define WG_C13 2\n#define WG_RSNB 3\n#define WG_DECX 1\n#define C86BN (BN >= 128 || ST != 6)\n' + WGC_SRC


def _wgc13s_pack(w: torch.Tensor, base: int):
    """13-bit sign-plane variant: [lo 8 KB][4-bit codes 4 KB][sign words 1 KB] per (128-row, 64-k) block."""
    N, K = w.shape
    NT, KT = N // 128, K // 64
    v = w.reshape(N // 16, 2, 8, K // 16, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6).reshape(N // 16, K // 16, 256)
    t = v.reshape(NT, 8, KT, 4, 256).permute(0, 2, 1, 3, 4).contiguous()      # [nt][kt][w][kk][lane*8+i]
    b = t.view(torch.int16).int() & 0xFFFF
    sgn, eh = b >> 15, (b >> 8) & 0x7F
    c = eh - base
    escm = (c < 0) | (c > 15)
    cc = c.clamp(0, 15).reshape(NT, KT, 8, 4, 32, 8)
    lo = (b & 0xFF).to(torch.uint8).reshape(NT, KT, 8192)
    nb = (cc[..., :4] | (cc[..., 4:] << 4)).to(torch.uint8).reshape(NT, KT, 4096)
    sg = sgn.reshape(NT, KT, 8, 4, 32, 2, 4).long()                            # [..][kk][lane][h][i]
    kk = torch.arange(4, device=w.device).view(4, 1, 1, 1)
    h = torch.arange(2, device=w.device).view(1, 1, 2, 1)
    i = torch.arange(4, device=w.device).view(1, 1, 1, 4)
    pos = 8 * i + 7 - (2 * kk + h)                                             # [4][1][2][4]
    sw = (sg << pos).sum(dim=(3, 5, 6))                                        # [nt][kt][w][lane]
    sw = torch.where(sw >= 2 ** 31, sw - 2 ** 32, sw).int().contiguous().view(torch.uint8).reshape(NT, KT, 1024)
    blk = torch.cat([lo, nb, sw], dim=2).reshape(-1).contiguous()
    ei = escm.reshape(NT, KT, 8, 4, 256).nonzero()
    grp = ei[:, 0] * 8 + ei[:, 2]
    key = (ei[:, 1] << 10) | (ei[:, 3] << 8) | ((ei[:, 4] // 8) << 3) | (ei[:, 4] % 8)
    val = b[ei[:, 0], ei[:, 1], ei[:, 2], ei[:, 3], ei[:, 4]]
    order = torch.argsort(grp * (1 << 20) + key)
    grp, key, val = grp[order], key[order], val[order]
    gcnt = torch.bincount(grp, minlength=NT * 8)
    assert int(gcnt.max()) <= 64, "too many escapes for one warp"
    gbase = torch.zeros(NT * 8, dtype=torch.int64, device=w.device)
    gbase[1:] = gcnt.cumsum(0)[:-1]
    slot = torch.arange(len(grp), device=w.device) - gbase[grp]
    esc = torch.zeros(NT * 8, 64, 2, dtype=torch.int64, device=w.device)
    esc[..., 0] = 0xFFFFFFFF
    esc[grp, slot, 0] = key.long()
    esc[grp, slot, 1] = val.long()
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).int().reshape(-1, 2).contiguous()
    eoff = torch.zeros(1, dtype=torch.int32, device=w.device)
    return blk, blk, esc, eoff


def _wgc_corr(w: torch.Tensor, base: int):
    """[NT + 1 offsets][(row, k, delta) per escape] int32, escapes sorted by row; delta = exact - coded (fp32) for
    weights whose exponent is outside the 16-value window of the 13-bit format (decoded clamped to it)."""
    N = w.shape[0]
    b = w.contiguous().view(torch.int16).int() & 0xFFFF
    eh = (b >> 8) & 0x7F
    rows, ks = ((eh < base) | (eh > base + 15)).nonzero(as_tuple=True)
    bb = b[rows, ks]
    coded = (bb & 0x80FF) | (((bb >> 8) & 0x7F).clamp(base, base + 15) << 8)
    tof = lambda q: torch.where(q >= 2 ** 15, q - 2 ** 16, q).to(torch.int16).view(torch.bfloat16).float()
    dl = (tof(bb) - tof(coded)).view(torch.int32)
    cnt = torch.bincount(rows // 128, minlength=N // 128)
    assert len(rows) == 0 or int(cnt.max()) <= 3, "more than 3 escapes in one 128-row tile"
    off = torch.zeros(N // 128 + 1, dtype=torch.int64, device=w.device)
    off[1:] = cnt.cumsum(0)
    lst = torch.stack([rows.int(), ks.int(), dl], 1).reshape(-1)
    return torch.cat([off.int(), lst]).contiguous()


def _wgc_pack(w: torch.Tensor, base: int):
    """[N, K] bf16 -> per (128-row, 64-k) block: 8 KB low bytes + 4 KB nibbles in wgmma RS fragment order
    [warp][k16][lane][8], plus per-(n tile, warp) escape lists sorted by k tile, with offsets per k tile."""
    N, K = w.shape
    NT, KT = N // 128, K // 64
    v = w.reshape(N // 16, 2, 8, K // 16, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6).reshape(N // 16, K // 16, 256)
    t = v.reshape(NT, 8, KT, 4, 256).permute(0, 2, 1, 3, 4).contiguous()      # [nt][kt][w][kk][lane*8+i]
    b = t.view(torch.int16).int() & 0xFFFF
    sgn, eh = b >> 15, (b >> 8) & 0x7F
    idx = eh - base
    escm = (idx < 0) | (idx > 7)
    nib = ((sgn << 3) | idx.clamp(0, 7)).reshape(NT, KT, 8, 4, 32, 8)
    lo = (b & 0xFF).to(torch.uint8).reshape(-1).contiguous()
    nb = (nib[..., :4] | (nib[..., 4:] << 4)).to(torch.uint8).reshape(-1).contiguous()
    ei = escm.reshape(NT, KT, 8, 4, 256).nonzero()                               # [E, 5]: nt, kt, w, kk, e
    grp = ei[:, 0] * 8 + ei[:, 2]
    key = (ei[:, 1] << 10) | (ei[:, 3] << 8) | ((ei[:, 4] // 8) << 3) | (ei[:, 4] % 8)
    val = b[ei[:, 0], ei[:, 1], ei[:, 2], ei[:, 3], ei[:, 4]]
    order = torch.argsort(grp * (1 << 20) + key)
    grp, key, val, ktv = grp[order], key[order], val[order], ei[order, 1]
    cnt = torch.zeros(NT * 8, KT, dtype=torch.int64, device=w.device)
    cnt.index_put_((grp, ktv), torch.ones_like(grp), accumulate=True)
    assert int(cnt.sum(1).max()) <= 64, "too many escapes for one warp"
    gcnt = cnt.sum(1)
    gbase = torch.zeros(NT * 8, dtype=torch.int64, device=w.device)
    gbase[1:] = gcnt.cumsum(0)[:-1]
    slot = torch.arange(len(grp), device=w.device) - gbase[grp]
    esc = torch.zeros(NT * 8, 64, 2, dtype=torch.int64, device=w.device)
    esc[..., 0] = 0xFFFFFFFF
    esc[grp, slot, 0] = key.long()
    esc[grp, slot, 1] = val.long()
    esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).int().reshape(-1, 2).contiguous()
    eoff = torch.zeros(1, dtype=torch.int32, device=w.device)
    return lo, nb, esc, eoff


# ---- one extension for all kernels (each source in its own namespace; global forwarders for the bindings) ----
_DECLS = {
    "bg": (CPP_SRC, "CUDA_SRC"),
    "wgk": (WG_CPP, "WG_SRC"),
    "rgk": ("void rg(torch::Tensor W, torch::Tensor x, torch::Tensor out);", "RG_SRC"),
    "cgk": ("void cg(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out, int64_t N, int64_t RW, int64_t WKS, double lsc);", "CG_SRC"),
    "fkrk": ("void fkr_run(torch::Tensor loh, torch::Tensor nbh, torch::Tensor lol, torch::Tensor nbl, torch::Tensor esch, torch::Tensor escl, int64_t B4h, int64_t B4l, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t SK);", "FKR_SRC"),
    "fkk": ("void fk2_run(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out, int64_t N, int64_t TPC, int64_t NW, int64_t KSP, double lsc);", "FK2_SRC"),
    "wgck": ("void wgc_gemm(torch::Tensor wlo, torch::Tensor wnb, torch::Tensor esc, torch::Tensor eoff, int64_t B4, int64_t KA, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK, int64_t BN, int64_t CLa);", "WGC_SRC"),
}
# m = 17..32: 12-bit weights on the compressed wg path (BN, SK, CL); CL 33 = reduce-add split-K
_WGC = {"o": (32, 2, 33), "pooler": (32, 4, 97), "unpooler": (32, 2, 97), "qkv_gate": (32, 7, 97)}
_WGC128 = {"pooler": (128, 4, 33), "unpooler": (128, 2, 33), "qkv_gate": (128, 7, 33)}
_all = None


def _merged_sources():
    incs, bodies, fwds, decls, names = [], [], [], [], []
    for ns, (decl, srcname) in _DECLS.items():
        src = globals()[srcname]
        keep = []
        for line in src.split("\n"):
            if line.strip().startswith("#include"):
                if line.strip() not in incs:
                    incs.append(line.strip())
            else:
                keep.append(line)
        bodies.append("namespace " + ns + " {\n" + "\n".join(keep) + "\n}  // namespace " + ns + "\n")
        sig = decl.strip().rstrip(";")
        fname = sig.split("(")[0].split()[-1]
        args = sig[sig.index("(") + 1:sig.rindex(")")]
        anames = [a.strip().split()[-1] for a in args.split(",")]
        fwds.append(sig + " { " + ns + "::" + fname + "(" + ", ".join(anames) + "); }")
        decls.append(decl)
        names.append(fname)
    cuda = "\n".join(incs) + "\n" + "\n".join(bodies) + "\n" + "\n".join(fwds) + "\n"
    return "\n".join(decls), cuda, names


def _get_all():
    global _all
    if _all is None:
        cpp, cuda, names = _merged_sources()
        _all = load_inline(name="muse_bf16_proj_all_d210", cpp_sources=cpp, cuda_sources=cuda, functions=names,
                           extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"],
                           verbose=False)
    return _all


_get_ext = _get_wg = _get_rg = _get_cg = _get_fk = _get_all

def _swz_pack(A: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 -> wg's smem image, lossless reorder: [N/128][K/64][128 rows][8 16-byte chunks], chunk c at c ^ (row & 7)."""
    N, K = A.shape
    v = A.contiguous().view(N // 128, 128, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(128, device=A.device)[:, None]
    c = torch.arange(8, device=A.device)[None, :]
    idx = (c ^ (r & 7))[None, None, :, :, None].expand(N // 128, K // 64, 128, 8, 8)
    return torch.gather(v, 3, idx).contiguous().view(N, K)


def prepare(weights: Weights):
    _get_ext()
    dev = weights["qkv_gate"].device
    state = {"raw": {}, "packed": {}}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        state["raw"][name] = _swz_pack(weights[name])
    r = weights["router"].float()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    tiles = {name: _tiles(weights[name].contiguous()) for name in ("qkv_gate", "o", "pooler", "unpooler")}
    tiles["router"] = torch.stack([_tiles(hi), _tiles(lo)], 2).reshape(16, 512, 512)
    bases = {name: [_window_base(weights[name])] for name in ("qkv_gate", "o", "pooler", "unpooler")}
    bases["router"] = [_window_base(hi), _window_base(lo)]
    for (name, n, mc), cfg in _CFG.items():
        stream, counts = _pack(tiles[name][: n // 16], *cfg)
        tpu = 2 if name == "router" else 1
        wl, wn_, eoff, ent = _compress(stream, bases[name], counts, tpu)
        b4 = [bb * 0x01010101 for bb in bases[name]] + [0]
        state["packed"][(name, n, mc)] = (wl, wn_, b4[0], b4[1], eoff, ent,
                                          torch.zeros(256, dtype=torch.int32, device=dev))
        del stream
    state["ws"] = torch.zeros(4 * 1024 * 1024, dtype=torch.float32, device=dev)
    _get_wg()
    state["router_cat"] = _swz_pack(torch.cat([hi, lo], 1))
    state["router_f32"] = weights["router"].float().contiguous()
    _get_rg()
    _get_cg()
    state["cg"] = {}
    _get_fk()
    state["fk"] = {}
    for (name, mc), (tpc, nw, ksp) in _FKCFG.items():
        nf = 1024 if (name == "unpooler" and mc == 8) else weights[name].shape[0]
        bse = bases[name][0]
        try:
            state["fk"][(name, mc)] = tuple(fk2c_pack(weights[name], nf, tpc, nw, bse, ksp)) + (bse * 0x01010101, (tpc, nw, ksp))
        except AssertionError:   # escape list overflow: keep the other paths
            pass
    try:
        ph = fk2_pack(hi, 256, 1, 16 * _FKR_SK, bases["router"][0], True)
        pl = fk2_pack(lo, 256, 1, 16 * _FKR_SK, bases["router"][1], True)
        state["fkr"] = (ph[0], ph[1], pl[0], pl[1], ph[2], pl[2], bases["router"][0] * 0x01010101, bases["router"][1] * 0x01010101)
    except AssertionError:   # escape list overflow: keep bgemv
        state["fkr"] = None
    for name, (rw, wks) in _CGCFG.items():
        n1 = 1024 if name == "unpooler" else weights[name].shape[0]
        bse = bases[name][0]
        try:
            state["cg"][name] = cg_pack(weights[name], n1, rw, wks, bse) + (bse * 0x01010101,)
        except AssertionError:   # escape list overflow (not seen with this weight distribution): use bgemv
            pass
    # router m = 1: [hi | lo * 2^S] as one 12-bit matrix (S aligns lo's exponent window with hi's; exact power-of-two scale)
    bh, bl_ = bases["router"]
    S = 2 * (bh - bl_)
    try:
        assert 0 <= S <= 40
        wcat = torch.cat([hi, (lo.float() * 2.0 ** S).to(torch.bfloat16)], 1)
        assert torch.equal(wcat[:, 8192:].float() * 2.0 ** -S, lo.float())
        state["cgr"] = cg_pack(wcat, 256, _CGR[0], _CGR[1], bh) + (bh * 0x01010101, 2.0 ** -S)
    except AssertionError:
        state["cgr"] = None
    # router 2 <= m <= 16: fk2 on the same [hi | lo * 2^S] matrix, cluster of _FKX_KSP CTAs over K, DSMEM reduce
    try:
        assert 0 <= S <= 40
        wvi = _rt_interleave(wcat)
        state["fkx"] = _rt_fix(fk2c_pack(wvi, 256, 1, 16, bh, _FKX_KSP), S) + (bh * 0x01010101, 2.0 ** -S)
        state["fkxr"] = {c: _rt_fix(fk2c_pack(wvi, 256, 1, c[0], bh, c[1]), S) + (bh * 0x01010101, 2.0 ** -S)
                         for c in set(_FKXR.values())}
    except (AssertionError, NameError):
        state["fkx"] = None
    state["plain"] = {name: weights[name].contiguous() for name in _CUBLAS}
    state["wgc"] = {}
    for name in _WGC:
        try:
            eh_ = ((weights[name].contiguous().view(torch.int16).int() >> 8) & 0x7F).flatten()
            h_ = torch.bincount(eh_, minlength=128).cpu()
            b16 = max(range(1, 113), key=lambda s_: int(h_[s_:s_ + 16].sum()))
            # decode13s ORs the base into the 4-bit code: base must be a multiple of 16 covering the same weights
            assert int(h_[48:64].sum()) >= int(h_[b16:b16 + 16].sum()), "window 48..63 loses coverage"
            b16 = 48
            pk_ = _wgc13s_pack(weights[name], b16)
            state["wgc"][name] = (pk_[0], pk_[1], pk_[2], _wgc_corr(weights[name], b16), b16 * 0x01010101)
        except AssertionError:   # escape list overflow: keep the bf16 path
            pass
    state["wgc_cnt"] = {name: torch.zeros(1024, dtype=torch.int32, device=dev) for name in _WGC}
    state["wgc_cnt128"] = {name: torch.zeros(1024, dtype=torch.int32, device=dev) for name in _WGC128}
    state["wg_ws"] = torch.zeros(5 * 1024 * 1024, dtype=torch.float32, device=dev)
    state["wg_cnt"] = {}
    for (name, mc) in _WGCFG:
        n = 256 if name == "router" else weights[name].shape[0]
        state["wg_cnt"][_wg_cfg(name, n, mc, (16384 if name == "router" else weights[name].shape[1]))] = \
            torch.zeros(1024, dtype=torch.int32, device=dev)
    state["cnt"] = torch.zeros(1024, dtype=torch.int32, device=dev)
    state["fkr_cnt"] = torch.zeros(64, dtype=torch.int32, device=dev)
    torch.cuda.synchronize()
    return state


_WGC_LO = 8
_WGC_L8 = ()
_WGC_L16 = ("qkv_gate",)


def _wgc_small(layer, m, state):
    # m <= 16 on the 13-bit compressed wgmma kernel (BN 32 token tile): above _WGC_LO for all compressed layers,
    # 5..8 only for the listed ones (unpooler at m <= 8 is the 1024-row slice: keep fk2)
    if layer not in state["wgc"]:
        return False
    return (_WGC_LO < m <= 16 and layer in _WGC_L16) or (4 < m <= 8 and layer in _WGC_L8)


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n, m, K = cfg["layer"], cfg["n"], x.shape[0], x.shape[1]
    if m == 1 and layer in state["cg"]:
        lo, nb, esc, b4 = state["cg"][layer]
        rw, wks = _CGCFG[layer]
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        _get_cg().cg(lo, nb, esc, b4, x.contiguous(), out, n, rw, wks, 0.0)
        return out
    if 2 <= m <= 16 and (layer, _mclass(m)) in state["fk"] and not _wgc_small(layer, m, state):
        lo, nb, esc, b4, (tpc, nw, ksp) = state["fk"][(layer, _mclass(m))]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_fk().fk2_run(lo, nb, esc, b4, x.contiguous(), out, n, tpc, nw, ksp, 0.0)
        return out
    if layer == "router" and 8 < m <= 32 and _mclass(m) in _FKXR and state.get("fkxr"):
        nw_, ksp_ = _FKXR[_mclass(m)]
        lo, nb, esc, b4, lsc = state["fkxr"][(nw_, ksp_)]
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_fk().fk2_run(lo, nb, esc, b4, x.contiguous(), out, n, 1, nw_, ksp_, lsc)
        return out
    if layer == "router" and 2 <= m <= 8 and state["fkx"] is not None:
        lo, nb, esc, b4, lsc = state["fkx"]
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_fk().fk2_run(lo, nb, esc, b4, x.contiguous(), out, n, 1, 16, _FKX_KSP, lsc)
        return out
    if layer == "router" and 2 <= m <= 16 and state["fkr"] is not None:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_all().fkr_run(*state["fkr"][:6], state["fkr"][6], state["fkr"][7], x.contiguous(), out, state["fkr_cnt"], _FKR_SK)
        return out
    if layer == "router" and m == 1 and state["cgr"] is not None:
        lo, nb, esc, b4, lsc = state["cgr"]
        rw, wks = _CGR
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_cg().cg(lo, nb, esc, b4, x.contiguous(), out, n, rw, wks, lsc)
        return out
    if layer == "router" and m == 1:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_rg().rg(state["router_f32"], x.contiguous(), out)
        return out
    if layer in state["plain"] and _bclass(m) in _CUBLAS[layer]:
        # shapes where cuBLAS's tiling beats ours: use it (same library call the baseline makes)
        return torch.matmul(x, state["plain"][layer][:n].T)
    if (16 < m <= 32 or _wgc_small(layer, m, state)) and layer in state["wgc"]:
        lo, nb, esc, eoff, b4 = state["wgc"][layer]
        BN, SK, CL = _WGC[layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_all().wgc_gemm(lo, nb, esc, eoff, b4, K, x.contiguous(), out, state["wg_ws"], state["wgc_cnt"][layer], n, SK, BN, CL)
        return out
    if 96 < m <= 128 and layer in _WGC128 and layer in state["wgc"]:
        lo, nb, esc, eoff, b4 = state["wgc"][layer]
        BN, SK, CL = _WGC128[layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_all().wgc_gemm(lo, nb, esc, eoff, b4, K, x.contiguous(), out, state["wg_ws"], state["wgc_cnt128"][layer], n, SK, BN, CL)
        return out
    if m <= 32 and ((layer, _mclass(m)) not in _WGCFG or (layer == "o" and m < 4)):
        key = (layer, n, _mclass(m))
        NTC, SK, WN, WK = _CFG[key]
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        wl, wnb, b4a, b4b, eoff, ent, cnt = state["packed"][key]
        _get_ext().bgemv(wl, wnb, b4a, b4b, eoff, ent, x.contiguous(), out, state["ws"], cnt, n, K, NTC, SK, WN, WK,
                         2 if layer == "router" else 1)
        return out
    A = state["router_cat"] if layer == "router" else state["raw"][layer]
    BN, SK, CL = _wg_cfg(layer, n, m, A.shape[1])
    key = (BN, SK, CL)
    cnt = state["wg_cnt"].get(key)
    if cnt is None:
        cnt = state["wg_cnt"][key] = torch.zeros(1024, dtype=torch.int32, device=x.device)
    # CL >= 32: split-K partials are bulk-added into the output, zeroed in-kernel
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    _get_wg().wg_gemm(A, x.contiguous(), out, state["wg_ws"], cnt, n, SK, BN, CL)
    return out
