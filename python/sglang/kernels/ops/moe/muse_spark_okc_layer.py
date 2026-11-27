"""okc_layer_srv: okc_layer_pf dcef7507 for serving only (serving/OKC_LAYER_API.md, API 1).
Built by layer28/trim_srv.py, which keeps every kernel, table and self-check that SGLang's serving path
reaches and drops the rest (the board entry, the router, decode-only attention, the residual boundaries,
tuning and diagnostics); supports("router") is False."""


import tempfile
import os
import re

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache

from sglang.kernels.ops.layernorm.muse_spark_norm_gate import FusedRMSNormGate
from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

try:
    from triton.language.extra.cuda import gdc_launch_dependents as _gdc_go, gdc_wait as _gdc_wait
    _GDC_OK = True
except Exception:
    _GDC_OK = False

    @triton.jit
    def _gdc_wait():
        pass

    @triton.jit
    def _gdc_go():
        pass


_BUILD_DIR = [None]


def _okc_bdir(prefix):
    base = _BUILD_DIR[0] or os.environ.get("OKC_BUILD_DIR")
    if not base:
        return tempfile.mkdtemp(prefix=prefix)
    d = os.path.join(base, prefix.rstrip("_"))
    os.makedirs(d, exist_ok=True)
    return d


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROPE_THETA = 500_000.0


COMBINE_BH = 512

NS = (8, 16, 24, 32, 40, 48, 56, 64, 96, 128)

def wg_struct(n):
    nd = n // 2
    outs = ", ".join(f"%{i}" for i in range(nd))
    a0 = nd
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    return f'''template <> struct WG<{n}> {{
  static __device__ __forceinline__ void mma(float (&d)[{nd}], const uint32_t (&a)[4], uint64_t desc) {{
    asm volatile(
        "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{a0+5}, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{%{a0}, %{a0+1}, %{a0+2}, %{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n}}\\n"
        : {cons}
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }}
}};
'''

DEV = r'''

template <int N> struct WG;
@@WG@@

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int K> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(K) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory"); }
template <int ND> __device__ __forceinline__ void fence_acc(float (&d)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
__device__ __forceinline__ void fence_a(uint32_t (&a)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i])::"memory");
}

__device__ __forceinline__ int perm64(int a) {
  const int t = a >> 4, j = (a >> 2) & 3, r = a & 3;
  return 16 * j + 2 * t + (r & 1) + 8 * (r >> 1);
}

template <int N, int NM, int S, int DB, bool COMP = true, bool COPY = true, int UNR = 8, int DIAG = 0>
__device__ __forceinline__ void wg_item(uint8_t* smem, const __nv_bfloat16* __restrict__ act, int K,
                                        const int (&rowoff)[(N * 8 + 127) / 128], const uint32_t (&bytes)[(N * 8 + 127) / 128],
                                        const uint8_t* __restrict__ wq, const uint16_t* __restrict__ ws,
                                        const long long (&blk)[NM], const long long (&sblk)[NM], float (&acc)[NM][N / 2]) {
  constexpr int UPT = (N * 8 + 127) / 128;
  constexpr int ACT = N * 128;
  constexpr int STAGE = ACT + 4 * NM * 512;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int C = K / 64;
  const uint32_t sbase = smem_u32(smem);
  uint32_t dst[UPT];
#pragma unroll
  for (int i = 0; i < UPT; ++i) {
    const int u = tid + 128 * i;
    const int n = u >> 3, c16 = u & 7;
    dst[i] = n * 128 + ((c16 ^ (n & 7)) << 4);
  }
  const uint8_t* wp[NM];
  const uint16_t* sp[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) {
    wp[m] = wq + blk[m] * 512 + lane * 16;
    sp[m] = ws + sblk[m] * 256 + lane * 8;
  }
  const uint32_t wofs = ACT + warp * NM * 512 + lane * 16;
  auto copy = [&](int c, int s) {
    const uint32_t st = sbase + s * STAGE;
#pragma unroll
    for (int i = 0; i < UPT; ++i)
      if (tid + 128 * i < N * 8) cp_async16(st + dst[i], act + rowoff[i] + c * 64, bytes[i]);
#pragma unroll
    for (int m = 0; m < NM; ++m) cp_async16(st + wofs + m * 512, wp[m] + c * 512, 16u);
  };
#pragma unroll
  for (int s = 0; s < S - 1; ++s) { copy(s, s); cp_commit(); }
#pragma unroll
  for (int m = 0; m < NM; ++m)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[m][i] = 0.f;

  uint32_t a[DB ? 2 : 1][NM][4][4];
  uint4 sc[NM], scn[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) scn[m] = ldg16(sp[m]);

  int stage = 0;
  int wstage = S - 1;
#pragma unroll 1
  for (int grp = 0; grp < C; grp += 8) {
#pragma unroll
    for (int m = 0; m < NM; ++m) {
      sc[m] = scn[m];
      if (grp + 8 < C) scn[m] = ldg16(sp[m] + (grp / 8 + 1) * 256);
    }
#pragma unroll UNR
    for (int u = 0; u < 8; ++u) {
      const int c = grp + u;
      cp_wait<S - 2>();
      if (DIAG != 3 && DIAG != 4) fence_async_smem();
      if (DIAG != 3) __syncthreads();
      if (!DB && COMP) wg_wait<0>();
      const uint32_t st = sbase + stage * STAGE;
      if (COMP) {
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        uint4 qq;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(qq.x), "=r"(qq.y), "=r"(qq.z), "=r"(qq.w) : "r"(st + wofs + m * 512));
        uint32_t sg, s8;
        decode_scales(scale_of(sc[m], u), sg, s8);
        const uint32_t qs[4] = {qq.x, qq.y, qq.z, qq.w};
#pragma unroll
        if (DIAG != 2) {
#pragma unroll
          for (int j = 0; j < 4; ++j) decode_frag(qs[j], sg, s8, a[DB ? (u & 1) : 0][m][j]);
        } else if (c == 0) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) a[0][m][j][r] = qs[j] & 0x3F003F00u;
        }
      }
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        fence_acc(acc[m]);
#pragma unroll
        for (int j = 0; j < 4; ++j) fence_a(a[DB ? (u & 1) : 0][m][j]);
      }
      wg_fence();
      const uint64_t desc = make_desc(st);
      if (DIAG != 1 && DIAG != 3) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int m = 0; m < NM; ++m) WG<N>::mma(acc[m], a[DB ? (u & 1) : 0][m][j], desc + 2 * j);
      } else {
#pragma unroll
        for (int m = 0; m < NM; ++m)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            acc[m][j] += __int_as_float((a[0][m][j][0] ^ a[0][m][j][1] ^ a[0][m][j][2] ^ a[0][m][j][3] ^ (uint32_t)desc) & 0x3F00FFFFu);
      }
      wg_commit();
#pragma unroll
      for (int m = 0; m < NM; ++m) fence_acc(acc[m]);
      if (DB) wg_wait<1>();
      }
      if (COPY && c + S - 1 < C) copy(c + S - 1, wstage);
      cp_commit();
      stage = stage + 1 == S ? 0 : stage + 1;
      wstage = wstage + 1 == S ? 0 : wstage + 1;
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int m = 0; m < NM; ++m) fence_acc(acc[m]);
  cp_wait<0>();
  __syncthreads();
}

template <int N, int NM, bool BAR2>
__device__ __forceinline__ void wg_item8(uint8_t* smem, const __nv_bfloat16* __restrict__ act, int K,
                                         const int (&rowoff)[(N * 8 + 127) / 128], const uint32_t (&bytes)[(N * 8 + 127) / 128],
                                         const uint8_t* __restrict__ wq, const uint16_t* __restrict__ ws,
                                         const long long (&blk)[NM], const long long (&sblk)[NM], float (&acc)[NM][N / 2]) {
  constexpr int S = 8;
  constexpr int PRO = BAR2 ? 5 : 6;
  constexpr int UPT = (N * 8 + 127) / 128;
  constexpr int ACT = N * 128;
  constexpr int STAGE = ACT + 4 * NM * 512;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int C = K / 64;
  const uint32_t sbase = smem_u32(smem);
  uint32_t dst[UPT];
#pragma unroll
  for (int i = 0; i < UPT; ++i) {
    const int u = tid + 128 * i;
    const int n = u >> 3, c16 = u & 7;
    dst[i] = sbase + n * 128 + ((c16 ^ (n & 7)) << 4);
  }
  const uint8_t* wpg[NM];
  const uint16_t* sp[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) {
    wpg[m] = wq + blk[m] * 512 + lane * 16;
    sp[m] = ws + sblk[m] * 256 + lane * 8;
  }
  const __nv_bfloat16* ag[UPT];
#pragma unroll
  for (int i = 0; i < UPT; ++i) ag[i] = act + rowoff[i];
  const uint32_t wofs = sbase + ACT + warp * NM * 512 + lane * 16;
  auto copy = [&](int o, int s) {
#pragma unroll
    for (int i = 0; i < UPT; ++i)
      if (tid + 128 * i < N * 8) cp_async16(dst[i] + s * STAGE, ag[i] + o * 64, bytes[i]);
#pragma unroll
    for (int m = 0; m < NM; ++m) cp_async16(wofs + s * STAGE + m * 512, wpg[m] + o * 512, 16u);
  };
#pragma unroll
  for (int s = 0; s < PRO; ++s) { copy(s, s); cp_commit(); }
#pragma unroll
  for (int m = 0; m < NM; ++m)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[m][i] = 0.f;

  uint32_t a[NM][4][4];
  uint4 sc[NM], scn[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) scn[m] = ldg16(sp[m]);
  const uint64_t desc0 = make_desc(sbase);

#pragma unroll 1
  for (int grp = 0; grp < C; grp += 8) {
#pragma unroll
    for (int m = 0; m < NM; ++m) {
      sc[m] = scn[m];
      if (grp + 8 < C) scn[m] = ldg16(sp[m] + (grp / 8 + 1) * 256);
    }
    const bool more = grp + 8 < C;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (!BAR2 || (u & 1) == 0) {
        cp_wait<BAR2 ? 3 : 5>();
        fence_async_smem();
        __syncthreads();
        wg_wait<0>();
        if (BAR2) {
          if (u + 5 < 8 || more) copy(u + 5, (u + 5) & 7);
          cp_commit();
          if (u + 6 < 8 || more) copy(u + 6, (u + 6) & 7);
          cp_commit();
        } else {
          if (u + 6 < 8 || more) copy(u + 6, (u + 6) & 7);
          cp_commit();
        }
      } else {
        wg_wait<0>();
      }
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        uint4 qq;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(qq.x), "=r"(qq.y), "=r"(qq.z), "=r"(qq.w) : "r"(wofs + u * STAGE + m * 512));
        uint32_t sg, s8;
        decode_scales(scale_of(sc[m], u), sg, s8);
        const uint32_t qs[4] = {qq.x, qq.y, qq.z, qq.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) decode_frag(qs[j], sg, s8, a[m][j]);
      }
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        fence_acc(acc[m]);
#pragma unroll
        for (int j = 0; j < 4; ++j) fence_a(a[m][j]);
      }
      wg_fence();
      const uint64_t desc = desc0 + (uint64_t)((u * STAGE) >> 4);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int m = 0; m < NM; ++m) WG<N>::mma(acc[m], a[m][j], desc + 2 * j);
      wg_commit();
#pragma unroll
      for (int m = 0; m < NM; ++m) fence_acc(acc[m]);
    }
#pragma unroll
    for (int m = 0; m < NM; ++m) wpg[m] += 8 * 512;
#pragma unroll
    for (int i = 0; i < UPT; ++i) ag[i] += 8 * 64;
  }
  wg_wait<0>();
#pragma unroll
  for (int m = 0; m < NM; ++m) fence_acc(acc[m]);
  cp_wait<0>();
  __syncthreads();
}

// wg_item8 with a 4-stage ring: tiles up to 128 tokens fit two CTAs per SM. Chunks u+2 and u+3 are
// fetched while u and u+1 run, so every output sums its K chunks in the same order as wg_item8.
template <int N, int NM>
__device__ __forceinline__ void wg_item4(uint8_t* smem, const __nv_bfloat16* __restrict__ act, int K,
                                         const int (&rowoff)[(N * 8 + 127) / 128], const uint32_t (&bytes)[(N * 8 + 127) / 128],
                                         const uint8_t* __restrict__ wq, const uint16_t* __restrict__ ws,
                                         const long long (&blk)[NM], const long long (&sblk)[NM], float (&acc)[NM][N / 2]) {
  constexpr int UPT = (N * 8 + 127) / 128;
  constexpr int ACT = N * 128;
  constexpr int STAGE = ACT + 4 * NM * 512;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int C = K / 64;
  const uint32_t sbase = smem_u32(smem);
  uint32_t dst[UPT];
#pragma unroll
  for (int i = 0; i < UPT; ++i) {
    const int u = tid + 128 * i;
    const int n = u >> 3, c16 = u & 7;
    dst[i] = sbase + n * 128 + ((c16 ^ (n & 7)) << 4);
  }
  const uint8_t* wpg[NM];
  const uint16_t* sp[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) {
    wpg[m] = wq + blk[m] * 512 + lane * 16;
    sp[m] = ws + sblk[m] * 256 + lane * 8;
  }
  const __nv_bfloat16* ag[UPT];
#pragma unroll
  for (int i = 0; i < UPT; ++i) ag[i] = act + rowoff[i];
  const uint32_t wofs = sbase + ACT + warp * NM * 512 + lane * 16;
  auto copy = [&](int o, int s) {
#pragma unroll
    for (int i = 0; i < UPT; ++i)
      if (tid + 128 * i < N * 8) cp_async16(dst[i] + s * STAGE, ag[i] + o * 64, bytes[i]);
#pragma unroll
    for (int m = 0; m < NM; ++m) cp_async16(wofs + s * STAGE + m * 512, wpg[m] + o * 512, 16u);
  };
#pragma unroll
  for (int s = 0; s < 2; ++s) { copy(s, s); cp_commit(); }
#pragma unroll
  for (int m = 0; m < NM; ++m)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[m][i] = 0.f;

  uint32_t a[NM][4][4];
  uint4 sc[NM], scn[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) scn[m] = ldg16(sp[m]);
  const uint64_t desc0 = make_desc(sbase);

#pragma unroll 1
  for (int grp = 0; grp < C; grp += 8) {
#pragma unroll
    for (int m = 0; m < NM; ++m) {
      sc[m] = scn[m];
      if (grp + 8 < C) scn[m] = ldg16(sp[m] + (grp / 8 + 1) * 256);
    }
    const bool more = grp + 8 < C;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int st = u & 3;
      if ((u & 1) == 0) {
        cp_wait<0>();
        fence_async_smem();
        __syncthreads();
        wg_wait<0>();
        if (u + 2 < 8 || more) copy(u + 2, (u + 2) & 3);
        cp_commit();
        if (u + 3 < 8 || more) copy(u + 3, (u + 3) & 3);
        cp_commit();
      } else {
        wg_wait<0>();
      }
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        uint4 qq;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(qq.x), "=r"(qq.y), "=r"(qq.z), "=r"(qq.w) : "r"(wofs + st * STAGE + m * 512));
        uint32_t sg, s8;
        decode_scales(scale_of(sc[m], u), sg, s8);
        const uint32_t qs[4] = {qq.x, qq.y, qq.z, qq.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) decode_frag(qs[j], sg, s8, a[m][j]);
      }
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        fence_acc(acc[m]);
#pragma unroll
        for (int j = 0; j < 4; ++j) fence_a(a[m][j]);
      }
      wg_fence();
      const uint64_t desc = desc0 + (uint64_t)((st * STAGE) >> 4);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int m = 0; m < NM; ++m) WG<N>::mma(acc[m], a[m][j], desc + 2 * j);
      wg_commit();
#pragma unroll
      for (int m = 0; m < NM; ++m) fence_acc(acc[m]);
    }
#pragma unroll
    for (int m = 0; m < NM; ++m) wpg[m] += 8 * 512;
#pragma unroll
    for (int i = 0; i < UPT; ++i) ag[i] += 8 * 64;
  }
  wg_wait<0>();
#pragma unroll
  for (int m = 0; m < NM; ++m) fence_acc(acc[m]);
  cp_wait<0>();
  __syncthreads();
}

template <int MODE, int TMAX, int S, int MINB, int R, int COMP, int NG>
__global__ void __launch_bounds__(128, MINB) wg1_kernel(
    const __nv_bfloat16* __restrict__ act, const uint8_t* __restrict__ wq, const uint16_t* __restrict__ ws,
    const float* __restrict__ gs, const int* __restrict__ cnt, const int* __restrict__ lst,
    float* __restrict__ out, int M, int H, int I, int L, int local_start,
    const __nv_bfloat16* __restrict__ nw, float* __restrict__ ss) {
  extern __shared__ uint8_t dsm[];
  uint8_t* smem = dsm + ((1024u - (smem_u32(dsm) & 1023u)) & 1023u);
  const TileMap tm = tile_map<TMAX>(cnt, L);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  static_assert(MODE != 2 || R == 2, "MODE 2 pairs one gate and one up block");
  const int K = MODE == 1 ? I : H;
  const int ROWS = MODE == 1 ? H : 2 * I;
  const int C = K / 64;
  const int RB = ROWS / 16;
  const int n_rg = MODE == 2 ? I / 64 : ROWS / (64 * R);
  const int total = tm.ntot * n_rg;
#pragma unroll 1
  for (int w = blockIdx.x; w < total; w += gridDim.x) {
    const int rg = w / tm.ntot, tile = w - rg * tm.ntot;
    int le, n_tok, t0;
    tile_of(tm, tile, TMAX, le, n_tok, t0);
    const int nthis = min(TMAX, n_tok - t0);
    const int e = local_start + le;
    long long blk[R], sblk[R];
    int row0[R];
    float wr[R][2];
    const float sc = gs[e] * 256.f;
#pragma unroll
    for (int q = 0; q < R; ++q) {
      const long long gr = MODE == 2 ? (long long)e * RB + q * (I / 16) + rg * 4 + warp
                                     : (long long)e * RB + (rg * R + q) * 4 + warp;
      blk[q] = gr * C;
      sblk[q] = gr * (C / 8);
      row0[q] = ((rg * R + q) * 4 + warp) * 16 + g;
      wr[q][0] = wr[q][1] = sc;
      if (MODE == 1) {
        wr[q][0] = sc * (1.f + __bfloat162float(nw[row0[q]]));
        wr[q][1] = sc * (1.f + __bfloat162float(nw[row0[q] + 8]));
      }
    }
    auto run = [&](auto nt_tag) {
      constexpr int N = decltype(nt_tag)::value;
      constexpr int UPT = (N * 8 + 127) / 128;
      int rowoff[UPT];
      uint32_t bytes[UPT];
#pragma unroll
      for (int i = 0; i < UPT; ++i) {
        const int u = threadIdx.x + 128 * i;
        const int n = u >> 3, c16 = u & 7;
        const bool ok = n < nthis;
        const int p = lst[le * M + t0 + (ok ? n : 0)];
        rowoff[i] = (MODE != 1 ? (p >> 3) : p) * K + c16 * 8;
        bytes[i] = ok ? 16u : 0u;
      }
      float acc[R][N / 2];
      if constexpr (COMP == 40 || COMP == 41) wg_item8<N, R, COMP == 41>(smem, act, K, rowoff, bytes, wq, ws, blk, sblk, acc);
      else if constexpr (COMP == 42) wg_item4<N, R>(smem, act, K, rowoff, bytes, wq, ws, blk, sblk, acc);
      else
      wg_item<N, R, S, (COMP == 2 ? 1 : 0), COMP != 0, COMP != 3 && (COMP < 7 || COMP == 10), (COMP == 4 ? 4 : COMP == 5 ? 2 : COMP == 6 ? 1 : 8), (COMP == 7 ? 1 : COMP == 8 ? 2 : COMP == 9 ? 3 : COMP == 10 ? 4 : 0)>(smem, act, K, rowoff, bytes, wq, ws, blk, sblk, acc);
      if constexpr (MODE == 2) {
        __nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
        for (int i = 0; i < N / 8; ++i)
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int n = i * 8 + 2 * t + (r & 1);
            if (n < nthis) {
              const int p = lst[le * M + t0 + n];
              const int col = (rg * 4 + warp) * 16 + g + (r >> 1) * 8;
              const float gv = acc[0][4 * i + r] * sc, uv = acc[1 % R][4 * i + r] * sc;
              inter[(long long)p * I + (col & ~63) + perm64(col & 63)] = __float2bfloat16_rn(gv / (1.f + __expf(-gv)) * uv);
            }
          }
        return;
      }
#pragma unroll
      for (int i = 0; i < N / 8; ++i) {
        float part[2] = {0.f, 0.f};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int n = i * 8 + 2 * t + (r & 1);
          if (n < nthis) {
            const int p = lst[le * M + t0 + n];
#pragma unroll
            for (int q = 0; q < R; ++q) {
              const float v = acc[q][4 * i + r] * wr[q][r >> 1];
              out[(long long)p * ROWS + row0[q] + (r >> 1) * 8] = v;
              part[r & 1] += v * v;
            }
          }
        }
        if (MODE == 1) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float s = part[h];
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            const int n = i * 8 + 2 * t + h;
            if (g == 0 && n < nthis) atomicAdd(ss + lst[le * M + t0 + n], s);
          }
        }
      }
    };
    auto pick = [&](auto self, auto n_tag) -> void {
      constexpr int NN = decltype(n_tag)::value;
      if constexpr (NN >= TMAX) run(std::integral_constant<int, TMAX>{});
      else {
        if (nthis <= NN) run(std::integral_constant<int, NN>{});
        else self(self, std::integral_constant<int, NN + NG>{});
      }
    };
    pick(pick, std::integral_constant<int, NG>{});
  }
}

'''

HOST = r'''
static int wg_smem_bytes(int S, int nmax, int nm) { return S * (nmax * 128 + 4 * nm * 512) + 1024; }

template <typename K>
static int wg_grid(K kern, int smem, long long bound) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  int dev = 0, sms = 0, occ = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 128, smem);
  long long g = (long long)sms * (occ > 0 ? occ : 1);
  if (g > bound) g = bound;
  return (int)(g > 0 ? g : 1);
}

'''

CPP = r'''
void wg1(torch::Tensor act, torch::Tensor wq, torch::Tensor ws, torch::Tensor gs, torch::Tensor cnt,
         torch::Tensor lst, torch::Tensor out, int64_t local_start, int64_t mode, int64_t tmax, int64_t s, int64_t minb, int64_t r, int64_t comp, int64_t ng,
         int64_t H, int64_t I, torch::Tensor nw, torch::Tensor ss);
'''

def device_src():
    return DEV.replace("@@WG@@", "\n".join(wg_struct(n) for n in NS))


class _WG:
    CPP = CPP
    HOST = HOST
    device_src = staticmethod(device_src)


CUDA_SRC = r"""

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>

namespace okc {

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ void mma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t shl_fma(uint32_t w, uint32_t m) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, 0;" : "=r"(d) : "r"(w), "r"(m));
  return d;
}
__device__ __forceinline__ void decode_frag(uint32_t w, uint32_t sg, uint32_t s8, uint32_t a[4]) {
  const uint32_t M = 0x81C081C0u;
  a[0] = bmul2(w & M, sg);
  a[1] = bmul2(__funnelshift_l(w, w, 12) & M, s8);
  a[2] = bmul2(shl_fma(w, 64u) & M, sg);
  a[3] = bmul2((shl_fma(w, 4u) & 0x80C080C0u) | ((w >> 6) & 0x01000100u), s8);
}

__device__ __forceinline__ void decode_scales(uint32_t s2, uint32_t& sg, uint32_t& s8) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(s2 & 0xFFFFu), __NV_E4M3);
  const float k = 3.3230699894622896e35f;
  const float fg = __half2float(__ushort_as_half(h.x)) * k;
  const float f8 = __half2float(__ushort_as_half(h.y)) * k;
  __nv_bfloat162 vg = __floats2bfloat162_rn(fg, fg);
  __nv_bfloat162 v8 = __floats2bfloat162_rn(f8, f8);
  sg = *reinterpret_cast<uint32_t*>(&vg);
  s8 = *reinterpret_cast<uint32_t*>(&v8);
}

__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldx16(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t scale_of(const uint4& s, int i) {
  const uint32_t w = (i >> 1) == 0 ? s.x : (i >> 1) == 1 ? s.y : (i >> 1) == 2 ? s.z : s.w;
  return (i & 1) ? (w >> 16) : (w & 0xFFFFu);
}

__device__ __forceinline__ uint32_t fs_mad_lo(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t fs_mad_hi(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
template <bool ODD>
__device__ __forceinline__ void scales_fast(uint32_t word, uint32_t& sg, uint32_t& s8) {
  if (!ODD) {
    const uint32_t lo = word & 0x7Fu, hi = word & 0x7F00u;
    sg = fs_mad_lo(lo, 0x00100010u, 0x70007000u);
    s8 = fs_mad_lo(hi, 4096u, fs_mad_hi(hi, 1u << 28, 0x70007000u));
  } else {
    const uint32_t lo = word & 0x7F0000u, hi = word & 0x7F000000u;
    sg = fs_mad_lo(lo, 16u, fs_mad_hi(lo, 1u << 20, 0x70007000u));
    s8 = fs_mad_hi(hi, 1u << 28, fs_mad_hi(hi, 1u << 12, 0x70007000u));
  }
}

template <int NT, bool FS = false, bool ODD = false>
__device__ __forceinline__ void chunk_mma(const uint4& q, uint32_t s2, const uint4 (&x)[NT][2], float (&acc)[NT][4]) {
  uint32_t sg, s8;
  if (FS) scales_fast<ODD>(s2, sg, s8);
  else decode_scales(s2, sg, s8);
  const uint32_t qs[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a[4];
    decode_frag(qs[j], sg, s8, a);
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const uint4& v = x[i][j >> 1];
      mma_bf16(acc[i], a, (j & 1) ? v.z : v.x, (j & 1) ? v.w : v.y);
    }
  }
}

__device__ __forceinline__ int active_expert(const int* __restrict__ cnt, int L, int y) {
  const int lane = threadIdx.x & 31;
  const unsigned m = __ballot_sync(0xffffffffu, lane < L && cnt[lane] > 0);
  if (y >= __popc(m)) return -1;
  return __fns(m, 0, y + 1);
}

template <int NT, int NM, bool XJIT = false, int PF = 4, bool FS = false>
__device__ __forceinline__ void gemm_rows(const __nv_bfloat16* const (&xrow)[NT], const uint8_t* __restrict__ wq,
                                          const uint16_t* __restrict__ ws, const long long (&blk)[NM],
                                          const long long (&sblk)[NM], int c0, int c_per, float (&acc)[NM][NT][4]) {
  const int lane = threadIdx.x & 31;
  const uint8_t* wp[NM];
  const uint16_t* sp[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) {
    wp[m] = wq + (blk[m] + c0) * 512 + lane * 16;
    sp[m] = ws + (sblk[m] + c0 / 8) * 256 + lane * 8;
  }
  const __nv_bfloat16* xp[NT];
#pragma unroll
  for (int i = 0; i < NT; ++i) xp[i] = xrow[i] + c0 * 64;

  uint4 q[PF][NM];
  uint4 xv[XJIT ? 1 : PF][NT][2];
  auto load = [&](int c, int b) {
#pragma unroll
    for (int m = 0; m < NM; ++m) q[b][m] = ldg16(wp[m] + c * 512);
    if (!XJIT) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        xv[b][i][0] = ldx16(xp[i] + c * 64);
        xv[b][i][1] = ldx16(xp[i] + c * 64 + 8);
      }
    }
  };
  uint4 sc[NM], sc_next[NM];
#pragma unroll
  for (int m = 0; m < NM; ++m) sc_next[m] = ldg16(sp[m]);
#pragma unroll
  for (int b = 0; b < PF - 1; ++b)
#pragma unroll
    for (int m = 0; m < NM; ++m) q[b][m] = ldg16(wp[m] + b * 512);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!XJIT) {
#pragma unroll
    for (int b = 0; b < PF - 1; ++b)
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        xv[b][i][0] = ldx16(xp[i] + b * 64);
        xv[b][i][1] = ldx16(xp[i] + b * 64 + 8);
      }
  }
  auto group = [&](auto last_tag) {
    constexpr bool LAST = decltype(last_tag)::value;
#pragma unroll
    for (int m = 0; m < NM; ++m) {
      sc[m] = sc_next[m];
      if (!LAST) sc_next[m] = ldg16(sp[m] + 256);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (!LAST || u + PF - 1 < 8) load(u + PF - 1, (u + PF - 1) & (PF - 1));
      const int xb = XJIT ? 0 : (u & (PF - 1));
      if (XJIT) {
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          xv[0][i][0] = ldx16(xp[i] + u * 64);
          xv[0][i][1] = ldx16(xp[i] + u * 64 + 8);
        }
      }
#pragma unroll
      for (int m = 0; m < NM; ++m) {
        const uint32_t word = (u >> 1) == 0 ? sc[m].x : (u >> 1) == 1 ? sc[m].y : (u >> 1) == 2 ? sc[m].z : sc[m].w;
        if (FS) {
          if (u & 1) chunk_mma<NT, true, true>(q[u & (PF - 1)][m], word, xv[xb], acc[m]);
          else chunk_mma<NT, true, false>(q[u & (PF - 1)][m], word, xv[xb], acc[m]);
        } else {
          chunk_mma<NT>(q[u & (PF - 1)][m], (u & 1) ? (word >> 16) : (word & 0xFFFFu), xv[xb], acc[m]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < NM; ++m) {
      wp[m] += 8 * 512;
      sp[m] += 256;
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) xp[i] += 8 * 64;
  };
#pragma unroll 1
  for (int grp = 8; grp < c_per; grp += 8) group(std::false_type{});
  group(std::true_type{});
}

template <int NM, int NT, int KS, int RW>
__device__ __forceinline__ bool reduce_warps(float (&acc)[NM][NT][4]) {
  if (KS == 1) return true;
  constexpr int SZ = (KS > 1 ? KS - 1 : 1) * NM * NT * 4 * 32;
  __shared__ float red[RW * SZ];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int kw = warp % KS;
  float* rr = red + (warp / KS) * SZ;
  if (kw > 0) {
#pragma unroll
    for (int m = 0; m < NM; ++m)
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int r = 0; r < 4; ++r) rr[(((kw - 1) * NM + m) * NT * 4 + i * 4 + r) * 32 + lane] = acc[m][i][r];
  }
  __syncthreads();
  if (kw == 0) {
#pragma unroll
    for (int w = 0; w < KS - 1; ++w)
#pragma unroll
      for (int m = 0; m < NM; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[m][i][r] += rr[((w * NM + m) * NT * 4 + i * 4 + r) * 32 + lane];
  }
  __syncthreads();
  return kw == 0;
}

struct TileMap {
  int c, nt, incl, ntot;
};
template <int TT>
__device__ __forceinline__ TileMap tile_map(const int* __restrict__ cnt, int L) {
  const int lane = threadIdx.x & 31;
  TileMap tm;
  tm.c = lane < L ? cnt[lane] : 0;
  tm.nt = (tm.c + TT - 1) / TT;
  tm.incl = tm.nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, tm.incl, o);
    if (lane >= o) tm.incl += v;
  }
  tm.ntot = __shfl_sync(0xffffffffu, tm.incl, 31);
  return tm;
}
__device__ __forceinline__ void tile_of(const TileMap& tm, int tile, int TT, int& le, int& n_tok, int& t0) {
  const unsigned m = __ballot_sync(0xffffffffu, tm.incl > tile);
  le = __ffs(m) - 1;
  const int excl = __shfl_sync(0xffffffffu, tm.incl - tm.nt, le);
  n_tok = __shfl_sync(0xffffffffu, tm.c, le);
  t0 = (tile - excl) * TT;
}

template <int NT, int KS, bool XJIT, int R, bool PERSIST, int MINB, int STAG, bool FR, int PF, int RW, bool FS = false>
__global__ void __launch_bounds__(32 * KS * RW, MINB) gateup_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ wq, const uint16_t* __restrict__ ws,
    const float* __restrict__ gs, int* __restrict__ cnt, int* __restrict__ lst,
    __nv_bfloat16* __restrict__ inter, int M, int H, int I, int L, int local_start,
    const int* __restrict__ ids, int n_pairs, float* __restrict__ ss, const float* __restrict__ rsq) {
  constexpr int TT = 8 * NT;
  constexpr int NM = 2 * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int* cntp = cnt;
  const int* lstp = lst;
  if (FR) {
    __shared__ int s_cnt[32];
    __shared__ int s_lst[FR ? 32 * 32 : 1];
    if (warp == 0) {
      s_cnt[lane] = 0;
      __syncwarp();
      for (int c0 = 0; c0 < n_pairs; c0 += 32) {
        const int pi = c0 + lane;
        const int le = (pi < n_pairs ? __ldcg(ids + pi) : -1) - local_start;
        const bool loc = pi < n_pairs && le >= 0 && le < L;
        const unsigned act = __ballot_sync(0xffffffffu, loc);
        unsigned peers = 0;
        int base = 0;
        if (loc) {
          peers = __match_any_sync(act, le);
          base = s_cnt[le] + __popc(peers & ((1u << lane) - 1u));
          s_lst[le * M + base] = pi;
        }
        __syncwarp();
        if (loc && (peers & ((1u << lane) - 1u)) == 0) s_cnt[le] += __popc(peers);
        __syncwarp();
      }
    }
    __syncthreads();
    if (blockIdx.x == 0 && blockIdx.y == 0) {
      for (int i = threadIdx.x; i < L * M; i += blockDim.x) lst[i] = s_lst[i];
      for (int i = threadIdx.x; i < L; i += blockDim.x) cnt[i] = s_cnt[i];
      for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) ss[i] = 0.f;
    }
    cntp = s_cnt;
    lstp = s_lst;
  }
  const TileMap tm = tile_map<TT>(cntp, L);
  const int g = lane >> 2, t = lane & 3;
  const int C = H / 64;
  const int RB = 2 * I / 16;
  const int n_rg = I / (16 * R * RW);
  const int kw = warp % KS, rw = warp / KS;
  int w, total, step;
  if (PERSIST) { w = blockIdx.x; total = tm.ntot * n_rg; step = gridDim.x; }
  else if (STAG < 0) { if ((int)blockIdx.y >= tm.ntot) return; w = blockIdx.y * n_rg + blockIdx.x; total = w + 1; step = 1; }
  else { if ((int)blockIdx.x >= tm.ntot) return; w = blockIdx.y * tm.ntot + blockIdx.x; total = w + 1; step = 1; }
#pragma unroll 1
  for (; w < total; w += step) {
    int rg, tile;
    if (STAG < 0) { tile = w / n_rg; rg = w - tile * n_rg; }
    else { rg = w / tm.ntot; tile = w - rg * tm.ntot; }
    int le, n_tok, t0;
    tile_of(tm, tile, TT, le, n_tok, t0);
    if (STAG > 0) rg = (rg + le * STAG) % n_rg;
    const int e = local_start + le;
    const __nv_bfloat16* xrow[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int n = t0 + i * 8 + g;
      const int p = n < n_tok ? lstp[le * M + n] : lstp[le * M + t0];
      xrow[i] = x + (long long)(p / 8) * H + t * 16;
    }
    float acc[NM][NT][4];
#pragma unroll
    for (int m = 0; m < NM; ++m)
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[m][i][r] = 0.f;
    long long blk[NM], sblk[NM];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const long long gr = (long long)e * RB + (rg * RW + rw) * R + r;
      blk[r] = gr * C;
      sblk[r] = gr * (C / 8);
      blk[R + r] = (gr + I / 16) * C;
      sblk[R + r] = (gr + I / 16) * (C / 8);
    }
    const int c_per = C / KS;
    gemm_rows<NT, NM, XJIT, PF, FS>(xrow, wq, ws, blk, sblk, kw * c_per, c_per, acc);
    if (!reduce_warps<NM, NT, KS, RW>(acc)) continue;
    const float sc = gs[e] * (FS ? 4194304.f : 256.f);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int n = t0 + i * 8 + 2 * t + (r & 1);
        if (n < n_tok) {
          const int p = lstp[le * M + n];
          const float scn = rsq != nullptr ? sc * rsqrtf(__ldcg(rsq + p / 8) * (1.f / (float)H) + 1e-5f) : sc;
#pragma unroll
          for (int q = 0; q < R; ++q) {
            const float gv = acc[q][i][r] * scn, uv = acc[R + q][i][r] * scn;
            inter[(long long)p * I + ((rg * RW + rw) * R + q) * 16 + g + (r >> 1) * 8] =
                __float2bfloat16_rn(gv / (1.f + __expf(-gv)) * uv);
          }
        }
      }
  }
}

template <int NT, int KS, bool XJIT, int R, bool PERSIST, int MINB, int STAG, int PF, int RW, bool FS = false>
__global__ void __launch_bounds__(32 * KS * RW, MINB) down_kernel(
    const __nv_bfloat16* __restrict__ a, const uint8_t* __restrict__ wq, const uint16_t* __restrict__ ws,
    const float* __restrict__ gs, const int* __restrict__ cnt, const int* __restrict__ lst,
    float* __restrict__ y, int M, int H, int I, int L, int local_start,
    const __nv_bfloat16* __restrict__ nw, float* __restrict__ ss) {
  constexpr int TT = 8 * NT;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const TileMap tm = tile_map<TT>(cnt, L);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int C = I / 64;
  const int RB = H / 16;
  const int n_rg = H / (16 * R * RW);
  const int kw = warp % KS, rw = warp / KS;
  int w, total, step;
  if (PERSIST) { w = blockIdx.x; total = tm.ntot * n_rg; step = gridDim.x; }
  else if (STAG < 0) { if ((int)blockIdx.y >= tm.ntot) return; w = blockIdx.y * n_rg + blockIdx.x; total = w + 1; step = 1; }
  else { if ((int)blockIdx.x >= tm.ntot) return; w = blockIdx.y * tm.ntot + blockIdx.x; total = w + 1; step = 1; }
#pragma unroll 1
  for (; w < total; w += step) {
    int rg, tile;
    if (STAG < 0) { tile = w / n_rg; rg = w - tile * n_rg; }
    else { rg = w / tm.ntot; tile = w - rg * tm.ntot; }
    int le, n_tok, t0;
    tile_of(tm, tile, TT, le, n_tok, t0);
    if (STAG > 0) rg = (rg + le * STAG) % n_rg;
    const int e = local_start + le;
    const __nv_bfloat16* arow[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int n = t0 + i * 8 + g;
      const int p = n < n_tok ? lst[le * M + n] : lst[le * M + t0];
      arow[i] = a + (long long)p * I + t * 16;
    }
    float acc[R][NT][4];
#pragma unroll
    for (int m = 0; m < R; ++m)
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[m][i][r] = 0.f;
    long long blk[R], sblk[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const long long gr = (long long)e * RB + (rg * RW + rw) * R + r;
      blk[r] = gr * C;
      sblk[r] = gr * (C / 8);
    }
    const int c_per = C / KS;
    gemm_rows<NT, R, XJIT, PF, FS>(arow, wq, ws, blk, sblk, kw * c_per, c_per, acc);
    if (!reduce_warps<R, NT, KS, RW>(acc)) continue;
    const float sc = gs[e] * (FS ? 4194304.f : 256.f);
    float wr[R][2];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
      for (int h = 0; h < 2; ++h) wr[q][h] = sc * (1.f + __bfloat162float(nw[((rg * RW + rw) * R + q) * 16 + g + h * 8]));
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      float part[2] = {0.f, 0.f};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int n = t0 + i * 8 + 2 * t + (r & 1);
        if (n < n_tok) {
          const int p = lst[le * M + n];
#pragma unroll
          for (int q = 0; q < R; ++q) {
            const float v = acc[q][i][r] * wr[q][r >> 1];
            y[(long long)p * H + ((rg * RW + rw) * R + q) * 16 + g + (r >> 1) * 8] = v;
            part[r & 1] += v * v;
          }
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float s = part[h];
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        const int n = t0 + i * 8 + 2 * t + h;
        if (g == 0 && n < n_tok) atomicAdd(ss + lst[le * M + n], s);
      }
    }
  }
}

@@WGDEV@@
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template <typename K>
static int persistent_grid(K kern, int threads, long long bound) {
  int dev = 0, sms = 0, occ = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, threads, 0);
  long long g = (long long)sms * (occ > 0 ? occ : 1);
  if (g > bound) g = bound;
  return (int)(g > 0 ? g : 1);
}

static long long tile_bound(int M, int L, int nt) {
  const long long T = 8 * nt;
  const long long a = (long long)L * ((M + T - 1) / T);
  const long long b = L + (8LL * M) / T;
  return a < b ? a : b;
}

template <typename K, typename... Args>
static void launch(K kern, bool persist, int threads, long long tiles, int groups, int stag, bool pdl, Args... args) {
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid;
  if (persist) grid = dim3((unsigned)persistent_grid(kern, threads, tiles * groups));
  else if (stag < 0) grid = dim3((unsigned)groups, (unsigned)tiles);
  else grid = dim3((unsigned)tiles, (unsigned)groups);
  if (!pdl) {
    kern<<<grid, threads, 0, stream>>>(args...);
    return;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, args...);
}

static bool g_fs = false;
void set_fs(int64_t v) { g_fs = v != 0; }

void gateup(torch::Tensor x, torch::Tensor wq, torch::Tensor ws, torch::Tensor gs, torch::Tensor cnt,
            torch::Tensor lst, torch::Tensor inter, int64_t local_start, int64_t nt, int64_t ks, int64_t xj,
            int64_t r, int64_t persist, int64_t stag, int64_t fr, int64_t pf, int64_t rw, torch::Tensor ids, torch::Tensor ss,
            torch::Tensor rsq, int64_t pdl) {
  const int M = x.size(0), H = x.size(1), I = inter.size(1), L = cnt.size(0);
  TORCH_CHECK(rsq.numel() == 0 || (rsq.numel() >= M && rsq.scalar_type() == torch::kFloat32), "gateup rsq");
  const float* rsqp = rsq.numel() > 0 ? rsq.data_ptr<float>() : nullptr;
  TORCH_CHECK(H % (512 * ks) == 0 && I % (16 * r * rw) == 0 && L <= 32 && (!fr || M <= 32), "bad shape");
  const int n_pairs = ids.numel();
  const long long tiles = tile_bound(M, L, nt);
  const int groups = I / (16 * r * rw);
  bool done = false;
#define OKC_GU(NT, KS, XJ, R, P, MB, ST, FRV, PFV, RWV, FSV)                                                              \
  if (!done && nt == NT && ks == KS && xj == XJ && r == R && persist == P && stag == ST && fr == FRV && pf == PFV && rw == RWV && g_fs == FSV) {      \
    launch(okc::gateup_kernel<NT, KS, XJ, R, P, MB, ST, FRV, PFV, RWV, FSV>, P, 32 * KS * RWV, tiles, groups, ST, pdl != 0,                      \
           reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (const uint8_t*)wq.data_ptr<uint8_t>(), \
           reinterpret_cast<const uint16_t*>(ws.data_ptr()), (const float*)gs.data_ptr<float>(),  \
           cnt.data_ptr<int>(), lst.data_ptr<int>(),                                               \
           reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), M, H, I, L, (int)local_start,        \
           (const int*)ids.data_ptr<int>(), n_pairs, ss.data_ptr<float>(), rsqp);                   \
    done = true;                                                                                    \
  }
@@GU@@
#undef OKC_GU
  TORCH_CHECK(done, "gateup config not instantiated");
}

void down(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor gs, torch::Tensor cnt,
          torch::Tensor lst, torch::Tensor y, int64_t local_start, int64_t nt, int64_t ks, int64_t xj,
          int64_t r, int64_t persist, int64_t stag, int64_t pf, int64_t rw, int64_t pdl, torch::Tensor nw, torch::Tensor ss) {
  const int M = lst.size(1), I = a.size(1), H = y.size(1), L = cnt.size(0);
  TORCH_CHECK(I % (512 * ks) == 0 && H % (16 * r * rw) == 0 && L <= 32, "bad shape");
  const long long tiles = tile_bound(M, L, nt);
  const int groups = H / (16 * r * rw);
  bool done = false;
#define OKC_DN(NT, KS, XJ, R, P, MB, ST, PFV, RWV, FSV)                                                              \
  if (!done && nt == NT && ks == KS && xj == XJ && r == R && persist == P && stag == ST && pf == PFV && rw == RWV && g_fs == FSV) {                       \
    launch(okc::down_kernel<NT, KS, XJ, R, P, MB, ST, PFV, RWV, FSV>, P, 32 * KS * RWV, tiles, groups, ST, pdl != 0,                           \
           reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), (const uint8_t*)wq.data_ptr<uint8_t>(), \
           reinterpret_cast<const uint16_t*>(ws.data_ptr()), (const float*)gs.data_ptr<float>(),  \
           (const int*)cnt.data_ptr<int>(), (const int*)lst.data_ptr<int>(),                       \
           y.data_ptr<float>(), M, H, I, L, (int)local_start,                                       \
           reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ss.data_ptr<float>());            \
    done = true;                                                                                    \
  }
@@DN@@
#undef OKC_DN
  TORCH_CHECK(done, "down config not instantiated");
}
@@WGHOST@@

void wg1(torch::Tensor act, torch::Tensor wq, torch::Tensor ws, torch::Tensor gs, torch::Tensor cnt,
         torch::Tensor lst, torch::Tensor out, int64_t local_start, int64_t mode, int64_t tmax, int64_t s, int64_t minb, int64_t r, int64_t comp, int64_t ng,
         int64_t H, int64_t I, torch::Tensor nw, torch::Tensor ss) {
  const int M = lst.size(1), L = cnt.size(0);
  const int rows = mode == 1 ? H : 2 * I;
  const long long bound = tile_bound(M, L, tmax / 8) * (mode == 2 ? I / 64 : rows / (64 * r));
  auto stream = at::cuda::getCurrentCUDAStream();
  bool done = false;
#define OKC_W1(MO, TM, SV, MB, RV, CO, NGV)                                                                   \
  if (!done && mode == MO && tmax == TM && s == SV && minb == MB && r == RV && comp == CO && ng == NGV) {                               \
    auto k = okc::wg1_kernel<MO, TM, SV, MB, RV, CO, NGV>;                                                      \
    const int smem = wg_smem_bytes(SV, TM, RV);                                                     \
    const int grid = wg_grid(k, smem, bound);                                                      \
    k<<<grid, 128, smem, stream>>>(                                                                \
        reinterpret_cast<const __nv_bfloat16*>(act.data_ptr()), (const uint8_t*)wq.data_ptr<uint8_t>(), \
        reinterpret_cast<const uint16_t*>(ws.data_ptr()), (const float*)gs.data_ptr<float>(),     \
        (const int*)cnt.data_ptr<int>(), (const int*)lst.data_ptr<int>(),                          \
        reinterpret_cast<float*>(out.data_ptr()), M, (int)H, (int)I, L, (int)local_start,           \
        reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), ss.data_ptr<float>());              \
    done = true;                                                                                   \
  }
@@W1@@
#undef OKC_W1
  TORCH_CHECK(done, "wg1 config not instantiated");
}

"""

CPP_SRC = r"""
#include <torch/extension.h>
void set_fs(int64_t v);
void gateup(torch::Tensor x, torch::Tensor wq, torch::Tensor ws, torch::Tensor gs, torch::Tensor cnt,
            torch::Tensor lst, torch::Tensor inter, int64_t local_start, int64_t nt, int64_t ks, int64_t xj,
            int64_t r, int64_t persist, int64_t stag, int64_t fr, int64_t pf, int64_t rw, torch::Tensor ids, torch::Tensor ss,
            torch::Tensor rsq, int64_t pdl);
void down(torch::Tensor a, torch::Tensor wq, torch::Tensor ws, torch::Tensor gs, torch::Tensor cnt,
          torch::Tensor lst, torch::Tensor y, int64_t local_start, int64_t nt, int64_t ks, int64_t xj,
          int64_t r, int64_t persist, int64_t stag, int64_t pf, int64_t rw, int64_t pdl, torch::Tensor nw, torch::Tensor ss);
""" + _WG.CPP

_EXT = None


def _fs2(lines):
    """Each OKC_GU / OKC_DN instantiation line once with the cvt scale path and once with the fast one."""
    out = []
    for ln in lines.split("\n"):
        if ln.strip():
            out += [ln[:-1] + ", false)", ln[:-1] + ", true)"]
    return "\n".join(out)


def _fs_ok(packed, sf):
    """True if the fast E4M3 scale path is exact for these NVFP4 weights: every block scale is positive,
    not NaN and normal, or (zero / subnormal) on a block whose 16 codes all have zero magnitude."""
    b = sf.view(torch.uint8)
    if bool((b >= 0x80).any()) or bool(((b & 0x7F) == 0x7F).any()):
        return False
    sub = (b & 0x78) == 0
    if bool(sub.any()):
        blocks = packed.view(torch.uint8).reshape(*b.shape, 8)
        if bool((sub & ((blocks & 0x77) != 0).any(-1)).any()):
            return False
    return True


def _fs_stats(sf):
    """(scale bytes, negative, NaN, E = 0) counts, for the prepare log."""
    b = sf.view(torch.uint8)
    return (b.numel(), int((b >= 0x80).sum()), int(((b & 0x7F) == 0x7F).sum()), int(((b & 0x78) == 0).sum()))


def _base_only(kind, have):
    """OKC_GU / OKC_DN lines, cvt scale path only, for the CFG_BASE configs that CFG does not use."""
    out = []
    for g, d in CFG_BASE.values():
        c = tuple(g) if kind == "g" else tuple(d[:8]) + (d[9],)
        if c in have:
            continue
        have.add(c)
        if kind == "g":
            out.append("OKC_GU(%d, %d, %s, %d, %s, %d, %d, %s, %d, %d, false)" % (
                c[0], c[1], "true" if c[2] else "false", c[3], "true" if c[4] else "false", c[5], c[6],
                "true" if c[8] else "false", c[7], c[9]))
        else:
            out.append("OKC_DN(%d, %d, %s, %d, %s, %d, %d, %d, %d, false)" % (
                c[0], c[1], "true" if c[2] else "false", c[3], "true" if c[4] else "false", c[5], c[6], c[7], c[8]))
    return "".join("\n" + ln for ln in out)


def _instantiations():
    gu, dn = set(), set()
    for g, d in CFG.values():
        gu.add(tuple(g))
        dn.add(tuple(d[:8]) + (d[9],))
    lines_g = "\n".join("OKC_GU(%d, %d, %s, %d, %s, %d, %d, %s, %d, %d)" % (c[0], c[1], "true" if c[2] else "false", c[3],
                                                          "true" if c[4] else "false", c[5], c[6],
                                                          "true" if c[8] else "false", c[7], c[9]) for c in sorted(gu))
    lines_d = "\n".join("OKC_DN(%d, %d, %s, %d, %s, %d, %d, %d, %d)" % (c[0], c[1], "true" if c[2] else "false", c[3],
                                                          "true" if c[4] else "false", c[5], c[6], c[7], c[8]) for c in sorted(dn))
    src = CUDA_SRC.replace("@@WGDEV@@", _WG.device_src()).replace("@@WGHOST@@", _WG.HOST)
    return (src.replace("@@GU@@", _fs2(lines_g) + _base_only("g", set(gu)))
            .replace("@@DN@@", _fs2(lines_d) + _base_only("d", set(dn)))
            .replace("@@W1@@", "\n".join("OKC_W1(%d, %d, %d, %d, %d, %d, %d)" % c for c in sorted(set(W1_INST)))))


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="okc_srv_moe", cpp_sources=CPP_SRC, cuda_sources=_instantiations(), functions=["gateup", "down", "wg1", "set_fs"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"],
            build_directory=_okc_bdir("okc_moe_"), verbose=False)
    return _EXT


@triton.jit
def _route(ids_ptr, cnt_ptr, list_ptr, ss_ptr, n_pairs, M, local_start, BLOCK: tl.constexpr):
    le = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    valid = offs < n_pairs
    if le == 0:
        tl.store(ss_ptr + offs, tl.zeros((BLOCK,), dtype=tl.float32), mask=valid)
    ids = tl.load(ids_ptr + offs, mask=valid, other=-1)
    hit = (ids == local_start + le) & valid
    hit_i = hit.to(tl.int32)
    pos = tl.cumsum(hit_i, axis=0) - 1
    tl.store(list_ptr + le * M + pos, offs, mask=hit)
    tl.store(cnt_ptr + le, tl.sum(hit_i, axis=0))


@triton.jit
def _combine(y_ptr, ss_ptr, ids_ptr, tw_ptr, out_ptr, H, local_start, local_count, eps, BH: tl.constexpr):
    """out[t, block] = sum over t's local pairs of weight * rsqrt(mean(y'^2) + eps) * y', where
    y' = y * (1 + w) and its sum of squares come from the down kernel."""
    _gdc_go()
    t = tl.program_id(0)
    hb = tl.program_id(1)
    s = tl.arange(0, 8)
    e = tl.load(ids_ptr + t * 8 + s)
    loc = (e >= local_start) & (e < local_start + local_count)
    ssq = tl.load(ss_ptr + t * 8 + s, mask=loc, other=0.0)
    w = tl.load(tw_ptr + t * 8 + s, mask=loc, other=0.0)
    coef = tl.where(loc, w * tl.rsqrt(ssq / H + eps), 0.0)
    rh = hb * BH + tl.arange(0, BH)
    yv = tl.load(y_ptr + (t * 8 + s)[:, None] * H + rh[None, :], mask=loc[:, None], other=0.0)
    acc = tl.sum(yv * coef[:, None], axis=0)
    tl.store(out_ptr + t * H + rh, acc.to(tl.bfloat16))


@triton.jit
def _combinep(y_ptr, ss_ptr, ids_ptr, tw_ptr, out_ptr, H, local_start, local_count, eps, BH: tl.constexpr):
    """_combine for a PDL launch after the down kernel: the routing (ids, weights; from the side
    stream, complete before the experts started) before griddepcontrol.wait, y and its sums after."""
    _gdc_go()
    t = tl.program_id(0)
    hb = tl.program_id(1)
    s = tl.arange(0, 8)
    e = tl.load(ids_ptr + t * 8 + s)
    loc = (e >= local_start) & (e < local_start + local_count)
    w = tl.load(tw_ptr + t * 8 + s, mask=loc, other=0.0)
    rh = hb * BH + tl.arange(0, BH)
    _gdc_wait()
    ssq = tl.load(ss_ptr + t * 8 + s, mask=loc, other=0.0)
    coef = tl.where(loc, w * tl.rsqrt(ssq / H + eps), 0.0)
    yv = tl.load(y_ptr + (t * 8 + s)[:, None] * H + rh[None, :], mask=loc[:, None], other=0.0)
    acc = tl.sum(yv * coef[:, None], axis=0)
    tl.store(out_ptr + t * H + rh, acc.to(tl.bfloat16))


MOE_PDL = {}


_SRC = {
    0: ((6, 7, 8, 15), (22, 23, 24, 31)),
    1: ((26, 27, 28, 3), (10, 11, 12, 19)),
    2: ((0, 1, 2, 9), (16, 17, 18, 25)),
    3: ((4, 5, 14, 13), (20, 21, 30, 29)),
}


def repack_codes(packed):
    """uint8 [E, R, K/2] (two E2M1 codes per byte, element 2i low) -> uint8 [E, R/16, K/64, 32, 16].
    Row block rb, K chunk c, lane (g, t) = (lane // 4, lane % 4): uint32 j holds the 8 codes of
    MMA j, k0 = 64c + 16t + 4j: register 0 = row g (k0, k0+1), 1 = row g+8 (k0, k0+1),
    2 = row g (k0+2, k0+3), 3 = row g+8 (k0+2, k0+3); low half the first of each pair. Code
    bits go to the positions _SRC gives, so each register is one or a few shifts and masks."""
    E, R, K2 = packed.shape
    K = 2 * K2
    dev = packed.device
    lut = torch.zeros((4, 2, 16), dtype=torch.int64, device=dev)
    for r in range(4):
        for h in range(2):
            for code in range(16):
                lut[r, h, code] = sum(((code >> bit) & 1) << pos for bit, pos in enumerate(_SRC[r][h]))
    out = torch.empty((E, R // 16, K // 64, 32, 16), dtype=torch.uint8, device=dev)
    for e in range(E):
        p = packed[e]
        codes = torch.stack((p & 0xF, p >> 4), dim=-1).reshape(R, K).long()
        c = codes.view(R // 16, 2, 8, K // 64, 4, 4, 4).permute(0, 3, 2, 4, 5, 1, 6)
        word = torch.zeros(c.shape[:5], dtype=torch.int64, device=dev)
        for r in range(4):
            for h in range(2):
                word += lut[r, h][c[..., r % 2, 2 * (r // 2) + h]]
        byt = torch.stack([(word >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
        out[e] = byt.reshape(R // 16, K // 64, 32, 16)
    return out


def repack_scales(sf):
    """E4M3 [E, R, K/16] -> uint16 [E, R/16, K/512, 32, 8]: lane (g, t), chunk group q, entry i
    (chunk 8q + i) holds the scale of K block 4(8q+i) + t for row 16rb+g (low byte) and
    row 16rb+g+8 (high byte)."""
    E, R, KS = sf.shape
    b = sf.view(torch.uint8).view(E, R // 16, 2, 8, KS // 32, 8, 4)
    b = b.permute(0, 1, 4, 3, 6, 5, 2).contiguous()
    return b.view(torch.uint16).reshape(E, R // 16, KS // 32, 32, 8)


CFG = {
    1: ((1, 8, 0, 1, 1, 2, -1, 4, 1, 1), (1, 4, 0, 1, 1, 0, -1, 4, 0, 1, 0)),
    8: ((1, 2, 1, 1, 1, 10, 0, 4, 1, 1), (1, 4, 1, 2, 1, 5, 0, 4, 0, 1, 0)),
    16: ((1, 2, 1, 1, 1, 10, 0, 4, 1, 1), (1, 2, 1, 2, 1, 10, 0, 4, 0, 1, 0)),
    32: ((1, 2, 1, 1, 1, 10, 0, 4, 1, 1), (1, 4, 1, 2, 1, 5, 0, 4, 0, 1, 0)),
    128: ((2, 2, 0, 1, 1, 6, 0, 4, 0, 1), (2, 2, 0, 2, 1, 6, 0, 4, 0, 1, 0)),
    256: ((2, 2, 0, 1, 1, 6, 0, 4, 0, 1), (2, 2, 0, 2, 1, 6, 0, 4, 0, 1, 0)),
}

CFG_BASE = {
    1: ((1, 4, 0, 1, 1, 5, -1, 4, 1, 1), (1, 8, 0, 1, 1, 0, -1, 4, 0, 1, 0)),
    8: ((1, 2, 0, 1, 0, 10, -1, 4, 1, 1), (1, 4, 0, 1, 0, 0, -1, 4, 0, 1, 0)),
    16: ((1, 2, 1, 1, 1, 10, 0, 4, 1, 1), (1, 4, 1, 1, 1, 0, 0, 4, 0, 1, 0)),
    32: ((1, 2, 1, 1, 1, 10, 0, 4, 1, 1), (1, 2, 1, 2, 1, 10, 0, 4, 0, 1, 0)),
}


@triton.jit
def _perm_k(x_ptr, out_ptr, H, BLOCK: tl.constexpr):
    """out[m, 64c + 16j + kk] = x[m, 64c + 16t + 4j + r], kk = 2t + (r & 1) + 8 (r >> 1): the
    activations in the weights' logical K order inside each 64-chunk (for wgmma's B operand)."""
    m = tl.program_id(0)
    L = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    c = L // 64
    l = L % 64
    j = l // 16
    kk = l % 16
    t = (kk % 8) // 2
    r = (kk % 2) + 2 * (kk // 8)
    src = c * 64 + 16 * t + 4 * j + r
    v = tl.load(x_ptr + m * H + src)
    tl.store(out_ptr + m * H + L, v)


@triton.jit
def _silu_mul(g_ptr, cnt_ptr, lst_ptr, out_ptr, M, I: tl.constexpr, BLOCK: tl.constexpr):
    """inter[p, 64c + perm(a)] = silu(G[p, n]) * G[p, I + n], n = 64c + a, for this expert's pairs."""
    le = tl.program_id(0)
    n = tl.program_id(1)
    if n < tl.load(cnt_ptr + le):
        p = tl.load(lst_ptr + le * M + n).to(tl.int64)
        L = tl.arange(0, BLOCK)
        c = L // 64
        l = L % 64
        j = l // 16
        kk = l % 16
        t = (kk % 8) // 2
        r = (kk % 2) + 2 * (kk // 8)
        src = c * 64 + 16 * t + 4 * j + r
        gv = tl.load(g_ptr + p * (2 * I) + src)
        uv = tl.load(g_ptr + p * (2 * I) + I + src)
        v = gv / (1.0 + tl.exp(-gv)) * uv
        tl.store(out_ptr + p * I + L, v.to(tl.bfloat16))


W1_CFG = {128: ((32, 8, 3, 2, 40, 16), (32, 8, 3, 2, 40, 16)), 256: ((32, 8, 3, 2, 40, 16), (32, 8, 3, 2, 40, 16))}
W1_INST = []
FUSE_SILU = True
for _a, _b in W1_CFG.values():
    W1_INST += [(2 if FUSE_SILU else 0,) + _a, (1,) + _b]


def _cfg(m):
    keys = sorted(CFG)
    for k in keys:
        if m <= k:
            return CFG[k]
    return CFG[keys[-1]]


_INV = {}


def _inv_freq(theta, d, device):
    """RoPE inverse frequencies, as SGLang's RotaryEmbedding computes them, cached per theta."""
    key = (theta, d, str(device))
    if key not in _INV:
        _INV[key] = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
    return _INV[key]


@triton.jit
def _prep(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, q8_ptr, inv_ptr, eps, ss_ptr,
          HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, ROPE: tl.constexpr, ZSS: tl.constexpr):
    """One token: q, k = rope(rmsnorm(.)) (no weight), q -> FP8 for FA3; k / k_scale and
    v / v_scale -> FP8 at the token's cache row. ZSS: also zeroes the token's slot of the deferred
    pre-expert norm's sum of squares (the pooler's epilogue adds into it later)."""
    t = tl.program_id(0)
    if ZSS:
        tl.store(ss_ptr + t, 0.0)
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    row = qkv_ptr + t * W
    i2 = tl.arange(0, D // 2)
    if ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        inv = tl.load(inv_ptr + i2)
        ang = pos * inv
        cs = tl.cos(ang)
        sn = tl.sin(ang)
    hq = tl.arange(0, HQ)
    qe = tl.load(row + hq[:, None] * D + 2 * i2[None, :]).to(tl.float32)
    qo = tl.load(row + hq[:, None] * D + 2 * i2[None, :] + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D + eps)
    qe = qe * r[:, None]
    qo = qo * r[:, None]
    if ROPE:
        qe, qo = qe * cs[None, :] - qo * sn[None, :], qe * sn[None, :] + qo * cs[None, :]
    qbase = q8_ptr + t * HQ * D + hq[:, None] * D + 2 * i2[None, :]
    tl.store(qbase, qe.to(tl.float8e4nv))
    tl.store(qbase + 1, qo.to(tl.float8e4nv))
    hk = tl.arange(0, HKV)
    ke = tl.load(row + HQ * D + hk[:, None] * D + 2 * i2[None, :]).to(tl.float32)
    ko = tl.load(row + HQ * D + hk[:, None] * D + 2 * i2[None, :] + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / D + eps)
    ke = ke * r[:, None]
    ko = ko * r[:, None]
    if ROPE:
        ke, ko = ke * cs[None, :] - ko * sn[None, :], ke * sn[None, :] + ko * cs[None, :]
    ksc = 1.0 / tl.load(ks_ptr)
    vsc = 1.0 / tl.load(vs_ptr)
    loc = tl.load(loc_ptr + t)
    kb = kc_ptr + loc * HKV * D + hk[:, None] * D + 2 * i2[None, :]
    tl.store(kb, (ke * ksc).to(tl.float8e4nv))
    tl.store(kb + 1, (ko * ksc).to(tl.float8e4nv))
    hv = tl.arange(0, HKV * D)
    v = tl.load(row + (HQ + HKV) * D + hv).to(tl.float32)
    tl.store(vc_ptr + loc * HKV * D + hv, (v * vsc).to(tl.float8e4nv))


@triton.jit
def _prepp(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, q8_ptr, inv_ptr, eps, ss_ptr,
           HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, ROPE: tl.constexpr, ZSS: tl.constexpr):
    """_prep for a PDL launch after the qkv projection: positions, rotary angles, cache rows and
    scales before griddepcontrol.wait, the projection's row after it (same arithmetic as _prep)."""
    _gdc_go()
    t = tl.program_id(0)
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    row = qkv_ptr + t * W
    i2 = tl.arange(0, D // 2)
    if ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        inv = tl.load(inv_ptr + i2)
        ang = pos * inv
        cs = tl.cos(ang)
        sn = tl.sin(ang)
    ksc = 1.0 / tl.load(ks_ptr)
    vsc = 1.0 / tl.load(vs_ptr)
    loc = tl.load(loc_ptr + t)
    if ZSS:
        tl.store(ss_ptr + t, 0.0)
    _gdc_wait()
    hq = tl.arange(0, HQ)
    qe = tl.load(row + hq[:, None] * D + 2 * i2[None, :]).to(tl.float32)
    qo = tl.load(row + hq[:, None] * D + 2 * i2[None, :] + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D + eps)
    qe = qe * r[:, None]
    qo = qo * r[:, None]
    if ROPE:
        qe, qo = qe * cs[None, :] - qo * sn[None, :], qe * sn[None, :] + qo * cs[None, :]
    qbase = q8_ptr + t * HQ * D + hq[:, None] * D + 2 * i2[None, :]
    tl.store(qbase, qe.to(tl.float8e4nv))
    tl.store(qbase + 1, qo.to(tl.float8e4nv))
    hk = tl.arange(0, HKV)
    ke = tl.load(row + HQ * D + hk[:, None] * D + 2 * i2[None, :]).to(tl.float32)
    ko = tl.load(row + HQ * D + hk[:, None] * D + 2 * i2[None, :] + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / D + eps)
    ke = ke * r[:, None]
    ko = ko * r[:, None]
    if ROPE:
        ke, ko = ke * cs[None, :] - ko * sn[None, :], ke * sn[None, :] + ko * cs[None, :]
    kb = kc_ptr + loc * HKV * D + hk[:, None] * D + 2 * i2[None, :]
    tl.store(kb, (ke * ksc).to(tl.float8e4nv))
    tl.store(kb + 1, (ko * ksc).to(tl.float8e4nv))
    hv = tl.arange(0, HKV * D)
    v = tl.load(row + (HQ + HKV) * D + hv).to(tl.float32)
    tl.store(vc_ptr + loc * HKV * D + hv, (v * vsc).to(tl.float8e4nv))


PREP_PDL = {}


def _prep_any(T, *args, **kw):
    if PREP_PDL.get(p3_bucket(T), False) and _GDC_OK:
        _prepp[(T,)](*args, **kw, launch_pdl=True)
    else:
        _prep[(T,)](*args, **kw)


@triton.jit
def _attn_split(q_ptr, kc_ptr, vc_ptr, pt_ptr, seqlen_ptr, ks_ptr, vs_ptr,
                part_o_ptr, part_m_ptr, part_l_ptr,
                sm_scale, max_pages, n_split, keys_per_split, window,
                L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
                BN: tl.constexpr, MQ: tl.constexpr, F32: tl.constexpr,
                FP8DOT: tl.constexpr = False, PREPAGE: tl.constexpr = False):
    """One (request b, kv head h, split s): queries [L tokens x G heads] (G = HQ / HKV) against
    keys [lo, hi) of this split. Writes the unnormalized partial output and its running max
    and sum (log-sum-exp pieces) for the combine kernel."""
    _gdc_go()
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    G: tl.constexpr = HQ // HKV
    seqlen = tl.load(seqlen_ptr + b)
    start = 0
    if window > 0:
        start = tl.maximum(seqlen - L - window + 1, 0)
    lo = start + s * keys_per_split
    hi = tl.minimum(lo + keys_per_split, seqlen)
    r = tl.arange(0, MQ)
    j = r // G
    g = r % G
    r_ok = r < L * G
    dd = tl.arange(0, D)
    qv = tl.load(q_ptr + ((b * L + j) * HQ + h * G + g)[:, None] * D + dd[None, :], mask=r_ok[:, None], other=0.0)
    qf = qv.to(tl.float32)
    ksc = tl.load(ks_ptr)
    vsc = tl.load(vs_ptr)
    qpos = seqlen - L + j
    m_i = tl.full((MQ,), -float("inf"), tl.float32)
    l_i = tl.zeros((MQ,), tl.float32)
    acc = tl.zeros((MQ, D), tl.float32)
    scale = sm_scale * 1.4426950408889634 * ksc
    if PREPAGE:
        kn0 = lo + tl.arange(0, BN)
        page_nx = tl.load(pt_ptr + b * max_pages + kn0 // PAGE, mask=kn0 < hi, other=0)
    for n0 in range(lo, hi, BN):
        kn = n0 + tl.arange(0, BN)
        k_ok = kn < hi
        if PREPAGE:
            page = page_nx
            kn2 = kn + BN
            page_nx = tl.load(pt_ptr + b * max_pages + kn2 // PAGE, mask=kn2 < hi, other=0)
        else:
            page = tl.load(pt_ptr + b * max_pages + kn // PAGE, mask=k_ok, other=0)
        row = page.to(tl.int64) * PAGE + kn % PAGE
        kv = tl.load(kc_ptr + (row * HKV + h)[:, None] * D + dd[None, :], mask=k_ok[:, None], other=0.0)
        kf = kv.to(tl.float32)
        if F32:
            sc = tl.dot(qf, tl.trans(kf), input_precision="ieee")
        elif FP8DOT:
            sc = tl.dot(qv, tl.trans(kv))
        else:
            sc = tl.dot(qv.to(tl.bfloat16), tl.trans(kv.to(tl.bfloat16)))
        sc = sc * scale
        ok = k_ok[None, :] & (kn[None, :] <= qpos[:, None])
        if window > 0:
            ok = ok & (kn[None, :] > qpos[:, None] - window)
        sc = tl.where(ok, sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(sc - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vv = tl.load(vc_ptr + (row * HKV + h)[:, None] * D + dd[None, :], mask=k_ok[:, None], other=0.0)
        if F32:
            acc = acc * alpha[:, None] + tl.dot(p, vv.to(tl.float32), input_precision="ieee")
        elif FP8DOT:
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), vv)
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vv.to(tl.bfloat16))
        m_i = m_new
    acc = acc * vsc
    base = ((b * L + j) * HQ + h * G + g) * n_split + s
    tl.store(part_o_ptr + base[:, None] * D + dd[None, :], acc, mask=r_ok[:, None])
    tl.store(part_m_ptr + base, m_i, mask=r_ok)
    tl.store(part_l_ptr + base, l_i, mask=r_ok)


@triton.jit
def _combine_gate(part_o_ptr, part_m_ptr, part_l_ptr, gate_ptr, gate_stride, out_ptr, eps, n_split,
                  HQ: tl.constexpr, D: tl.constexpr, NS: tl.constexpr):
    """One (token t, query head): merge the splits, then out = rmsnorm(attn) * sigmoid(gate)."""
    _gdc_go()
    t = tl.program_id(0)
    hh = tl.program_id(1)
    sidx = tl.arange(0, NS)
    s_ok = sidx < n_split
    base = (t * HQ + hh) * n_split
    m = tl.load(part_m_ptr + base + sidx, mask=s_ok, other=-float("inf"))
    l = tl.load(part_l_ptr + base + sidx, mask=s_ok, other=0.0)
    mx = tl.max(m, 0)
    w = tl.where(m == -float("inf"), 0.0, tl.exp2(m - mx))
    den = tl.sum(l * w, 0)
    dd = tl.arange(0, D)
    o = tl.load(part_o_ptr + (base + sidx)[:, None] * D + dd[None, :], mask=s_ok[:, None], other=0.0)
    a = tl.sum(o * w[:, None], 0) / den
    a = a.to(tl.bfloat16).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, 0) / D + eps)
    gt = tl.load(gate_ptr + t * gate_stride + hh * D + dd).to(tl.float32)
    o = a / (1.0 + tl.exp(-gt))
    tl.store(out_ptr + (t * HQ + hh) * D + dd, o.to(tl.bfloat16))


@triton.jit
def _combine_gatep(part_o_ptr, part_m_ptr, part_l_ptr, gate_ptr, gate_stride, out_ptr, eps, n_split,
                   HQ: tl.constexpr, D: tl.constexpr, NS: tl.constexpr):
    """_combine_gate for a PDL launch after the attention kernel: griddepcontrol.wait first, then the gate
    (from the qkv projection) and the splits (audit2: the gate used to be loaded before the wait)."""
    _gdc_go()
    t = tl.program_id(0)
    hh = tl.program_id(1)
    dd = tl.arange(0, D)
    _gdc_wait()
    gt = tl.load(gate_ptr + t * gate_stride + hh * D + dd).to(tl.float32)
    sidx = tl.arange(0, NS)
    s_ok = sidx < n_split
    base = (t * HQ + hh) * n_split
    m = tl.load(part_m_ptr + base + sidx, mask=s_ok, other=-float("inf"))
    l = tl.load(part_l_ptr + base + sidx, mask=s_ok, other=0.0)
    mx = tl.max(m, 0)
    w = tl.where(m == -float("inf"), 0.0, tl.exp2(m - mx))
    den = tl.sum(l * w, 0)
    o = tl.load(part_o_ptr + (base + sidx)[:, None] * D + dd[None, :], mask=s_ok[:, None], other=0.0)
    a = tl.sum(o * w[:, None], 0) / den
    a = a.to(tl.bfloat16).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, 0) / D + eps)
    o = a / (1.0 + tl.exp(-gt))
    tl.store(out_ptr + (t * HQ + hh) * D + dd, o.to(tl.bfloat16))


CG_PDL = {}


def _cg_ref(po, pm, pl, gate, eps):
    """Torch reference of _combine_gate: merge the splits, BF16, RMS norm (no weight), times sigmoid(gate)."""
    T, hq, ns, d = po.shape
    mx = pm.max(dim=2, keepdim=True).values
    w = torch.where(pm == float("-inf"), torch.zeros_like(pm), torch.exp2(pm - mx))
    den = (pl * w).sum(2, keepdim=True)
    a = ((po * w[..., None]).sum(2) / den).bfloat16().float()
    a = a * torch.rsqrt((a * a).mean(-1, keepdim=True) + eps)
    g = gate.float().reshape(T, hq, d)
    return (a / (1.0 + torch.exp(-g))).bfloat16().reshape(T, hq * d)


_CG_JOIN = []


def _cg_join():
    while _CG_JOIN:
        torch.cuda.current_stream().wait_stream(_CG_JOIN.pop())


def _cg(path, po, pm, pl, gate, out, eps, ns, hq, d):
    _cg_join()
    T = out.shape[0]
    nw = 1
    if _GDC_OK and CG_PDL.get((path, p3_bucket(T)), False):
        _combine_gatep[(T, hq)](po, pm, pl, gate, gate.stride(0), out, eps, ns, HQ=hq, D=d,
                                NS=max(2, triton.next_power_of_2(ns)), num_warps=nw, launch_pdl=True)
    else:
        _combine_gate[(T, hq)](po, pm, pl, gate, gate.stride(0), out, eps, ns, HQ=hq, D=d,
                               NS=max(2, triton.next_power_of_2(ns)), num_warps=nw)


def attention(q8, k_cache, v_cache, page_table, cache_seqlens, k_scale, v_scale, gate, cfg, max_keys,
              eps, F32=False, BN=64, NW=4, NSTAGE=1, TARGET=528, BOTH=False, FP8DOT=False, PREPAGE=False):
    """q8 [T, HQ, D] (FP8 or float), gate [T, HQ*D] view; returns [T, HQ*D] BF16."""
    batch, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    window = cfg["window"]
    page = cfg["page_size"]
    keys = min(max_keys, window + L - 1) if window else max_keys
    ns = max(1, min(max(1, TARGET // (batch * (1 if BOTH else hkv))), triton.cdiv(keys, 128)))
    per = triton.cdiv(triton.cdiv(keys, ns), BN) * BN
    ns = triton.cdiv(keys, per)
    T = batch * L
    dev = q8.device
    po = torch.empty((T, hq, ns, d), dtype=torch.float32, device=dev)
    pm = torch.empty((T, hq, ns), dtype=torch.float32, device=dev)
    pl = torch.empty((T, hq, ns), dtype=torch.float32, device=dev)
    MQ = max(16, triton.next_power_of_2(L * (hq // hkv)))
    _attn_split[(batch, hkv, ns)](q8, k_cache, v_cache, page_table, cache_seqlens, k_scale, v_scale, po, pm, pl,
                                  cfg["sm_scale"] * cfg["qk_scale_factor"], page_table.shape[1], ns, per, window,
                                  L=L, HQ=hq, HKV=hkv, D=d, PAGE=page, BN=BN, MQ=MQ, F32=F32, num_warps=NW,
                                  num_stages=NSTAGE, FP8DOT=FP8DOT, PREPAGE=PREPAGE)
    out = torch.empty((T, hq * d), dtype=torch.bfloat16, device=dev)
    _cg("split", po, pm, pl, gate, out, eps, ns, hq, d)
    return out


p3_KEEP_PLAIN = True
p3_KEEP_WT = True

p3_CUDA_V3 = r"""

#include <cuda_bf16.h>
#include <stdint.h>
#include <cooperative_groups.h>

namespace okc3 {
namespace cg = cooperative_groups;

__device__ __forceinline__ void mma_bf16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 r;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldx(const void* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ float ldx1f(const __nv_bfloat16* p) {
  unsigned short r;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(r) : "l"(p) : "memory");
  return __uint_as_float((uint32_t)r << 16);
}

__device__ __forceinline__ uint32_t dec_pair(uint32_t aw, uint32_t sel, uint32_t ns, uint32_t scale) {
  const uint32_t v = __byte_perm(aw, 0u, sel) | (ns & 0x87008700u);
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(scale));
  return r;
}

template <int COMP>
__device__ __forceinline__ void decode(const uint4* q, uint32_t a[16], uint32_t scale) {
  if constexpr (!COMP) {
#pragma unroll
    for (int j = 0; j < 4; ++j) { a[4 * j] = q[j].x; a[4 * j + 1] = q[j].y; a[4 * j + 2] = q[j].z; a[4 * j + 3] = q[j].w; }
  } else {
    const uint32_t A[8] = {q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w};
    const uint32_t Nw[4] = {q[2].x, q[2].y, q[2].z, q[2].w};
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      const uint32_t n = Nw[p >> 2];
      const int sl = p & 3;
      const uint32_t ns = sl == 0 ? n : sl == 1 ? (n << 8) : sl == 2 ? (n << 4) : __funnelshift_r(n, n, 4);
      a[p] = dec_pair(A[p >> 1], (p & 1) ? 0x4342u : 0x4140u, ns, scale);
    }
  }
}

__device__ __forceinline__ void topk8_warp(const float* __restrict__ lg, const float* __restrict__ bias, int ls,
                                           int* __restrict__ ids, int* __restrict__ lid, float* __restrict__ tw,
                                           float mult, float eps, int lane) {
  const float4 v0 = __ldcg(reinterpret_cast<const float4*>(lg + lane * 8));
  const float4 v1 = __ldcg(reinterpret_cast<const float4*>(lg + lane * 8 + 4));
  const float xv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  float sc[8], b[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    sc[q] = 1.0f / (1.0f + __expf(-xv[q] * mult));
    b[q] = sc[q] + __ldg(bias + lane * 8 + q);
  }
  int sel = 0;
  float sv = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float m = b[0];
    int idx = lane * 8;
#pragma unroll
    for (int q = 1; q < 8; ++q)
      if (b[q] > m) { m = b[q]; idx = lane * 8 + q; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, m, off);
      const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
      if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
    }
    float mine = 0.f;
#pragma unroll
    for (int q = 0; q < 8; ++q)
      if (lane * 8 + q == idx) { mine = sc[q]; b[q] = -INFINITY; }
    const float v = __shfl_sync(0xffffffffu, mine, idx >> 3);
    if (lane == i) { sel = idx; sv = v; }
  }
  float tot = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) tot += __shfl_sync(0xffffffffu, sv, k);
  if (lane < 8) {
    ids[lane] = sel;
    lid[lane] = (sel - ls + 256) % 256;
    tw[lane] = sv / (tot + eps);
  }
}
__device__ __forceinline__ uint2 ldw2(const void* p) {
  uint2 r;
  asm("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

template <int NT, int COMP, int R, int RPW, int RT = 0>
__global__ void __launch_bounds__(((NT * RPW == 1 && R <= 4 && COMP != 2) ? 512 : (RPW == 2 && COMP) ? 128 : 256) + (COMP == 1 ? 32 : 0)) cproj_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const int2* __restrict__ exc,
    const int* __restrict__ eptr, __nv_bfloat16* __restrict__ out, int M, int N, int K, int KS, int RW, int KZ,
    uint32_t scale, int PF, const float* __restrict__ ow, float* __restrict__ ssq,
    const float* __restrict__ wr, float* __restrict__ lg, unsigned* __restrict__ cnt, const float* __restrict__ rbias,
    const int* __restrict__ lsp, int* __restrict__ ids, int* __restrict__ lidp, float* __restrict__ twp,
    float rmult, float reps) {
  constexpr int NP = COMP == 1 ? 3 : COMP == 2 ? 8 : 4;
  constexpr int XD = (RT || NT >= 4 || R % 4 || (NT == 2 && COMP != 2)) ? 2 : 4;
  constexpr int EW = COMP == 1 ? 1 : 0;
  constexpr int TS = RPW * NT * 4 * 32;
  if constexpr (!RT) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool ewarp = EW && warp == KS * RW;
  const int kw = ewarp ? 0 : warp % KS, rw = ewarp ? 0 : warp / KS;
  const int g = lane >> 2, t = lane & 3;
  const int rb0 = (blockIdx.y * RW + rw) * RPW;
  const int kz = blockIdx.z;
  const int t0 = blockIdx.x * 8 * NT;
  const int C = K / 64;
  const int units = KZ * KS, unit = kz * KS + kw;
  const int cb = unit * C / units, ce = (unit + 1) * C / units;
  const int c_per = ce - cb;
  if (KZ > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  extern __shared__ float sm[];

  float acc[RPW][NT][4];
#pragma unroll
  for (int p = 0; p < RPW; ++p)
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[p][i][r] = 0.f;
  float racc = 0.f;

  if (!ewarp) {
    const uint8_t* wp = w + ((long long)rb0 * C + cb) * (NP * 512) + lane * 16;
    uint4 q[R][RPW][NP];
    const int last = c_per - 1;
    auto loadw = [&](int c, int b) {
      c = c < last ? c : last;
#pragma unroll
      for (int p = 0; p < RPW; ++p)
#pragma unroll
        for (int j = 0; j < NP; ++j) q[b][p][j] = ldw(wp + ((long long)p * C + c) * (NP * 512) + j * 512);
    };
    const float* wrp = wr + (RT ? (long long)blockIdx.y * K + cb * 64 + 16 * t + 2 * g : 0);
    uint2 wq[RT ? R : 1];
    auto loadr = [&](int c, int b) {
      if constexpr (RT) {
        c = c < last ? c : last;
        wq[b] = ldw2(wrp + c * 64);
      }
    };
#pragma unroll
    for (int b = 0; b < R - 1; ++b) {
      loadw(b, b);
      loadr(b, b);
    }
    auto l2pf = [&](int c0, int c1) {
      c1 = c1 < c_per ? c1 : c_per;
      if (lane == 0 && c1 > c0) {
#pragma unroll
        for (int p = 0; p < RPW; ++p)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n"
                       :: "l"(wp - lane * 16 + ((long long)p * C + c0) * (NP * 512)), "r"((c1 - c0) * NP * 512) : "memory");
      }
    };
    if (PF > 0) l2pf(R - 1, PF + R);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const __nv_bfloat16* xp[NT];
    uint4 xv[XD][NT][2];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int n = t0 + i * 8 + g;
      xp[i] = x + (long long)(n < M ? n : M - 1) * K + t * 16 + cb * 64;
    }
    auto loadx = [&](int c, int b) {
      c = c < last ? c : last;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        xv[b][i][0] = ldx(xp[i] + c * 64);
        xv[b][i][1] = ldx(xp[i] + c * 64 + 8);
      }
    };
#pragma unroll
    for (int b = 0; b < XD - 1; ++b) loadx(b, b);

    for (int c4 = 0; c4 < c_per; c4 += R) {
      if (PF > 0) l2pf(c4 + PF + R, c4 + PF + 2 * R);
#pragma unroll
      for (int u = 0; u < R; ++u) {
        if (c4 + u >= c_per) break;
        loadw(c4 + u + R - 1, (u + R - 1) % R);
        loadr(c4 + u + R - 1, (u + R - 1) % R);
        loadx(c4 + u + XD - 1, (u + XD - 1) % XD);
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
#pragma unroll
          for (int hl = 0; hl < (COMP == 2 ? 2 : 1); ++hl) {
            uint32_t a[16];
            decode<COMP == 1>(q[u][p] + hl * 4, a, scale);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                const uint4& v = xv[u % XD][i][j >> 1];
                mma_bf16(acc[p][i], a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3], (j & 1) ? v.z : v.x, (j & 1) ? v.w : v.y);
              }
            }
          }
        }
        if constexpr (RT) {
          const uint4& xa = xv[u % XD][0][0];
          const uint4& xb = xv[u % XD][0][1];
          const uint32_t xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
          for (int gg = 0; gg < 8; ++gg) {
            const uint32_t w0 = __shfl_sync(0xffffffffu, wq[u % R].x, gg * 4 + t);
            const uint32_t w1 = __shfl_sync(0xffffffffu, wq[u % R].y, gg * 4 + t);
            racc = fmaf(__uint_as_float(xs[gg] << 16), __uint_as_float(w0), racc);
            racc = fmaf(__uint_as_float(xs[gg] & 0xffff0000u), __uint_as_float(w1), racc);
          }
        }
      }
    }
    if constexpr (RT) {
      racc += __shfl_xor_sync(0xffffffffu, racc, 1);
      racc += __shfl_xor_sync(0xffffffffu, racc, 2);
    }
  }

  const int nslots = KS - 1 + EW;
  if (nslots > 0) {
    if (!ewarp && kw > 0) {
      float* red = sm + (rw * nslots + kw - 1) * TS;
#pragma unroll
      for (int p = 0; p < RPW; ++p)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int r = 0; r < 4; ++r) red[((p * NT + i) * 4 + r) * 32 + lane] = acc[p][i][r];
    }
    if (ewarp) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const int k0 = (kz * KS * C / units) * 64, k1 = ((kz * KS + KS) * C / units) * 64;
      for (int rwi = 0; rwi < RW; ++rwi) {
        float ea[RPW][NT][4];
#pragma unroll
        for (int p = 0; p < RPW; ++p)
#pragma unroll
          for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) ea[p][i][r] = 0.f;
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
          const int rb = (blockIdx.y * RW + rwi) * RPW + p;
          const int es = eptr[rb], ee = eptr[rb + 1];
          for (int base = es; base < ee; base += 32) {
            const int idx = base + lane;
            int2 ent = make_int2(0, 0);
            bool mine = false;
            if (idx < ee) {
              ent = __ldg(exc + idx);
              const int kk = ent.x & 0xFFFF;
              mine = kk >= k0 && kk < k1;
            }
            unsigned bal = __ballot_sync(0xffffffffu, mine);
            while (bal) {
              const int src = __ffs(bal) - 1;
              bal &= bal - 1;
              const int ex = __shfl_sync(0xffffffffu, ent.x, src);
              const int ey = __shfl_sync(0xffffffffu, ent.y, src);
              const int r = ex >> 16, kk = ex & 0xFFFF;
              if (g == (r & 7)) {
                const float wv = __uint_as_float(((uint32_t)ey & 0xFFFFu) << 16);
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                  for (int j = 0; j < 2; ++j) {
                    const int n = t0 + i * 8 + 2 * t + j;
                    const float v = n < M ? ldx1f(x + (long long)n * K + kk) * wv : 0.f;
                    if (r >> 3) ea[p][i][2 + j] += v; else ea[p][i][j] += v;
                  }
              }
            }
          }
        }
        float* red = sm + (rwi * nslots + KS - 1) * TS;
#pragma unroll
        for (int p = 0; p < RPW; ++p)
#pragma unroll
          for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) red[((p * NT + i) * 4 + r) * 32 + lane] = ea[p][i][r];
      }
    }
    if constexpr (RT) {
      if (!ewarp && t == 0) sm[RW * nslots * TS + kw * 8 + g] = racc;
    }
    __syncthreads();
    if (!ewarp && kw == 0) {
      for (int sl = 0; sl < nslots; ++sl) {
        const float* red = sm + (rw * nslots + sl) * TS;
#pragma unroll
        for (int p = 0; p < RPW; ++p)
#pragma unroll
          for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[p][i][r] += red[((p * NT + i) * 4 + r) * 32 + lane];
      }
    }
  }
  if (KZ > 1) {
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = (int)cluster.block_rank();
    float* cred = sm + RW * nslots * TS;
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    if (rank > 0 && kw == 0 && !ewarp) {
      float* dst = cluster.map_shared_rank(cred, 0) + ((rank - 1) * RW + rw) * TS;
#pragma unroll
      for (int p = 0; p < RPW; ++p)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int r = 0; r < 4; ++r) dst[((p * NT + i) * 4 + r) * 32 + lane] = acc[p][i][r];
    }
    cluster.sync();
    if (rank > 0) return;
    if (kw == 0 && !ewarp) {
      for (int z = 0; z < KZ - 1; ++z) {
        const float* src = cred + (z * RW + rw) * TS;
#pragma unroll
        for (int p = 0; p < RPW; ++p)
#pragma unroll
          for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[p][i][r] += src[((p * NT + i) * 4 + r) * 32 + lane];
      }
    }
  }
  auto pool_epilogue = [&]() {
  if constexpr (COMP != 2) {
    if (ssq != nullptr) {
      float sq[NT][2];
#pragma unroll
      for (int i = 0; i < NT; ++i) sq[i][0] = sq[i][1] = 0.f;
#pragma unroll
      for (int p = 0; p < RPW; ++p) {
        const int row0 = (rb0 + p) * 16;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int n = t0 + i * 8 + 2 * t;
            const int o = row0 + g + h * 8;
            const float wv = __ldg(ow + o);
            const float e0 = __bfloat162float(__float2bfloat16_rn(acc[p][i][h * 2]));
            const float e1 = __bfloat162float(__float2bfloat16_rn(acc[p][i][h * 2 + 1]));
            if (n < M) { out[(long long)n * N + o] = __float2bfloat16_rn(e0 * wv); sq[i][0] += e0 * e0; }
            if (n + 1 < M) { out[(long long)(n + 1) * N + o] = __float2bfloat16_rn(e1 * wv); sq[i][1] += e1 * e1; }
          }
      }
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float s = sq[i][j];
          s += __shfl_xor_sync(0xffffffffu, s, 4);
          s += __shfl_xor_sync(0xffffffffu, s, 8);
          s += __shfl_xor_sync(0xffffffffu, s, 16);
          const int n = t0 + i * 8 + 2 * t + j;
          if (g == 0 && n < M) atomicAdd(ssq + n, s);
        }
      return;
    }
  }
#pragma unroll
  for (int p = 0; p < RPW; ++p) {
    const int row0 = (rb0 + p) * 16;
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = t0 + i * 8 + 2 * t;
        const int o = row0 + g + h * 8;
        if constexpr (COMP == 2) {
          float* of = reinterpret_cast<float*>(out);
          if (n < M) of[(long long)n * N + o] = acc[p][i][h * 2];
          if (n + 1 < M) of[(long long)(n + 1) * N + o] = acc[p][i][h * 2 + 1];
        } else {
          if (n < M) out[(long long)n * N + o] = __float2bfloat16_rn(acc[p][i][h * 2]);
          if (n + 1 < M) out[(long long)(n + 1) * N + o] = __float2bfloat16_rn(acc[p][i][h * 2 + 1]);
        }
      }
  }
  };
  if constexpr (RT) {
    const float* rsm = sm + RW * nslots * TS;
    unsigned* flag = reinterpret_cast<unsigned*>(sm + RW * nslots * TS + 8 * KS);
    if (!ewarp && kw == 0) {
      if (t == 0 && t0 + g < M) {
        float sl = 0.f;
        for (int k = 0; k < KS; ++k) sl += rsm[k * 8 + g];
        lg[(long long)(t0 + g) * gridDim.y + blockIdx.y] = sl;
      }
      __threadfence();
      __syncwarp();
      unsigned old = 0u;
      if (lane == 0) old = atomicInc(cnt, gridDim.y - 1);
      pool_epilogue();
      if (lane == 0) *flag = (old == gridDim.y - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (*flag) {
      __threadfence();
      const int ls = __ldg(lsp);
      for (int n = warp; n < M; n += (int)(blockDim.x >> 5))
        topk8_warp(lg + (long long)n * gridDim.y, rbias, ls, ids + n * 8, lidp + n * 8, twp + n * 8, rmult, reps, lane);
    }
    return;
  }
  if (kw != 0 || ewarp) return;
  pool_epilogue();
}

}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define KERNEL_SET C3(1, 1, 4, 2) C3(1, 1, 4, 1) C3(1, 0, 4, 1) C3(1, 2, 4, 1) C3(2, 2, 4, 1) C3(4, 2, 4, 1) \
  C3(2, 1, 4, 1) C3(2, 0, 4, 1)

template <int NT, int COMP, int R, int RPW>
static void launch3(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& exc, const torch::Tensor& eptr,
                    torch::Tensor& out, int N, int KS, int RW, int KZ, uint32_t scale, int PF,
                    const float* ow = nullptr, float* ssq = nullptr, bool pdl = false, int ldo = 0) {
  const int M = x.size(0), K = x.size(1);
  auto kern = okc3::cproj_kernel<NT, COMP, R, RPW>;
  const int TS = RPW * NT * 4 * 32;
  const int nslots = KS - 1 + (COMP == 1 ? 1 : 0);
  const int smem = (RW * nslots + (KZ - 1) * RW) * TS * 4;
  TORCH_CHECK(smem <= 227 * 1024, "smem too big");
  if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((M + 8 * NT - 1) / (8 * NT), N / (16 * RW * RPW), KZ);
  cfg.blockDim = dim3(32 * (KS * RW + (COMP == 1 ? 1 : 0)), 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (KZ > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = 1;
    attr[na].val.clusterDim.y = 1;
    attr[na].val.clusterDim.z = KZ;
    ++na;
  }
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  auto err = cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr<uint8_t>(),
                                reinterpret_cast<const int2*>(exc.data_ptr<int>()), eptr.data_ptr<int>(),
                                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, ldo > 0 ? ldo : N, K, KS, RW, KZ, scale, PF,
                                ow, ssq, (const float*)nullptr, (float*)nullptr, (unsigned*)nullptr, (const float*)nullptr,
                                (const int*)nullptr, (int*)nullptr, (int*)nullptr, (float*)nullptr, 0.f, 0.f);
  TORCH_CHECK(err == cudaSuccess, "cproj launch: ", cudaGetErrorString(err));
}

void cproj(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor eptr, torch::Tensor out,
           int64_t n_rows, int64_t comp, int64_t nt, int64_t ks, int64_t rw, int64_t kz, int64_t scale, int64_t ring, int64_t xs, int64_t pf,
           torch::Tensor ow, torch::Tensor ssq, int64_t pdl) {
  const int M = x.size(0), K = x.size(1);
  const int rpw = xs;
  TORCH_CHECK(n_rows % (16 * rw * rpw) == 0 && K % 64 == 0 && ks * rw <= ((nt * rpw == 1 && ring <= 4 && comp != 2) ? 16 : (rpw == 2 && comp) ? 4 : 8) && kz <= 8, "bad cfg");
  TORCH_CHECK((comp == 2) == (out.scalar_type() == torch::kFloat32), "out dtype");
  TORCH_CHECK((K / 64) >= ks * kz, "too many splits");
  const bool fx = ssq.numel() > 0;
  TORCH_CHECK(!fx || (comp != 2 && ssq.numel() >= M && ow.numel() >= n_rows && ssq.scalar_type() == torch::kFloat32
                      && ow.scalar_type() == torch::kFloat32), "cproj norm epilogue");
  const float* owp = fx ? ow.data_ptr<float>() : nullptr;
  float* ssp = fx ? ssq.data_ptr<float>() : nullptr;
  const int N = n_rows, KS = ks, RW = rw, KZ = kz;
  const uint32_t sc = (uint32_t)scale;
#define C3(NT_, CO_, R_, XS_) if (nt == NT_ && comp == CO_ && ring == R_ && rpw == XS_) { launch3<NT_, CO_, R_, XS_>(x, w, exc, eptr, out, N, KS, RW, KZ, sc, (int)pf, owp, ssp, pdl != 0); return; }
#define C3N(CO_, R_, XS_) C3(1, CO_, R_, XS_) C3(2, CO_, R_, XS_) C3(4, CO_, R_, XS_)
  KERNEL_SET
  TORCH_CHECK(false, "unsupported nt/comp");
}

"""

p3_CPP_SRC = r"""
#include <torch/extension.h>
void cproj(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor eptr, torch::Tensor out,
           int64_t n_rows, int64_t comp, int64_t nt, int64_t ks, int64_t rw, int64_t kz, int64_t scale, int64_t ring,
           int64_t xs, int64_t pf, torch::Tensor ow, torch::Tensor ssq, int64_t pdl);
"""

p3_EXT = None


def p3_ext():
    global p3_EXT
    if p3_EXT is None:
        from torch.utils.cpp_extension import load_inline
        p3_EXT = load_inline(name="okc_srv_proj3", cpp_sources=p3_CPP_SRC, cuda_sources=[p3_CUDA_V3],
                           functions=["cproj"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90"],
                           build_directory=_okc_bdir("okc_proj3_"), verbose=False)
    return p3_EXT


def p3_repack_bf16(w):
    """BF16 [N, K] -> uint8 [N/16, K/64, 32, 64]: row block rb, chunk c, lane (g, t): for MMA
    j = 0..3 the four A registers (rows g, g+8 of the block; K 64c + 16t + 4j + (0,1) and
    (2,3)): reg 0 = row g (+0, +1), 1 = row g+8 (+0, +1), 2 = row g (+2, +3), 3 = row g+8 (+2, +3)."""
    N, K = w.shape
    v = w.contiguous().view(N // 16, 2, 8, K // 64, 4, 4, 2, 2)
    v = v.permute(0, 3, 2, 4, 5, 6, 1, 7).contiguous()
    return v.view(torch.uint8).reshape(N // 16, K // 64, 32, 64)


def p3_plain_planar(w):
    """Uncompressed, planar: [N/16, K/64, 4 planes, 32 lanes, 16 bytes]."""
    r = p3_repack_bf16(w)
    N16, C = r.shape[:2]
    return r.view(N16, C, 32, 4, 16).permute(0, 1, 3, 2, 4).contiguous()


def p3_choose_base(w):
    e = ((w.view(torch.int16).to(torch.int32) >> 7) & 0xFF)
    h = torch.bincount(e.flatten(), minlength=256).cpu()
    best, bb = None, None
    for B in range(0, 112):
        ok = int(h[B + 1:B + 16].sum())
        if best is None or ok > best:
            best, bb = ok, B
    return bb


def p3_compress(w):
    """Lossless 12-bit form of BF16 W [N, K]: planes uint8 [N/16, K/64, 3, 32, 16], exceptions
    int32 [E, 2] (k | row-in-block << 16, BF16 bits), per-row-block offsets int32 [N/16 + 1], B.

    Weight bits (s, e, m): c = e - B in 1..15, or 0 for +-0. Plane 0/1 byte = (c & 1) << 7 | m;
    plane 2 holds (s, c >> 1) at the slot positions the kernel's shifts expect. Weights outside
    the window are stored as 0 in the planes and exactly in the exception list."""
    N, K = w.shape
    B = p3_choose_base(w)
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    s = u >> 15
    e = (u >> 7) & 0xFF
    m = u & 0x7F
    zero = (u & 0x7FFF) == 0
    inwin = (e >= B + 1) & (e <= B + 15)
    exc_mask = ~(zero | inwin)
    c = torch.where(inwin, e - B, torch.zeros_like(e))
    m = torch.where(exc_mask, torch.zeros_like(m), m)
    s = torch.where(exc_mask, torch.zeros_like(s), s)
    byteA = ((c & 1) << 7) | m
    hb = c >> 1

    def frag(t):
        v = t.view(N // 16, 2, 8, K // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
        return v.reshape(N // 16, K // 64, 32, 32)

    A = frag(byteA).to(torch.uint8)
    S = frag(s)
    H = frag(hb)
    del byteA, hb, u, e, m, s, c
    idx = torch.arange(32, device=w.device)
    p = idx // 2
    h = idx % 2
    slot = p % 4
    q = p // 4
    shift = torch.tensor([0, 8, 4, -4], device=w.device)[slot]
    words = torch.zeros(N // 16, K // 64, 32, 4, dtype=torch.int64, device=w.device)
    for b, (src, tb) in enumerate([(H, 8), (H, 9), (H, 10), (S, 15)]):
        bit = ((src >> b) & 1) if b < 3 else src
        pp = ((tb + 16 * h - shift) % 32).to(torch.int64)
        for qq in range(4):
            sel = (q == qq).nonzero().flatten()
            words[..., qq] |= (bit[..., sel].to(torch.int64) << pp[sel]).sum(-1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    Nb = words.contiguous().view(torch.uint8).view(N // 16, K // 64, 32, 16)
    planes = torch.stack([A[..., :16], A[..., 16:], Nb], dim=2).contiguous()
    nz = exc_mask.nonzero()
    rows, ks = nz[:, 0], nz[:, 1]
    order = torch.argsort(rows * K + ks)
    rows, ks = rows[order], ks[order]
    vals = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF)[rows, ks]
    exc = torch.stack([(ks | ((rows % 16) << 16)).to(torch.int32), vals.to(torch.int32)], 1).contiguous()
    cnt = torch.bincount(rows // 16, minlength=N // 16)
    ptr = torch.zeros(N // 16 + 1, dtype=torch.int32, device=w.device)
    ptr[1:] = torch.cumsum(cnt, 0).to(torch.int32)
    if exc.shape[0] == 0:
        exc = torch.zeros((1, 2), dtype=torch.int32, device=w.device)
    sc = (127 + B) << 7
    return {"planes": planes, "exc": exc, "ptr": ptr, "B": B, "scale": sc | (sc << 16), "n_exc": int(cnt.sum())}


def p3_prepare_base(weights):
    ext = p3_ext()
    st = {name: w.contiguous() for name, w in weights.items()}
    dev = next(iter(weights.values())).device
    present = [n for n in p3_BF16_LAYERS if n in weights]
    _p3_tail(st, weights, present, dev, ext)
    torch.cuda.synchronize()
    return st


def _p3_tail(st, weights, present, dev, ext):
    st["cp"] = {name: p3_compress(weights[name]) for name in present}
    st["pp"] = {name: p3_plain_planar(weights[name]) for name in present} if p3_KEEP_PLAIN else {}
    st["dummy_i32"] = torch.zeros(2, dtype=torch.int32, device=dev)
    st["empty_f"] = torch.empty(0, dtype=torch.float32, device=dev)
    st["wt"] = {name: weights[name].t().contiguous() for name in present} if p3_KEEP_WT else {}
    st["zb"] = {name: torch.zeros(weights[name].shape[0], dtype=torch.bfloat16, device=dev) for name in present}
    st["ext"] = ext


p3_BF16_LAYERS = ("qkv_gate", "o", "pooler", "unpooler")


def p3_v3(x, layer, n, state, cfg, fx=None, pdl=False):
    M = x.shape[0]
    nt = 1 if M <= 8 else 2 if M <= 16 else 4
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    comp, ks, rw, kz, ring, rpw = cfg[:6]
    fn = state["ext"].cproj
    e0 = state["empty_f"]
    tail = (ring, rpw, cfg[6] if len(cfg) > 6 else 0) + (fx if fx is not None else (e0, e0)) + (1 if pdl else 0,)
    if comp:
        cp = state["cp"][layer]
        fn(x, cp["planes"], cp["exc"], cp["ptr"], out, n, 1, nt, ks, rw, kz, cp["scale"], *tail)
    else:
        d = state["dummy_i32"]
        fn(x, state["pp"][layer], d, d, out, n, 0, nt, ks, rw, kz, 0, *tail)
    return out


p3_CFG = {
 ("qkv_gate", 1): (1, 2, 1, 4, 4, 2), ("qkv_gate", 8): (1, 2, 1, 4, 4, 2), ("qkv_gate", 16): (0, 4, 1, 2, 4, 1), ("qkv_gate", 32): None,
 ("o", 1): (1, 4, 1, 1, 4, 1), ("o", 8): None, ("o", 16): None, ("o", 32): None,
 ("pooler", 1): (1, 8, 1, 1, 4, 1), ("pooler", 8): (1, 8, 1, 1, 4, 1), ("pooler", 16): (0, 4, 1, 1, 4, 1), ("pooler", 32): ("addmm_nn",),
 ("pooler", 128): ("nn",), ("pooler", 256): ("nn",),
 ("unpooler", 1): (0, 2, 1, 8, 4, 1), ("unpooler", 8): (0, 2, 1, 8, 4, 1), ("unpooler", 16): ("nn",), ("unpooler", 32): ("nn",),
 ("unpooler", 128): ("nn",), ("unpooler", 256): ("nn",), ("qkv_gate", 128): ("lin_b",),
}
p3_CFG.update({
 ("qkv_gate", 16): ("w", 16, 0, 8, 6, 0), ("qkv_gate", 32): ("w", 32, 0, 8, 4, 0),
 ("o", 16): ("w", 16, 0, 1, 6, 100),
 ("pooler", 16): ("w", 16, 1, 8, 4, 0),
 ("unpooler", 16): ("w", 16, 1, 2, 4, 100),
})


def p3_bucket(m):
    return 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256


def p3_default(layer, m):
    return p3_CFG.get((layer, p3_bucket(m)))


W5PROJ_SRC = r'''

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cooperative_groups.h>
#include <type_traits>

namespace okw {
namespace cg = cooperative_groups;

template <int N> struct WG;
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};
template <> struct WG<16> {
  static __device__ __forceinline__ void mma(float (&d)[8], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};
template <> struct WG<24> {
  static __device__ __forceinline__ void mma(float (&d)[12], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};
template <> struct WG<32> {
  static __device__ __forceinline__ void mma(float (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
  }
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int K> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(K) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory"); }
template <int ND> __device__ __forceinline__ void fence_acc(float (&d)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
__device__ __forceinline__ void fence_a(uint32_t (&a)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i])::"memory");
}

__device__ __forceinline__ uint32_t dec_pair(uint32_t aw, uint32_t sel, uint32_t ns, uint32_t scale) {
  const uint32_t v = __byte_perm(aw, 0u, sel) | (ns & 0x87008700u);
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(v), "r"(scale));
  return r;
}

template <int COMP>
__device__ __forceinline__ void decode(const uint4 (&q)[COMP ? 3 : 4], uint32_t (&a)[4][4], uint32_t scale) {
  if constexpr (!COMP) {
#pragma unroll
    for (int j = 0; j < 4; ++j) { a[j][0] = q[j].x; a[j][1] = q[j].y; a[j][2] = q[j].z; a[j][3] = q[j].w; }
  } else {
    const uint32_t A[8] = {q[0].x, q[0].y, q[0].z, q[0].w, q[1].x, q[1].y, q[1].z, q[1].w};
    const uint32_t Nw[4] = {q[2].x, q[2].y, q[2].z, q[2].w};
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      const uint32_t n = Nw[p >> 2];
      const int sl = p & 3;
      const uint32_t ns = sl == 0 ? n : sl == 1 ? (n << 8) : sl == 2 ? (n << 4) : __funnelshift_r(n, n, 4);
      a[p >> 2][p & 3] = dec_pair(A[p >> 1], (p & 1) ? 0x4342u : 0x4140u, ns, scale);
    }
  }
}

struct PrepArgs {
  const long long* pos;
  const long long* loc;
  uint8_t* kc;
  uint8_t* vc;
  const float* ks;
  const float* vs;
  uint8_t* q8;
  const float* inv;
  float* ssz;
  float eps;
  int rope;
};

__device__ __forceinline__ uint16_t fp8x2(float lo, float hi) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void prep_pair(const PrepArgs& pa, int rg, int n, int lane, float v0, float v1,
                                          __nv_bfloat16* __restrict__ out, int NR) {
  const float e0 = __bfloat162float(__float2bfloat16_rn(v0)), e1 = __bfloat162float(__float2bfloat16_rn(v1));
  if (rg == 0 && lane == 0 && pa.ssz != nullptr) pa.ssz[n] = 0.f;
  if (rg >= 20) {
    __nv_bfloat162 o2;
    o2.x = __float2bfloat16_rn(e0);
    o2.y = __float2bfloat16_rn(e1);
    *reinterpret_cast<__nv_bfloat162*>(out + (long long)n * NR + rg * 64 + 2 * lane) = o2;
    return;
  }
  if (rg >= 18) {
    const float vsc = 1.f / __ldg(pa.vs);
    const long long row = __ldg(pa.loc + n);
    *reinterpret_cast<uint16_t*>(pa.vc + (row * 2 + (rg - 18)) * 64 + 2 * lane) = fp8x2(e0 * vsc, e1 * vsc);
    return;
  }
  float ss = e0 * e0 + e1 * e1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss / 64.f + pa.eps);
  float a = e0 * r, b = e1 * r;
  if (pa.rope) {
    const float ang = (float)__ldg(pa.pos + n) * __ldg(pa.inv + lane);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float a2 = a * cs - b * sn, b2 = a * sn + b * cs;
    a = a2;
    b = b2;
  }
  if (rg < 16) {
    *reinterpret_cast<uint16_t*>(pa.q8 + ((long long)n * 16 + rg) * 64 + 2 * lane) = fp8x2(a, b);
  } else {
    const float ksc = 1.f / __ldg(pa.ks);
    const long long row = __ldg(pa.loc + n);
    *reinterpret_cast<uint16_t*>(pa.kc + (row * 2 + (rg - 16)) * 64 + 2 * lane) = fp8x2(a * ksc, b * ksc);
  }
}

template <int N, int COMP, int S, int DBV, int NWG>
__global__ void __launch_bounds__(128 * NWG, 1) wproj_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const int2* __restrict__ exc,
    const int* __restrict__ eptr, __nv_bfloat16* __restrict__ out, int M, int NR, int K, int KZ, const uint32_t* __restrict__ scales,
    const float* __restrict__ ow, float* __restrict__ ssq, const PrepArgs pa) {
  constexpr int DB = COMP ? 0 : DBV % 10, DIAG = DBV / 10;
  constexpr int NP = COMP ? 3 : 4;
  constexpr int XB = N * 128;
  constexpr int WB = 4 * NP * 512;
  constexpr int STAGE = XB + WB;
  constexpr int UPT = (N * 8 + 127) / 128;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ uint8_t dsm[];
  uint8_t* smem0 = dsm + ((1024u - (smem_u32(dsm) & 1023u)) & 1023u);
  const int wg = NWG > 1 ? (int)(threadIdx.x >> 7) : 0;
  uint8_t* smem = smem0 + wg * (S * STAGE);
  const uint32_t sbase = smem_u32(smem);
  const int tid = threadIdx.x & 127, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rg = blockIdx.x, kz = blockIdx.y;
  const int C = K / 64;
  const int cpz = C / (KZ * NWG);
  const int c0 = (kz * NWG + wg) * cpz;
  const int rb = rg * 4 + warp;
  const uint8_t* wp = w + ((long long)rb * C + c0) * (NP * 512) + lane * 16;
  const uint32_t wofs = XB + warp * (NP * 512) + lane * 16;
  const uint32_t scale = COMP ? __ldg(scales + rb) : 0u;
  auto wgsync = [&]() {
    if constexpr (NWG == 1) __syncthreads();
    else if (wg == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
    else asm volatile("bar.sync 2, 128;" ::: "memory");
  };
  int xoff[UPT];
  uint32_t xdst[UPT], xby[UPT];
#pragma unroll
  for (int i = 0; i < UPT; ++i) {
    const int u = tid + 128 * i;
    const int n = u >> 3, c16 = u & 7;
    xoff[i] = (n < M ? n : 0) * K + c0 * 64 + c16 * 8;
    xby[i] = n < M ? 16u : 0u;
    xdst[i] = n * 128 + ((c16 ^ (n & 7)) << 4);
  }
  auto copy = [&](int cc, int s) {
    const uint32_t st = sbase + s * STAGE;
#pragma unroll
    for (int i = 0; i < UPT; ++i)
      if (tid + 128 * i < N * 8) cp_async16(st + xdst[i], x + xoff[i] + cc * 64, xby[i]);
    if (DIAG != 3)
#pragma unroll
      for (int p = 0; p < NP; ++p) cp_async16(st + wofs + p * 512, wp + (long long)cc * (NP * 512) + p * 512, 16u);
  };
#pragma unroll
  for (int s = 0; s < S - 2; ++s) {
    if (s < cpz && DIAG != 3)
#pragma unroll
      for (int p = 0; p < NP; ++p) cp_async16(sbase + s * STAGE + wofs + p * 512, wp + (long long)s * (NP * 512) + p * 512, 16u);
    cp_commit();
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int s = 0; s < S - 2; ++s) {
    if (s < cpz)
#pragma unroll
      for (int i = 0; i < UPT; ++i)
        if (tid + 128 * i < N * 8) cp_async16(sbase + s * STAGE + xdst[i], x + xoff[i] + s * 64, xby[i]);
    cp_commit();
  }
  float acc[N / 2], eacc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = eacc[i] = 0.f;
  uint32_t a[2][4][4];

  int epos = 0, eend = 0, ek = 0x7FFFFFFF;
  int2 ebuf = make_int2(0, 0);
  int ebase = 0;
  if constexpr (COMP == 1) {
    epos = eptr[rb];
    eend = eptr[rb + 1];
    const int k0 = c0 * 64;
    int found = eend;
    for (int base = epos; base < eend; base += 32) {
      const int kk = base + lane < eend ? (__ldg(&exc[base + lane].x) & 0xFFFF) : 0x7FFFFFFF;
      const unsigned b = __ballot_sync(0xffffffffu, kk >= k0);
      if (b) { found = base + __ffs(b) - 1; break; }
    }
    epos = found;
    ebase = epos;
    ebuf = ebase + lane < eend ? __ldg(exc + ebase + lane) : make_int2(0x7FFFFFFF, 0);
    if (epos < eend) ek = __shfl_sync(0xffffffffu, ebuf.x, 0) & 0xFFFF;
  }
  int stage = 0;
  int wstage = S - 2;
  auto step = [&](int c, auto bt) {
    constexpr int B = decltype(bt)::value;
    cp_wait<S - 3>();
    fence_async_smem();
    wgsync();
    if (c + S - 2 < cpz) copy(c + S - 2, wstage);
    cp_commit();
    const uint32_t st = sbase + stage * STAGE;
    if constexpr (DIAG != 4) {
    uint4 q[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p)
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q[p].x), "=r"(q[p].y), "=r"(q[p].z), "=r"(q[p].w) : "r"(st + wofs + p * 512));
    if constexpr (DIAG == 2) {
#pragma unroll
      for (int j = 0; j < 4; ++j) { a[B][j][0] = q[j % NP].x; a[B][j][1] = q[j % NP].y; a[B][j][2] = q[j % NP].z; a[B][j][3] = q[j % NP].w; }
    } else {
      decode<COMP>(q, a[B], scale);
    }
    fence_acc(acc);
#pragma unroll
    for (int j = 0; j < 4; ++j) fence_a(a[B][j]);
    if constexpr (DIAG == 1) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j] += __uint_as_float((a[B][j][0] ^ a[B][j][1] ^ a[B][j][2] ^ a[B][j][3]) & 0x3F00FFFFu);
    } else {
    wg_fence();
    const uint64_t desc = make_desc(st);
#pragma unroll
    for (int j = 0; j < 4; ++j) WG<N>::mma(acc, a[B][j], desc + 2 * j);
    wg_commit();
    fence_acc(acc);
    if constexpr (COMP == 1 && DIAG != 5 && DIAG != 6) {
      const int kend = (c0 + c + 1) * 64;
      while (ek < kend) {
        const int ex = __shfl_sync(0xffffffffu, ebuf.x, epos - ebase);
        const int ey = __shfl_sync(0xffffffffu, ebuf.y, epos - ebase);
        const int r = ex >> 16, kc = ek & 63;
        const float v = __uint_as_float(((uint32_t)ey & 0xFFFFu) << 16);
        ++epos;
        if (epos - ebase == 32) {
          ebase = epos;
          ebuf = ebase + lane < eend ? __ldg(exc + ebase + lane) : make_int2(0x7FFFFFFF, 0);
        }
        ek = epos < eend ? (__shfl_sync(0xffffffffu, ebuf.x, epos - ebase) & 0xFFFF) : 0x7FFFFFFF;
        if (g == (r & 7)) {
          const uint8_t* xs = smem + stage * STAGE;
#pragma unroll
          for (int i = 0; i < N / 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int n = i * 8 + 2 * t + h;
              const float d = v * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xs + n * 128 + ((((kc >> 3) ^ (n & 7))) << 4) + (kc & 7) * 2));
              if (r >> 3) eacc[4 * i + 2 + h] += d; else eacc[4 * i + h] += d;
            }
        }
      }
    }
    if (DB) wg_wait<1>(); else wg_wait<0>();
    }
    }
    stage = stage + 1 == S ? 0 : stage + 1;
    wstage = wstage + 1 == S ? 0 : wstage + 1;
  };
#pragma unroll 1
  for (int c = 0; c < cpz; c += 2) {
    step(c, std::integral_constant<int, 0>{});
    if (c + 1 < cpz) step(c + 1, std::integral_constant<int, DB ? 1 : 0>{});
  }
  wg_wait<0>();
  fence_acc(acc);
  cp_wait<0>();
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] += eacc[i];

  float* red = reinterpret_cast<float*>(smem0);
  constexpr int RED = N * 64;
#pragma unroll
  for (int i = 0; i < N / 8; ++i)
#pragma unroll
    for (int r = 0; r < 4; ++r) red[wg * RED + (i * 8 + 2 * t + (r & 1)) * 64 + warp * 16 + g + (r >> 1) * 8] = acc[4 * i + r];
  if (pa.q8 != nullptr) {
    const int gw = threadIdx.x >> 5, nw = 4 * NWG;
    if (KZ > 1) {
      cg::cluster_group cl = cg::this_cluster();
      cl.sync();
      const int rank = (int)cl.block_rank();
      const int per = (M + KZ - 1) / KZ;
      const int n0 = rank * per, n1 = min(M, n0 + per);
      for (int n = n0 + gw; n < n1; n += nw) {
        float v0 = 0.f, v1 = 0.f;
        for (int z = 0; z < KZ; ++z) {
          const float* rz = cl.map_shared_rank(red, z);
#pragma unroll
          for (int q = 0; q < NWG; ++q) {
            v0 += rz[q * RED + n * 64 + 2 * lane];
            v1 += rz[q * RED + n * 64 + 2 * lane + 1];
          }
        }
        prep_pair(pa, rg, n, lane, v0, v1, out, NR);
      }
      cl.sync();
    } else {
      __syncthreads();
      for (int n = gw; n < M; n += nw) {
        float v0 = 0.f, v1 = 0.f;
#pragma unroll
        for (int q = 0; q < NWG; ++q) {
          v0 += red[q * RED + n * 64 + 2 * lane];
          v1 += red[q * RED + n * 64 + 2 * lane + 1];
        }
        prep_pair(pa, rg, n, lane, v0, v1, out, NR);
      }
    }
    return;
  }
  const int tot = M * 64;
  if (KZ == 1) {
    __syncthreads();
    for (int e = threadIdx.x; e < tot; e += 128 * NWG) {
      float s = red[e];
#pragma unroll
      for (int q = 1; q < NWG; ++q) s += red[q * RED + e];
      if (ssq != nullptr) {
        const float ev = __bfloat162float(__float2bfloat16_rn(s));
        out[(long long)(e >> 6) * NR + rg * 64 + (e & 63)] = __float2bfloat16_rn(ev * __ldg(ow + rg * 64 + (e & 63)));
        float q2 = ev * ev;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
        if (lane == 0) atomicAdd(ssq + (e >> 6), q2);
      } else {
        out[(long long)(e >> 6) * NR + rg * 64 + (e & 63)] = __float2bfloat16_rn(s);
      }
    }
  } else {
    cg::cluster_group cl = cg::this_cluster();
    cl.sync();
    const int rank = (int)cl.block_rank();
    const int per = (((tot + KZ - 1) / KZ) + 63) & ~63;
    const int e0 = rank * per, e1 = min(tot, e0 + per);
    for (int e = e0 + (int)threadIdx.x; e < e1; e += 128 * NWG) {
      float s = 0.f;
      for (int z = 0; z < KZ; ++z) {
        const float* rz = cl.map_shared_rank(red, z);
#pragma unroll
        for (int q = 0; q < NWG; ++q) s += rz[q * RED + e];
      }
      if (ssq != nullptr) {
        const float ev = __bfloat162float(__float2bfloat16_rn(s));
        out[(long long)(e >> 6) * NR + rg * 64 + (e & 63)] = __float2bfloat16_rn(ev * __ldg(ow + rg * 64 + (e & 63)));
        float q2 = ev * ev;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
        if (lane == 0) atomicAdd(ssq + (e >> 6), q2);
      } else {
        out[(long long)(e >> 6) * NR + rg * 64 + (e & 63)] = __float2bfloat16_rn(s);
      }
    }
    cl.sync();
  }
}

}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template <int N, int COMP, int S, int DB, int NWG>
static void launchw(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor eptr, torch::Tensor out,
                    int M, int NR, int K, int KZ, const uint32_t* sc, const float* ow, float* ssq,
                    const okw::PrepArgs& pa, bool pdl = false) {
  auto kern = okw::wproj_kernel<N, COMP, S, DB, NWG>;
  constexpr int NP = COMP ? 3 : 4;
  const int smem = NWG * S * (N * 128 + 4 * NP * 512) + 1024;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NR / 64, KZ, 1);
  cfg.blockDim = dim3(128 * NWG, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (KZ > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = 1;
    attr[na].val.clusterDim.y = KZ;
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
  auto err = cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr<uint8_t>(),
                                reinterpret_cast<const int2*>(exc.data_ptr<int>()), eptr.data_ptr<int>(),
                                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, NR, K, KZ, sc, ow, ssq, pa);
  TORCH_CHECK(err == cudaSuccess, "wproj launch: ", cudaGetErrorString(err));
}

#define WKERNEL_SET WK(16, 0, 6, 0, 1) WK(32, 0, 4, 0, 1) WK(16, 0, 6, 0, 2) WK(16, 1, 4, 0, 1) WK(16, 1, 4, 0, 2) \
  WK(32, 1, 4, 0, 1) WK(16, 1, 8, 0, 1) WK(16, 1, 12, 0, 1) WK(16, 1, 8, 0, 2) WK(16, 1, 12, 0, 2) WK(16, 0, 8, 0, 1) \
  WK(16, 0, 12, 0, 1)
#ifndef WKERNEL_SET
#define WKERNEL_SET WK(8, 0, 4, 0, 1) WK(8, 0, 4, 1, 1) WK(8, 1, 4, 0, 1) WK(8, 0, 4, 0, 2) WK(8, 0, 4, 1, 2) WK(8, 1, 4, 0, 2) \
  WK(8, 0, 6, 0, 1) WK(8, 0, 6, 1, 1) WK(8, 1, 6, 0, 1) WK(8, 0, 6, 0, 2) WK(8, 0, 6, 1, 2) WK(8, 1, 6, 0, 2) \
  WK(16, 0, 4, 0, 1) WK(16, 0, 4, 1, 1) WK(16, 1, 4, 0, 1) WK(16, 0, 4, 0, 2) WK(16, 0, 4, 1, 2) WK(16, 1, 4, 0, 2) \
  WK(16, 0, 6, 0, 1) WK(16, 0, 6, 1, 1) WK(16, 1, 6, 0, 1) WK(16, 0, 6, 0, 2) WK(16, 0, 6, 1, 2) WK(16, 1, 6, 0, 2) \
  WK(16, 1, 8, 0, 1) WK(16, 1, 8, 0, 2) WK(32, 0, 4, 0, 1) WK(32, 0, 4, 1, 1) WK(32, 1, 4, 0, 1) WK(32, 0, 4, 0, 2) \
  WK(32, 0, 4, 1, 2) WK(32, 1, 4, 0, 2) WK(32, 0, 6, 0, 1) WK(32, 0, 6, 1, 1) WK(32, 1, 6, 0, 1) WK(32, 0, 6, 0, 2) \
  WK(32, 0, 6, 1, 2) WK(32, 1, 6, 0, 2) WK(32, 1, 8, 0, 1) WK(32, 1, 8, 0, 2) WK(16, 1, 4, 60, 1) WK(16, 1, 4, 50, 1) \
  WK(32, 1, 4, 60, 1) WK(32, 1, 4, 50, 1)
#endif

void wproj(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor eptr, torch::Tensor out,
           int64_t n_rows, int64_t comp, int64_t nt, int64_t kz, torch::Tensor scales, int64_t stages, int64_t db,
           torch::Tensor ow, torch::Tensor ssq, int64_t pdl) {
  const int M = x.size(0), K = x.size(1);
  const bool fx = ssq.numel() > 0;
  TORCH_CHECK(!fx || (ssq.numel() >= M && ow.numel() >= n_rows && ssq.scalar_type() == torch::kFloat32
                      && ow.scalar_type() == torch::kFloat32), "wproj norm epilogue");
  const float* owp = fx ? ow.data_ptr<float>() : nullptr;
  float* ssp = fx ? ssq.data_ptr<float>() : nullptr;
  const int nwg = 1 + (int)(db / 100), dbv = (int)(db % 100);
  TORCH_CHECK(n_rows % 64 == 0 && K % 64 == 0 && M <= nt && kz >= 1 && kz <= 8 && (K / 64) % (kz * nwg) == 0, "bad wproj cfg");
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == n_rows, "wproj tensors");
  const uint32_t* sc = reinterpret_cast<const uint32_t*>(scales.data_ptr<int>());
  const okw::PrepArgs pa = {};
#define WK(N_, C_, S_, D_, G_) if (nt == N_ && comp == C_ && stages == S_ && dbv == D_ && nwg == G_) { launchw<N_, C_, S_, D_, G_>(x, w, exc, eptr, out, M, (int)n_rows, K, (int)kz, sc, owp, ssp, pa, pdl != 0); return; }
  WKERNEL_SET
  TORCH_CHECK(false, "unsupported wproj variant");
}

void wproj_prep(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor eptr, torch::Tensor out,
                int64_t n_rows, int64_t comp, int64_t nt, int64_t kz, torch::Tensor scales, int64_t stages, int64_t db,
                torch::Tensor pos, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
                torch::Tensor vs, torch::Tensor q8, torch::Tensor inv, double eps, int64_t rope, torch::Tensor ssz) {
  const int M = x.size(0), K = x.size(1);
  const int nwg = 1 + (int)(db / 100), dbv = (int)(db % 100);
  TORCH_CHECK(n_rows == 2304 && K % 64 == 0 && M <= nt && kz >= 1 && kz <= 8 && (K / 64) % (kz * nwg) == 0, "bad wproj_prep cfg");
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && out.size(0) == M && out.size(1) == n_rows, "wproj_prep tensors");
  TORCH_CHECK(pos.scalar_type() == torch::kInt64 && loc.scalar_type() == torch::kInt64 && pos.numel() >= M && loc.numel() >= M,
              "wproj_prep pos / loc");
  TORCH_CHECK(kc.element_size() == 1 && vc.element_size() == 1 && q8.element_size() == 1 && kc.is_contiguous() &&
              vc.is_contiguous() && q8.is_contiguous() && q8.numel() >= (long long)M * 1024, "wproj_prep caches");
  TORCH_CHECK(ks.scalar_type() == torch::kFloat32 && vs.scalar_type() == torch::kFloat32 && inv.scalar_type() == torch::kFloat32
              && inv.numel() >= 32, "wproj_prep scales");
  TORCH_CHECK(ssz.numel() == 0 || (ssz.scalar_type() == torch::kFloat32 && ssz.numel() >= M), "wproj_prep ssz");
  okw::PrepArgs pa;
  pa.pos = reinterpret_cast<const long long*>(pos.data_ptr<int64_t>());
  pa.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  pa.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  pa.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  pa.ks = ks.data_ptr<float>();
  pa.vs = vs.data_ptr<float>();
  pa.q8 = reinterpret_cast<uint8_t*>(q8.data_ptr());
  pa.inv = inv.data_ptr<float>();
  pa.ssz = ssz.numel() > 0 ? ssz.data_ptr<float>() : nullptr;
  pa.eps = (float)eps;
  pa.rope = (int)rope;
  const float* owp = nullptr;
  float* ssp = nullptr;
  const int64_t pdl = 0;
  const uint32_t* sc = reinterpret_cast<const uint32_t*>(scales.data_ptr<int>());
  WKERNEL_SET
  TORCH_CHECK(false, "unsupported wproj variant");
}

'''


def _frag_nat(t, N, K):
    """[N, K] -> [N/16, K/64, 32 lanes, 32]: lane (g, t), index j*8 + p*4 + h*2 + e holds
    row 16 rb + 8 h + g, K 64 c + 16 j + 8 p + 2 t + e (wgmma register-A order, natural K)."""
    v = t.reshape(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
    return v.permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(N // 16, K // 64, 32, 32)


def plain_nat(w):
    """Uncompressed: uint8 [N/16, K/64, 4 planes (k16 step), 32 lanes, 16 bytes]."""
    N, K = w.shape
    r = _frag_nat(w.contiguous(), N, K).contiguous().view(torch.uint8).reshape(N // 16, K // 64, 32, 64)
    return r.view(N // 16, K // 64, 32, 4, 16).permute(0, 1, 3, 2, 4).contiguous()


def compress_nat(w):
    """compress() with the natural-K fragment order (same bit format and exception list)."""
    N, K = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    s = u >> 15
    e = (u >> 7) & 0xFF
    m = u & 0x7F
    zero = (u & 0x7FFF) == 0
    eb = e.view(N // 16, 16 * K).long()
    hist = torch.zeros(N // 16, 257, dtype=torch.int64, device=w.device)
    hist.scatter_add_(1, eb + 1, torch.ones_like(eb))
    cs = hist.cumsum(1)
    Bs = torch.arange(0, 241, device=w.device)
    win = cs[:, Bs + 16] - cs[:, Bs + 1]
    Brb = win.argmax(1).to(torch.int32)
    Bm = Brb.repeat_interleave(16).view(N, 1)
    inwin = (e >= Bm + 1) & (e <= Bm + 15)
    B = Bm
    exc_mask = ~(zero | inwin)
    c = torch.where(inwin, e - B, torch.zeros_like(e))
    del B, Bm
    m = torch.where(exc_mask, torch.zeros_like(m), m)
    s = torch.where(exc_mask, torch.zeros_like(s), s)
    byteA = ((c & 1) << 7) | m
    hb = c >> 1
    A = _frag_nat(byteA, N, K).to(torch.uint8)
    S = _frag_nat(s, N, K)
    H = _frag_nat(hb, N, K)
    del byteA, hb, u, e, m, s, c
    idx = torch.arange(32, device=w.device)
    p = idx // 2
    h = idx % 2
    slot = p % 4
    q = p // 4
    shift = torch.tensor([0, 8, 4, -4], device=w.device)[slot]
    words = torch.zeros(N // 16, K // 64, 32, 4, dtype=torch.int64, device=w.device)
    for b, (src, tb) in enumerate([(H, 8), (H, 9), (H, 10), (S, 15)]):
        bit = ((src >> b) & 1) if b < 3 else src
        pp = ((tb + 16 * h - shift) % 32).to(torch.int64)
        for qq in range(4):
            sel = (q == qq).nonzero().flatten()
            words[..., qq] |= (bit[..., sel].to(torch.int64) << pp[sel]).sum(-1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    Nb = words.contiguous().view(torch.uint8).view(N // 16, K // 64, 32, 16)
    planes = torch.stack([A[..., :16], A[..., 16:], Nb], dim=2).contiguous()
    nz = exc_mask.nonzero()
    rows, ks = nz[:, 0], nz[:, 1]
    order = torch.argsort((rows // 16) * K + ks)
    rows, ks = rows[order], ks[order]
    vals = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF)[rows, ks]
    exc = torch.stack([(ks | ((rows % 16) << 16)).to(torch.int32), vals.to(torch.int32)], 1).contiguous()
    cnt = torch.bincount(rows // 16, minlength=N // 16)
    ptr = torch.zeros(N // 16 + 1, dtype=torch.int32, device=w.device)
    ptr[1:] = torch.cumsum(cnt, 0).to(torch.int32)
    if exc.shape[0] == 0:
        exc = torch.zeros((1, 2), dtype=torch.int32, device=w.device)
    sc = ((127 + Brb.long()) << 7)
    sc = sc | (sc << 16)
    sc = torch.where(sc >= 2 ** 31, sc - 2 ** 32, sc).to(torch.int32).contiguous()
    return {"planes": planes, "exc": exc, "ptr": ptr, "B": Brb, "scales": sc, "n_exc": int(cnt.sum()),
            "max_rb": int(cnt.max()), "B_range": (int(Brb.min()), int(Brb.max()))}

W5PROJ_CPP = r"""
#include <torch/extension.h>
void wproj(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor eptr, torch::Tensor out,
           int64_t n_rows, int64_t comp, int64_t nt, int64_t kz, torch::Tensor scales, int64_t stages, int64_t db,
           torch::Tensor ow, torch::Tensor ssq, int64_t pdl);
void wproj_prep(torch::Tensor x, torch::Tensor w, torch::Tensor exc, torch::Tensor eptr, torch::Tensor out,
                int64_t n_rows, int64_t comp, int64_t nt, int64_t kz, torch::Tensor scales, int64_t stages, int64_t db,
                torch::Tensor pos, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
                torch::Tensor vs, torch::Tensor q8, torch::Tensor inv, double eps, int64_t rope, torch::Tensor ssz);
"""

_W5EXT = None


def _w5ext():
    global _W5EXT
    if _W5EXT is None:
        from torch.utils.cpp_extension import load_inline
        _W5EXT = load_inline(name="okc_srv_proj5", cpp_sources=W5PROJ_CPP, cuda_sources=[W5PROJ_SRC],
                             functions=["wproj", "wproj_prep"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                            build_directory=_okc_bdir("okc_proj5_"), verbose=False)
    return _W5EXT


def _wproj(x, layer, n, state, cfg, fx=None, pdl=False):
    _, nt, comp, kz, stages = cfg[:5]
    db = cfg[5] if len(cfg) > 5 else 1
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    e0 = state["empty_f"]
    ow, ssq = fx if fx is not None else (e0, e0)
    if comp:
        cp = state["wc"][layer]
        state["wext"].wproj(x, cp["planes"], cp["exc"], cp["ptr"], out, n, 1, nt, kz, cp["scales"], stages, db, ow, ssq,
                            1 if pdl else 0)
    else:
        d = state["dummy_i32"]
        state["wext"].wproj(x, state["wp"][layer], d, d, out, n, 0, nt, kz, d, stages, db, ow, ssq, 1 if pdl else 0)
    return out


def _prepare_w2(st, weights):
    st["wext"] = _w5ext()
    st["wc"] = {name: compress_nat(weights[name]) for name in ("pooler", "unpooler", "qkv_gate") if name in weights}
    st["wp"] = {name: plain_nat(weights[name]) for name in ("qkv_gate", "o") if name in weights}
    torch.cuda.synchronize()


FMT_PLAN = {"qkv_gate": ("cp", "zb", "wc"), "o": ("cp", "zb"), "pooler": ("cp", "zb"), "unpooler": ()}
STRICT_FORMATS = False
_LAYER_PART = {"qkv_gate": "attn", "o": "attn", "pooler": "pooler", "unpooler": "unpool"}


def _fmt_ok(p3, c, layer):
    """Whether config c (p3_proj / the fused qkv / the qkv split) reads only formats p3 holds for layer."""
    if c is None:
        return True
    k = c[0]
    if k == "w":
        return layer in p3.get("wc" if c[2] else "wp", {})
    if k == "nn":
        return layer in p3.get("wt", {})
    if k == "addmm_nn":
        return layer in p3.get("wt", {}) and layer in p3.get("zb", {})
    if k == "lin_b":
        return layer in p3.get("zb", {})
    comp = c[1] if k in ("b", "t") else k
    return layer in p3.get("cp" if comp else "pp", {})


def _p3_partial(weights, dev):
    """p3 of the partial path: the reference weights (no copies) and FMT_PLAN's formats."""
    st = {name: w.contiguous() for name, w in weights.items()}
    present = [n for n in p3_BF16_LAYERS if n in weights]

    def want(f):
        return [n for n in present if f in FMT_PLAN.get(n, ())]
    st["ext"] = p3_ext()
    st["wext"] = _w5ext()
    st["cp"] = {n: p3_compress(weights[n]) for n in want("cp")}
    st["pp"] = {n: p3_plain_planar(weights[n]) for n in want("pp")}
    st["wt"] = {n: weights[n].t().contiguous() for n in want("wt")}
    st["zb"] = {n: torch.zeros(weights[n].shape[0], dtype=torch.bfloat16, device=dev) for n in want("zb")}
    st["wc"] = {n: compress_nat(weights[n]) for n in want("wc") if n in ("pooler", "unpooler", "qkv_gate")}
    st["wp"] = {n: plain_nat(weights[n]) for n in want("wp") if n in ("qkv_gate", "o")}
    st["dummy_i32"] = torch.zeros(2, dtype=torch.int32, device=dev)
    st["empty_f"] = torch.empty(0, dtype=torch.float32, device=dev)
    torch.cuda.synchronize()
    return st


def _tuned_fmt_ok(p3, kind, T):
    """STRICT_FORMATS: each projection of kind at T has its tuned config's format."""
    def cfg_of(layer):
        c = p3_CFG.get((layer, T), "default")
        return p3_default(layer, T) if c == "default" else c
    if kind == "pooler":
        return _fmt_ok(p3, cfg_of("pooler"), "pooler")
    qc = QP_CFG.get(p3_bucket(T))
    if qc is not None and T <= qc[1] and _w_built(qc):
        q_ok = _fmt_ok(p3, qc, "qkv_gate")
    else:
        q_ok = _fmt_ok(p3, cfg_of("qkv_gate"), "qkv_gate")
    return q_ok and _fmt_ok(p3, cfg_of("o"), "o")


_C_INST = {(1, 1, 4, 2), (1, 1, 4, 1), (1, 0, 4, 1), (1, 2, 4, 1), (2, 2, 4, 1), (4, 2, 4, 1),
           (2, 1, 4, 1), (2, 0, 4, 1)}
_W_INST = {(16, 0, 6, 0, 1), (32, 0, 4, 0, 1), (16, 0, 6, 0, 2), (16, 1, 4, 0, 1), (16, 1, 4, 0, 2),
           (32, 1, 4, 0, 1), (16, 1, 8, 0, 1), (16, 1, 12, 0, 1), (16, 1, 8, 0, 2), (16, 1, 12, 0, 2), (16, 0, 8, 0, 1),
           (16, 0, 12, 0, 1)}


def _c_built(cfg, M):
    nt = 1 if M <= 8 else 2 if M <= 16 else 4
    return (nt, cfg[0], cfg[4], cfg[5]) in _C_INST


def _w_built(cfg):
    _, nt, comp, kz, stages = cfg[:5]
    db = cfg[5] if len(cfg) > 5 else 1
    return (nt, comp, stages, db % 100, 1 + db // 100) in _W_INST


def p3_kind(layer, M):
    """Which kernel p3_proj runs for (layer, M): "c" (cproj), "w" (wproj) or None (anything else)."""
    c = p3_CFG.get((layer, M), "default")
    if c == "default":
        c = p3_default(layer, M)
    if c is None:
        return None
    if c[0] == "w":
        return "w" if (M <= c[1] and _w_built(c)) else None
    if c[0] in ("nn", "addmm_nn", "lin_b", "b", "t"):
        return None
    return "c" if _c_built(c, M) else None


def p3_proj(x, layer, n, state, fx=None, pdl=False):
    """Projection dispatch from the bf16_proj submission (cfg tables keyed by token count).
    fx = (ow, ssq): the deferred-norm epilogue (only where p3_kind is "c" or "w")."""
    M = x.shape[0]
    if fx is not None:
        kind = p3_kind(layer, M)
        assert kind is not None and layer != "router"
    c = p3_CFG.get((layer, M), "default")
    if c == "default":
        c = p3_default(layer, M)
    if c is not None and not _fmt_ok(state, c, layer):
        assert fx is None, "p3_proj: the deferred-norm epilogue needs its config's format"
        c = None
    if c is not None and c[0] == "w" and M <= c[1] and _w_built(c):
        return _wproj(x.contiguous(), layer, n, state, c, fx, pdl)
    if c is not None and c[0] == "w":
        c = None
    if c is not None and c[0] not in ("nn", "addmm_nn", "lin_b", "b", "t") and not _c_built(c, M):
        c = None
    if c is not None and c[0] == "nn":
        return torch.mm(x, state["wt"][layer][:, :n])
    if c is not None and c[0] == "addmm_nn":
        return torch.addmm(state["zb"][layer][:n], x, state["wt"][layer][:, :n])
    if c is not None and c[0] == "lin_b":
        return F.linear(x, state[layer][:n], state["zb"][layer][:n])
    if c is not None:
        return p3_v3(x.contiguous(), layer, n, state, c, fx, pdl and c[0] not in ("b", "t"))
    return _bf16_gemm_dispatch_impl(x, state[layer][:n], None)


QP_CFG = {}


def _qp_ok(data, cfg):
    """The fused path's input assumptions (else the separate projection + _prep)."""
    return ((cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) == (16, 2, 64)
            and data["positions"].dtype == torch.int64 and data["cache_loc"].dtype == torch.int64
            and data["k_cache"].dtype == FP8 and data["v_cache"].dtype == FP8
            and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32
            and data["attn_input"].dtype == torch.bfloat16)


def _qkv_prep_fused(x, pos, loc, kc, vc, ks, vs, q8, inv, rope, ssz, state, c):
    """qkv projection + _prep in one wproj launch (the gate columns of the returned [T, 2304] only)."""
    _, nt, comp, kz, stages, db = c
    st = state["p3"]
    M = x.shape[0]
    out = torch.empty((M, 2304), dtype=torch.bfloat16, device=x.device)
    e0 = st["empty_f"]
    if comp:
        cp = st["wc"]["qkv_gate"]
        w, exc, ptr, sc = cp["planes"], cp["exc"], cp["ptr"], cp["scales"]
    else:
        w, exc, ptr, sc = st["wp"]["qkv_gate"], st["dummy_i32"], st["dummy_i32"], st["dummy_i32"]
    st["wext"].wproj_prep(x.contiguous(), w, exc, ptr, out, 2304, comp, nt, kz, sc, stages, db, pos, loc,
                          kc.view(torch.uint8), vc.view(torch.uint8), ks, vs, q8.view(torch.uint8), inv, RMS_EPS,
                          1 if rope else 0, ssz if ssz is not None else e0)
    return out


@triton.jit
def _xnorm_route(x_ptr, w_ptr, out_ptr, ids_ptr, cnt_ptr, list_ptr, ss_ptr, n_pairs, M, eps,
                 H: tl.constexpr, PERM: tl.constexpr, ROUTE: tl.constexpr, BLOCK: tl.constexpr):
    """Programs 0..M-1: out[m] = rmsnorm(x[m]) * (1 + w) (in the wgmma K order when PERM);
    programs M..M+31 (ROUTE): _route's per-expert pair lists."""
    pid = tl.program_id(0)
    if pid < M:
        L = tl.arange(0, H)
        if PERM:
            c = L // 64
            l = L % 64
            j = l // 16
            kk = l % 16
            t = (kk % 8) // 2
            r = (kk % 2) + 2 * (kk // 8)
            src = c * 64 + 16 * t + 4 * j + r
        else:
            src = L
        v = tl.load(x_ptr + pid * H + src).to(tl.float32)
        rr = tl.rsqrt(tl.sum(v * v, axis=0) / H + eps)
        w = tl.load(w_ptr + src)
        tl.store(out_ptr + pid * H + L, (v * rr * w).to(tl.bfloat16))
    else:
        if ROUTE:
            le = pid - M
            offs = tl.arange(0, BLOCK)
            valid = offs < n_pairs
            if le == 0:
                tl.store(ss_ptr + offs, tl.zeros((BLOCK,), dtype=tl.float32), mask=valid)
            ids = tl.load(ids_ptr + offs, mask=valid, other=-1)
            hit = (ids == le) & valid
            hit_i = hit.to(tl.int32)
            pos = tl.cumsum(hit_i, axis=0) - 1
            tl.store(list_ptr + le * M + pos, offs, mask=hit)
            tl.store(cnt_ptr + le, tl.sum(hit_i, axis=0))


def _moe(expert_input, lid, tw, state):
    """pre-expert norm (+ wgmma K permutation) and pair lists in one launch, then the experts."""
    k = state["okc"]
    M, H = expert_input.shape[0], D_EXPERT
    L = LOCAL_EXPERTS
    dev = expert_input.device
    n_pairs = M * TOP_K
    ext = k["ext"]
    cnt = torch.empty((L,), dtype=torch.int32, device=dev)
    lst = torch.empty((L, M), dtype=torch.int32, device=dev)
    ss = torch.empty((n_pairs,), dtype=torch.float32, device=dev)
    y = torch.empty((n_pairs, H), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    xn = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    w1 = W1_CFG.get(M)
    c1, c2 = _cfg(M)
    fr = 1 if (w1 is None and c1[8] and M <= 32) else 0
    route = not fr
    _xnorm_route[(M + (L if route else 0),)](
        expert_input, state["pre_expert_w1"], xn, lid, cnt, lst, ss, n_pairs, M, RMS_EPS,
        H=H, PERM=w1 is not None, ROUTE=route, BLOCK=triton.next_power_of_2(n_pairs),
        num_warps=GLUE_NW.get(("xnorm", _tbucket(M)), 8))
    if w1 is not None:
        (tg, sg_, mg, rg_, cg, ngg), (td, sd, md, rd, cd, ngd) = w1
        I = D_EXPERT
        inter = torch.empty((n_pairs, I), dtype=torch.bfloat16, device=dev)
        if FUSE_SILU:
            ext.wg1(xn, k["w13q"], k["w13s"], k["w13_gs"], cnt, lst, inter, 0, 2, tg, sg_, mg, rg_, cg, ngg, H, I,
                    k["post_norm_w"], ss)
        else:
            G = torch.empty((n_pairs, 2 * I), dtype=torch.float32, device=dev)
            ext.wg1(xn, k["w13q"], k["w13s"], k["w13_gs"], cnt, lst, G, 0, 0, tg, sg_, mg, rg_, cg, ngg, H, I,
                    k["post_norm_w"], ss)
            _silu_mul[(L, M)](G, cnt, lst, inter, M, I=I, BLOCK=I)
        ext.wg1(inter, k["w2q"], k["w2s"], k["w2_gs"], cnt, lst, y, 0, 1, td, sd, md, rd, cd, ngd, H, I,
                k["post_norm_w"], ss)
    else:
        inter = torch.empty((n_pairs, D_EXPERT), dtype=torch.bfloat16, device=dev)
        ext.gateup(xn, k["w13q"], k["w13s"], k["w13_gs"], cnt, lst, inter, 0, *c1[:5], c1[6], fr, c1[7], c1[9],
                   lid, ss, k["empty_f"], 0)
        ext.down(inter, k["w2q"], k["w2s"], k["w2_gs"], cnt, lst, y, 0, *c2[:5], c2[6], c2[7], c2[9],
                 c2[10], k["post_norm_w"], ss)
    _combine[(M, H // COMBINE_BH)](y, ss, lid, tw, out, H, 0, L, POST_NORM_EPS, BH=COMBINE_BH, num_warps=4)
    return out


FA_CFG = {}


def _fa_eligible(T):
    """The deferred pre-expert norm needs our pooler kernel (cproj / wproj epilogue), routing fused
    into gateup (fr: no route kernel) and the mma.sync expert path (not the wgmma one)."""
    c1, _ = _cfg(T)
    return (p3_kind("pooler", T) is not None and bool(c1[8]) and T <= 32 and W1_CFG.get(T) is None)


def _fa_on(T):
    return FA_CFG.get(p3_bucket(T), False) and _fa_eligible(T)


def _moe_fa(xw, ssq, lid, tw, state):
    """_moe with the pre-expert norm deferred: xw = bf16(e * (1 + w)) from the pooler's epilogue,
    ssq[t] = sum of e^2; gateup scales its accumulators by rsqrt(mean(e^2) + eps)."""
    k = state["okc"]
    M, H = xw.shape[0], D_EXPERT
    L = LOCAL_EXPERTS
    dev = xw.device
    n_pairs = M * TOP_K
    ext = k["ext"]
    c1, c2 = _cfg(M)
    assert c1[8] and M <= 32
    cnt = torch.empty((L,), dtype=torch.int32, device=dev)
    lst = torch.empty((L, M), dtype=torch.int32, device=dev)
    ss = torch.empty((n_pairs,), dtype=torch.float32, device=dev)
    y = torch.empty((n_pairs, H), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((n_pairs, D_EXPERT), dtype=torch.bfloat16, device=dev)
    b = p3_bucket(M)
    ext.gateup(xw, k["w13q"], k["w13s"], k["w13_gs"], cnt, lst, inter, 0, *c1[:5], c1[6], 1, c1[7], c1[9],
               lid, ss, ssq, 1 if MOE_PDL.get(("gateup", b)) else 0)
    ext.down(inter, k["w2q"], k["w2s"], k["w2_gs"], cnt, lst, y, 0, *c2[:5], c2[6], c2[7], c2[9],
             c2[10], k["post_norm_w"], ss)
    if _GDC_OK and MOE_PDL.get(("combine", b)):
        _combinep[(M, H // COMBINE_BH)](y, ss, lid, tw, out, H, 0, L, POST_NORM_EPS, BH=COMBINE_BH, num_warps=4,
                                        launch_pdl=True)
    else:
        _combine[(M, H // COMBINE_BH)](y, ss, lid, tw, out, H, 0, L, POST_NORM_EPS, BH=COMBINE_BH, num_warps=4)
    return out


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def _graph_run(fn):
    """fn's outputs when it runs inside a CUDA graph (warm-up on a side stream, capture, replay)."""
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outs = fn()
    g.replay()
    torch.cuda.synchronize()
    return tuple(o.clone() for o in outs), g


CP_PDL = {}


def _cp_pdl(layer, T):
    return CP_PDL.get((layer, p3_bucket(T)), False) and p3_kind(layer, T) in ("c", "w")


def _tbucket(t):
    for b in (1, 8, 16, 32, 128, 256):
        if t <= b:
            return b
    return 256


GLUE_NW = {}


WG_VERIFY = True


WG_NS = {}


def attention_wg(q8, k_cache, v_cache, page_table, cache_seqlens, k_scale, v_scale, gate, cfg, eps, max_keys):
    """Full-context verify (q_len 8, 16/2 heads, dim 64): wgmma split-KV kernel + Triton combine and gate."""
    batch, L = cfg["batch"], cfg["q_len"]
    hq, d = cfg["num_q_heads"], cfg["head_dim"]
    ns = WG_NS.get(batch, max(1, min(512 // batch, 128)))
    dev = q8.device
    T = batch * L
    po = torch.empty((T, hq, ns, d), dtype=torch.float32, device=dev)
    pm = torch.empty((T, hq, ns), dtype=torch.float32, device=dev)
    pl = torch.empty((T, hq, ns), dtype=torch.float32, device=dev)
    _w8ext().attn_wg8(q8, k_cache, v_cache, page_table, cache_seqlens, k_scale, v_scale, po, pm, pl, ns,
                      cfg["page_size"], cfg["sm_scale"] * cfg["qk_scale_factor"], W8_VAR, 0, 0, 2)
    out = torch.empty((T, hq * d), dtype=torch.bfloat16, device=dev)
    _cg("wg", po, pm, pl, gate, out, eps, ns, hq, d)
    return out


def _build_exts():
    """The CUDA extensions, built concurrently: nvcc runs in subprocesses and each build has its own directory."""
    import concurrent.futures as cf
    import os
    import time as _t
    t0 = _t.time()

    def one(nf):
        a = _t.time()
        nf[1]()
        return nf[0], _t.time() - a
    fns = (("moe", _ext), ("proj3", p3_ext), ("attn_wg8", _w8ext), ("proj5", _w5ext))
    try:
        with cf.ThreadPoolExecutor(len(fns)) as ex:
            res = list(ex.map(one, fns))
    except Exception as e:
        print("prepare: concurrent extension build failed, building one by one:", repr(e)[:300], flush=True)
        res = [one(nf) for nf in fns]
    try:
        ncpu = len(os.sched_getaffinity(0))
    except Exception:
        ncpu = os.cpu_count()
    print(f"prepare: {len(fns)} extensions built concurrently in {_t.time() - t0:.1f} s on {ncpu} CPUs ("
          + ", ".join(f"{n} {d:.0f} s" for n, d in res) + ")", flush=True)


_W8_SRC_PY = r'''

def _wg8_asm():
    qk_out = ", ".join("%{}".format(i) for i in range(64))
    pv_out = ", ".join("%{}".format(i) for i in range(32))
    qk = (
        "template <int SCALE_D> __device__ __forceinline__ void wg_qk(float (&d)[64], uint64_t da, uint64_t db) {\n"
        "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {" + qk_out + "}, %64, %65, p, 1, 1;\\n}\\n\"\n"
        "    : " + ", ".join('"+f"(d[{}])'.format(i) for i in range(64)) + "\n"
        "    : \"l\"(da), \"l\"(db), \"n\"(SCALE_D));\n}\n")
    pv = (
        "__device__ __forceinline__ void wg_pv(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {\n"
        "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {" + pv_out + "}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\\n}\\n\"\n"
        "    : " + ", ".join('"+f"(d[{}])'.format(i) for i in range(32)) + "\n"
        "    : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(db));\n}\n")
    pv8 = (
        "__device__ __forceinline__ void wg_pv8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {\n"
        "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\\n}\\n\"\n"
        "    : \"+f\"(d[0]), \"+f\"(d[1]), \"+f\"(d[2]), \"+f\"(d[3])\n"
        "    : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(db));\n}\n")
    o16 = ", ".join("%{}".format(i) for i in range(32))
    qk16 = (
        "template <int SCALE_D> __device__ __forceinline__ void wg_qk16(uint32_t (&d)[32], uint64_t da, uint64_t db) {\n"
        "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %34, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {" + o16 + "}, %32, %33, p, 1, 1;\\n}\\n\"\n"
        "    : " + ", ".join('"+r"(d[{}])'.format(i) for i in range(32)) + "\n"
        "    : \"l\"(da), \"l\"(db), \"n\"(SCALE_D));\n}\n")
    q64_out = ", ".join("%{}".format(i) for i in range(32))
    qk64 = (
        "template <int SCALE_D> __device__ __forceinline__ void wg_qk64(float (&d)[32], uint64_t da, uint64_t db) {\n"
        "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %34, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {" + q64_out + "}, %32, %33, p, 1, 1;\\n}\\n\"\n"
        "    : " + ", ".join('"+f"(d[{}])'.format(i) for i in range(32)) + "\n"
        "    : \"l\"(da), \"l\"(db), \"n\"(SCALE_D));\n}\n")
    pv8f = (
        "__device__ __forceinline__ void wg_pv8f(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {\n"
        "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {" + pv_out + "}, {%32, %33, %34, %35}, %36, p, 1, 1;\\n}\\n\"\n"
        "    : " + ", ".join('"+f"(d[{}])'.format(i) for i in range(32)) + "\n"
        "    : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(db));\n}\n")
    return qk + qk16 + pv + pv8 + qk64 + pv8f


WG8_SRC = r"""
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <climits>

namespace okw8 {

constexpr int TK = 128;
constexpr int HT = TK * 64;
constexpr int STAGE = 4 * HT;
constexpr int VH_OFF = 0;
constexpr int Q_OFF = 2 * TK * 128;
constexpr int ONES_OFF = Q_OFF + 2 * 64 * 64;
constexpr int PT_OFF = ONES_OFF + 1024;
constexpr int ST_OFF = PT_OFF + 4 * TK * 4;
static_assert(ST_OFF % 1024 == 0, "stage alignment");
template <bool HC, bool SUMT, int PTN = 4> struct L8 {
  static constexpr int VH = 0;
  static constexpr int Q = HC ? TK * 128 : 2 * TK * 128;
  static constexpr int PT = Q + (HC ? 4096 : 8192);
  static constexpr int ONES = PT + PTN * TK * 4;
  static constexpr int ST = HC ? ((ONES + (SUMT ? 1024 : 0) + 1023) / 1024 * 1024) : ((ONES + 1024 + 1023) / 1024 * 1024);
  static constexpr int STG = HC ? 2 * HT : STAGE;
  __host__ __device__ static constexpr int KOFF(int h) { return HC ? 0 : h * HT; }
  __host__ __device__ static constexpr int VOFF(int h) { return HC ? HT : 2 * HT + h * HT; }
  __host__ __device__ static constexpr int SMEM(int S) { return ST + S * STG + 1024; }
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int K> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(K) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void cp_mbar_arrive(uint32_t a) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nLAB_W:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra LAB_W;\n}\n"
               ::"r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
template <int ND> __device__ __forceinline__ void fence_f(float (&d)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
template <int ND> __device__ __forceinline__ void fence_u(uint32_t (&d)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; ++i) asm volatile("" : "+r"(d[i])::"memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ int lds32(uint32_t a) {
  int v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ uint64_t desc_k64(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;
  d |= (uint64_t)2 << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_mn128(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_ones(uint32_t addr) {
  uint64_t d = (uint64_t)((addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)(128 >> 4) << 16;
  d |= (uint64_t)(256 >> 4) << 32;
  return d;
}
__device__ __forceinline__ uint32_t cvt_h2(float hi, float lo) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ float ex2f(float x) {
  float d;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(x));
  return d;
}
__device__ __forceinline__ float ex2_poly(float x) {
  x = fmaxf(x, -30.f);
  const float t = __fadd_rn(x, 12582912.f);
  const float f = __fsub_rn(x, __fsub_rn(t, 12582912.f));
  const float q = fmaf(fmaf(fmaf(0.055118882f, f, 0.24221086f), f, 0.69326042f), f, 1.0f);
  return __uint_as_float((uint32_t)__float_as_int(t) * 0x800000u + (uint32_t)__float_as_int(q));
}
template <bool POLY> __device__ __forceinline__ float ex2s(float x) {
  if constexpr (POLY) return ex2_poly(x); else return ex2f(x);
}
__device__ __forceinline__ void fence4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d)::"memory");
}
__device__ __forceinline__ uint32_t ex2_h2(uint32_t x) {
  uint32_t d;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t two) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two & 0xFFFFu), __NV_E4M3);
  return (uint32_t)h.x | ((uint32_t)h.y << 16);
}

@@ASM@@

#define W8_TM(k) do { } while (0)

template <int S, bool PAGE1, int MINB, int VAR, int DIAG>
__global__ void __launch_bounds__(((VAR & 64) ? 128 : 256), MINB)
attn_wg8_kernel(const uint8_t* __restrict__ q8, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ ksp,
                const float* __restrict__ vsp, float* __restrict__ po, float* __restrict__ pm,
                float* __restrict__ pl, int ns, int max_pages, int page, float sm_scale, int window) {
  constexpr bool EXP32 = (VAR & 1) != 0, SUMT = (VAR & 2) != 0, PTS = (VAR & 4) != 0 && PAGE1;
  constexpr bool UNI = (VAR & 8) != 0, F16S = (VAR & 16) != 0, LATEPV = (VAR & 32) != 0, HC = (VAR & 64) != 0;
  constexpr bool PVI = (VAR & (128 | 1024 | 2048)) != 0 && EXP32 && !SUMT && !F16S && DIAG == 0;
  constexpr int PG = (VAR & 2048) ? 4 : (VAR & 1024) ? 2 : 1;
  constexpr bool POLY1 = (VAR & 256) != 0, POLY2 = (VAR & 512) != 0;
  constexpr bool TREE = (VAR & 4096) != 0 && EXP32 && !PVI && !F16S && !SUMT;
  constexpr bool TIMERS = (VAR & 8192) != 0;
  constexpr bool PP = (VAR & 16384) != 0 && !HC && !SUMT && !LATEPV && !PVI && !F16S && DIAG == 0;
  constexpr int TOK = PP ? ((VAR >> 15) & 3) : 0;
  constexpr bool RF0 = PP && (VAR & 131072) != 0, RF1 = PP && (VAR & 262144) != 0;
  constexpr bool LDF = (VAR & 524288) != 0 && !HC;
  constexpr int VCG = (VAR & 2097152) ? 4 : (VAR & 1048576) ? 2 : 1;
  constexpr bool RFX = PP && !RF1 && (VAR & 4194304) != 0;
  constexpr bool RFV = PP && !RF0 && (VAR & 8388608) != 0 && VCG == 1;
  constexpr bool F8 = (VAR & 16777216) != 0 && EXP32 && !SUMT && !F16S && !PVI && !TREE && !LATEPV && !HC && !RFX
                      && DIAG == 0;
  constexpr bool VT = F8 && (VAR & 33554432) != 0;
  constexpr bool VT2 = VT && (VAR & 67108864) != 0;
  constexpr int PTN = S + 1 <= 4 ? 4 : 8;
  using LY = L8<HC, SUMT, PTN>;
  constexpr int NTH = HC ? 128 : 256;
  constexpr bool DO_QK = DIAG <= 2, DO_VCVT = DIAG != 4, DO_PV = DIAG == 0 || DIAG == 1;
  static_assert(S + 1 <= PTN, "page-table ring too small");
  static_assert(LY::ST % 1024 == 0, "stage alignment");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  const uint32_t mbf = base + LY::ONES, mbe = base + LY::ONES + 64;
  if constexpr (PP) {
    if (threadIdx.x == 0) {
#pragma unroll
      for (int i = 0; i < S; ++i) {
        mbar_init(mbf + 8 * i, 256);
        mbar_init(mbe + 8 * i, 256);
      }
      mbar_fence_init();
    }
    __syncthreads();
  }
  const int s = blockIdx.x, b = blockIdx.y;
  int h = HC ? (int)blockIdx.z : (int)(threadIdx.x >> 7);
  if constexpr (UNI && !HC) h = __shfl_sync(0xffffffffu, h, 0);
  const int tid = threadIdx.x & 127;
  const int warp = tid >> 5, lane = tid & 31, q4 = lane & 3, g = lane >> 2;
  const int seqlen = seqlens[b];
  const int qpos0 = seqlen - 8;
  const int kstart = window > 0 ? max(0, qpos0 - window + 1) : 0;
  int per = (seqlen - kstart + ns - 1) / ns;
  per = (per + TK - 1) / TK * TK;
  const int lo = kstart + s * per;
  const int hi = min(lo + per, seqlen);
  const int nt = hi > lo ? (hi - lo + TK - 1) / TK : 0;
  const float scale = sm_scale * 1.4426950408889634f * ksp[0];
  const int* ptb = pt + (size_t)b * max_pages;
  const int sw = (tid >> 1) & 3;

  if constexpr (SUMT) {
    for (int i = threadIdx.x; i < 256; i += NTH)
      *reinterpret_cast<uint32_t*>(smem_raw + (base - raw) + LY::ONES + i * 4) = 0x3C003C00u;
  }
  {
    const int r = tid >> 1;
    const uint8_t* src = q8 + ((size_t)(b * 8 + (r >> 3)) * 16 + h * 8 + (r & 7)) * 64;
    const int rs = (r >> 1) & 3;
#pragma unroll
    for (int c2 = 0; c2 < 2; ++c2) {
      const int c = (tid & 1) * 2 + c2;
      cp_async16(base + LY::Q + (HC ? 0 : h * 4096) + r * 64 + ((c ^ rs) << 4), src + c * 16, 16);
    }
  }
  const int at = threadIdx.x;
  auto pt_chunk = [&](int t) {
    if (t < nt && at < TK) {
      const int key = lo + t * TK + at;
      const bool ok = key < hi;
      cp_async4(base + LY::PT + (t & (PTN - 1)) * (TK * 4) + at * 4, ptb + (ok ? key : lo), ok ? 4u : 0u);
    }
  };
  auto load_tile = [&](int j) {
    if (j < nt) {
      const uint32_t st = base + LY::ST + (j % S) * LY::STG;
      const bool ring = PTS && j >= S;
      if constexpr (LDF) {
        int rowv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int kr = i * 32 + (at >> 3);
          const int key = lo + j * TK + kr;
          rowv[i] = 0;
          if (key < hi) {
            if (ring) rowv[i] = lds32(base + LY::PT + (j & (PTN - 1)) * (TK * 4) + kr * 4);
            else rowv[i] = PAGE1 ? ptb[key] : ptb[key / page] * page + key % page;
          }
        }
        if constexpr (PTS) pt_chunk(j + S);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int kr = i * 32 + (at >> 3);
          const int c8 = at & 7, hh = c8 >> 2, c = c8 & 3;
          const bool ok = lo + j * TK + kr < hi;
          const uint32_t dst = st + LY::KOFF(hh) + kr * 64 + ((c ^ ((kr >> 1) & 3)) << 4);
          const uint32_t nb = ok ? 16u : 0u;
          cp_async16(dst, kc + (size_t)rowv[i] * 128 + c8 * 16, nb);
          cp_async16(dst + (LY::VOFF(hh) - LY::KOFF(hh)), vc + (size_t)rowv[i] * 128 + c8 * 16, nb);
        }
      } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int kr = HC ? i * 32 + (at >> 2) : i * 32 + (at >> 3);
        const int c8 = HC ? (h * 4 + (at & 3)) : (at & 7), hh = c8 >> 2, c = c8 & 3;
        const int key = lo + j * TK + kr;
        const bool ok = key < hi;
        int row = 0;
        if (ok) {
          if (ring) row = lds32(base + LY::PT + (j & (PTN - 1)) * (TK * 4) + kr * 4);
          else row = PAGE1 ? ptb[key] : ptb[key / page] * page + key % page;
        }
        const uint32_t dst = st + LY::KOFF(hh) + kr * 64 + ((c ^ ((kr >> 1) & 3)) << 4);
        const uint32_t nb = ok ? 16u : 0u;
        cp_async16(dst, kc + (size_t)row * 128 + c8 * 16, nb);
        cp_async16(dst + (LY::VOFF(hh) - LY::KOFF(hh)), vc + (size_t)row * 128 + c8 * 16, nb);
      }
      if constexpr (PTS) pt_chunk(j + S);
      }
      if constexpr (PP) cp_mbar_arrive(mbf + (j % S) * 8);
    }
    if constexpr (!PP) cp_commit();
  };
  auto load_row = [&](int jt, int i) {
    const uint32_t st = base + LY::ST + (jt % S) * LY::STG;
    const bool ring = PTS && jt >= S;
    const int kr = i * 32 + (at >> 3);
    const int c8 = at & 7, hh = c8 >> 2, c = c8 & 3;
    const int key = lo + jt * TK + kr;
    const bool ok = key < hi;
    int row = 0;
    if (ok) {
      if (ring) row = lds32(base + LY::PT + (jt & (PTN - 1)) * (TK * 4) + kr * 4);
      else row = PAGE1 ? ptb[key] : ptb[key / page] * page + key % page;
    }
    const uint32_t dst = st + LY::KOFF(hh) + kr * 64 + ((c ^ ((kr >> 1) & 3)) << 4);
    const uint32_t nb = ok ? 16u : 0u;
    cp_async16(dst, kc + (size_t)row * 128 + c8 * 16, nb);
    cp_async16(dst + (LY::VOFF(hh) - LY::KOFF(hh)), vc + (size_t)row * 128 + c8 * 16, nb);
    if (i == 3) {
      if constexpr (PTS) pt_chunk(jt + S);
      if constexpr (PP) cp_mbar_arrive(mbf + (jt % S) * 8);
    }
  };
#pragma unroll
  for (int j = 0; j < S; ++j) load_tile(j);

  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float osum[4] = {0.f, 0.f, 0.f, 0.f};
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const int lim0w = qpos0 + 2 * warp;
  const int low0 = window > 0 ? lim0w - window + 1 : INT_MIN;
  const int lowmax = window > 0 ? qpos0 + 8 - window : INT_MIN;
  const uint32_t qa = base + LY::Q + (HC ? 0 : h * 4096);
  const uint32_t vha = base + LY::VH + (HC ? 0 : h * (TK * 128));
  const uint64_t dq0 = desc_k64(qa), dq1 = desc_k64(qa + 32);
  const uint64_t dk0 = desc_k64(base + LY::ST + LY::KOFF(h));
  const uint64_t dv0 = desc_mn128(vha);
  const uint64_t d1s = desc_ones(base + LY::ONES);
  uint32_t p[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) p[i] = 0u;
  uint32_t p8[F8 ? 16 : 1];
#pragma unroll
  for (int i = 0; i < (F8 ? 16 : 1); ++i) p8[i] = 0u;
  uint32_t vt_a0 = 0u, vt_a1 = 0u, vt_s0 = 0u, vt_s1 = 0u;
  if constexpr (VT2) {
    const int mi = lane >> 3, rr = lane & 7;
    const uint32_t lb = (uint32_t)((32 * warp + 8 * (mi & 1) + rr) * 64);
    vt_a0 = lb + ((((mi >> 1)) ^ (rr >> 1)) << 4);
    vt_a1 = lb + (((2 + (mi >> 1)) ^ (rr >> 1)) << 4);
    const int jp = lane & 7, sA = (mi & 1) ? (jp < 4 ? 1 : 0) : (jp >= 4 ? 1 : 0);
    const int r7 = (2 * jp + sA) & 7;
    const uint32_t sb = vha + 2048u * (mi >> 1) + 1024u * ((2 * jp + sA) >> 3) + 128u * r7;
    vt_s0 = sb + (((2 * warp) ^ r7) << 4);
    vt_s1 = sb + (((2 * warp + 1) ^ r7) << 4);
  }

  if constexpr (TOK != 0) {
    if (h == 1 && nt > 0) nb_arrive(1, 256);
  }
  for (int j = 0; j < nt; ++j) {
    W8_TM(0);
    if constexpr (PP) {
      if (!RF0 && !RFV && h == 0 && j >= 1 && j - 1 + S < nt) {
        mbar_wait(mbe + ((j - 1) % S) * 8, ((j - 1) / S) & 1);
        load_tile(j - 1 + S);
      }
      W8_TM(1);
      mbar_wait(mbf + (j % S) * 8, (j / S) & 1);
      fence_async_smem();
      nb_sync(3 + h, 128);
    } else {
      cp_wait<S - 1>();
      W8_TM(1);
      fence_async_smem();
      __syncthreads();
    }
    W8_TM(2);
    if constexpr (LATEPV && DO_PV) {
      if (j > 0) {
        wg_wait<0>();
        fence_f(o);
        fence_f(osum);
        fence_u(p);
      }
    }
    const uint32_t ka = base + LY::ST + (j % S) * LY::STG + LY::KOFF(h);
    float sc[F16S ? 1 : 64];
    uint32_t sh[F16S ? 32 : 1];
    if constexpr (!DO_QK) {
#pragma unroll
      for (int i = 0; i < (F16S ? 32 : 64); ++i) { if constexpr (F16S) sh[i] = 0u; else sc[i] = 0.f; }
    } else {
      const uint64_t dk = UNI ? dk0 + (uint64_t)(((j % S) * LY::STG) >> 4) : desc_k64(ka);
      wg_fence();
      if constexpr (F16S) {
        wg_qk16<0>(sh, dq0, dk);
        wg_qk16<1>(sh, dq1, dk + 2);
      } else {
        wg_qk<0>(sc, dq0, dk);
        wg_qk<1>(sc, dq1, dk + 2);
      }
      wg_commit();
    }
    W8_TM(3);
    if constexpr (VT) {
      const uint32_t vsrc = ka + (LY::VOFF(h) - LY::KOFF(h));
      const int q = lane & 3, jj = lane >> 2, mi = lane >> 3, rr = lane & 7;
      const bool swp = jj >= 4;
      const uint32_t selA = swp ? 0x7531u : 0x6420u, selB = swp ? 0x6420u : 0x7531u;
      if constexpr (VT2) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          uint32_t R0, R1, R2, R3;
          ldsm4t(vsrc + ((n & 1) ? vt_a1 : vt_a0) + 1024u * (n >> 1), R0, R1, R2, R3);
          stsm4(((n >> 1) ? vt_s1 : vt_s0) + 4096u * (n & 1), prmt(R0, R1, selA), prmt(R0, R1, selB),
                prmt(R2, R3, selA), prmt(R2, R3, selB));
        }
      } else
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int blk = 2 * warp + (n >> 1), c0 = 2 * (n & 1);
        const int key = 16 * blk + 8 * (mi & 1) + rr, cc = c0 + (mi >> 1);
        uint32_t R0, R1, R2, R3;
        ldsm4t(vsrc + key * 64 + ((cc ^ ((key >> 1) & 3)) << 4), R0, R1, R2, R3);
#pragma unroll
        for (int hh2 = 0; hh2 < 2; ++hh2) {
          const uint32_t X = hh2 ? R2 : R0, Y = hh2 ? R3 : R1;
          const int d = 16 * (c0 + hh2) + 2 * jj;
          const int ra = d + (swp ? 1 : 0), rb = d + (swp ? 0 : 1);
          sts32(vha + (ra >> 3) * 1024 + (ra & 7) * 128 + ((blk ^ (ra & 7)) << 4) + 4 * q, prmt(X, Y, selA));
          sts32(vha + (rb >> 3) * 1024 + (rb & 7) * 128 + ((blk ^ (rb & 7)) << 4) + 4 * q, prmt(X, Y, selB));
        }
      }
    }
    if constexpr (DO_VCVT && !F8) {
      const uint32_t vr = ka + (LY::VOFF(h) - LY::KOFF(h)) + tid * 64;
      const uint32_t vd = vha + tid * 128;
      const int s7 = tid & 7;
      const bool rfv = RFV && h == 0 && j >= 1 && j - 1 + S < nt;
      if constexpr (RFV) {
        if (rfv) mbar_wait(mbe + ((j - 1) % S) * 8, ((j - 1) / S) & 1);
      }
#pragma unroll
      for (int c0 = 0; c0 < 4; c0 += VCG) {
        uint4 wv[VCG];
#pragma unroll
        for (int u = 0; u < VCG; ++u) wv[u] = lds128(vr + (((c0 + u) ^ sw) << 4));
#pragma unroll
        for (int u = 0; u < VCG; ++u) {
          const int c = c0 + u;
          const uint4 w = wv[u];
          sts128(vd + (((2 * c) ^ s7) << 4), e4m3x2_to_h2(w.x), e4m3x2_to_h2(w.x >> 16), e4m3x2_to_h2(w.y),
                 e4m3x2_to_h2(w.y >> 16));
          sts128(vd + (((2 * c + 1) ^ s7) << 4), e4m3x2_to_h2(w.z), e4m3x2_to_h2(w.z >> 16), e4m3x2_to_h2(w.w),
                 e4m3x2_to_h2(w.w >> 16));
        }
        if constexpr (RFV) {
          if (rfv) load_row(j - 1 + S, c0);
        }
      }
    }
    W8_TM(4);
    fence_async_smem();
    if constexpr (DO_QK) wg_wait<0>();
    W8_TM(5);
    if constexpr (PP) {
      mbar_arrive(mbe + (j % S) * 8);
      if (!RF1 && h == 1 && j + S < nt) {
        mbar_wait(mbe + (j % S) * 8, (j / S) & 1);
        W8_TM(6);
        if constexpr (!RFX) load_tile(j + S);
      }
    } else {
      __syncthreads();
      W8_TM(6);
      load_tile(j + S);
    }
    W8_TM(7);
    if constexpr (DIAG >= 3) continue;
    if constexpr (F16S) fence_u(sh); else fence_f(sc);

    const int k0 = lo + j * TK;
    float a0 = 1.f, a1 = 1.f;
    uint32_t s0 = 0u, s1 = 0u;
    float f0 = 0.f, f1 = 0.f;
    if constexpr (DIAG == 1) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if constexpr (F16S) {
          p[2 * i] = sh[2 * i];
          p[2 * i + 1] = sh[2 * i + 1];
        } else {
          p[2 * i] = __float_as_uint(sc[4 * i]) ^ __float_as_uint(sc[4 * i + 1]);
          p[2 * i + 1] = __float_as_uint(sc[4 * i + 2]) ^ __float_as_uint(sc[4 * i + 3]);
        }
      }
    } else if constexpr (F16S) {
      if (k0 + TK > hi || k0 + TK - 1 > qpos0 || k0 < lowmax) {
        const int lim0 = min(hi - 1, lim0w), lim1 = min(hi - 1, lim0w + 1);
#pragma unroll
        for (int i = 0; i < 16; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = k0 + 8 * i + 2 * q4 + e;
            const uint32_t keep = e ? 0x0000FFFFu : 0xFFFF0000u, ninf = e ? 0xFC000000u : 0x0000FC00u;
            if (key > lim0 || key < low0) sh[2 * i] = (sh[2 * i] & keep) | ninf;
            if (key > lim1 || key < low0 + 1) sh[2 * i + 1] = (sh[2 * i + 1] & keep) | ninf;
          }
      }
      __half2 x0 = *reinterpret_cast<__half2*>(&sh[0]), x1 = *reinterpret_cast<__half2*>(&sh[1]);
#pragma unroll
      for (int i = 1; i < 16; ++i) {
        x0 = __hmax2(x0, *reinterpret_cast<__half2*>(&sh[2 * i]));
        x1 = __hmax2(x1, *reinterpret_cast<__half2*>(&sh[2 * i + 1]));
      }
      float mx0 = fmaxf(__low2float(x0), __high2float(x0)), mx1 = fmaxf(__low2float(x1), __high2float(x1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const float n0 = fmaxf(m0, mx0 * scale), n1 = fmaxf(m1, mx1 * scale);
      const __half h0 = __float2half_rn(n0 == -INFINITY ? 0.f : -n0), h1 = __float2half_rn(n1 == -INFINITY ? 0.f : -n1);
      const float u0 = -__half2float(h0), u1 = -__half2float(h1);
      a0 = exp2f(m0 - u0);
      a1 = exp2f(m1 - u1);
      m0 = n0 == -INFINITY ? n0 : u0;
      m1 = n1 == -INFINITY ? n1 : u1;
      const __half2 sc2 = __float2half2_rn(scale), nu0 = __half2half2(h0), nu1 = __half2half2(h1);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const __half2 y0 = __hfma2(*reinterpret_cast<__half2*>(&sh[2 * i]), sc2, nu0);
        const __half2 y1 = __hfma2(*reinterpret_cast<__half2*>(&sh[2 * i + 1]), sc2, nu1);
        p[2 * i] = ex2_h2(*reinterpret_cast<const uint32_t*>(&y0));
        p[2 * i + 1] = ex2_h2(*reinterpret_cast<const uint32_t*>(&y1));
        if constexpr (!SUMT) {
          s0 = hadd2(s0, p[2 * i]);
          s1 = hadd2(s1, p[2 * i + 1]);
        }
      }
    } else {
      if constexpr (TOK == 2) nb_sync(1 + h, 256);
      if (k0 + TK > hi || k0 + TK - 1 > qpos0 || k0 < lowmax) {
        const int lim0 = min(hi - 1, lim0w), lim1 = min(hi - 1, lim0w + 1);
#pragma unroll
        for (int i = 0; i < 16; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = k0 + 8 * i + 2 * q4 + e;
            if (key > lim0 || key < low0) sc[4 * i + e] = -INFINITY;
            if (key > lim1 || key < low0 + 1) sc[4 * i + 2 + e] = -INFINITY;
          }
      }
      float mx0 = -INFINITY, mx1 = -INFINITY;
      if constexpr (TREE) {
        float ma[4], mb[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          ma[k] = fmaxf(sc[4 * k], sc[4 * k + 1]);
          mb[k] = fmaxf(sc[4 * k + 2], sc[4 * k + 3]);
        }
#pragma unroll
        for (int i = 4; i < 16; ++i) {
          ma[i & 3] = fmaxf(ma[i & 3], fmaxf(sc[4 * i], sc[4 * i + 1]));
          mb[i & 3] = fmaxf(mb[i & 3], fmaxf(sc[4 * i + 2], sc[4 * i + 3]));
        }
        mx0 = fmaxf(fmaxf(ma[0], ma[1]), fmaxf(ma[2], ma[3]));
        mx1 = fmaxf(fmaxf(mb[0], mb[1]), fmaxf(mb[2], mb[3]));
      } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        mx0 = fmaxf(mx0, fmaxf(sc[4 * i], sc[4 * i + 1]));
        mx1 = fmaxf(mx1, fmaxf(sc[4 * i + 2], sc[4 * i + 3]));
      }
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const float n0 = fmaxf(m0, mx0 * scale), n1 = fmaxf(m1, mx1 * scale);
      const float u0 = n0 == -INFINITY ? 0.f : n0, u1 = n1 == -INFINITY ? 0.f : n1;
      const float v0 = F8 ? u0 - 8.f : u0, v1 = F8 ? u1 - 8.f : u1;
      a0 = exp2f(m0 - u0);
      a1 = exp2f(m1 - u1);
      m0 = n0;
      m1 = n1;
      W8_TM(8);
      if constexpr (TOK == 1 || TOK == 3) nb_sync(1 + h, 256);
      if constexpr (PVI) {
        if (__any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            o[4 * i] *= a0;
            o[4 * i + 1] *= a0;
            o[4 * i + 2] *= a1;
            o[4 * i + 3] *= a1;
          }
        }
        fence_f(o);
#pragma unroll
        for (int kg = 0; kg < 8; kg += PG) {
#pragma unroll
          for (int ii = 0; ii < 2 * PG; ++ii) {
            const int i = 2 * kg + ii;
            const float y0 = ex2f(fmaf(sc[4 * i], scale, -u0));
            const float y1 = ex2s<POLY2>(fmaf(sc[4 * i + 1], scale, -u0));
            const float y2 = ex2s<POLY1>(fmaf(sc[4 * i + 2], scale, -u1));
            const float y3 = ex2s<POLY1 || POLY2>(fmaf(sc[4 * i + 3], scale, -u1));
            p[2 * i] = cvt_h2(y1, y0);
            p[2 * i + 1] = cvt_h2(y3, y2);
            f0 += y0 + y1;
            f1 += y2 + y3;
          }
#pragma unroll
          for (int kk = kg; kk < kg + PG; ++kk) fence4(p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]);
          wg_fence();
#pragma unroll
          for (int kk = kg; kk < kg + PG; ++kk)
            wg_pv(o, p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3], desc_mn128(vha + kk * 2048));
        }
        wg_commit();
      } else if constexpr (TREE) {
        float fa[4] = {0.f, 0.f, 0.f, 0.f}, fb[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float y0 = ex2f(fmaf(sc[4 * i], scale, -u0)), y1 = ex2f(fmaf(sc[4 * i + 1], scale, -u0));
          const float y2 = ex2f(fmaf(sc[4 * i + 2], scale, -u1)), y3 = ex2f(fmaf(sc[4 * i + 3], scale, -u1));
          p[2 * i] = cvt_h2(y1, y0);
          p[2 * i + 1] = cvt_h2(y3, y2);
          fa[i & 3] += y0 + y1;
          fb[i & 3] += y2 + y3;
        }
        f0 = (fa[0] + fa[1]) + (fa[2] + fa[3]);
        f1 = (fb[0] + fb[1]) + (fb[2] + fb[3]);
      } else if constexpr (F8) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        float y[8];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int i = 2 * t + u;
          y[4 * u] = ex2f(fmaf(sc[4 * i], scale, -v0));
          y[4 * u + 1] = ex2f(fmaf(sc[4 * i + 1], scale, -v0));
          y[4 * u + 2] = ex2f(fmaf(sc[4 * i + 2], scale, -v1));
          y[4 * u + 3] = ex2f(fmaf(sc[4 * i + 3], scale, -v1));
          f0 += y[4 * u] + y[4 * u + 1];
          f1 += y[4 * u + 2] + y[4 * u + 3];
        }
        p8[2 * t] = e4m3x4(y[0], y[1], y[4], y[5]);
        p8[2 * t + 1] = e4m3x4(y[2], y[3], y[6], y[7]);
      }
      } else {
      const bool rfx = RFX && h == 1 && j + S < nt;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if constexpr (RFX) {
          if (rfx && (i & 3) == 1) load_row(j + S, i >> 2);
        }
        if constexpr (EXP32) {
          const float y0 = ex2f(fmaf(sc[4 * i], scale, -u0));
          const float y1 = ex2s<POLY2>(fmaf(sc[4 * i + 1], scale, -u0));
          const float y2 = ex2s<POLY1>(fmaf(sc[4 * i + 2], scale, -u1));
          const float y3 = ex2s<POLY1 || POLY2>(fmaf(sc[4 * i + 3], scale, -u1));
          p[2 * i] = cvt_h2(y1, y0);
          p[2 * i + 1] = cvt_h2(y3, y2);
          if constexpr (!SUMT) {
            f0 += y0 + y1;
            f1 += y2 + y3;
          }
        } else {
          p[2 * i] = ex2_h2(cvt_h2(fmaf(sc[4 * i + 1], scale, -u0), fmaf(sc[4 * i], scale, -u0)));
          p[2 * i + 1] = ex2_h2(cvt_h2(fmaf(sc[4 * i + 3], scale, -u1), fmaf(sc[4 * i + 2], scale, -u1)));
          if constexpr (!SUMT) {
            s0 = hadd2(s0, p[2 * i]);
            s1 = hadd2(s1, p[2 * i + 1]);
          }
        }
      }
      }
    }
    if constexpr (TOK == 1 || TOK == 2) {
      if (h == 0 || j + 1 < nt) nb_arrive(2 - h, 256);
    }
    W8_TM(9);
    if constexpr (!SUMT && DIAG != 1) {
      if constexpr (EXP32 && !F16S) {
        l0 = l0 * a0 + f0;
        l1 = l1 * a1 + f1;
      } else {
        const __half2 h0 = *reinterpret_cast<const __half2*>(&s0), h1 = *reinterpret_cast<const __half2*>(&s1);
        l0 = l0 * a0 + (__low2float(h0) + __high2float(h0));
        l1 = l1 * a1 + (__low2float(h1) + __high2float(h1));
      }
    }
    if (!PVI && __any_sync(0xffffffffu, a0 != 1.f || a1 != 1.f)) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[4 * i] *= a0;
        o[4 * i + 1] *= a0;
        o[4 * i + 2] *= a1;
        o[4 * i + 3] *= a1;
      }
      if constexpr (SUMT) {
        osum[0] *= a0;
        osum[1] *= a0;
        osum[2] *= a1;
        osum[3] *= a1;
      }
    }
    fence_f(o);
    fence_f(osum);
    fence_u(p);
    fence_u(p8);
    W8_TM(10);
    if constexpr (PVI) {
      if constexpr (!LATEPV) {
        wg_wait<0>();
        fence_f(o);
        fence_u(p);
      }
    } else if constexpr (DO_PV) {
      if constexpr (PP) nb_sync(3 + h, 128);
      wg_fence();
      if constexpr (F8) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          wg_pv8f(o, p8[4 * kk], p8[4 * kk + 1], p8[4 * kk + 2], p8[4 * kk + 3], desc_mn128(vha + kk * 32));
      } else {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint64_t dv = UNI ? dv0 + (uint64_t)(kk * 128) : desc_mn128(vha + kk * 2048);
        wg_pv(o, p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3], dv);
        if constexpr (SUMT) wg_pv8(osum, p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3], d1s);
      }
      }
      wg_commit();
      if constexpr (TOK == 3) {
        if (h == 0 || j + 1 < nt) nb_arrive(2 - h, 256);
      }
      if constexpr (RF0 || RF1) {
        if (((RF0 && h == 0) || (RF1 && h == 1)) && j + S < nt) {
          mbar_wait(mbe + (j % S) * 8, (j / S) & 1);
          load_tile(j + S);
        }
      }
      W8_TM(11);
      if constexpr (!LATEPV) {
        wg_wait<0>();
        fence_f(o);
        fence_f(osum);
        fence_u(p);
        fence_u(p8);
      }
      W8_TM(12);
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) o[i] += __uint_as_float(p[i] & 0x00010001u);
    }
  }
  if constexpr (LATEPV && DO_PV) {
    wg_wait<0>();
    fence_f(o);
    fence_f(osum);
  }
  if constexpr (PP) cp_wait_all(); else cp_wait<0>();

  if constexpr (SUMT) {
    l0 = osum[0];
    l1 = osum[2];
  } else {
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  }
  const float vsc = vsp[0];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int tok = b * 8 + 2 * warp + rr;
    const size_t pidx = ((size_t)tok * 16 + h * 8 + g) * ns + s;
    if (q4 == 0) {
      pm[pidx] = rr ? m1 : m0;
      pl[pidx] = rr ? l1 : l0;
    }
    float* dst = po + pidx * 64;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      *reinterpret_cast<float2*>(dst + 8 * i + 2 * q4) = make_float2(o[4 * i + 2 * rr] * vsc, o[4 * i + 2 * rr + 1] * vsc);
  }
}

}

template <int S, bool P1, int MINB, int VAR, int DIAG>
static void okw8_launch(torch::Tensor& q8, torch::Tensor& kc, torch::Tensor& vc, torch::Tensor& pt, torch::Tensor& seqlens,
                        torch::Tensor& ks, torch::Tensor& vs, torch::Tensor& po, torch::Tensor& pm, torch::Tensor& pl,
                        int ns, int page, float sm_scale, int window) {
  const int batch = seqlens.size(0);
  const int max_pages = pt.size(1);
  constexpr bool HC = (VAR & 64) != 0;
  dim3 grid(ns, batch, HC ? 2 : 1);
  auto stream = at::cuda::getCurrentCUDAStream();
  const int sm = okw8::L8<HC, (VAR & 2) != 0, (S + 1 <= 4 ? 4 : 8)>::SMEM(S);
  auto kern = okw8::attn_wg8_kernel<S, P1, MINB, VAR, DIAG>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
  cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  kern<<<grid, HC ? 128 : 256, sm, stream>>>((const uint8_t*)q8.data_ptr(), (const uint8_t*)kc.data_ptr(),
                                  (const uint8_t*)vc.data_ptr(), pt.data_ptr<int>(), seqlens.data_ptr<int>(),
                                  ks.data_ptr<float>(), vs.data_ptr<float>(), po.data_ptr<float>(),
                                  pm.data_ptr<float>(), pl.data_ptr<float>(), ns, max_pages, page, sm_scale, window);
}

@@DISPATCH@@
"""


def wg8_dispatch(variants, p1only=False):
    """C++ dispatcher over (VAR, DIAG) or (VAR, DIAG, stages) entries. Stages 2: 2 CTAs/SM (4 for HC); more: 1/SM."""
    lines = ["void attn_wg8(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,",
             "              torch::Tensor ks, torch::Tensor vs, torch::Tensor po, torch::Tensor pm, torch::Tensor pl,",
             "              int64_t ns, int64_t page, double sm_scale, int64_t var, int64_t diag, int64_t window, int64_t nst) {",
             "  const float sc = (float)sm_scale;"]
    for ent in variants:
        v, dg = ent[0], ent[1]
        st = ent[2] if len(ent) > 2 else 2
        mb = (4 if v & 64 else 2) if st == 2 else 1
        args = "(q8, kc, vc, pt, seqlens, ks, vs, po, pm, pl, (int)ns, (int)page, sc, (int)window)"
        lines.append(f"  if (var == {v} && diag == {dg} && nst == {st}) {{ if (page == 1) okw8_launch<{st}, true, {mb}, {v}, {dg}>{args};")
        if p1only:
            lines.append('    else TORCH_CHECK(false, "attn_wg8: page 1 only"); return; }')
        else:
            lines.append(f"    else okw8_launch<{st}, false, {mb}, {v}, {dg}>{args}; return; }}")
    lines.append('  TORCH_CHECK(false, "attn_wg8: variant not built");')
    lines.append("}")
    return "\n".join(lines)


WG8_CPP = r"""
#include <torch/extension.h>
void attn_wg8(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,
              torch::Tensor ks, torch::Tensor vs, torch::Tensor po, torch::Tensor pm, torch::Tensor pl,
              int64_t ns, int64_t page, double sm_scale, int64_t var, int64_t diag, int64_t window, int64_t nst);
"""


def wg8_source(variants, p1only=False):
    return WG8_SRC.replace("@@ASM@@", _wg8_asm()).replace("@@DISPATCH@@", wg8_dispatch(variants, p1only))
'''
_W8_MOD = {}
exec(compile(_W8_SRC_PY, "wg8", "exec"), _W8_MOD)
_W8EXT = None
W8_VAR = 117522437
W8_SAFE = 5
W8_SLIDE = True
W8_SLIDE_NS = {16: 6}
W8_CHECK = ""


def _w8ext():
    global _W8EXT
    if _W8EXT is None:
        from torch.utils.cpp_extension import load_inline
        _W8EXT = load_inline(
            name="okc_srv_attn_wg8", cpp_sources=_W8_MOD["WG8_CPP"],
            cuda_sources="#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n"
            + _W8_MOD["wg8_source"]([(v, 0, 2) for v in dict.fromkeys((W8_VAR, W8_SAFE))], p1only=False),
            functions=["attn_wg8"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"],
            build_directory=_okc_bdir("okc_attn_wg8_"), verbose=False)
    return _W8EXT


def attention_wg_slide(q8, k_cache, v_cache, page_table, cache_seqlens, k_scale, v_scale, gate, cfg, eps, max_keys):
    """Sliding-window verify (q_len 8, 16/2 heads, dim 64) on the attn8 kernel: ~1 CTA per SM, 128-key tiles."""
    batch, L = cfg["batch"], cfg["q_len"]
    hq, d = cfg["num_q_heads"], cfg["head_dim"]
    span = cfg["window"] + L - 1
    ns = W8_SLIDE_NS.get(batch, max(1, min(triton.cdiv(span, 128), 128 // batch)))
    dev = q8.device
    T = batch * L
    po = torch.empty((T, hq, ns, d), dtype=torch.float32, device=dev)
    pm = torch.empty((T, hq, ns), dtype=torch.float32, device=dev)
    pl = torch.empty((T, hq, ns), dtype=torch.float32, device=dev)
    _w8ext().attn_wg8(q8, k_cache, v_cache, page_table, cache_seqlens, k_scale, v_scale, po, pm, pl, ns,
                      cfg["page_size"], cfg["sm_scale"] * cfg["qk_scale_factor"], W8_VAR, 0, cfg["window"], 2)
    out = torch.empty((T, hq * d), dtype=torch.bfloat16, device=dev)
    _cg("split", po, pm, pl, gate, out, eps, ns, hq, d)
    return out


def _w8_check_one():
    """attn8 kernel vs an fp32 torch reference on small synthetic caches (page 1 and 64, full and window 2048,
    1 / 3 / 17 splits, two requests of uneven length; 17 = the batch-1 sliding split count, whose last split
    holds no key of the early tokens, and empty splits in the full case). Any failure switches the path off."""
    dev = "cuda"
    gen = torch.Generator(device=dev)
    gen.manual_seed(1234)
    worst = 0.0
    ok = True
    msgs = []
    try:
        for page in (1, 64):
            lens = (3001, 2105)
            pages_per = [(n + page - 1) // page for n in lens]
            mp = max(pages_per)
            npages = sum(pages_per) + 3
            kc = (torch.randn((npages, page, 2, 64), device=dev, generator=gen) * 0.8).to(FP8)
            vc = (torch.randn((npages, page, 2, 64), device=dev, generator=gen) * 0.8).to(FP8)
            perm = torch.randperm(npages, device=dev, generator=gen)
            pt = torch.full((2, mp), -1, dtype=torch.int32, device=dev)
            o_ = 0
            for r, n in enumerate(pages_per):
                pt[r, :n] = perm[o_:o_ + n].to(torch.int32)
                o_ += n
            sl = torch.tensor(lens, dtype=torch.int32, device=dev)
            q8 = (torch.randn((16, 16, 64), device=dev, generator=gen) * 0.5).to(FP8)
            ks = torch.full((1,), 0.75, device=dev)
            vs = torch.full((1,), 1.25, device=dev)
            kf = kc.view(-1, 2, 64).float() * 0.75
            vf = vc.view(-1, 2, 64).float() * 1.25
            for window in (0, 2048):
                ref = []
                for r, n in enumerate(lens):
                    k0 = max(0, n - 8 - window + 1) if window else 0
                    keys = torch.arange(k0, n, device=dev)
                    rows = (pt[r, keys // page].long() * page + keys % page)
                    K, V = kf[rows], vf[rows]
                    q = q8[r * 8:(r + 1) * 8].float().view(8, 2, 8, 64)
                    S = torch.einsum("thgd,nhd->thgn", q, K) * 0.125
                    lim = (n - 8) + torch.arange(8, device=dev)
                    mask = keys[None, :] > lim[:, None]
                    if window:
                        mask = mask | (keys[None, :] < (lim - window + 1)[:, None])
                    P = torch.softmax(S.masked_fill(mask[:, None, None, :], float("-inf")), dim=-1)
                    ref.append(torch.einsum("thgn,nhd->thgd", P, V).reshape(8, 16, 64))
                ref = torch.cat(ref, 0)
                for ns in (1, 3, 17):
                    po = torch.empty((16, 16, ns, 64), dtype=torch.float32, device=dev)
                    pm = torch.empty((16, 16, ns), dtype=torch.float32, device=dev)
                    pl = torch.empty((16, 16, ns), dtype=torch.float32, device=dev)
                    _w8ext().attn_wg8(q8, kc, vc, pt, sl, ks, vs, po, pm, pl, ns, page, 0.125, W8_VAR, 0, window, 2)
                    M = pm.max(dim=2, keepdim=True).values
                    M = torch.where(torch.isfinite(M), M, torch.zeros_like(M))
                    w = torch.where(torch.isfinite(pm), torch.exp2(pm - M), torch.zeros_like(pm))
                    o = (po * w[..., None]).sum(2) / (pl * w).sum(2)[..., None]
                    err = ((o - ref).norm() / ref.norm()).item()
                    good = bool(torch.isfinite(o).all()) and err < (8e-2 if W8_VAR & 16777216 else 2e-3)
                    worst = max(worst, err)
                    ok = ok and good
                    if not good:
                        msgs.append(f"page {page} window {window} ns {ns}: rel {err:.2e}")
    except Exception as e:
        ok = False
        msgs.append(repr(e)[:200])
    return ok, worst, msgs


def _w8_self_check():
    """attn9: the FP8 P.V variant (W8_VAR) first, VAR 5 (W8_SAFE) if it fails, FA3 / Triton if that fails too."""
    global WG_VERIFY, W8_SLIDE, W8_CHECK, W8_VAR
    tag = f"var {W8_VAR}"
    ok, worst, msgs = _w8_check_one()
    if not ok and W8_VAR != W8_SAFE:
        W8_VAR = W8_SAFE
        ok, worst, msgs2 = _w8_check_one()
        msgs = msgs + ["-> VAR 5:"] + msgs2
        tag = f"var {W8_VAR} (the FP8 P.V variant failed)"
    if not ok:
        WG_VERIFY = False
        W8_SLIDE = False
    W8_CHECK = (f"attn8 self-check: {'ok' if ok else 'FAILED -> FA3 / Triton'} {tag} (worst rel {worst:.1e}) "
                + "; ".join(msgs))
    print(W8_CHECK, flush=True)


def prepare(weights):
    """The state the self-checks run on (synthetic full weights; _ensure_checked calls this once per process)."""
    import time as _time
    _t0 = _time.time()
    device = weights["qkv_gate"].device
    _build_exts()
    _w8_self_check()
    state = {"okc": {"ext": _ext(), "w13q": repack_codes(weights["w13"]), "w13s": repack_scales(weights["w13_sf"]),
                     "w13_gs": weights["w13_gs"].float().contiguous(), "w2q": repack_codes(weights["w2"]),
                     "w2s": repack_scales(weights["w2_sf"]), "w2_gs": weights["w2_gs"].float().contiguous(),
                     "post_norm_w": weights["post_expert_norm"].contiguous(),
                     "empty_f": torch.empty(0, dtype=torch.float32, device=device)}}
    state["okc"]["fs"] = bool(_fs_ok(weights["w13"], weights["w13_sf"]) and _fs_ok(weights["w2"], weights["w2_sf"]))
    _FS_ALL[0] = _FS_ALL[0] and state["okc"]["fs"]
    state["okc"]["ext"].set_fs(1 if _FS_ALL[0] else 0)
    for _nm in ("w13_sf", "w2_sf"):
        print("moe38: %s: %d scale bytes, %d negative, %d NaN, %d with E=0; eligible=%s"
              % ((_nm,) + _fs_stats(weights[_nm]) + (state["okc"]["fs"],)), flush=True)
    state["pre_expert_w1"] = (1.0 + weights["pre_expert_norm"].float()).contiguous()
    state["p3"] = p3_prepare_base({name: weights[name] for name in ("qkv_gate", "o")})
    _prepare_w2(state["p3"], {name: weights[name] for name in ("qkv_gate", "o")})
    torch.cuda.synchronize()
    print(f"prepare: extensions and weights {_time.time() - _t0:.1f} s", flush=True)
    if not _CHECKS["done"]:
        _set_hard()
        _self_checks(state)
        torch.cuda.synchronize()
        print(f"prepare: self-checks {_time.time() - _t0:.1f} s", flush=True)
        _CHECKS["done"] = True
    return state


def _set_hard():
    GLUE_NW.clear()
    for b in (1, 8, 16, 32, 128, 256):
        GLUE_NW[("xnorm", b)] = 8 if b == 256 else 16
        GLUE_NW[("topk", b)] = 1
    FA_CFG.clear()
    FA_CFG.update({1: True, 8: True, 16: True})
    PREP_PDL.clear()
    if _GDC_OK:
        PREP_PDL.update({1: True, 8: True, 16: True, 32: True, 256: True})
    CP_PDL.clear()
    CP_PDL.update({("o", 1): True, ("pooler", 1): True, ("unpooler", 1): True, ("unpooler", 8): True,
                   ("o", 16): True, ("pooler", 16): True})
    QP_CFG.clear()
    QP_CFG.update({16: ("w", 16, 1, 8, 4, 0), 32: ("w", 32, 1, 8, 4, 0)})
    p3_CFG[("pooler", 32)] = ("w", 32, 1, 8, 4, 0)
    FA_CFG[32] = True
    CG_PDL.clear()
    MOE_PDL.clear()
    if _GDC_OK:
        CG_PDL.update({("dec", 1): True, ("dec", 16): True, ("dec", 32): True, ("split", 8): True, ("split", 128): True,
                       ("split", 256): True, ("wg", 8): True, ("wg", 256): True})
        MOE_PDL.update({("gateup", 1): True, ("combine", 1): True, ("gateup", 8): True, ("combine", 8): True,
                        ("combine", 16): True})
    p3_CFG.update({("qkv_gate", 1): (1, 8, 1, 1, 4, 1, 0), ("qkv_gate", 8): (1, 8, 1, 1, 4, 1, 0),
                   ("unpooler", 1): (0, 16, 1, 1, 4, 1, 4), ("unpooler", 8): (0, 8, 1, 1, 4, 1, 8),
                   ("o", 8): (1, 4, 1, 1, 4, 1, 0)})
    if _GDC_OK:
        CP_PDL[("o", 8)] = True


def _m38_routing(T, gen, dev):
    """[T, 8] local ids, distinct per token (0..39: 32 local experts, the rest non-local), expert 3 hot on
    half the tokens (multi-tile experts at T >= 16), and [T, 8] weights."""
    rows = []
    for t in range(T):
        v = torch.randperm(40, generator=gen, device=dev)[:8]
        if t < (T + 1) // 2:
            hit = (v == 3).nonzero()
            if len(hit):
                j = int(hit[0])
                v[j] = v[0].clone()
            v[0] = 3
        rows.append(v)
    return torch.stack(rows).to(torch.int32), torch.rand((T, 8), device=dev, generator=gen)


def _m38_l2(a, b):
    return float((a - b).norm()) / max(float(b.norm()), 1e-30)


def _m38_mx(a, b):
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-30)


def _fs_check(state, lines):
    """moe38: the mma.sync expert kernels (T <= 32, production configs, fused routing) with the fast scale path
    vs the cvt one on the same inputs, plain and deferred-norm (rsq) gateup: gateup's inter and down's y (each
    element written once; the atomically summed norms ss are not compared, their order varies run to run) must
    be bit-identical. Then _moe / _moe_fa (production PDL) with the fast path, eager and in a CUDA graph, must
    stay finite and agree with the cvt path up to that ss noise (bf16 output: rel L2 < 1e-3, max |d| / max |ref|
    < 5e-2). Any failure turns the fast path off."""
    k = state["okc"]
    if not k.get("fs"):
        lines.append("fs: off (weights not eligible)")
        return
    ext = k["ext"]
    dev = k["w13_gs"].device
    gen = torch.Generator(device=dev).manual_seed(38)
    L, H = LOCAL_EXPERTS, D_EXPERT
    ok = True
    try:
        for T in (1, 5, 8, 13, 16, 32):
            c1, c2 = _cfg(T)
            if W1_CFG.get(T) is not None or not c1[8]:
                lines.append(f"fs T={T}: not the fused-routing mma.sync path, skipped")
                continue
            e_in = (torch.randn((T, H), device=dev, generator=gen) * 0.7).bfloat16()
            lid, tw = _m38_routing(T, gen, dev)
            ssq = e_in.float().pow(2).sum(-1)
            xw = (e_in.float() * state["pre_expert_w1"]).bfloat16()
            n = T * TOP_K
            res = {}
            for fs in (0, 1):
                ext.set_fs(fs)
                for fa in (0, 1):
                    cnt = torch.zeros((L,), dtype=torch.int32, device=dev)
                    lst = torch.zeros((L, T), dtype=torch.int32, device=dev)
                    ss = torch.zeros((n,), dtype=torch.float32, device=dev)
                    inter = torch.zeros((n, H), dtype=torch.bfloat16, device=dev)
                    y = torch.zeros((n, H), dtype=torch.float32, device=dev)
                    ext.gateup(xw if fa else e_in, k["w13q"], k["w13s"], k["w13_gs"], cnt, lst, inter, 0, *c1[:5], c1[6],
                               1, c1[7], c1[9], lid, ss, ssq if fa else k["empty_f"], 0)
                    ext.down(inter, k["w2q"], k["w2s"], k["w2_gs"], cnt, lst, y, 0, *c2[:5], c2[6], c2[7], c2[9],
                             c2[10], k["post_norm_w"], ss)
                    res[(fs, fa)] = (inter, y)
            torch.cuda.synchronize()
            same = True
            for fa in (0, 1):
                same = same and torch.equal(res[(0, fa)][0], res[(1, fa)][0]) and torch.equal(res[(0, fa)][1], res[(1, fa)][1])
            hit = int((res[(1, 0)][1].abs().amax(-1) > 0).sum())
            outs = {}
            for fs in (0, 1):
                ext.set_fs(fs)
                outs[fs] = _moe(e_in, lid, tw, state).float()
                if fs:
                    g, _ = _graph_run(lambda: (_moe(e_in, lid, tw, state),))
                    outs["g"] = g[0].float()
                if _fa_eligible(T):
                    outs[(fs, "fa")] = _moe_fa(xw, ssq.clone(), lid, tw, state).float()
            torch.cuda.synchronize()
            pairs = [(outs[1], outs[0]), (outs["g"], outs[0])]
            if (0, "fa") in outs:
                pairs.append((outs[(1, "fa")], outs[(0, "fa")]))
            l2 = max(_m38_l2(a, b) for a, b in pairs)
            mx = max(_m38_mx(a, b) for a, b in pairs)
            fin = all(bool(torch.isfinite(v).all()) for v in outs.values())
            ok = ok and same and hit > 0 and fin and l2 < 1e-3 and mx < 5e-2
            lines.append(f"fs T={T}: inter/y bit-identical={same} pairs={hit}/{n} e2e rel L2 {l2:.1e} max {mx:.1e}")
    except Exception as e:
        ok = False
        lines.append(f"fs FAIL {e!r}"[:200])
    k["fs"] = ok
    ext.set_fs(1 if ok else 0)
    lines.append(f"fs: {'on' if ok else 'OFF'}")


def _m38_base_check(state, lines):
    """moe38 in-prepare compare against the base (layer30): the T <= 32 expert path with the moe38 configs
    (+ the fast scale path when on) vs the base configs on the cvt path, _moe and (when eligible) _moe_fa,
    same inputs. The configs change only K-split summation orders (bf16 rounding flips), so rel L2 < 2e-3 and
    max |d| / max |ref| < 5e-2; otherwise (or on any error) the base configs and the cvt path are restored."""
    k = state["okc"]
    ext = k["ext"]
    dev = k["w13_gs"].device
    gen = torch.Generator(device=dev).manual_seed(31)
    new = {t: CFG[t] for t in CFG_BASE}
    fs = bool(k.get("fs"))
    ok = True
    try:
        for T in (1, 5, 8, 13, 16, 32):
            e_in = (torch.randn((T, D_EXPERT), device=dev, generator=gen) * 0.7).bfloat16()
            lid, tw = _m38_routing(T, gen, dev)
            ssq = e_in.float().pow(2).sum(-1)
            xw = (e_in.float() * state["pre_expert_w1"]).bfloat16()
            fa = _fa_eligible(T)
            res = {}
            for arm in ("base", "new"):
                CFG.update(CFG_BASE if arm == "base" else new)
                ext.set_fs(1 if (arm == "new" and fs) else 0)
                res[arm] = [_moe(e_in, lid, tw, state).float()]
                if fa:
                    res[arm].append(_moe_fa(xw, ssq.clone(), lid, tw, state).float())
            torch.cuda.synchronize()
            l2 = [_m38_l2(a, b) for a, b in zip(res["new"], res["base"])]
            mx = [_m38_mx(a, b) for a, b in zip(res["new"], res["base"])]
            good = (all(bool(torch.isfinite(a).all()) for a in res["new"]) and len(l2) == len(res["base"])
                    and max(l2) < 2e-3 and max(mx) < 5e-2)
            ok = ok and good
            lines.append(f"m38 vs base T={T}: rel L2 " + " / ".join(f"{x:.1e}" for x in l2) + "  max "
                         + " / ".join(f"{x:.1e}" for x in mx) + f" ok={good}")
    except Exception as e:
        ok = False
        lines.append(f"m38 vs base FAIL {e!r}"[:200])
    if ok:
        CFG.update(new)
    else:
        CFG.update(CFG_BASE)
        k["fs"] = False
    ext.set_fs(1 if (ok and fs) else 0)
    lines.append(f"m38: {'moe38 configs' if ok else 'BASE configs restored'}, fast scales {'on' if (ok and fs) else 'off'}")


def _self_checks(state):
    """Eager checks of each fused / PDL path against the plain one on synthetic inputs; a path that
    fails (or raises) is switched off. Prints one line per check."""
    global W8_SLIDE
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(37)
    lines = ["SELF CHECKS"]
    _fs_check(state, lines)
    _m38_base_check(state, lines)
    st = state["p3"]
    import time as _tm
    _ts = _tm.time()
    inv = _inv_freq(ROPE_THETA, 64, dev)
    rows = 4096
    ks = torch.full((1,), 0.5, device=dev)
    vs = torch.full((1,), 0.25, device=dev)
    for T in (1, 8, 16, 32, 12):
        x = (torch.randn((T, HIDDEN), device=dev, generator=gen) * 0.5).bfloat16()
        pos = torch.randint(0, 80000, (T,), device=dev, generator=gen, dtype=torch.int64)
        loc = torch.randperm(rows, device=dev, generator=gen)[:T].to(torch.int64)
        b = p3_bucket(T)

        def sep(prep_pdl, rope):
            kc = torch.zeros((rows, 2, 64), dtype=torch.uint8, device=dev).view(FP8)
            vc = torch.zeros((rows, 2, 64), dtype=torch.uint8, device=dev).view(FP8)
            ssq = torch.empty((T,), dtype=torch.float32, device=dev)
            qkv = p3_proj(x, "qkv_gate", 2304, st)
            q8 = torch.empty((T, 16, 64), dtype=FP8, device=dev)
            kern = _prepp if prep_pdl else _prep
            extra = {"launch_pdl": True} if prep_pdl else {}
            kern[(T,)](qkv, pos, loc, kc, vc, ks, vs, q8, inv, RMS_EPS, ssq, HQ=16, HKV=2, D=64, ROPE=rope, ZSS=False,
                       num_warps=4, **extra)
            return q8.float(), kc[loc].float() * 0.5, vc[loc].float() * 0.25, qkv[:, 1280:].float()
        try:
            if PREP_PDL.get(b) and T in (1, 8, 16, 32):
                r0, r1 = sep(False, True), sep(True, True)
                torch.cuda.synchronize()
                ok = all(torch.equal(u, v) for u, v in zip(r0, r1))
                lines.append(f"prep T={T}: equal={ok}")
                if not ok:
                    PREP_PDL[b] = False
        except Exception as e:
            PREP_PDL[b] = False
            lines.append(f"prep T={T} FAIL {e!r}"[:200])
        c = QP_CFG.get(b)
        if c is not None and T <= c[1]:
            try:
                errs = []
                for rope in (True, False):
                    r0 = sep(False, rope)
                    kc = torch.zeros((rows, 2, 64), dtype=torch.uint8, device=dev).view(FP8)
                    vc = torch.zeros((rows, 2, 64), dtype=torch.uint8, device=dev).view(FP8)
                    q8 = torch.empty((T, 16, 64), dtype=FP8, device=dev)
                    out = _qkv_prep_fused(x, pos, loc, kc, vc, ks, vs, q8, inv, rope, None, state, c)
                    r1 = (q8.float(), kc[loc].float() * 0.5, vc[loc].float() * 0.25, out[:, 1280:].float())
                    torch.cuda.synchronize()
                    errs += [_rel(u, v) for u, v in zip(r1, r0)]
                ok = max(errs) < 2e-2 and all(e_ == e_ for e_ in errs)
                lines.append(f"qp T={T}: max rel {max(errs):.1e} ok={ok}")
                if not ok:
                    QP_CFG.pop(b, None)
            except Exception as e:
                QP_CFG.pop(b, None)
                lines.append(f"qp T={T} FAIL {e!r}"[:200])
    for layer, T, n_in, n_out in (("o", 1, 1024, HIDDEN), ("o", 8, 1024, HIDDEN)):
        key = (layer, p3_bucket(T))
        if not CP_PDL.get(key):
            continue
        try:
            xin = (torch.randn((T, n_in), device=dev, generator=gen) * 0.5).bfloat16()
            r0 = p3_proj(xin, layer, n_out, st, pdl=False)
            r1 = p3_proj(xin, layer, n_out, st, pdl=True)
            torch.cuda.synchronize()
            ok = torch.equal(r0, r1)
            lines.append(f"cp {layer} T={T}: equal={ok}")
            if not ok:
                CP_PDL[key] = False
        except Exception as e:
            CP_PDL[key] = False
            lines.append(f"cp {layer} T={T} FAIL {e!r}"[:200])
    for layer, T, n_in, n_out in (("o", 16, 1024, HIDDEN),):
        key = (layer, p3_bucket(T))
        if not CP_PDL.get(key):
            continue
        try:
            xin = (torch.randn((T, n_in), device=dev, generator=gen) * 0.5).bfloat16()
            r0 = p3_proj(xin, layer, n_out, st, pdl=False)
            r1 = p3_proj(xin, layer, n_out, st, pdl=True)
            torch.cuda.synchronize()
            ok = torch.equal(r0, r1)
            lines.append(f"cp {layer} T={T}: equal={ok}")
            if not ok:
                CP_PDL[key] = False
        except Exception as e:
            CP_PDL[key] = False
            lines.append(f"cp {layer} T={T} FAIL {e!r}"[:200])
    try:
        ctx = 2048
        lines.append(f"  ({_tm.time() - _ts:.1f} s)")
        _ts = _tm.time()
        for path, L, window, batch, mk in (("wg", 8, 0, 1, 65536), ("wg", 8, 0, 32, 8192),
                                           ("ws", 8, 2048, 1, 8192), ("ws", 8, 2048, 16, 8192),
                                           ("ws", 8, 2048, 32, 8192)):
            T = batch * L
            cgp = "split" if path == "ws" else path
            key = (cgp, p3_bucket(T))
            if not CG_PDL.get(key) or (path == "ws" and not W8_SLIDE):
                continue
            rows = batch * (ctx + L)
            kc = torch.randint(0, 120, (rows, 2, 64), dtype=torch.uint8, device=dev, generator=gen).view(FP8)
            vc = torch.randint(0, 120, (rows, 2, 64), dtype=torch.uint8, device=dev, generator=gen).view(FP8)
            pt = torch.zeros((batch, mk), dtype=torch.int32, device=dev)
            pt[:, :ctx + L] = torch.randperm(rows, device=dev, generator=gen).view(batch, ctx + L).to(torch.int32)
            sl = torch.full((batch,), ctx + L, dtype=torch.int32, device=dev)
            q8 = (torch.randn((T, 16, 64), device=dev, generator=gen) * 0.3).to(FP8)
            gate = torch.randn((T, 2304), device=dev, generator=gen).bfloat16()[:, 1280:]
            one = torch.ones((1,), device=dev)
            if path == "ws":
                ns = W8_SLIDE_NS.get(batch, max(1, min(triton.cdiv(min(mk, window + L - 1), 128), 128 // batch)))
            else:
                ns = WG_NS.get(batch, max(1, min(triton.cdiv(mk, 512), 512 // batch, 128)))
            po = torch.full((T, 16, ns, 64), float("nan"), device=dev)
            pm = torch.full((T, 16, ns), float("nan"), device=dev)
            pl = torch.full((T, 16, ns), float("nan"), device=dev)
            if path == "ws":
                _w8ext().attn_wg8(q8, kc, vc, pt, sl, one, one, po, pm, pl, ns, 1, 0.125, W8_VAR, 0, window, 2)
            else:
                _w8ext().attn_wg8(q8, kc, vc, pt, sl, one, one, po, pm, pl, ns, 1, 0.125, W8_VAR, 0, 0, 2)
            out = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
            _cg(cgp, po, pm, pl, gate, out, RMS_EPS, ns, 16, 64)
            torch.cuda.synchronize()
            d = _rel(out, _cg_ref(po, pm, pl, gate, RMS_EPS))
            ok = bool(torch.isfinite(out.float()).all()) and d < 1e-2
            lines.append(f"cg {path} b={batch} ns={ns}: rel {d:.1e} ok={ok}")
            if not ok:
                CG_PDL[key] = False
                if path == "ws":
                    W8_SLIDE = False
    except Exception as e:
        CG_PDL.clear()
        W8_SLIDE = False
        lines.append(f"cg FAIL {e!r}"[:200])
    lines.append(f"  ({_tm.time() - _ts:.1f} s)")
    for T in (128, 256):
        if W1_CFG.get(T) is None:
            continue
        keep = W1_CFG[T]
        try:
            e_in = (torch.randn((T, D_EXPERT), device=dev, generator=gen) * 0.7).bfloat16()
            lid = torch.randint(0, 40, (T, 8), device=dev, generator=gen, dtype=torch.int32)
            lid[: T // 2, 0] = 3
            tw = torch.rand((T, 8), device=dev, generator=gen)
            r1 = _moe(e_in, lid, tw, state)
            g1, _ = _graph_run(lambda: (_moe(e_in, lid, tw, state),))
            W1_CFG.pop(T)
            r0 = _moe(e_in, lid, tw, state)
            W1_CFG[T] = keep
            torch.cuda.synchronize()
            d1, dg = _rel(r1, r0), _rel(g1[0], r0)
            ok = d1 < 1e-2 and dg < 1e-2 and bool(torch.isfinite(r1.float()).all())
            lines.append(f"w1 T={T}: eager {d1:.1e} graph {dg:.1e} ok={ok}")
            if not ok:
                W1_CFG.pop(T, None)
        except Exception as e:
            W1_CFG.pop(T, None)
            lines.append(f"w1 T={T} FAIL {e!r}"[:200])
    lines.append(f"tables: FA {FA_CFG} PREP {PREP_PDL} QP {QP_CFG} CP {CP_PDL} CG {CG_PDL} MOE {MOE_PDL} W1 {sorted(W1_CFG)}")
    print("\n".join(lines), flush=True)


def _experts(x, topk_weights, topk_ids, state):
    """The local experts with our kernels (moe25): topk_ids are already local (0-31 are this GPU's)."""
    k = state["okc"]
    M, H = x.shape
    I = D_EXPERT
    L = LOCAL_EXPERTS
    dev = x.device
    n_pairs = M * TOP_K
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    x = x.contiguous()
    cnt = torch.empty((L,), dtype=torch.int32, device=dev)
    lst = torch.empty((L, M), dtype=torch.int32, device=dev)
    inter = torch.empty((n_pairs, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((n_pairs, H), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    ss = torch.empty((n_pairs,), dtype=torch.float32, device=dev)
    ext = k["ext"]
    w1 = W1_CFG.get(M)
    if w1 is not None:
        (tg, sg_, mg, rg_, cg, ngg), (td, sd, md, rd, cd, ngd) = w1
        _route[(L,)](ids, cnt, lst, ss, n_pairs, M, 0, BLOCK=triton.next_power_of_2(n_pairs))
        xp = torch.empty_like(x)
        _perm_k[(M, H // 1024)](x, xp, H, BLOCK=1024)
        if FUSE_SILU:
            ext.wg1(xp, k["w13q"], k["w13s"], k["w13_gs"], cnt, lst, inter, 0, 2, tg, sg_, mg, rg_, cg, ngg, H, I,
                    k["post_norm_w"], ss)
        else:
            G = torch.empty((n_pairs, 2 * I), dtype=torch.float32, device=dev)
            ext.wg1(xp, k["w13q"], k["w13s"], k["w13_gs"], cnt, lst, G, 0, 0, tg, sg_, mg, rg_, cg, ngg, H, I,
                    k["post_norm_w"], ss)
            _silu_mul[(L, M)](G, cnt, lst, inter, M, I=I, BLOCK=I)
        ext.wg1(inter, k["w2q"], k["w2s"], k["w2_gs"], cnt, lst, y, 0, 1, td, sd, md, rd, cd, ngd, H, I,
                k["post_norm_w"], ss)
        _combine[(M, H // COMBINE_BH)](y, ss, ids, tw, out, H, 0, L, POST_NORM_EPS, BH=COMBINE_BH, num_warps=4)
        return out
    c1, c2 = _cfg(M)
    fr = 1 if (c1[8] and M <= 32) else 0
    if not fr:
        _route[(L,)](ids, cnt, lst, ss, n_pairs, M, 0, BLOCK=triton.next_power_of_2(n_pairs))
    ext.gateup(x, k["w13q"], k["w13s"], k["w13_gs"], cnt, lst, inter, 0, *c1[:5], c1[6], fr, c1[7], c1[9], ids, ss,
               k["empty_f"], 0)
    ext.down(inter, k["w2q"], k["w2s"], k["w2_gs"], cnt, lst, y, 0, *c2[:5], c2[6], c2[7], c2[9],
             c2[10], k["post_norm_w"], ss)
    _combine[(M, H // COMBINE_BH)](y, ss, ids, tw, out, H, 0, L, POST_NORM_EPS, BH=COMBINE_BH, num_warps=4)
    return out


RL_BLOCK = 512
RL_W1 = ((32, 8, 3, 2, 40, 16), (32, 8, 3, 2, 40, 16))
for _t in ((2,) + RL_W1[0], (1,) + RL_W1[1]):
    if _t not in W1_INST:
        W1_INST.append(_t)
PF_W1 = ((64, 8, 2, 2, 41, 16), (64, 8, 2, 2, 41, 16))
PF_MIN_M = 8192
for _t in ((2,) + PF_W1[0], (1,) + PF_W1[1]):
    if _t not in W1_INST:
        W1_INST.append(_t)
# 128-token tiles on a 4-stage ring (wg_item4). Off until pf2_self_check passes on this GPU.
PF2_W1 = ((128, 4, 2, 2, 42, 32), (128, 4, 2, 2, 42, 32))
PF2 = {"on": False}
for _t in ((2,) + PF2_W1[0], (1,) + PF2_W1[1]):
    if _t not in W1_INST:
        W1_INST.append(_t)


@triton.jit
def _rl_hist(ids_ptr, hist_ptr, n_pairs, L: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    valid = offs < n_pairs
    ids = tl.load(ids_ptr + offs, mask=valid, other=-1)
    e = tl.arange(0, L)
    hit = (ids[:, None] == e[None, :]) & valid[:, None]
    tl.store(hist_ptr + b * L + e, tl.sum(hit.to(tl.int32), axis=0))


@triton.jit
def _rl_scatter(ids_ptr, hist_ptr, cnt_ptr, lst_ptr, ss_ptr, n_pairs, nblk, M, L: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    e = tl.arange(0, L)
    base = tl.zeros((L,), dtype=tl.int32)
    for j in range(0, b):
        base += tl.load(hist_ptr + j * L + e)
    offs = b * BLOCK + tl.arange(0, BLOCK)
    valid = offs < n_pairs
    ids = tl.load(ids_ptr + offs, mask=valid, other=-1)
    hit = (ids[:, None] == e[None, :]) & valid[:, None]
    hi = hit.to(tl.int32)
    pos = base[None, :] + tl.cumsum(hi, axis=0) - hi
    tl.store(lst_ptr + e[None, :] * M + pos, offs[:, None] + e[None, :] * 0, mask=hit)
    tl.store(ss_ptr + offs, tl.zeros((BLOCK,), dtype=tl.float32), mask=valid)
    if b == 0:
        tot = tl.zeros((L,), dtype=tl.int32)
        for j in range(0, nblk):
            tot += tl.load(hist_ptr + j * L + e)
        tl.store(cnt_ptr + e, tot)


def route_large(ids, M, cnt, lst, ss):
    """ids: [M, 8] int32 local expert ids (0..31 this GPU's, anything else ignored), in pair order p = token * 8 + slot.
    Fills cnt [32], lst [32, M] (pair indices, increasing per expert) and zeroes ss [M * 8]."""
    n_pairs = M * TOP_K
    nblk = triton.cdiv(n_pairs, RL_BLOCK)
    hist = torch.empty((nblk, LOCAL_EXPERTS), dtype=torch.int32, device=ids.device)
    _rl_hist[(nblk,)](ids, hist, n_pairs, L=LOCAL_EXPERTS, BLOCK=RL_BLOCK, num_warps=8)
    _rl_scatter[(nblk,)](ids, hist, cnt, lst, ss, n_pairs, nblk, M, L=LOCAL_EXPERTS, BLOCK=RL_BLOCK, num_warps=8)


def experts_any_m(x, topk_weights, local_ids, state):
    """The local experts at any M on our kernels: route_large, _perm_k, wg1 (gate/up with silu * up fused; down with
    the post-expert norm's weight and sums of squares) and _combine. Stock _experts' contract: x [M, 4096] bf16
    already pre-expert-normed, local_ids [M, 8] (0..31 local), topk_weights [M, 8]; returns [M, 4096] bf16."""
    k = state["okc"]
    ext = k["ext"]
    M, H = x.shape
    I = D_EXPERT
    L = LOCAL_EXPERTS
    dev = x.device
    n_pairs = M * TOP_K
    ids = local_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    x = x.contiguous()
    cnt = torch.empty((L,), dtype=torch.int32, device=dev)
    lst = torch.empty((L, M), dtype=torch.int32, device=dev)
    ss = torch.empty((n_pairs,), dtype=torch.float32, device=dev)
    route_large(ids, M, cnt, lst, ss)
    xp = torch.empty_like(x)
    _perm_k[(M, H // 1024)](x, xp, H, BLOCK=1024)
    inter = torch.empty((n_pairs, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((n_pairs, H), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    (tg, sg_, mg, rg_, cg, ngg), (td, sd, md, rd, cd, ngd) = (
        (PF2_W1 if PF2["on"] else PF_W1) if M >= PF_MIN_M else RL_W1)
    if M >= PF_MIN_M and not PF2.get("said") and torch.cuda.is_current_stream_capturing():
        PF2["said"] = True
        print(f"okc_layer experts in a prefill graph at {M} tokens: 128-token tiles {PF2.get('msg', 'not decided')}", flush=True)
    ext.wg1(xp, k["w13q"], k["w13s"], k["w13_gs"], cnt, lst, inter, 0, 2, tg, sg_, mg, rg_, cg, ngg, H, I,
            k["post_norm_w"], ss)
    ext.wg1(inter, k["w2q"], k["w2s"], k["w2_gs"], cnt, lst, y, 0, 1, td, sd, md, rd, cd, ngd, H, I,
            k["post_norm_w"], ss)
    _combine[(M, H // COMBINE_BH)](y, ss, ids, tw, out, H, 0, L, POST_NORM_EPS, BH=COMBINE_BH, num_warps=4)
    return out


API = 1
_CHECKS = {"done": False}
_FS_ALL = [True]
_BUILT = {"done": False}
_PART_KEYS = {
    "attn": ("qkv_gate", "o"),
    "pooler": ("pooler",),
    "experts": ("post_expert_norm", "w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs"),
}


def build(build_dir=None):
    """Compile and load every extension once per process (idempotent; raises on failure). Ranks that pass the same
    build_dir share one build under load_inline's lock."""
    if build_dir:
        _BUILD_DIR[0] = build_dir
    if not _BUILT["done"]:
        _build_exts()
        _w8_self_check()
        _BUILT["done"] = True


def _parts_of(w):
    return {p: all(w.get(k) is not None for k in ks) for p, ks in _PART_KEYS.items()}


def _synth_weights(dev):
    """Deterministic synthetic weights with the full key set, for the module's self-checks (kernel equivalences)."""
    g = torch.Generator(device=dev)
    g.manual_seed(20261101)

    def bf(*s, sc=0.02):
        return (torch.randn(s, generator=g, device=dev) * sc).to(torch.bfloat16)

    def sf(*s):
        return (torch.rand(s, generator=g, device=dev) * 0.75 + 0.25).to(torch.float8_e4m3fn)
    w = {"qkv_gate": bf(2304, HIDDEN), "o": bf(HIDDEN, 1024), "pooler": bf(D_EXPERT, HIDDEN), "unpooler": bf(HIDDEN, D_EXPERT),
         "router": torch.randn((N_EXPERTS, HIDDEN), generator=g, device=dev) * 0.02,
         "router_bias": torch.randn((N_EXPERTS,), generator=g, device=dev) * 0.01,
         "w13": torch.randint(0, 256, (LOCAL_EXPERTS, 2 * D_EXPERT, D_EXPERT // 2), generator=g, device=dev, dtype=torch.uint8),
         "w13_sf": sf(LOCAL_EXPERTS, 2 * D_EXPERT, D_EXPERT // 16), "w13_gs": torch.full((LOCAL_EXPERTS,), 1e-3, device=dev),
         "w2": torch.randint(0, 256, (LOCAL_EXPERTS, D_EXPERT, D_EXPERT // 2), generator=g, device=dev, dtype=torch.uint8),
         "w2_sf": sf(LOCAL_EXPERTS, D_EXPERT, D_EXPERT // 16), "w2_gs": torch.full((LOCAL_EXPERTS,), 1e-3, device=dev)}
    for k in ("attn_residual_gate", "pre_ffn_norm", "post_ffn_norm", "ffn_residual_gate", "next_pre_attn_norm"):
        w[k] = bf(HIDDEN, sc=0.1)
    for k in ("pre_expert_norm", "post_expert_norm"):
        w[k] = bf(D_EXPERT, sc=0.1)
    return w


def _ensure_checked(dev):
    """The module's self-checks, once per process, on synthetic full weights (they gate process-wide tables)."""
    if not _CHECKS["done"]:
        fs0 = _FS_ALL[0]
        w = _synth_weights(dev)
        st = prepare(w)
        del st, w
        _FS_ALL[0] = fs0
        torch.cuda.empty_cache()


def _prepare_partial(w, have, dev):
    names = [n for n in p3_BF16_LAYERS if w.get(n) is not None and have.get(_LAYER_PART[n])]
    return {"p3": _p3_partial({n: w[n] for n in names}, dev),
            "side_stream": torch.cuda.Stream(dev),
            "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
            "dense": {n: w[n].contiguous() for n in names}}


def prepare_layer(w, cfg=None, *, tp_rank=0, local_start=0, side_stream=None):
    """One decoder layer (OKC_LAYER_API.md 1). w: a partial dict of SGLang's parameters (references kept); parts
    without their weights are not built, and supports() reports them off. The self-checks run once per process."""
    have = _parts_of(w)
    if not have["attn"]:
        raise ValueError("prepare_layer: qkv_gate and o are required")
    dev = w["qkv_gate"].device
    checks0 = (_CHECKS["done"], _EXP_CHECK["done"])
    build()
    _ensure_checked(dev)
    state = _prepare_partial(w, have, dev)
    if have["experts"]:
        est = prepare_experts(w["w13"], w["w13_sf"], w["w13_gs"], w["w2"], w["w2_sf"], w["w2_gs"],
                              w["post_expert_norm"], local_start=local_start)
        if est is None:
            have = dict(have, experts=False)
        else:
            state["okc"] = est["okc"]
    torch.cuda.synchronize()
    state["_parts"] = have
    state["_tp_rank"] = int(tp_rank)
    state["_local_start"] = int(local_start)
    state["_cfg"] = dict(cfg) if cfg else {}
    if side_stream is not None:
        state["side_stream"] = side_stream
    if checks0 != (_CHECKS["done"], _EXP_CHECK["done"]):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return state


def covered(cfg):
    """The config guard (OKC_LAYER_API.md 5): False means stock runs this call."""
    try:
        T, B, L = int(cfg["tokens"]), int(cfg["batch"]), int(cfg["q_len"])
        return (L == 8 and B >= 1 and T == B * L and 1 <= T <= 256 and int(cfg["page_size"]) == 1
                and float(cfg["kv_scale"]) == 1.0
                and (int(cfg["num_q_heads"]), int(cfg["num_kv_heads"]), int(cfg["head_dim"])) == (16, 2, 64)
                and int(cfg.get("hidden", HIDDEN)) == HIDDEN and int(cfg.get("n_experts", N_EXPERTS)) == N_EXPERTS
                and int(cfg.get("top_k", TOP_K)) == TOP_K and int(cfg.get("local_experts", LOCAL_EXPERTS)) == LOCAL_EXPERTS)
    except Exception:
        return False


_KIND_PART = {"attn_sliding": "attn", "attn_full": "attn", "pooler": "pooler", "router": "router",
              "moe_half": None, "experts": "experts", "ffn_boundary": None}


def supports(kind, T, st=None):
    """Whether the module covers (kind, T); with st, also whether that part's weights were prepared."""
    T = int(T)
    if kind in ("attn_sliding", "attn_full", "pooler"):
        ok = 1 <= T <= 256
    elif kind == "router":
        return False
    elif kind == "experts":
        ok = T >= 1
    else:
        return False
    if ok and st is not None:
        part = _KIND_PART[kind]
        parts = st.get("_parts")
        ok = bool(parts is None or parts.get(part))
        if ok and STRICT_FORMATS and kind in ("attn_sliding", "attn_full", "pooler") and "p3" in st:
            ok = _tuned_fmt_ok(st["p3"], kind, T)
        if kind == "experts":
            ok = ok and "okc" in st and _EXP_CHECK["ok"] is not False
    return ok


def pooler(x, st):
    """bf16 [T, 8192] -> bf16 [T, 4096] = x @ pooler.T: no norm, FP32 accumulation, one BF16 rounding."""
    return p3_proj(x, "pooler", D_EXPERT, st["p3"])


def router_split2(x, st):
    """T > 8: fp32 [T, 256] = x @ hi.T + x @ lo.T over the BF16 hi / lo split of the FP32 router (stock's split2)."""
    raise NotImplementedError("okc_layer_srv: no router (OKC_ROUTER is off in every patch); supports() says False")


def experts(x, topk_ids, topk_weights, st):
    """Any M (OKC_LAYER_API.md 1): x pre-expert-normed bf16 [M, 4096]; topk_ids [M, 8] GLOBAL expert ids (stock's
    top-8; localized as (id - local_start) mod 256, as baseline.py); topk_weights [M, 8]. Returns this rank's bf16
    [M, 4096] partial (stock _forward_marlin after its pre-norm). M <= 256: c19's kernels; above: route_large + wg1."""
    lid = torch.remainder(topk_ids.to(torch.int32) - st.get("_local_start", 0), N_EXPERTS).to(torch.int32)
    tw = topk_weights.to(torch.float32)
    if x.shape[0] <= 256:
        return _experts(x, tw, lid, st)
    return experts_any_m(x, tw, lid, st)


_EXP_CHECK = {"done": False, "ok": None, "msg": ""}


def _nvfp4_dequant(codes, sf, gs):
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                       device=codes.device)
    c = codes.to(torch.int64)
    v = torch.stack((lut[c & 15], lut[c >> 4]), -1).reshape(codes.shape[0], codes.shape[1] * 2)
    return v * sf.float().repeat_interleave(16, dim=1) * float(gs)


def _experts_self_check(est, nat):
    """experts() against an FP32 dequant reference of the natives at M = 64, 256 (c19's kernels), 512 (route_large
    + wg1) and PF_MIN_M (PF_W1's 64-token tiles): 2 local picks per token among 4 experts, 6 non-local; rel L2 <= 1e-2."""
    dev = nat["w13"].device
    g = torch.Generator(device=dev)
    g.manual_seed(4242)
    ls = est["_local_start"]
    hot = torch.tensor((0, 9, 18, 27), device=dev)
    far = torch.tensor([(ls + 32 + 7 * k) % N_EXPERTS for k in range(6)], device=dev)
    worst, fin, msg = 0.0, True, []
    deq = {}
    for e in hot.tolist():
        deq[e] = (_nvfp4_dequant(nat["w13"][e], nat["w13_sf"][e], nat["w13_gs"][e]),
                  _nvfp4_dequant(nat["w2"][e], nat["w2_sf"][e], nat["w2_gs"][e]))
    for M in (64, 256, 512, PF_MIN_M):
        x = (torch.randn((M, D_EXPERT), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        two = torch.argsort(torch.rand((M, 4), generator=g, device=dev), dim=1)[:, :2]
        ids = torch.cat([ls + hot[two], far.expand(M, 6)], 1).to(torch.int32).contiguous()
        tw = torch.softmax(torch.rand((M, 8), generator=g, device=dev), -1).contiguous()
        out = experts(x, ids, tw, est)
        ref = torch.zeros((M, D_EXPERT), dtype=torch.float32, device=dev)
        for e, (w13f, w2f) in deq.items():
            tok, slot = (ids == ls + e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            h = x[tok].float() @ w13f.t()
            y = (torch.nn.functional.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]) @ w2f.t()
            y = y * (1.0 + nat["post_expert_norm"].float())
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
            ref.index_add_(0, tok, y * tw[tok, slot].unsqueeze(1))
        err = float((out.float() - ref).norm() / ref.norm().clamp_min(1e-30))
        fin = fin and bool(torch.isfinite(out).all())
        worst = max(worst, err)
        msg.append(f"M {M}: {err:.2e}")
    del deq
    ok = fin and worst <= 1e-2
    return ok, f"{'ok' if ok else 'FAIL'} (rel L2 vs FP32 dequant: {', '.join(msg)}; finite {fin})"


def _pf2_decide(est):
    """Use the 128-token tiles (PF2_W1) only where they match the 64-token path and are faster on this GPU.
    One chunk of 16384 tokens, one local pick per token over this rank's 32 experts, as in a prefill."""
    import time

    M = 16384
    PF2["on"] = False
    if M < PF_MIN_M:
        return "off (PF_MIN_M above 16384)"
    try:
        dev = est["okc"]["w13q"].device
        g = torch.Generator(device=dev)
        g.manual_seed(777)
        ls = est["_local_start"]
        x = (torch.randn((M, D_EXPERT), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        loc = torch.randint(0, LOCAL_EXPERTS, (M, 1), generator=g, device=dev)
        far = torch.tensor([(ls + LOCAL_EXPERTS + 7 * k) % N_EXPERTS for k in range(7)], device=dev)
        ids = torch.cat([ls + loc, far.expand(M, 7)], 1).to(torch.int32).contiguous()
        tw = torch.softmax(torch.rand((M, 8), generator=g, device=dev), -1).contiguous()

        def run(on):
            PF2["on"] = on
            out = experts(x, ids, tw, est)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                out = experts(x, ids, tw, est)
            torch.cuda.synchronize()
            return out.float(), (time.perf_counter() - t0) / 5

        o64, t64 = run(False)
        o128, t128 = run(True)
        err = float((o128 - o64).norm() / o64.norm().clamp_min(1e-30))
        same = bool(torch.isfinite(o128).all()) and err <= 2e-4
        PF2["on"] = same and t128 < 0.97 * t64
        return (f"{'on' if PF2['on'] else 'off'} (64-token tiles {t64 * 1e3:.2f} ms, 128-token {t128 * 1e3:.2f} ms, "
                f"rel L2 {err:.1e})")
    except Exception as e:
        PF2["on"] = False
        return "off (" + repr(e)[:160] + ")"


def prepare_experts(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_expert_norm, *, local_start=0):
    """This rank's 32 experts in our layout: the natives' bytes reordered, so it replaces Marlin's copy (the caller
    frees the natives afterwards, as the Marlin path does). None when not covered; the caller then keeps Marlin."""
    try:
        if w13_gs.dim() == 2:
            w13_gs = w13_gs[:, 0]
        ok = (tuple(w13.shape) == (LOCAL_EXPERTS, 2 * D_EXPERT, D_EXPERT // 2) and w13.dtype == torch.uint8
              and tuple(w13_sf.shape) == (LOCAL_EXPERTS, 2 * D_EXPERT, D_EXPERT // 16) and w13_sf.dtype == torch.float8_e4m3fn
              and tuple(w2.shape) == (LOCAL_EXPERTS, D_EXPERT, D_EXPERT // 2) and w2.dtype == torch.uint8
              and tuple(w2_sf.shape) == (LOCAL_EXPERTS, D_EXPERT, D_EXPERT // 16) and w2_sf.dtype == torch.float8_e4m3fn
              and w13_gs.numel() == LOCAL_EXPERTS and w2_gs.numel() == LOCAL_EXPERTS
              and tuple(post_expert_norm.shape) == (D_EXPERT,) and w13.is_cuda)
        if ok:
            gs = torch.cat([w13_gs.float().reshape(-1), w2_gs.float().reshape(-1)])
            ok = bool(torch.isfinite(gs).all()) and bool((gs > 0).all())
        if not ok:
            return None
    except Exception:
        return None
    dev = w13.device
    build()
    _ensure_checked(dev)
    okc = {"ext": _ext(), "w13q": repack_codes(w13), "w13s": repack_scales(w13_sf),
           "w13_gs": w13_gs.float().reshape(-1).contiguous(), "w2q": repack_codes(w2), "w2s": repack_scales(w2_sf),
           "w2_gs": w2_gs.float().reshape(-1).contiguous(), "post_norm_w": post_expert_norm.contiguous(),
           "empty_f": torch.empty(0, dtype=torch.float32, device=dev)}
    okc["fs"] = bool(_fs_ok(w13, w13_sf) and _fs_ok(w2, w2_sf))
    _FS_ALL[0] = _FS_ALL[0] and okc["fs"]
    okc["ext"].set_fs(1 if _FS_ALL[0] else 0)
    est = {"okc": okc, "_parts": {"experts": True}, "_local_start": int(local_start)}
    if not _EXP_CHECK["done"]:
        nat = {"w13": w13, "w13_sf": w13_sf, "w13_gs": w13_gs, "w2": w2, "w2_sf": w2_sf, "w2_gs": w2_gs,
               "post_expert_norm": post_expert_norm}
        try:
            ok, msg = _experts_self_check(est, nat)
        except Exception as e:
            ok, msg = False, "FAIL " + repr(e)[:200]
        _EXP_CHECK.update(done=True, ok=ok, msg=msg)
        print(f"okc_layer experts self-check: {msg}", flush=True)
        if ok:
            PF2["msg"] = _pf2_decide(est)
            print(f"okc_layer experts 128-token tiles: {PF2['msg']}", flush=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return est if _EXP_CHECK["ok"] else None


def moe_half(st, inp, o, experts=None):
    raise NotImplementedError("okc_layer: moe_half (the full path) is the next revision; supports() says False")


def unpool(st, y):
    raise NotImplementedError("okc_layer: unpool (the full path) is the next revision; supports() says False")


def ffn_boundary(st, s1, f):
    raise NotImplementedError("okc_layer: ffn_boundary (the full path) is the next revision; supports() says False")


def memory_report(st, w=None):
    """New device bytes per part held by st: tensors not sharing storage with w's (SGLang's) tensors."""
    own = set()
    for t in (w or {}).values():
        if isinstance(t, torch.Tensor):
            own.add(t.untyped_storage().data_ptr())
    seen, rep = set(), {}

    def part_of(path):
        p = "/".join(str(x) for x in path)
        if any(k in p for k in ("router", "/rq", "/rp", "rt_w", "rt_cnt")):
            return "router"
        for k, v in (("unpooler", "unpool"), ("qkv_gate", "attn"), ("pooler", "pooler")):
            if k in p:
                return v
        if re.search(r"(^|/)o($|/)", p):
            return "attn"
        if p.startswith("okc") or "expert" in p:
            return "experts"
        return "other"

    def walk(x, path):
        if isinstance(x, torch.Tensor):
            if x.is_cuda:
                s = x.untyped_storage()
                k = s.data_ptr()
                if k not in seen and k not in own:
                    seen.add(k)
                    rep[part_of(path)] = rep.get(part_of(path), 0) + s.nbytes()
        elif isinstance(x, dict):
            for kk, v in x.items():
                walk(v, path + (kk,))
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, path + (i,))
    walk(st, ())
    rep["total"] = sum(rep.values())
    return rep


def attn_half(st, inp, out=None):
    """OKC_LAYER_API.md 1: qkv -> QK norm, RoPE, q -> FP8, K / V store at cache_loc -> attention -> output gate norm
    -> o projection. Returns this rank's o partial bf16 [T, 8192] before the all-reduce (into out when given). The
    first kernel launches without PDL; inp's stream / seq_lens / local_start are not read."""
    data, state = inp, st
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    dev0 = data["attn_input"].device
    q8 = torch.empty((tokens, hq, d), dtype=FP8, device=dev0)
    inv = _inv_freq(float(cfg["rope_theta"]) if cfg["rope_theta"] else 1.0, d, dev0)
    fa = _fa_on(tokens)
    ssq = torch.empty((tokens,), dtype=torch.float32, device=dev0)
    qc = QP_CFG.get(p3_bucket(tokens))
    if (qc is not None and tokens <= qc[1] and _w_built(qc) and _qp_ok(data, cfg)
            and _fmt_ok(state["p3"], qc, "qkv_gate")):
        qkv = _qkv_prep_fused(data["attn_input"], data["positions"], data["cache_loc"], k_cache, v_cache,
                              data["k_scale"], data["v_scale"], q8, inv, bool(cfg["rope_theta"]),
                              ssq if fa else None, state, qc)
    else:
        qkv = p3_proj(data["attn_input"], "qkv_gate", 2304, state["p3"])
        _prep_any(tokens, qkv, data["positions"], data["cache_loc"], k_cache, v_cache, data["k_scale"],
                  data["v_scale"], q8, inv, RMS_EPS, ssq, HQ=hq, HKV=hkv, D=d, ROPE=bool(cfg["rope_theta"]), ZSS=fa,
                  num_warps=4)
    gate = qkv[:, hq * d + 2 * hkv * d:]
    if cfg["window"]:
        max_keys = data["page_table"].shape[1] * cfg["page_size"]
        if W8_SLIDE and length == 8 and (hq, hkv, d) == (16, 2, 64):
            o = attention_wg_slide(q8, k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"],
                                   data["v_scale"], gate, cfg, RMS_EPS, max_keys)
        else:
            fp8 = batch >= 8 and not (length > 1 and batch < 32)
            o = attention(q8, k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"],
                          data["v_scale"], gate, cfg, max_keys, RMS_EPS, BN=64, NW=4, NSTAGE=2, TARGET=528,
                          FP8DOT=fp8, PREPAGE=fp8)
    elif WG_VERIFY and length == 8 and (hq, hkv, d) == (16, 2, 64) and cfg["kv_scale"] >= 1.0 / 256:
        max_keys = data["page_table"].shape[1] * cfg["page_size"]
        o = attention_wg(q8, k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"],
                         data["v_scale"], gate, cfg, RMS_EPS, max_keys)
    else:
        window = cfg["window"]
        descale = {}
        if scaled:
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                           v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
        fo = flash_attn_with_kvcache(
            q=q8,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"],
            cu_seqlens_q=data["cu_seqlens_q"],
            max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
            causal=True,
            window_size=(window - 1, 0) if window else (-1, -1),
            scheduler_metadata=data["scheduler_metadata"],
            **descale,
        )
        if isinstance(fo, tuple):
            fo = fo[0]
        _cg_join()
        o = state["o_norm_gate"](fo.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    _cg_join()
    attn_output = p3_proj(o, "o", HIDDEN, state["p3"], pdl=_cp_pdl("o", tokens))
    data["_okc_carry"] = (ssq, fa)
    if out is not None:
        out.copy_(attn_output)
        return out
    return attn_output
