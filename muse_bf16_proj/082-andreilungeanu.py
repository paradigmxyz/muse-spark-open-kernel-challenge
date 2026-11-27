# okc: problem=muse_bf16_proj
# okc-strip: tools/okc_strip.py from submission_v87b.py (sha256 612a0c74560b)
from typing import TypedDict
import torch
import torch.nn.functional as F
class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor
class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str
class Inputs(TypedDict):
    x: torch.Tensor
    config: Config
CUDA_SRC = r"""#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/types.h>
#include <stdint.h>
#include <deque>
#ifndef OKC_NOMATH
#define OKC_NOMATH 0
#endif
#ifndef OKC_NOWCOPY
#define OKC_NOWCOPY 0
#endif
#if OKC_NOMATH || OKC_NOWCOPY
namespace okc {
__device__ __forceinline__ uint32_t opq(uint32_t s) {
  uint32_t v;
  asm volatile("mov.b32 %0, %1;" : "=r"(v) : "r"(s));
  return v;
}
__device__ __forceinline__ uint4 opq4(uint32_t s) { return make_uint4(opq(s), opq(s ^ 1u), opq(s ^ 2u), opq(s ^ 3u)); }
__device__ __forceinline__ void complete_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void keep_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  asm volatile("" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3));
}
__device__ __forceinline__ void fold(float& c, uint32_t v) { c = __uint_as_float(__float_as_uint(c) ^ v); }
__device__ __forceinline__ void fold_mma2(float (&c)[4], uint32_t b0, uint32_t b1) { fold(c[0], b0 ^ b1); }
__device__ __forceinline__ void clock_hold() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "{\n .reg .b32 c;\n .reg .f32 d0, d1, d2, d3;\n .reg .pred p;\n mov.u32 c, %%clock;\n mov.f32 d0, 0f00000000;\n"
      " mov.f32 d1, d0;\n mov.f32 d2, d0;\n mov.f32 d3, d0;\n"
      " mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {d0, d1, d2, d3}, {c, c, c, c}, {c, c}, {d0, d1, d2, d3};\n"
      " setp.eq.b32 p, d0, 0x7f812345;\n @p st.shared.b32 [%0], d1;\n}" ::"r"(0u) : "memory");
#endif
}
}
#endif
namespace {
constexpr int SMEM_ALIGN = 128;
template <int V>
struct IC {
  static constexpr int value = V;
};
template <int N, int I = 0, typename F>
__device__ __forceinline__ void unroll_for(F&& f) {
  if constexpr (I < N) {
    f(IC<I>{});
    unroll_for<N, I + 1>(f);
  }
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int IMM = 0>
__device__ __forceinline__ void cp_async16_cg(uint32_t smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0 + %2], [%1], 16;" ::"r"(smem), "l"(gmem), "n"(IMM));
}
template <int IMM = 0>
__device__ __forceinline__ void cp_async16_ca(uint32_t smem, const void* gmem) {
  asm volatile("cp.async.ca.shared.global [%0 + %2], [%1], 16;" ::"r"(smem), "l"(gmem), "n"(IMM));
}
template <int IMM = 0>
__device__ __forceinline__ void ld_shared_v4(uint32_t (&dst)[4], uint32_t smem) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4 + %5];"
               : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
               : "r"(smem), "n"(IMM));
}
template <int IMM = 0>
__device__ __forceinline__ void ld_shared_u4(uint4& dst, uint32_t smem) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4 + %5];"
               : "=r"(dst.x), "=r"(dst.y), "=r"(dst.z), "=r"(dst.w)
               : "r"(smem), "n"(IMM));
}
__device__ __forceinline__ void st_cg_f4(float* ptr, float x, float y, float z, float w) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
template <int KS, int THREADS>
__device__ __forceinline__ void slice_sync(int ks) {
  if constexpr (THREADS <= 32) {
    __syncwarp();
  } else {
    if (KS == 1 || ks == 0) asm volatile("bar.sync 1, %0;" ::"n"(THREADS) : "memory");
    else if (KS == 2 || ks == 1) asm volatile("bar.sync 2, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 2) asm volatile("bar.sync 3, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 3) asm volatile("bar.sync 4, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 4) asm volatile("bar.sync 5, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 5) asm volatile("bar.sync 6, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 6) asm volatile("bar.sync 7, %0;" ::"n"(THREADS) : "memory");
    else asm volatile("bar.sync 8, %0;" ::"n"(THREADS) : "memory");
  }
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}
__device__ __forceinline__ void cluster_sync_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ uint32_t cluster_ctarank() {
  uint32_t r = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
#endif
  return r;
}
__device__ __forceinline__ float4 ld_dsmem_f4(uint32_t local_addr, uint32_t rank) {
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(local_addr), "r"(rank));
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(ra) : "memory");
#endif
  return v;
}
bool pdl_supported() {
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  return major >= 9;
}
template <typename... Params, typename... Args>
void launch_pdl(void (*kern)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl_supported() ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<Params>(args)...));
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void decode_w12(uint32_t (&a)[4], uint32_t L0, uint32_t L1, uint32_t C, uint32_t K) {
  const uint32_t h0 = ((C & 0x07070707u) + K) | ((C << 4) & 0x80808080u);
  const uint32_t h1 = (((C >> 4) & 0x07070707u) + K) | (C & 0x80808080u);
  a[0] = __byte_perm(L0, h0, 0x5140);
  a[1] = __byte_perm(L0, h0, 0x7362);
  a[2] = __byte_perm(L1, h1, 0x5140);
  a[3] = __byte_perm(L1, h1, 0x7362);
}
__device__ unsigned g_w12_calls = 0;
template <bool IS_ROUTER, int BM, int NTILE, int NR, int KSPLIT, int STAGES, bool W12, bool CL>
__global__ void __launch_bounds__(NTILE * KSPLIT * 32) proj_main_kernel(
    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ W, void* __restrict__ out,
    float* __restrict__ part, int M, int N, int K, int GKS, const uint32_t* __restrict__ ktab,
    const uint4* __restrict__ esc) {
  static_assert(!(W12 && IS_ROUTER), "W12 is for the BF16 layers");
  constexpr int NJ = (BM == 1) ? 1 : (BM / 8);
  constexpr int XR = BM;
  constexpr int KC = 64;
  constexpr int LDX = KC + 8;
  constexpr int X_STAGE_BYTES = ((XR * LDX * 2 + 127) & ~127);
  constexpr int HL = IS_ROUTER ? 2 : 1;
  constexpr int REC = W12 ? 1536 : 2048 * HL;
  constexpr int W_STAGE = NR * REC;
  constexpr int NW = NTILE * KSPLIT;
  constexpr int GT = NTILE * 32;
  constexpr int BN = 16 * NTILE * NR;
  constexpr int BN_STRIDE = BN + 4;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  unsigned char* const smem =
      smem_raw + ((SMEM_ALIGN - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & (SMEM_ALIGN - 1))) &
                  (SMEM_ALIGN - 1));
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int ks = warp / NTILE;
  const int wi = warp % NTILE;
  const int gtid = tid - ks * GT;
  const int ntb = blockIdx.x;
  const int mb = blockIdx.y;
  const int gks = blockIdx.z;
  const int m_base = mb * BM;
  const int n_base = ntb * BN;
  const int kc64 = K / 64;
  const int total_slices = GKS * KSPLIT;
  const int slice_id = gks * KSPLIT + ks;
  const int k64_per_slice = (kc64 + total_slices - 1) / total_slices;
  const int k64_start = slice_id * k64_per_slice < kc64 ? slice_id * k64_per_slice : kc64;
  const int k64_end = (k64_start + k64_per_slice) < kc64 ? (k64_start + k64_per_slice) : kc64;
  const int nch = k64_end - k64_start;
  const int kbase = k64_start * 64;
  const uint32_t xs_s = smem_base + ks * STAGES * X_STAGE_BYTES;
  const uint32_t ws_s = smem_base + KSPLIT * STAGES * X_STAGE_BYTES + warp * STAGES * W_STAGE;
  const uint32_t w_smem = ws_s + lane * 16;
  const uint32_t x_smem_ld = xs_s + ((BM == 1) ? 0u : static_cast<uint32_t>(g * LDX * 2)) + t * 32;
  const char* wsrc[NR];
  uint32_t kw[NR];
#pragma unroll
  for (int nr = 0; nr < NR; ++nr) {
    const int nt = (ntb * NTILE + wi) * NR + nr;
    wsrc[nr] = reinterpret_cast<const char*>(W) + ((size_t)nt * kc64 + k64_start) * REC + lane * 16;
    kw[nr] = W12 ? __ldg(ktab + nt) : 0u;
#if defined(L2PF_LSU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    for (int l = lane; l < min(nch, STAGES - 1) * REC / 128; l += 32)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(wsrc[nr] - lane * 16 + (size_t)l * 128));
#endif
  }
  constexpr int ESC_X_CAP = 16;
  constexpr int ESC_OFF = ((KSPLIT * STAGES * X_STAGE_BYTES + NW * STAGES * W_STAGE) > (KSPLIT * BM * BN_STRIDE * 4)
                               ? (KSPLIT * STAGES * X_STAGE_BYTES + NW * STAGES * W_STAGE)
                               : (KSPLIT * BM * BN_STRIDE * 4));
  constexpr int ESC_WARP_BYTES = NR * 512 + ESC_X_CAP * BM * 4;
  unsigned char* const esc_w = smem + ESC_OFF + warp * ESC_WARP_BYTES;
  constexpr int X_COPIES = XR * 8;
  constexpr int XPT = (X_COPIES + GT - 1) / GT;
  const char* xsrc[XPT];
  uint32_t x_smem_cp[XPT];
  bool xvalid[XPT];
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = gtid + i * GT;
    const bool in = v < X_COPIES;
    const int r = v >> 3;
    const int col = (v & 7) * 8;
    const int m_clamped = (m_base + r < M) ? (m_base + r) : (M - 1);
    xsrc[i] = reinterpret_cast<const char*>(x + (size_t)m_clamped * K + kbase + col);
    x_smem_cp[i] = xs_s + (r * LDX + col) * 2;
    xvalid[i] = in;
  }
  auto load_stage_x = [&](auto st_ic, int c) {
    constexpr int ST = decltype(st_ic)::value;
    unroll_for<XPT>([&](auto i_ic) {
      constexpr int I = decltype(i_ic)::value;
      if (X_COPIES % GT == 0 || xvalid[I]) {
        cp_async16_ca<ST * X_STAGE_BYTES>(x_smem_cp[I], xsrc[I] + (size_t)c * 128);
      }
    });
  };
  auto load_stage_w = [&](auto st_ic, int c) {
    constexpr int ST = decltype(st_ic)::value;
    unroll_for<NR>([&](auto nr_ic) {
      constexpr int NR_I = decltype(nr_ic)::value;
      const char* src = wsrc[NR_I] + (size_t)c * REC;
      unroll_for<W12 ? 3 : 4 * HL>([&](auto idx_ic) {
        constexpr int IDX = decltype(idx_ic)::value;
        cp_async16_cg<ST * W_STAGE + NR_I * REC + IDX * 512>(w_smem, src + IDX * 512);
      });
    });
  };
  auto load_stage = [&](auto st_ic, int c) {
    load_stage_x(st_ic, c);
    load_stage_w(st_ic, c);
  };
  float acc[NR][NJ][4];
#pragma unroll
  for (int nr = 0; nr < NR; ++nr)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[nr][j][r] = 0.f;
  auto compute = [&](auto st_ic) {
    constexpr int ST = decltype(st_ic)::value;
    uint4 bq[NJ][2];
    unroll_for<NJ>([&](auto j_ic) {
      constexpr int J = decltype(j_ic)::value;
      constexpr int X_OFF = ST * X_STAGE_BYTES + J * 8 * LDX * 2;
      ld_shared_u4<X_OFF>(bq[J][0], x_smem_ld);
      ld_shared_u4<X_OFF + 16>(bq[J][1], x_smem_ld);
    });
    unroll_for<4>([&](auto kt_ic) {
      constexpr int KT = decltype(kt_ic)::value;
      unroll_for<NR>([&](auto nr_ic) {
        constexpr int NR_I = decltype(nr_ic)::value;
        constexpr int W_OFF = ST * W_STAGE + NR_I * REC + KT * 512;
        uint32_t a_hi[4];
        ld_shared_v4<W_OFF>(a_hi, w_smem);
        unroll_for<NJ>([&](auto j_ic) {
          constexpr int J = decltype(j_ic)::value;
          const uint32_t b0 = (KT < 2) ? ((KT == 0) ? bq[J][0].x : bq[J][0].z)
                                       : ((KT == 2) ? bq[J][1].x : bq[J][1].z);
          const uint32_t b1 = (KT < 2) ? ((KT == 0) ? bq[J][0].y : bq[J][0].w)
                                       : ((KT == 2) ? bq[J][1].y : bq[J][1].w);
          mma_bf16(acc[NR_I][J], a_hi, b0, b1);
        });
        if constexpr (IS_ROUTER) {
          uint32_t a_lo[4];
          ld_shared_v4<W_OFF + 2048>(a_lo, w_smem);
          unroll_for<NJ>([&](auto j_ic) {
            constexpr int J = decltype(j_ic)::value;
            const uint32_t b0 = (KT < 2) ? ((KT == 0) ? bq[J][0].x : bq[J][0].z)
                                         : ((KT == 2) ? bq[J][1].x : bq[J][1].z);
            const uint32_t b1 = (KT < 2) ? ((KT == 0) ? bq[J][0].y : bq[J][0].w)
                                         : ((KT == 2) ? bq[J][1].y : bq[J][1].w);
            mma_bf16(acc[NR_I][J], a_lo, b0, b1);
          });
        }
      });
    });
  };
  if constexpr (W12) {
    pdl_wait();
    auto load_rt = [&](int st, int c) {
      unroll_for<XPT>([&](auto i_ic) {
        constexpr int I = decltype(i_ic)::value;
        if (X_COPIES % GT == 0 || xvalid[I]) cp_async16_ca(x_smem_cp[I] + st * X_STAGE_BYTES, xsrc[I] + (size_t)c * 128);
      });
      unroll_for<NR>([&](auto nr_ic) {
        constexpr int NR_I = decltype(nr_ic)::value;
        const char* src = wsrc[NR_I] + (size_t)c * REC;
        const uint32_t dst = w_smem + st * W_STAGE;
        cp_async16_cg<NR_I * REC>(dst, src);
        cp_async16_cg<NR_I * REC + 512>(dst, src + 512);
        cp_async16_cg<NR_I * REC + 1024>(dst, src + 1024);
      });
    };
    auto compute_rt = [&](int st) {
      const uint32_t xo = st * X_STAGE_BYTES, wo = st * W_STAGE;
      uint4 bq[NJ][2];
      unroll_for<NJ>([&](auto j_ic) {
        constexpr int J = decltype(j_ic)::value;
        ld_shared_u4<J * 8 * LDX * 2>(bq[J][0], x_smem_ld + xo);
        ld_shared_u4<J * 8 * LDX * 2 + 16>(bq[J][1], x_smem_ld + xo);
      });
      unroll_for<NR>([&](auto nr_ic) {
        constexpr int NR_I = decltype(nr_ic)::value;
        uint4 l01, l23, cw;
        ld_shared_u4<NR_I * REC>(l01, w_smem + wo);
        ld_shared_u4<NR_I * REC + 512>(l23, w_smem + wo);
        ld_shared_u4<NR_I * REC + 1024>(cw, w_smem + wo);
        unroll_for<4>([&](auto kt_ic) {
          constexpr int KT = decltype(kt_ic)::value;
          const uint32_t L0 = KT == 0 ? l01.x : KT == 1 ? l01.z : KT == 2 ? l23.x : l23.z;
          const uint32_t L1 = KT == 0 ? l01.y : KT == 1 ? l01.w : KT == 2 ? l23.y : l23.w;
          const uint32_t C = KT == 0 ? cw.x : KT == 1 ? cw.y : KT == 2 ? cw.z : cw.w;
          uint32_t a[4];
          decode_w12(a, L0, L1, C, kw[NR_I]);
          unroll_for<NJ>([&](auto j_ic) {
            constexpr int J = decltype(j_ic)::value;
            const uint32_t b0 = (KT < 2) ? ((KT == 0) ? bq[J][0].x : bq[J][0].z)
                                         : ((KT == 2) ? bq[J][1].x : bq[J][1].z);
            const uint32_t b1 = (KT < 2) ? ((KT == 0) ? bq[J][0].y : bq[J][0].w)
                                         : ((KT == 2) ? bq[J][1].y : bq[J][1].w);
            mma_bf16(acc[NR_I][J], a, b0, b1);
          });
        });
      });
    };
    unroll_for<NR>([&](auto nr_ic) {
      constexpr int NR_I = decltype(nr_ic)::value;
      const int nt = (ntb * NTILE + wi) * NR + NR_I;
      cp_async16_cg(static_cast<uint32_t>(__cvta_generic_to_shared(esc_w)) + NR_I * 512 + lane * 16, esc + nt * 32 + lane);
    });
#pragma unroll 1
    for (int st = 0; st < STAGES - 1; ++st) {
      if (st < nch) load_rt(st, st);
      cp_commit();
    }
    int st_c = 0, st_l = STAGES - 1;
#pragma unroll 1
    for (int c = 0; c < nch; ++c) {
      if (c + STAGES - 1 < nch) load_rt(st_l, c + STAGES - 1);
      cp_commit();
      cp_wait<STAGES - 1>();
      slice_sync<KSPLIT, GT>(ks);
      compute_rt(st_c);
      if (c == 0) {
        const int k_lo = kbase, k_hi = kbase + nch * 64;
        int slot = 0;
        unroll_for<NR>([&](auto nr_ic) {
          constexpr int NR_I = decltype(nr_ic)::value;
          const uint2* lst = reinterpret_cast<const uint2*>(esc_w + NR_I * 512);
          const int n = lst[0].x;
#pragma unroll 1
          for (int e = 1; e <= n; ++e) {
            const int k = lst[e].x & 0xFFFF;
            if (k < k_lo || k >= k_hi) continue;
            if (slot < ESC_X_CAP && lane < BM) {
              const int row = m_base + lane < M ? m_base + lane : M - 1;
              asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(
                               esc_w + NR * 512 + (slot * BM + lane) * 4))),
                           "l"(x + (size_t)row * K + (k & ~1)));
            }
            ++slot;
          }
        });
      }
      if constexpr (NTILE > 1) slice_sync<KSPLIT, GT>(ks);
      st_c = st_c + 1 == STAGES ? 0 : st_c + 1;
      st_l = st_l + 1 == STAGES ? 0 : st_l + 1;
    }
  } else {
  unroll_for<STAGES - 1>([&](auto st_ic) {
    constexpr int ST = decltype(st_ic)::value;
    if (ST < nch) load_stage_w(st_ic, ST);
  });
  pdl_wait();
  unroll_for<STAGES - 1>([&](auto st_ic) {
    constexpr int ST = decltype(st_ic)::value;
    if (ST < nch) load_stage_x(st_ic, ST);
    cp_commit();
  });
#define K_ITER(ST, NEXT_ST, c_val)                                    \
  do {                                                                \
    const int next_c = (c_val) + STAGES - 1;                          \
    if (next_c < nch) load_stage(IC<NEXT_ST>{}, next_c);              \
    cp_commit();                                                      \
    cp_wait<STAGES - 1>();                                            \
    slice_sync<KSPLIT, GT>(ks);                                       \
    compute(IC<ST>{});                                                \
    if constexpr (NTILE > 1) slice_sync<KSPLIT, GT>(ks);              \
  } while (0)
  int c = 0;
  if constexpr (STAGES == 3) {
    for (; c + 3 <= nch; c += 3) {
      K_ITER(0, 2, c);
      K_ITER(1, 0, c + 1);
      K_ITER(2, 1, c + 2);
    }
    if (c < nch) {
      K_ITER(0, 2, c);
      if (c + 1 < nch) {
        K_ITER(1, 0, c + 1);
      }
    }
  } else if constexpr (STAGES == 4) {
    for (; c + 4 <= nch; c += 4) {
      K_ITER(0, 3, c);
      K_ITER(1, 0, c + 1);
      K_ITER(2, 1, c + 2);
      K_ITER(3, 2, c + 3);
    }
    if (c < nch) {
      K_ITER(0, 3, c);
      if (c + 1 < nch) {
        K_ITER(1, 0, c + 1);
        if (c + 2 < nch) {
          K_ITER(2, 1, c + 2);
        }
      }
    }
  } else if constexpr (STAGES == 5) {
    for (; c + 5 <= nch; c += 5) {
      K_ITER(0, 4, c);
      K_ITER(1, 0, c + 1);
      K_ITER(2, 1, c + 2);
      K_ITER(3, 2, c + 3);
      K_ITER(4, 3, c + 4);
    }
    if (c < nch) {
      K_ITER(0, 4, c);
      if (c + 1 < nch) {
        K_ITER(1, 0, c + 1);
        if (c + 2 < nch) {
          K_ITER(2, 1, c + 2);
          if (c + 3 < nch) {
            K_ITER(3, 2, c + 3);
          }
        }
      }
    }
  } else if constexpr (STAGES == 6) {
    for (; c + 6 <= nch; c += 6) {
      K_ITER(0, 5, c);
      K_ITER(1, 0, c + 1);
      K_ITER(2, 1, c + 2);
      K_ITER(3, 2, c + 3);
      K_ITER(4, 3, c + 4);
      K_ITER(5, 4, c + 5);
    }
    if (c < nch) {
      K_ITER(0, 5, c);
      if (c + 1 < nch) {
        K_ITER(1, 0, c + 1);
        if (c + 2 < nch) {
          K_ITER(2, 1, c + 2);
          if (c + 3 < nch) {
            K_ITER(3, 2, c + 3);
            if (c + 4 < nch) {
              K_ITER(4, 3, c + 4);
            }
          }
        }
      }
    }
  }
#undef K_ITER
  }
  cp_wait<0>();
  __syncthreads();
  float* const smem_red = reinterpret_cast<float*>(smem);
  if constexpr (BM == 1) {
    if (t == 0) {
      float* dst = smem_red + ks * BN_STRIDE + wi * NR * 16;
#pragma unroll
      for (int nr = 0; nr < NR; ++nr) {
        dst[nr * 16 + g] = acc[nr][0][0];
        dst[nr * 16 + g + 8] = acc[nr][0][2];
      }
    }
  } else {
    float* base = smem_red + ks * (BM * BN_STRIDE);
#pragma unroll
    for (int nr = 0; nr < NR; ++nr) {
      const int c0 = (wi * NR + nr) * 16 + g;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int r0 = j * 8 + 2 * t;
        base[r0 * BN_STRIDE + c0] = acc[nr][j][0];
        base[(r0 + 1) * BN_STRIDE + c0] = acc[nr][j][1];
        base[r0 * BN_STRIDE + c0 + 8] = acc[nr][j][2];
        base[(r0 + 1) * BN_STRIDE + c0 + 8] = acc[nr][j][3];
      }
    }
  }
  if constexpr (W12) {
    __syncwarp();
    const int k_lo = kbase, k_hi = kbase + nch * 64;
    int slot = 0;
    unroll_for<NR>([&](auto nr_ic) {
      constexpr int NR_I = decltype(nr_ic)::value;
      const uint2* lst = reinterpret_cast<const uint2*>(esc_w + NR_I * 512);
      const float wdec = __uint_as_float((kw[NR_I] & 0xFFu) << 24);
      const int n = lst[0].x;
#pragma unroll 1
      for (int e = 1; e <= n; ++e) {
        const uint2 ent = lst[e];
        const int k = ent.x & 0xFFFF;
        if (k < k_lo || k >= k_hi) continue;
        if (lane < BM) {
          const int row = m_base + lane < M ? m_base + lane : M - 1;
          const uint32_t xw = slot < ESC_X_CAP
                                  ? *reinterpret_cast<const uint32_t*>(esc_w + NR * 512 + (slot * BM + lane) * 4)
                                  : *reinterpret_cast<const uint32_t*>(x + (size_t)row * K + (k & ~1));
          const float xv = __uint_as_float((k & 1) ? (xw & 0xFFFF0000u) : (xw << 16));
          smem_red[(ks * BM + lane) * BN_STRIDE + (wi * NR + NR_I) * 16 + (ent.x >> 16)] +=
              fmaf(xv, __uint_as_float(ent.y << 16), -xv * wdec);
        }
        ++slot;
      }
    });
  }
  __syncthreads();
  constexpr int VECS_PER_ROW = BN / 4;
  constexpr int TOTAL_VECS = BM * VECS_PER_ROW;
#pragma unroll
  for (int i = 0; i < (TOTAL_VECS + NW * 32 - 1) / (NW * 32); ++i) {
    const int idx = tid + i * (NW * 32);
    if (TOTAL_VECS % (NW * 32) != 0 && idx >= TOTAL_VECS) continue;
    const int r = idx / VECS_PER_ROW;
    const int c = (idx % VECS_PER_ROW) * 4;
    const int m_idx = m_base + r;
    if (BM > 1 && m_idx >= M) continue;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int k = 0; k < KSPLIT; ++k) {
      const float* src = smem_red + (k * BM + r) * BN_STRIDE + c;
      s0 += src[0];
      s1 += src[1];
      s2 += src[2];
      s3 += src[3];
    }
    const size_t out_off = (size_t)m_idx * N + n_base + c;
    if constexpr (CL) {
      *reinterpret_cast<float4*>(smem_red + KSPLIT * BM * BN_STRIDE + idx * 4) = make_float4(s0, s1, s2, s3);
    } else if (GKS == 1) {
      if constexpr (IS_ROUTER) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + out_off) = make_float4(s0, s1, s2, s3);
      } else {
        uint2 v;
        v.x = pack_bf16x2(s0, s1);
        v.y = pack_bf16x2(s2, s3);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + out_off) = v;
      }
    } else {
      st_cg_f4(part + (size_t)gks * M * N + out_off, s0, s1, s2, s3);
    }
  }
  if constexpr (CL) {
    cluster_sync_all();
    const uint32_t q = cluster_ctarank();
    const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(smem_red + KSPLIT * BM * BN_STRIDE));
    const int lo = (int)(q * TOTAL_VECS / GKS), hi = (int)((q + 1) * TOTAL_VECS / GKS);
    for (int idx = lo + tid; idx < hi; idx += NW * 32) {
      const int r = idx / VECS_PER_ROW;
      const int c = (idx % VECS_PER_ROW) * 4;
      const int m_idx = m_base + r;
      if (BM > 1 && m_idx >= M) continue;
      float4 s = ld_dsmem_f4(pb + idx * 16, 0);
      for (int g = 1; g < GKS; ++g) {
        const float4 v = ld_dsmem_f4(pb + idx * 16, g);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
      }
      const size_t out_off = (size_t)m_idx * N + n_base + c;
      if constexpr (IS_ROUTER) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + out_off) = s;
      } else {
        uint2 v;
        v.x = pack_bf16x2(s.x, s.y);
        v.y = pack_bf16x2(s.z, s.w);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + out_off) = v;
      }
    }
    cluster_sync_all();
  } else if (GKS > 1) {
    pdl_trigger();
  }
}
template <bool IS_ROUTER, int GKS, int THREADS>
__global__ void __launch_bounds__(THREADS) proj_combine_kernel(
    const float* part, void* __restrict__ out, int MN, int GKS_rt) {
  const int elem = (blockIdx.x * THREADS + threadIdx.x) * 4;
  if (elem >= MN) return;
  const float* src = part + elem;
  pdl_wait();
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  if constexpr (GKS > 0) {
#pragma unroll
    for (int g = 0; g < GKS; ++g) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(src + (size_t)g * MN));
      s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
  } else {
    for (int g = 0; g < GKS_rt; ++g) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(src + (size_t)g * MN));
      s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
  }
  if constexpr (IS_ROUTER) {
    *reinterpret_cast<float4*>(static_cast<float*>(out) + elem) = make_float4(s0, s1, s2, s3);
  } else {
    uint2 u;
    u.x = pack_bf16x2(s0, s1);
    u.y = pack_bf16x2(s2, s3);
    *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + elem) = u;
  }
}
template <bool IS_ROUTER, int THREADS>
void launch_combine_t(const float* part, void* out, int MN, int gks) {
  const int blocks = (MN / 4 + THREADS - 1) / THREADS;
  dim3 grid(blocks), block(THREADS);
  if (gks == 2) launch_pdl(proj_combine_kernel<IS_ROUTER, 2, THREADS>, grid, block, 0, part, out, MN, gks);
  else if (gks == 3) launch_pdl(proj_combine_kernel<IS_ROUTER, 3, THREADS>, grid, block, 0, part, out, MN, gks);
  else if (gks == 4) launch_pdl(proj_combine_kernel<IS_ROUTER, 4, THREADS>, grid, block, 0, part, out, MN, gks);
  else if (gks == 6) launch_pdl(proj_combine_kernel<IS_ROUTER, 6, THREADS>, grid, block, 0, part, out, MN, gks);
  else if (gks == 8) launch_pdl(proj_combine_kernel<IS_ROUTER, 8, THREADS>, grid, block, 0, part, out, MN, gks);
  else if (gks == 16) launch_pdl(proj_combine_kernel<IS_ROUTER, 16, THREADS>, grid, block, 0, part, out, MN, gks);
  else launch_pdl(proj_combine_kernel<IS_ROUTER, 0, THREADS>, grid, block, 0, part, out, MN, gks);
}
template <bool IS_ROUTER>
void launch_combine(const float* part, void* out, int M, int N, int gks) {
  const int MN = M * N;
  if (MN <= 36864) {
    launch_combine_t<IS_ROUTER, 64>(part, out, MN, gks);
  } else {
    launch_combine_t<IS_ROUTER, 128>(part, out, MN, gks);
  }
}
template <bool IS_ROUTER, int BM, int NTILE, int NR, int KSPLIT, int STAGES, bool W12 = false>
void run_cfg(const __nv_bfloat16* x, const uint4* W, void* out, float* part, int M, int N, int K, int gks,
             const uint32_t* ktab = nullptr, const uint4* esc = nullptr, bool cl = false) {
  constexpr int XR = BM;
  constexpr int LDX = 64 + 8;
  constexpr int X_STAGE_BYTES = ((XR * LDX * 2 + 127) & ~127);
  constexpr int HL = IS_ROUTER ? 2 : 1;
  constexpr int W_STAGE = NR * (W12 ? 1536 : 2048 * HL);
  constexpr int NW = NTILE * KSPLIT;
  constexpr int BN = 16 * NTILE * NR;
  constexpr int BN_STRIDE = BN + 4;
  const size_t loop_smem = (size_t)KSPLIT * STAGES * X_STAGE_BYTES + (size_t)NW * STAGES * W_STAGE;
  const size_t red_smem = (size_t)KSPLIT * BM * BN_STRIDE * sizeof(float);
  const size_t cw_smem = W12 ? (size_t)NW * (NR * 512 + 16 * BM * 4) : 0;
  const size_t base_smem = (loop_smem > red_smem ? loop_smem : red_smem) + cw_smem;
  const size_t cl_smem = red_smem + (size_t)BM * BN * sizeof(float);
  const size_t smem = ((cl && cl_smem > base_smem) ? cl_smem : base_smem) + SMEM_ALIGN;
  dim3 grid(N / BN, (M + BM - 1) / BM, gks);
  dim3 block(NW * 32);
  if (cl && gks > 1) {
    auto kern = proj_main_kernel<IS_ROUTER, BM, NTILE, NR, KSPLIT, STAGES, W12, true>;
    if (smem > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
    if (gks > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 1;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = gks;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, x, W, out, part, M, N, K, gks, ktab, esc));
    return;
  }
  auto kern = proj_main_kernel<IS_ROUTER, BM, NTILE, NR, KSPLIT, STAGES, W12, false>;
  if (smem > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  }
  launch_pdl(kern, grid, block, smem, x, W, out, part, M, N, K, gks, ktab, esc);
  if (gks > 1) {
    launch_combine<IS_ROUTER>(part, out, M, N, gks);
  }
}
struct LtPlan {
  int M = 0, N = 0, K = 0, is_tn = 0;
  cublasLtMatmulDesc_t matmulDesc = nullptr;
  cublasLtMatrixLayout_t Adesc = nullptr;
  cublasLtMatrixLayout_t Bdesc = nullptr;
  cublasLtMatrixLayout_t Cdesc = nullptr;
  cublasLtMatmulAlgo_t algos[128];
  int num_algos = 0;
};
constexpr size_t LT_WORKSPACE_BYTES = 64 * 1024 * 1024;
LtPlan& get_lt_plan(int M, int N, int K, int is_tn) {
  static std::deque<LtPlan> cache;
  for (LtPlan& p : cache) {
    if (p.M == M && p.N == N && p.K == K && p.is_tn == is_tn) {
      return p;
    }
  }
  LtPlan& plan = cache.emplace_back();
  plan.M = M;
  plan.N = N;
  plan.K = K;
  plan.is_tn = is_tn;
  plan.num_algos = 0;
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cublasOperation_t opA = is_tn == 1 ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t opB = is_tn == 3 ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulDescCreate(&plan.matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasLtMatmulDescSetAttribute(plan.matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
  cublasLtMatmulDescSetAttribute(plan.matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
  if (is_tn >= 2) {
    cublasLtMatrixLayoutCreate(&plan.Adesc, CUDA_R_16BF, M, K, K);
    if (is_tn == 2) {
      cublasLtMatrixLayoutCreate(&plan.Bdesc, CUDA_R_16BF, K, N, N);
    } else {
      cublasLtMatrixLayoutCreate(&plan.Bdesc, CUDA_R_16BF, N, K, K);
    }
    cublasLtMatrixLayoutCreate(&plan.Cdesc, CUDA_R_16BF, M, N, N);
    cublasLtOrder_t row = CUBLASLT_ORDER_ROW;
    for (auto l : {plan.Adesc, plan.Bdesc, plan.Cdesc})
      cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof(row));
  } else {
    if (is_tn) {
      cublasLtMatrixLayoutCreate(&plan.Adesc, CUDA_R_16BF, K, N, K);
    } else {
      cublasLtMatrixLayoutCreate(&plan.Adesc, CUDA_R_16BF, N, K, N);
    }
    cublasLtMatrixLayoutCreate(&plan.Bdesc, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&plan.Cdesc, CUDA_R_16BF, N, M, N);
  }
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t ws = LT_WORKSPACE_BYTES;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  cublasLtMatmulHeuristicResult_t heur[64];
  int retCount = 0;
  cublasLtMatmulAlgoGetHeuristic(
      ltHandle, plan.matmulDesc, plan.Adesc, plan.Bdesc, plan.Cdesc, plan.Cdesc, pref, 64, heur, &retCount);
  for (int i = 0; i < retCount && plan.num_algos < 128; ++i) {
    if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= LT_WORKSPACE_BYTES) {
      plan.algos[plan.num_algos++] = heur[i].algo;
    }
  }
  const int baseCount = plan.num_algos < 8 ? plan.num_algos : 8;
  const int splitkFactors[5] = {2, 3, 4, 6, 8};
  for (int i = 0; i < baseCount; ++i) {
    int32_t splitkSup = 0;
    size_t sz = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(
            &plan.algos[i], CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &splitkSup, sizeof(splitkSup), &sz) ==
            CUBLAS_STATUS_SUCCESS &&
        splitkSup != 0) {
      for (int sk : splitkFactors) {
        if (plan.num_algos >= 128) break;
        cublasLtMatmulAlgo_t algoSk = plan.algos[i];
        int32_t skVal = sk;
        if (cublasLtMatmulAlgoConfigSetAttribute(
                &algoSk, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &skVal, sizeof(skVal)) == CUBLAS_STATUS_SUCCESS) {
          cublasLtMatmulHeuristicResult_t checkRes;
          if (cublasLtMatmulAlgoCheck(
                  ltHandle, plan.matmulDesc, plan.Adesc, plan.Bdesc, plan.Cdesc, plan.Cdesc, &algoSk, &checkRes) ==
                  CUBLAS_STATUS_SUCCESS &&
              checkRes.state == CUBLAS_STATUS_SUCCESS && checkRes.workspaceSize <= LT_WORKSPACE_BYTES) {
            plan.algos[plan.num_algos++] = algoSk;
          }
        }
      }
    }
  }
  cublasLtMatmulPreferenceDestroy(pref);
  return plan;
}
}
__global__ void __launch_bounds__(256) router_fp32_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ W,
    float* __restrict__ out,
    int K
) {
  const int n0 = blockIdx.x * 2;
  const int n1 = n0 + 1;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* w0_ptr = W + (size_t)n0 * K;
  const float* w1_ptr = W + (size_t)n1 * K;
  float acc0 = 0.f;
  float acc1 = 0.f;
  constexpr int STEPS = 8;
  #pragma unroll
  for (int s = 0; s < STEPS; ++s) {
    const int k_elem = (s * 256 + tid) * 4;
    const float4 w0 = *reinterpret_cast<const float4*>(w0_ptr + k_elem);
    const float4 w1 = *reinterpret_cast<const float4*>(w1_ptr + k_elem);
    const uint2 x_raw = *reinterpret_cast<const uint2*>(x + k_elem);
    const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.x);
    const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.y);
    const float2 xf01 = __bfloat1622float2(x01);
    const float2 xf23 = __bfloat1622float2(x23);
    acc0 += xf01.x * w0.x + xf01.y * w0.y + xf23.x * w0.z + xf23.y * w0.w;
    acc1 += xf01.x * w1.x + xf01.y * w1.y + xf23.x * w1.z + xf23.y * w1.w;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
  }
  __shared__ float s_acc0[8];
  __shared__ float s_acc1[8];
  if (lane == 0) {
    s_acc0[warp] = acc0;
    s_acc1[warp] = acc1;
  }
  __syncthreads();
  if (tid == 0) {
    float sum0 = 0.f;
    float sum1 = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      sum0 += s_acc0[w];
      sum1 += s_acc1[w];
    }
    out[n0] = sum0;
    out[n1] = sum1;
  }
}
__global__ void __launch_bounds__(256) router_m8_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ W,
    float* __restrict__ out,
    int K
) {
  const int n0 = blockIdx.x * 2;
  const int n1 = n0 + 1;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int m = tid >> 5;
  const float* w0_ptr = W + (size_t)n0 * K;
  const float* w1_ptr = W + (size_t)n1 * K;
  const __nv_bfloat16* x_ptr = x + (size_t)m * K;
  float acc0 = 0.f;
  float acc1 = 0.f;
  #pragma unroll 4
  for (int s = 0; s < 64; ++s) {
    const int k_elem = (s * 32 + lane) * 4;
    const float4 w0 = *reinterpret_cast<const float4*>(w0_ptr + k_elem);
    const float4 w1 = *reinterpret_cast<const float4*>(w1_ptr + k_elem);
    const uint2 x_raw = *reinterpret_cast<const uint2*>(x_ptr + k_elem);
    const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.x);
    const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.y);
    const float2 xf01 = __bfloat1622float2(x01);
    const float2 xf23 = __bfloat1622float2(x23);
    acc0 += xf01.x * w0.x + xf01.y * w0.y + xf23.x * w0.z + xf23.y * w0.w;
    acc1 += xf01.x * w1.x + xf01.y * w1.y + xf23.x * w1.z + xf23.y * w1.w;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    acc0 += __shfl_down_sync(0xffffffffu, acc0, offset);
    acc1 += __shfl_down_sync(0xffffffffu, acc1, offset);
  }
  if (lane == 0) {
    out[m * 256 + n0] = acc0;
    out[m * 256 + n1] = acc1;
  }
}
void router_gemv_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t M, int64_t K) {
  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* w_ptr = reinterpret_cast<const float*>(W.data_ptr());
  auto* out_ptr = reinterpret_cast<float*>(out.data_ptr());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(128);
  dim3 block(256);
  if (M == 1) {
    router_fp32_gemv_kernel<<<grid, block, 0, stream>>>(x_ptr, w_ptr, out_ptr, K);
  } else if (M == 8) {
    router_m8_gemv_kernel<<<grid, block, 0, stream>>>(x_ptr, w_ptr, out_ptr, K);
  } else {
    TORCH_CHECK(false, "Unsupported M for router_gemv: ", M);
  }
}
int64_t dev_counter(int64_t reset) {
  unsigned v = 0;
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(&v, g_w12_calls, sizeof(v)));
  if (reset) {
    unsigned z = 0;
    C10_CUDA_CHECK(cudaMemcpyToSymbol(g_w12_calls, &z, sizeof(z)));
  }
  return v;
}
int64_t cublaslt_num_algos(int64_t M, int64_t N, int64_t K, int64_t is_tn) {
  return static_cast<int64_t>(get_lt_plan(M, N, K, is_tn).num_algos);
}
int64_t cublaslt_add_cfg(int64_t M, int64_t N, int64_t K, int64_t is_tn, int64_t base, int64_t algo_id, int64_t tile,
                         int64_t stages, int64_t cluster, int64_t splitk, int64_t red, int64_t swz, int64_t custom,
                         int64_t inner) {
  LtPlan& plan = get_lt_plan(M, N, K, is_tn);
  if (plan.num_algos >= 128) return -1;
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t ws = LT_WORKSPACE_BYTES;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  cublasLtMatmulHeuristicResult_t heur[64];
  int n = 0;
  cublasLtMatmulAlgoGetHeuristic(ltHandle, plan.matmulDesc, plan.Adesc, plan.Bdesc, plan.Cdesc, plan.Cdesc, pref, 64,
                                 heur, &n);
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatmulAlgo_t al;
  if (base < 0) {
    if (cublasLtMatmulAlgoInit(ltHandle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                               CUDA_R_16BF, (int)algo_id, &al) != CUBLAS_STATUS_SUCCESS)
      return -1;
  } else {
    if (base >= n || heur[base].state != CUBLAS_STATUS_SUCCESS) return -1;
    al = heur[base].algo;
    int32_t id = -1;
    size_t sz = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&al, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
    if (id != algo_id) return -1;
  }
  const uint32_t t = (uint32_t)tile, st = (uint32_t)stages, rd = (uint32_t)red, sw = (uint32_t)swz, cu = (uint32_t)custom;
  const uint16_t cl = (uint16_t)cluster, in = (uint16_t)inner;
  const int32_t sk = (int32_t)splitk;
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st));
  if (cluster >= 0) cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rd, sizeof(rd));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu));
  if (inner >= 0) cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &in, sizeof(in));
  cublasLtMatmulHeuristicResult_t chk;
  if (cublasLtMatmulAlgoCheck(ltHandle, plan.matmulDesc, plan.Adesc, plan.Bdesc, plan.Cdesc, plan.Cdesc, &al, &chk) !=
          CUBLAS_STATUS_SUCCESS ||
      chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > LT_WORKSPACE_BYTES)
    return -1;
  plan.algos[plan.num_algos] = chk.algo;
  return plan.num_algos++;
}
void cublaslt_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor workspace,
                  int64_t M, int64_t N, int64_t K, int64_t is_tn, int64_t algo_idx) {
  LtPlan& plan = get_lt_plan(M, N, K, is_tn);
  TORCH_CHECK(algo_idx >= 0 && algo_idx < static_cast<int64_t>(plan.num_algos), "Invalid algo_idx");
  cublasLtHandle_t ltHandle = at::cuda::getCurrentCUDABlasLtHandle();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const bool row = is_tn >= 2;
  cublasStatus_t st = cublasLtMatmul(
      ltHandle, plan.matmulDesc, &alpha, row ? x.data_ptr() : W.data_ptr(), plan.Adesc,
      row ? W.data_ptr() : x.data_ptr(), plan.Bdesc,
      &beta, out.data_ptr(), plan.Cdesc, out.data_ptr(), plan.Cdesc,
      &plan.algos[algo_idx], workspace.data_ptr(), LT_WORKSPACE_BYTES, stream);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed with status ", static_cast<int>(st));
}
void proj_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor part,
              int64_t M, int64_t N, int64_t K, int64_t is_router,
              int64_t bm, int64_t ntile, int64_t nr, int64_t ksplit, int64_t gks, int64_t stages,
              torch::Tensor ktab, torch::Tensor esc, int64_t flags) {
  const bool w12 = flags & 1;
  const bool cl = flags & 2;
  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* w_ptr = reinterpret_cast<const uint4*>(W.data_ptr());
  void* out_ptr = out.data_ptr();
  float* part_ptr = part.numel() ? part.data_ptr<float>() : nullptr;
  const auto* ktab_ptr = ktab.numel() ? reinterpret_cast<const uint32_t*>(ktab.data_ptr()) : nullptr;
  const auto* esc_ptr = esc.numel() ? reinterpret_cast<const uint4*>(esc.data_ptr()) : nullptr;
#define DISPATCH_W12(BM_, NT_, NR_, KS_, ST_) \
  if (w12 && !is_router && bm == (BM_) && ntile == (NT_) && nr == (NR_) && ksplit == (KS_) && stages == (ST_)) { \
    run_cfg<false, BM_, NT_, NR_, KS_, ST_, true>(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, gks, ktab_ptr, esc_ptr, cl); \
    return; \
  }
  DISPATCH_W12(1, 1, 1, 4, 3)
  DISPATCH_W12(1, 1, 1, 4, 4)
  DISPATCH_W12(1, 1, 1, 4, 5)
  DISPATCH_W12(1, 1, 1, 4, 6)
  DISPATCH_W12(1, 1, 1, 4, 7)
  DISPATCH_W12(1, 1, 1, 4, 8)
  DISPATCH_W12(1, 1, 1, 8, 4)
  DISPATCH_W12(1, 1, 1, 8, 6)
  DISPATCH_W12(1, 1, 2, 4, 3)
  DISPATCH_W12(1, 1, 2, 4, 4)
  DISPATCH_W12(1, 1, 2, 4, 5)
  DISPATCH_W12(1, 1, 2, 4, 6)
  DISPATCH_W12(1, 2, 1, 2, 3)
  DISPATCH_W12(1, 2, 1, 2, 4)
  DISPATCH_W12(1, 2, 1, 2, 6)
  DISPATCH_W12(1, 2, 1, 2, 8)
  DISPATCH_W12(8, 1, 1, 4, 3)
  DISPATCH_W12(8, 1, 1, 4, 4)
  DISPATCH_W12(8, 1, 1, 4, 5)
  DISPATCH_W12(8, 1, 1, 4, 6)
  DISPATCH_W12(8, 1, 1, 4, 7)
  DISPATCH_W12(8, 1, 1, 4, 8)
  DISPATCH_W12(8, 1, 1, 8, 4)
  DISPATCH_W12(8, 1, 1, 8, 6)
  DISPATCH_W12(8, 1, 2, 4, 3)
  DISPATCH_W12(8, 1, 2, 4, 4)
  DISPATCH_W12(8, 1, 2, 4, 5)
  DISPATCH_W12(8, 1, 2, 4, 6)
  DISPATCH_W12(8, 2, 1, 2, 3)
  DISPATCH_W12(8, 2, 1, 2, 4)
  DISPATCH_W12(8, 2, 1, 2, 6)
  DISPATCH_W12(8, 2, 1, 2, 8)
  DISPATCH_W12(16, 1, 1, 4, 3)
  DISPATCH_W12(16, 1, 1, 4, 4)
  DISPATCH_W12(16, 1, 1, 4, 5)
  DISPATCH_W12(16, 1, 1, 4, 6)
  DISPATCH_W12(16, 1, 1, 4, 7)
  DISPATCH_W12(16, 1, 1, 4, 8)
  DISPATCH_W12(16, 1, 1, 8, 4)
  DISPATCH_W12(16, 1, 1, 8, 6)
  DISPATCH_W12(16, 1, 2, 4, 3)
  DISPATCH_W12(16, 1, 2, 4, 4)
  DISPATCH_W12(16, 1, 2, 4, 5)
  DISPATCH_W12(16, 1, 2, 4, 6)
  DISPATCH_W12(16, 2, 1, 2, 3)
  DISPATCH_W12(16, 2, 1, 2, 4)
  DISPATCH_W12(16, 2, 1, 2, 6)
  DISPATCH_W12(16, 2, 1, 2, 8)
  DISPATCH_W12(32, 1, 1, 4, 3)
  DISPATCH_W12(32, 1, 1, 4, 4)
  DISPATCH_W12(32, 1, 1, 4, 5)
  DISPATCH_W12(32, 1, 1, 4, 6)
  DISPATCH_W12(32, 2, 1, 2, 3)
  DISPATCH_W12(32, 2, 1, 2, 4)
  DISPATCH_W12(32, 2, 1, 2, 5)
  DISPATCH_W12(32, 2, 1, 2, 6)
  DISPATCH_W12(32, 2, 2, 2, 3)
  DISPATCH_W12(32, 2, 2, 2, 4)
  DISPATCH_W12(32, 1, 1, 8, 3)
  DISPATCH_W12(32, 1, 1, 8, 4)
#undef DISPATCH_W12
  TORCH_CHECK(!w12, "Unsupported W12 config: bm=", bm, " ntile=", ntile, " nr=", nr, " ksplit=", ksplit,
              " stages=", stages);
#define DISPATCH_CFG(R, BM_, NT_, NR_, KS_, ST_) \
  if (is_router == (R) && bm == (BM_) && ntile == (NT_) && nr == (NR_) && ksplit == (KS_) && stages == (ST_)) { \
    run_cfg<(R) != 0, BM_, NT_, NR_, KS_, ST_>(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, gks, nullptr, nullptr, cl); \
    return; \
  }
  DISPATCH_CFG(1, 1, 1, 1, 4, 3)
  DISPATCH_CFG(1, 1, 1, 1, 4, 4)
  DISPATCH_CFG(1, 1, 1, 1, 2, 3)
  DISPATCH_CFG(1, 1, 2, 1, 2, 3)
  DISPATCH_CFG(1, 8, 1, 1, 4, 3)
  DISPATCH_CFG(1, 8, 1, 1, 4, 4)
  DISPATCH_CFG(1, 8, 1, 1, 2, 3)
  DISPATCH_CFG(1, 8, 2, 1, 2, 3)
  DISPATCH_CFG(1, 16, 1, 1, 4, 3)
  DISPATCH_CFG(1, 16, 1, 1, 2, 3)
  DISPATCH_CFG(1, 16, 2, 1, 2, 3)
  DISPATCH_CFG(1, 32, 1, 1, 2, 3)
  DISPATCH_CFG(1, 32, 2, 1, 2, 3)
  DISPATCH_CFG(1, 32, 4, 1, 1, 3)
  DISPATCH_CFG(1, 64, 1, 1, 4, 3)
  DISPATCH_CFG(1, 64, 2, 1, 2, 3)
  DISPATCH_CFG(1, 128, 1, 1, 2, 3)
  DISPATCH_CFG(1, 128, 2, 1, 2, 3)
  DISPATCH_CFG(0, 1, 1, 1, 4, 3)
  DISPATCH_CFG(0, 1, 1, 1, 4, 4)
  DISPATCH_CFG(0, 1, 1, 1, 4, 5)
  DISPATCH_CFG(0, 1, 1, 1, 4, 6)
  DISPATCH_CFG(0, 1, 1, 2, 4, 3)
  DISPATCH_CFG(0, 1, 1, 2, 4, 4)
  DISPATCH_CFG(0, 1, 1, 2, 4, 5)
  DISPATCH_CFG(0, 1, 1, 2, 4, 6)
  DISPATCH_CFG(0, 1, 2, 1, 2, 3)
  DISPATCH_CFG(0, 1, 2, 2, 2, 3)
  DISPATCH_CFG(0, 1, 4, 1, 1, 3)
  DISPATCH_CFG(0, 8, 1, 1, 4, 3)
  DISPATCH_CFG(0, 8, 1, 1, 4, 4)
  DISPATCH_CFG(0, 8, 1, 1, 4, 5)
  DISPATCH_CFG(0, 8, 1, 1, 4, 6)
  DISPATCH_CFG(0, 8, 1, 2, 4, 3)
  DISPATCH_CFG(0, 8, 1, 2, 4, 4)
  DISPATCH_CFG(0, 8, 1, 2, 4, 5)
  DISPATCH_CFG(0, 8, 1, 2, 4, 6)
  DISPATCH_CFG(0, 8, 2, 1, 2, 3)
  DISPATCH_CFG(0, 8, 2, 2, 2, 3)
  DISPATCH_CFG(0, 8, 4, 1, 1, 3)
  DISPATCH_CFG(0, 16, 1, 1, 4, 3)
  DISPATCH_CFG(0, 16, 1, 1, 4, 4)
  DISPATCH_CFG(0, 16, 1, 1, 4, 5)
  DISPATCH_CFG(0, 16, 1, 1, 4, 6)
  DISPATCH_CFG(0, 16, 1, 2, 2, 3)
  DISPATCH_CFG(0, 16, 2, 1, 2, 3)
  DISPATCH_CFG(0, 16, 2, 2, 2, 3)
  DISPATCH_CFG(0, 16, 4, 1, 1, 3)
  DISPATCH_CFG(0, 32, 1, 1, 4, 3)
  DISPATCH_CFG(0, 32, 1, 1, 4, 4)
  DISPATCH_CFG(0, 32, 1, 1, 4, 5)
  DISPATCH_CFG(0, 32, 1, 1, 4, 6)
  DISPATCH_CFG(0, 32, 1, 2, 2, 3)
  DISPATCH_CFG(0, 32, 2, 1, 2, 3)
  DISPATCH_CFG(0, 32, 2, 2, 2, 3)
  DISPATCH_CFG(0, 32, 4, 1, 1, 3)
  DISPATCH_CFG(0, 32, 4, 2, 1, 3)
  DISPATCH_CFG(0, 64, 1, 1, 4, 3)
  DISPATCH_CFG(0, 64, 2, 1, 2, 3)
  DISPATCH_CFG(0, 64, 2, 2, 2, 3)
  DISPATCH_CFG(0, 64, 4, 1, 1, 3)
  DISPATCH_CFG(0, 128, 1, 1, 2, 3)
  DISPATCH_CFG(0, 128, 2, 1, 2, 3)
  DISPATCH_CFG(0, 128, 2, 2, 2, 3)
#undef DISPATCH_CFG
  TORCH_CHECK(false, "Unsupported proj_fwd config: is_router=", is_router, " bm=", bm,
              " ntile=", ntile, " nr=", nr, " ksplit=", ksplit, " stages=", stages);
}
#include <cuda.h>
#include <cudaTypedefs.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define GV_DEVICE_OK 0
#else
#define GV_DEVICE_OK 1
#endif
#ifndef GV_NA
#define GV_NA 0
#endif
#ifndef GV_PF_MUL
#define GV_PF_MUL 1
#endif
namespace gv {
constexpr int TG = 8;
constexpr int NTHR = 32 * (TG + 2);
#ifdef GV_TRACE
__device__ unsigned long long gv_trace_buf[4096 * 16];
__device__ __forceinline__ unsigned long long gv_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define GV_TR(slot) (gv_trace_buf[blockIdx.x * 16 + (slot)] = gv_now())
#else
#define GV_TR(slot) ((void)0)
#endif
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_dep(uint64_t* bar, uint32_t zero_dep) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(bar) + zero_dep) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(su32(bar))
               : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_cluster_v4(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t remote_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote_bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t@!p bra "
      "W_%=;\n\t}" ::"r"(su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2,
                                            uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
          dst),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(bar))
      : "memory");
}
__device__ __forceinline__ void lds128(uint32_t (&d)[4], uint32_t a) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void lds64(uint32_t (&d)[2], uint32_t a) {
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}
__device__ __forceinline__ float lds_bf16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return __uint_as_float((uint32_t)v << 16);
}
__device__ __forceinline__ uint32_t lds_u16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bar_consumers() { asm volatile("bar.sync 1, %0;" ::"n"(32 * TG) : "memory"); }
__device__ __forceinline__ void decode_w12(uint32_t (&a)[4], uint32_t L0, uint32_t L1, uint32_t C, uint32_t K) {
  const uint32_t h0 = ((C & 0x07070707u) + K) | ((C << 4) & 0x80808080u);
  const uint32_t h1 = (((C >> 4) & 0x07070707u) + K) | (C & 0x80808080u);
  a[0] = __byte_perm(L0, h0, 0x5140);
  a[1] = __byte_perm(L0, h0, 0x7362);
  a[2] = __byte_perm(L1, h1, 0x5140);
  a[3] = __byte_perm(L1, h1, 0x7362);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
struct EscCta {
  const uint32_t* elist;
  const unsigned char* etab;
  unsigned short* vbuf;
  unsigned* flags;
  int epass;
};
constexpr int EC_CAP = 1024;
__host__ __device__ constexpr int ec_sbh(int bm) { return bm < 8 ? 8 : bm; }
__host__ __device__ constexpr int ec_etb(int nl) { return nl * 320 + 32; }
template <int BM, int EC>
__device__ __forceinline__ void esc_cta(unsigned char* smem, const __nv_bfloat16* __restrict__ xg, int M, int K,
                                        int ngroups, const EscCta& ec) {
  constexpr int SBH = ec_sbh(BM);
  const int e = blockIdx.x, tid = threadIdx.x, nb = K / (EC * 256);
  uint64_t* bar = reinterpret_cast<uint64_t*>(smem);
  const uint32_t* ent = reinterpret_cast<const uint32_t*>(smem + 16);
  const uint32_t xsm = su32(smem + 16 + (EC_CAP + 4) * 4);
  const uint32_t* hdr = ec.elist + e * (nb + 1);
  const uint32_t* eg = ec.elist + ((EC * (nb + 1) + 3) & ~3);
  if (tid == 0) {
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (tid == 0) GV_TR(10);
  uint32_t ph = 0;
  for (int b0 = 0; b0 < nb; b0 += ec.epass) {
    const int b1 = min(b0 + ec.epass, nb), pc = (b1 - b0) * 256, rs = pc * 2 + 16;
    const int i0 = (int)__ldg(hdr + b0), i1 = (int)__ldg(hdr + b1);
    for (int j0 = i0; j0 < i1; j0 += EC_CAP) {
      const int j1 = min(j0 + EC_CAP, i1), a0 = j0 & ~3, nby = ((j1 - a0 + 3) & ~3) * 4;
      if (tid == 0) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_expect_tx(bar, nby + (j0 == i0 ? M * pc * 2 : 0));
        bulk_load(su32(ent), eg + a0, nby, bar);
        if (j0 == i0)
          for (int tk = 0; tk < M; ++tk)
            bulk_load(xsm + tk * rs + (tk >> 3) * 16, xg + (size_t)tk * K + (size_t)e * nb * 256 + b0 * 256, pc * 2,
                      bar);
      }
      mbar_wait(bar, ph);
      ph ^= 1;
      if (tid == 0 && j0 == i0 && b0 == 0) GV_TR(2);
      constexpr int NOCT = BM >= 8 ? BM / 8 : 1, LG = NOCT == 4 ? 2 : NOCT == 2 ? 1 : 0;
#pragma unroll 2
      for (int q = tid; q < (j1 - j0) * NOCT; q += NTHR) {
        const int o = q & (NOCT - 1);
        const uint32_t en = ent[j0 - a0 + (q >> LG)];
        const uint32_t xa = xsm + o * (8 * rs + 16) + ((en & 0xFFFFu) - b0 * 256) * 2;
        if constexpr (BM == 1) {
          ec.vbuf[(size_t)(en >> 16) * SBH] = lds_u16(xa);
        } else {
          uint32_t h[8];
#ifdef GV_EC_NOLDS
#pragma unroll
          for (int i = 0; i < 8; ++i) h[i] = xa + i;
#else
#pragma unroll
          for (int i = 0; i < 8; ++i) h[i] = lds_u16(xa + i * rs);
#endif
#ifdef GV_EC_NOST
          if (h[0] == 0x12345u && h[7] == 0x54321u)
#endif
          *reinterpret_cast<uint4*>(ec.vbuf + (size_t)(en >> 16) * SBH + o * 8) =
              make_uint4(h[0] | h[1] << 16, h[2] | h[3] << 16, h[4] | h[5] << 16, h[6] | h[7] << 16);
        }
      }
      __syncthreads();
      if (tid == 0 && b0 == 0) GV_TR(3);
    }
  }
  if (tid == 0) GV_TR(4);
  __threadfence();
  __syncthreads();
  if (tid == 0) GV_TR(6);
  for (int g = tid; g < ngroups; g += NTHR) atomicAdd(ec.flags + g, 1u);
  if (tid == 0) GV_TR(5);
}
template <int BM, int NL>
__device__ __forceinline__ float4 ec_quad(const unsigned char* etab, const void* xe, int q, int tk) {
  const float* ed = reinterpret_cast<const float*>(etab);
  const unsigned char* er = etab + NL * 256;
  const unsigned short* xv = static_cast<const unsigned short*>(xe);
  float z;
  asm volatile("mov.b32 %0, 0;" : "=f"(z));
  float4 c = make_float4(z, z, z, z);
  const int s1 = etab[NL * 320 + q + 1];
#pragma unroll 2
  for (int s = etab[NL * 320 + q]; s < s1; ++s) {
    const float p = __uint_as_float((uint32_t)xv[s * ec_sbh(BM) + tk] << 16), e = ed[s];
    const int k = er[s] & 3;
    c.x = k == 0 ? c.x + p * e : c.x;
    c.y = k == 1 ? c.y + p * e : c.y;
    c.z = k == 2 ? c.z + p * e : c.z;
    c.w = k == 3 ? c.w + p * e : c.w;
  }
  return c;
}
template <int BM, int TGT, int MODE, int EC = 0>
__global__ void __launch_bounds__(NTHR, MODE == 3 && BM == 32 ? 1 : 2) gv_kernel(const __grid_constant__ CUtensorMap tmx,
                                                     const unsigned char* __restrict__ W, void* __restrict__ out, int M,
                                                     int N, int K, int stages, int cl,
                                                     const __nv_bfloat16* __restrict__ xg,
                                                     const uint32_t* __restrict__ ktab, const uint2* __restrict__ esc,
                                                     int sideb, const EscCta ec) {
#if GV_DEVICE_OK
#ifdef GV_TRACE
  if (threadIdx.x == 0) {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    gv_trace_buf[blockIdx.x * 16] = sm;
    GV_TR(1);
  }
#endif
  constexpr int TGK = TG / TGT;
  constexpr int REC = MODE == 2 ? 4096 : MODE == 0 ? 2048 : 1536;
  constexpr bool W12 = MODE == 1 || MODE == 4;
  constexpr int XR = MODE == 4 ? 1 : 0;
  constexpr int NL = TGT + XR;
  static_assert(MODE != 4 || TGT == 1, "MODE 4: one 16-row tile + the pair per group");
  constexpr int W_UNIT = (TG + XR) * REC;
  constexpr int X_UNIT = TGK * BM * 128;
  constexpr int NJ = BM == 1 ? 1 : BM / 8;
  constexpr int GROWS = TGT * 16;
  constexpr int NV = BM * GROWS / 4;
#if defined(L2PF_BULK) || defined(L2PF_LSU)
  {
    const int kcb = K / (64 * TGK), ng = gridDim.x / cl;
    const unsigned char* p = W + ((size_t)(blockIdx.x % cl) * (kcb / cl) * ng + blockIdx.x / cl) * W_UNIT;
    const int n = min(stages * GV_PF_MUL, kcb / cl);
#ifdef L2PF_BULK
    if (threadIdx.x == 0)
      for (int i = 0; i < n; ++i) prefetch_l2(p + (size_t)i * ng * W_UNIT, W_UNIT);
#else
    for (int l = threadIdx.x; l < n * (W_UNIT / 128); l += NTHR)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p + (size_t)(l / (W_UNIT / 128)) * ng * W_UNIT +
                                                     (l % (W_UNIT / 128)) * 128));
#endif
  }
#endif
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  if constexpr (EC > 0) {
    static_assert(MODE == 1 || MODE == 4, "escape CTAs: 12-bit modes");
    if (blockIdx.x < EC) {
      esc_cta<BM, EC>(smem, xg, M, K, gridDim.x - EC, ec);
      return;
    }
  }
  const uint32_t xs = su32(smem);
  const uint32_t wsm = xs + stages * ((X_UNIT + 1023) & ~1023);
  float* red = reinterpret_cast<float*>(smem);
  float4* slots = reinterpret_cast<float4*>(smem + stages * (((X_UNIT + 1023) & ~1023) + W_UNIT));
  float* corr = reinterpret_cast<float*>(slots + (cl - 1) * NV);
  unsigned char* lst = reinterpret_cast<unsigned char*>(corr + (W12 ? NL * BM * 16 : 0));
  uint32_t* xe = reinterpret_cast<uint32_t*>(lst + (W12 ? NL * 512 : 0));
  constexpr int XE_W = EC ? NL * 64 * ec_sbh(BM) / 2 : 64 * BM;
  uint32_t* einfo = xe + (W12 ? XE_W : 0);
  float* ed = reinterpret_cast<float*>(einfo + (W12 ? 64 : 0));
  unsigned char* side = reinterpret_cast<unsigned char*>(ed + (W12 ? 64 : 0));
  uint64_t* full = reinterpret_cast<uint64_t*>(side + (MODE == 3 ? sideb : 0));
  uint64_t* empty = full + stages;
  uint64_t* lbar = empty + stages;
  uint64_t* cbar = lbar + 1;
  const uint32_t xstride = (X_UNIT + 1023) & ~1023;
#if defined(GV_PERM) && GV_PERM == 1
  const int pw = threadIdx.x >> 5, warp = pw < 3 ? pw : pw == 3 ? TG : pw < 7 ? pw - 1 : pw == 7 ? TG + 1 : pw - 2;
  const int lane = threadIdx.x & 31, tid = warp * 32 + lane;
#elif defined(GV_PERM) && GV_PERM == 2
  const int pw = threadIdx.x >> 5, warp = pw < 4 ? pw : pw == 4 ? TG + 1 : pw < 8 ? pw - 1 : pw == 8 ? TG : 7;
  const int lane = threadIdx.x & 31, tid = warp * 32 + lane;
#else
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#endif
  const int kcb_n = K / (64 * TGK);
  const unsigned bid = blockIdx.x - EC, ngrid = gridDim.x - EC;
  const int gi = bid / cl, rank = bid % cl;
  const int u0 = gi * kcb_n + rank * (kcb_n / cl), u1 = u0 + kcb_n / cl;
  const size_t wstep = (size_t)(ngrid / cl) * W_UNIT;
  const unsigned char* wsrc = W + ((size_t)(u0 - gi * kcb_n) * (ngrid / cl) + gi) * W_UNIT;
#ifdef GV_NO_X
  constexpr uint32_t STAGE_TX = W_UNIT;
#else
  constexpr uint32_t STAGE_TX = W_UNIT + X_UNIT;
#endif
#if defined(GV_EARLY) || defined(GV_EARLY_X)
  const int npre = min(stages, u1 - u0);
  if (warp == TG && lane == 0) {
    GV_TR(8);
    for (int s = 0; s < stages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], TG);
    }
    mbar_init(lbar, 1);
    mbar_init(cbar, cl > 1 ? (cl - 1) * 32 * TG : 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#ifdef GV_EARLY_X
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
#ifndef GV_NO_GDC
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#endif
    for (int i = 0; i < npre; ++i) {
      mbar_expect_tx(&full[i], STAGE_TX);
      bulk_load(wsm + i * W_UNIT, wsrc + i * wstep, W_UNIT, &full[i]);
#if defined(GV_EARLY_X) && !defined(GV_NO_X)
      tma_load_3d(xs + i * xstride, &tmx, 0, 0, (u0 - gi * kcb_n + i) * TGK, &full[i]);
#endif
    }
    GV_TR(2);
    if constexpr (W12) {
      if (rank == 0) {
        if constexpr (EC > 0) {
          mbar_expect_tx(lbar, ec_etb(NL));
          bulk_load(su32(lst), ec.etab + (size_t)gi * ec_etb(NL), ec_etb(NL), lbar);
        } else {
          mbar_expect_tx(lbar, NL * 512);
          bulk_load(su32(lst), esc + (size_t)gi * NL * 64, NL * 512, lbar);
        }
      }
    }
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
    GV_TR(9);
  }
#else
  constexpr int npre = 0;
  if (tid == 0) {
    for (int s = 0; s < stages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], TG);
    }
    mbar_init(lbar, 1);
    mbar_init(cbar, cl > 1 ? (cl - 1) * 32 * TG : 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#endif
  __syncthreads();
  if (cl > 1) cluster_arrive();
  if (warp == TG) {
    if (lane == 0) {
#if !defined(GV_EARLY) && !defined(GV_EARLY_X)
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
#endif
#ifndef GV_K3_NOSIDE
      if constexpr (MODE == 3) {
#else
      if constexpr (false) {
#endif
        mbar_expect_tx(lbar, sideb);
        bulk_load(su32(side), reinterpret_cast<const unsigned char*>(esc) + (size_t)gi * sideb, sideb, lbar);
      }
#ifndef GV_NO_GDC
      asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
      GV_TR(10);
#if !defined(GV_EARLY) && !defined(GV_EARLY_X)
      if constexpr (W12) {
        if (rank == 0) {
          if constexpr (EC > 0) {
            mbar_expect_tx(lbar, ec_etb(NL));
            bulk_load(su32(lst), ec.etab + (size_t)gi * ec_etb(NL), ec_etb(NL), lbar);
          } else {
            mbar_expect_tx(lbar, NL * 512);
            bulk_load(su32(lst), esc + (size_t)gi * NL * 64, NL * 512, lbar);
          }
        }
      }
#endif
      int s = 0, kc0 = (u0 - gi * kcb_n) * TGK;
      uint32_t ph = 0;
      const unsigned char* ws = wsrc;
      for (int u = u0; u < u1; ++u, kc0 += TGK, ws += wstep) {
        if (u - u0 >= npre) {
          mbar_wait(&empty[s], ph ^ 1);
          mbar_expect_tx(&full[s], STAGE_TX);
          bulk_load(wsm + s * W_UNIT, ws, W_UNIT, &full[s]);
        }
#ifndef GV_NO_X
#ifdef GV_EARLY_X
        if (u - u0 >= npre)
#endif
          tma_load_3d(xs + s * xstride, &tmx, 0, 0, kc0, &full[s]);
#endif
        if (u == u0) GV_TR(11);
        if (++s == stages) {
          s = 0;
          ph ^= 1;
        }
      }
      GV_TR(7);
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (cl > 1) cluster_wait();
    return;
  }
  if (warp == TG + 1) {
    if constexpr (W12 && EC > 0) {
      constexpr int SBH = ec_sbh(BM);
#ifndef GV_NO_GDC
      asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
      mbar_wait(lbar, 0);
      const int ne = lst[NL * 320 + NL * 4];
      if (lane == 0) {
        GV_TR(8);
        uint32_t v;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ec.flags + gi) : "memory");
          if (v < (uint32_t)EC) __nanosleep(128);
        } while (v < (uint32_t)EC);
        GV_TR(14);
      }
      __syncwarp();
      const unsigned short* src = ec.vbuf + (size_t)gi * NL * 64 * SBH;
      for (int c = lane; c < ne * (SBH / 8); c += 32)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(xe) + c * 16), "l"(src + c * 8) : "memory");
      asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
      __syncwarp();
      if (lane == 0) {
        ec.flags[gi] = 0u;
        GV_TR(2);
      }
      __syncwarp();
      if (lane == 0) GV_TR(6);
      asm volatile("bar.arrive 2, %0;" ::"n"(32 * TG + 32) : "memory");
      return;
    }
    if constexpr (W12) {
      if (rank == 0) {
        for (int i = lane; i < NL * BM * 16; i += 32) corr[i] = 0.f;
        __syncwarp();
#ifndef GV_NO_GDC
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
        mbar_wait(lbar, 0);
        const uint2* lst_s = reinterpret_cast<const uint2*>(lst);
        int cum[NL + 1];
        cum[0] = 0;
#pragma unroll
        for (int tt = 0; tt < NL; ++tt) cum[tt + 1] = cum[tt] + (int)lst_s[tt * 64].x;
        const uint32_t xe0 = su32(xe);
#ifdef GV_NO_ESC
        cum[NL] = 0;
#endif
#pragma unroll 1
        for (int p0 = 0; p0 < cum[NL]; p0 += 64) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int idx = p0 + h * 32 + lane;
            if (idx < cum[NL]) {
              int tt = 0;
#pragma unroll
              for (int q = 1; q < NL; ++q) tt += idx >= cum[q];
              const uint2 e = lst_s[tt * 64 + 1 + idx - cum[tt]];
              const int k = e.x & 0xFFFF;
              einfo[h * 32 + lane] = (uint32_t)(tt * 16 + (e.x >> 16)) | (uint32_t)(k & 1) << 16;
              ed[h * 32 + lane] =
                  __uint_as_float(e.y << 16) - __uint_as_float((__ldg(ktab + gi * NL + tt) & 0xFFu) << 24);
              for (int tk = 0; tk < M; ++tk)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(xe0 + ((h * 32 + lane) * BM + tk) * 4),
                             "l"(xg + (size_t)tk * K + (k & ~1))
                             : "memory");
            }
          }
          asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
          __syncwarp();
          const int ne = min(64, cum[NL] - p0);
          if (lane < M) {
#pragma unroll 4
            for (int i = 0; i < ne; ++i) {
              const uint32_t inf = einfo[i];
              const uint32_t xw = xe[i * BM + lane];
              const float xv = __uint_as_float((inf >> 16) ? (xw & 0xFFFF0000u) : (xw << 16));
              const int tr = inf & 0xFFFF, tt = tr >> 4, row = tr & 15;
              corr[(tt * BM + lane) * 16 + row] += xv * ed[i];
            }
          }
          __syncwarp();
        }
        __syncwarp();
        if (lane == 0) GV_TR(6);
        asm volatile("bar.arrive 2, %0;" ::"n"(32 * TG + 32) : "memory");
      }
    }
    if (cl > 1) cluster_wait();
    return;
  }
  const int g = lane >> 2, t = lane & 3;
  const int kk = warp % TGK;
  constexpr int NA = GV_NA > 0 ? GV_NA : (NJ >= 4 ? 1 : NJ == 2 ? 2 : 4);
  float acc[NA][NJ][4];
  constexpr int NP = XR ? (NJ + 1) / 2 : 0;
  float acc2[NA][NP > 0 ? NP : 1][4];
  uint32_t xo0[NJ], xo1[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int r = BM == 1 ? 0 : j * 8 + g;
    const int L = kk * BM + r;
    xo0[j] = L * 128 + (((2 * t) ^ (L & 7)) << 4);
    xo1[j] = L * 128 + (((2 * t + 1) ^ (L & 7)) << 4);
  }
  const uint32_t wo = warp * REC + lane * 16;
  const uint32_t wpo = TG * REC + kk * 192 + (lane & 7) * 16, wpc = TG * REC + kk * 192 + 128 + (lane & 7) * 8;
  const uint32_t zmask = (uint32_t)M >> 31;
  uint32_t kw = 0, kx = 0;
  int s = 0;
  uint32_t ph = 0;
  if constexpr (MODE != 0 && MODE != 2) kw = __ldg(ktab + gi * NL + warp / TGK);
  if constexpr (XR) kx = __ldg(ktab + gi * NL + TGT);
  const uint32_t* sw = reinterpret_cast<const uint32_t*>(side);
  const int xw0 = ((kcb_n * 4 + 15) & ~15) / 4 + lane;
  uint32_t cum = 0, mk = 0;
#ifndef GV_K3_NOSIDE
  if constexpr (MODE == 3) {
    mbar_wait(lbar, 0);
#ifndef GV_K3_NOMASK
    mk = sw[0];
#endif
  }
#endif
#pragma unroll
  for (int i = 0; i < NA * NJ; ++i) acc[i / NJ][i % NJ][0] = acc[i / NJ][i % NJ][1] = acc[i / NJ][i % NJ][2] =
      acc[i / NJ][i % NJ][3] = 0.f;
#pragma unroll
  for (int i = 0; i < NA * NP; ++i) acc2[i / NP][i % NP][0] = acc2[i / NP][i % NP][1] = acc2[i / NP][i % NP][2] =
      acc2[i / NP][i % NP][3] = 0.f;
#pragma unroll 1
  for (int u = u0; u < u1; ++u) {
    uint32_t my = 0, ex[4] = {0u, 0u, 0u, 0u};
    if constexpr (MODE == 3) {
      my = (mk >> (warp * 4)) & 15u;
      if (my) {
        uint32_t e = cum + __popc(mk & ((1u << (warp * 4)) - 1u));
#pragma unroll
        for (int kt = 0; kt < 4; ++kt)
          if ((my >> kt) & 1u) ex[kt] = sw[xw0 + 32 * e++];
      }
      cum += __popc(mk);
#ifndef GV_K3_NOMASK
      mk = u + 1 < u1 ? sw[u + 1 - u0] : 0u;
#endif
    }
    mbar_wait(&full[s], ph);
#ifdef GV_TRACE
    if (tid == 0 && u == u0) GV_TR(3);
    if (tid == 0 && u == u1 - 1) GV_TR(4);
#endif
#ifdef GV_NO_MMA
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
    if (++s == stages) {
      s = 0;
      ph ^= 1;
    }
    continue;
#endif
    const uint32_t xb = xs + s * xstride, wb = wsm + s * W_UNIT + wo;
    uint32_t b[NJ][8];
    uint32_t dep = 0;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#ifdef GV_NO_XLDS
#pragma unroll
      for (int i = 0; i < 8; ++i) b[j][i] = (uint32_t)(lane + u) * 0x00010001u + i;
#else
      lds128(*reinterpret_cast<uint32_t(*)[4]>(&b[j][0]), xb + xo0[j]);
      lds128(*reinterpret_cast<uint32_t(*)[4]>(&b[j][4]), xb + xo1[j]);
      dep ^= b[j][0] ^ b[j][4];
#endif
    }
    if constexpr (W12) {
      uint32_t l01[4], l23[4], cw[4];
      lds128(l01, wb);
      lds128(l23, wb + 512);
      lds128(cw, wb + 1024);
      dep ^= l01[0] ^ l23[0] ^ cw[0];
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        uint32_t a[4];
#ifdef GV_NO_DECODE
        a[0] = l01[kt]; a[1] = l23[kt]; a[2] = cw[kt]; a[3] = kw;
#else
        decode_w12(a, kt < 2 ? l01[2 * kt] : l23[2 * kt - 4], kt < 2 ? l01[2 * kt + 1] : l23[2 * kt - 3], cw[kt], kw);
#endif
#pragma unroll
        for (int j = 0; j < NJ; ++j) mma16816(acc[kt % NA][j], a, b[j][2 * kt], b[j][2 * kt + 1]);
      }
    }
    if constexpr (XR) {
      const uint32_t pw = wsm + s * W_UNIT;
      uint32_t pl[4], pc[2], pb[8];
      lds128(pl, pw + wpo);
      lds64(pc, pw + wpc);
      dep ^= pl[0] ^ pc[0];
      decode_w12(*reinterpret_cast<uint32_t(*)[4]>(&pb[0]), pl[0], pl[1], pc[0], kx);
      decode_w12(*reinterpret_cast<uint32_t(*)[4]>(&pb[4]), pl[2], pl[3], pc[1], kx);
#pragma unroll
      for (int kt = 0; kt < 4; ++kt)
#pragma unroll
        for (int jp = 0; jp < NP; ++jp) {
          const int j0 = NJ == 1 ? 0 : 2 * jp, j1 = NJ == 1 ? 0 : 2 * jp + 1;
          const uint32_t xa[4] = {b[j0][2 * kt], b[j1][2 * kt], b[j0][2 * kt + 1], b[j1][2 * kt + 1]};
          mma16816(acc2[kt % NA][jp], xa, pb[2 * kt], pb[2 * kt + 1]);
        }
    }
    if constexpr (MODE == 3) {
      uint32_t l01[4], l23[4], cw[4];
      lds128(l01, wb);
      lds128(l23, wb + 512);
      lds128(cw, wb + 1024);
      dep ^= l01[0] ^ l23[0] ^ cw[0];
      if (my == 0) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          uint32_t a[4];
          decode_w12(a, kt < 2 ? l01[2 * kt] : l23[2 * kt - 4], kt < 2 ? l01[2 * kt + 1] : l23[2 * kt - 3], cw[kt], kw);
#pragma unroll
          for (int j = 0; j < NJ; ++j) mma16816(acc[kt % NA][j], a, b[j][2 * kt], b[j][2 * kt + 1]);
        }
      } else {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const uint32_t L0 = kt < 2 ? l01[2 * kt] : l23[2 * kt - 4], L1 = kt < 2 ? l01[2 * kt + 1] : l23[2 * kt - 3];
          uint32_t a[4];
          decode_w12(a, L0, L1, cw[kt], kw);
          if ((my >> kt) & 1u) {
            a[0] = L0;
            a[1] = L1;
            a[2] = cw[kt];
            a[3] = ex[kt];
          }
#pragma unroll
          for (int j = 0; j < NJ; ++j) mma16816(acc[kt % NA][j], a, b[j][2 * kt], b[j][2 * kt + 1]);
        }
      }
    }
#pragma unroll
    for (int kt = 0; kt < (MODE == 0 || MODE == 2 ? 4 : 0); ++kt) {
      uint32_t a[4];
      lds128(a, wb + kt * 512);
      dep ^= a[0];
#pragma unroll
      for (int j = 0; j < NJ; ++j) mma16816(acc[kt % NA][j], a, b[j][2 * kt], b[j][2 * kt + 1]);
      if constexpr (MODE == 2) {
        uint32_t al[4];
        lds128(al, wb + 2048 + kt * 512);
        dep ^= al[0];
#pragma unroll
        for (int j = 0; j < NJ; ++j) mma16816(acc[(kt + NA / 2) % NA][j], al, b[j][2 * kt], b[j][2 * kt + 1]);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive_dep(&empty[s], dep & zmask);
    if (++s == stages) {
      s = 0;
      ph ^= 1;
    }
  }
#ifdef GV_NO_FLUSH
  if (acc[0][0][0] == 12345.f) static_cast<float*>(out)[tid] = acc[0][0][1];
  return;
#endif
#pragma unroll
  for (int i = 1; i < NA; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[0][j][c] += acc[i][j][c];
#pragma unroll
  for (int i = 1; i < NA; ++i)
#pragma unroll
    for (int j = 0; j < NP; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc2[0][j][c] += acc2[i][j][c];
  bar_consumers();
  float* rw = red + warp * BM * 16;
  if constexpr (BM == 1) {
    if (t == 0) {
      rw[g] = acc[0][0][0];
      rw[g + 8] = acc[0][0][2];
    }
  } else {
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int tk = j * 8 + 2 * t;
      rw[tk * 16 + g] = acc[0][j][0];
      rw[(tk + 1) * 16 + g] = acc[0][j][1];
      rw[tk * 16 + g + 8] = acc[0][j][2];
      rw[(tk + 1) * 16 + g + 8] = acc[0][j][3];
    }
  }
  if constexpr (XR) {
    float* rp = red + TG * BM * 16 + warp * BM * 2;
    if (t == 0 && (BM > 1 || g == 0)) {
#pragma unroll
      for (int jp = 0; jp < NP; ++jp) {
        const int tk = BM == 1 ? 0 : jp * 16 + g;
        rp[tk * 2] = acc2[0][jp][0];
        rp[tk * 2 + 1] = acc2[0][jp][1];
        if constexpr (BM >= 16) {
          rp[(tk + 8) * 2] = acc2[0][jp][2];
          rp[(tk + 8) * 2 + 1] = acc2[0][jp][3];
        }
      }
    }
  }
  bar_consumers();
  if (cl > 1) cluster_wait();
  if (tid == 0) GV_TR(13);
  if (rank != 0) {
    const uint32_t dst = mapa(su32(slots + (rank - 1) * NV), 0);
    for (int v = tid; v < NV; v += 32 * TG) {
      const int tk = v / (GROWS / 4), q = v % (GROWS / 4), tt = q >> 2, r4 = (q & 3) * 4;
      if (tk >= M) continue;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k2 = 0; k2 < TGK; ++k2) {
        const float4 p = *reinterpret_cast<const float4*>(red + ((tt * TGK + k2) * BM + tk) * 16 + r4);
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
      st_cluster_v4(dst + v * 16, sum);
    }
    if (tid == 0) GV_TR(14);
    mbar_arrive_cluster(mapa(su32(cbar), 0));
    if (tid == 0) GV_TR(5);
    return;
  }
  if constexpr (W12) asm volatile("bar.sync 2, %0;" ::"n"(32 * TG + 32) : "memory");
  if (cl > 1) mbar_wait_cluster(cbar, 0);
  if (tid == 0) GV_TR(15);
  const int f_base = gi * GROWS;
  for (int v = tid; v < NV + XR * BM; v += 32 * TG) {
    if (XR && v >= NV) {
      const int tk = v - NV;
      if (tk >= M) continue;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int w = 0; w < TG; ++w) {
        const float2 p = *reinterpret_cast<const float2*>(red + TG * BM * 16 + (w * BM + tk) * 2);
        s0 += p.x;
        s1 += p.y;
      }
      if constexpr (EC > 0) {
        const float4 c = ec_quad<BM, NL>(lst, xe, TGT * 4, tk);
        s0 += c.x;
        s1 += c.y;
      } else {
        s0 += corr[(TGT * BM + tk) * 16];
        s1 += corr[(TGT * BM + tk) * 16 + 1];
      }
      *reinterpret_cast<uint32_t*>(static_cast<__nv_bfloat16*>(out) + (size_t)tk * N + ngrid * GROWS + 2 * gi) =
          pack_bf16x2(s0, s1);
      continue;
    }
    const int tk = v / (GROWS / 4), q = v % (GROWS / 4), tt = q >> 2, r4 = (q & 3) * 4;
    if (tk >= M) continue;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k2 = 0; k2 < TGK; ++k2) {
      const float4 p = *reinterpret_cast<const float4*>(red + ((tt * TGK + k2) * BM + tk) * 16 + r4);
      sum.x += p.x;
      sum.y += p.y;
      sum.z += p.z;
      sum.w += p.w;
    }
    for (int r = 1; r < cl; ++r) {
      const float4 p = slots[(r - 1) * NV + v];
      sum.x += p.x;
      sum.y += p.y;
      sum.z += p.z;
      sum.w += p.w;
    }
    if constexpr (W12) {
      const float4 c4 = EC > 0 ? ec_quad<BM, NL>(lst, xe, tt * 4 + (r4 >> 2), tk)
                               : *reinterpret_cast<const float4*>(corr + (tt * BM + tk) * 16 + r4);
      sum.x += c4.x;
      sum.y += c4.y;
      sum.z += c4.z;
      sum.w += c4.w;
    }
    const size_t o = (size_t)tk * N + f_base + tt * 16 + r4;
    if constexpr (MODE == 2) {
      *reinterpret_cast<float4*>(static_cast<float*>(out) + o) = sum;
    } else {
      *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + o) =
          make_uint2(pack_bf16x2(sum.x, sum.y), pack_bf16x2(sum.z, sum.w));
    }
  }
#ifdef GV_TRACE
  bar_consumers();
  if (tid == 0) GV_TR(5);
#endif
#else
  __trap();
#endif
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int bm, int tgk) {
  CUtensorMap m;
  const cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)bm, (cuuint32_t)tgk};
  const cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
template <int BM, int TGT, int MODE, int EC = 0>
void launch(const void* x, const void* W, void* out, int M, int N, int K, int stages, int cl, const uint32_t* ktab,
            const uint2* esc, int sideb = 0, EscCta ec = {}) {
  constexpr int TGK = TG / TGT;
  constexpr int REC = MODE == 2 ? 4096 : MODE == 0 ? 2048 : 1536;
  constexpr int XR = MODE == 4 ? 1 : 0, NL = TGT + XR;
  constexpr int X_UNIT = TGK * BM * 128;
  constexpr int NV = BM * TGT * 16 / 4;
  static_assert(TG * BM * (16 + 2 * XR) * 4 <= ((X_UNIT + 1023) & ~1023) + TG * REC, "partials alias stage 0");
  const size_t smem = (size_t)stages * (((X_UNIT + 1023) & ~1023) + (TG + XR) * REC) +
                      (size_t)(cl - 1) * NV * 16 +
                      (MODE == 1 || MODE == 4 ? NL * BM * 16 * 4 + NL * 512 +
                                                    (EC ? NL * 64 * ec_sbh(BM) * 2 : 64 * BM * 4) + 512 : 0) +
                      (MODE == 3 ? sideb : 0) + 2 * stages * 8 + 16 +
                      1024;
  auto kern = gv_kernel<BM, TGT, MODE, EC>;
#ifdef GV_EC_BIGSMEM
  const size_t smem_l = smem + (EC ? 65536 : 0);
#else
  const size_t smem_l = smem;
#endif
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_l));
  const CUtensorMap tmx = make_xmap(x, M, K, BM, TGK);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((XR ? N / (16 * TGT + 2) : N / (16 * TGT) * cl) + EC);
  if constexpr (EC > 0) {
    const long avail = (long)smem - 1024 - 16 - (EC_CAP + 4) * 4 - 16 * BM - (BM >> 3) * 16;
    ec.epass = (int)std::min<long>(K / (EC * 256), avail / (512L * BM));
    TORCH_CHECK(cl == 1 && K % (EC * 256) == 0 && ec.epass >= 1, "gv escape CTAs: cl 1, K % (EC x 256), smem");
  }
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem_l;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = cl;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = cl > 1 ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W), out, M, N, K, stages, cl,
                                    static_cast<const __nv_bfloat16*>(x), ktab, esc, sideb, ec));
}
}
void gv_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t mode, int64_t tgt, int64_t stages, int64_t cl,
            torch::Tensor ktab, torch::Tensor esc) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  const int bm = M <= 1 ? 1 : M <= 8 ? 8 : M <= 16 ? 16 : 32;
  TORCH_CHECK(M <= 32 && N % (16 * tgt) == 0 && K % (64 * (8 / tgt) * cl) == 0 && (cl == 1 || cl == 2 || cl == 4 ||
              cl == 8), "gv_fwd: shape / cl");
  const bool w12 = mode == 1 || mode == 3 || mode == 4;
  const uint32_t* kt = w12 ? reinterpret_cast<const uint32_t*>(ktab.data_ptr<int>()) : nullptr;
  const uint2* es = w12 ? reinterpret_cast<const uint2*>(esc.data_ptr<int>()) : nullptr;
  TORCH_CHECK(mode != 4 || (tgt == 1 && cl == 1 && M <= 16 && N % 18 == 0 && ktab.numel() == N / 18 * 2 &&
              esc.numel() == (int64_t)N / 18 * 256 && W.numel() == (int64_t)K / 512 * (N / 18) * 9 * 1536),
              "gv_fwd: mode 4 shapes");
  TORCH_CHECK(mode != 3 || (cl == 1 && esc.dim() == 2 && esc.size(0) == N / (16 * tgt) && esc.size(1) % 4 == 0 &&
              esc.size(1) >= K / 512 * tgt), "gv_fwd: mode 3 side blocks / cl");
  const int sideb = mode == 3 ? (int)esc.size(1) * 4 : 0;
#define GV_CASE(BM_, TGT_, MODE_)                                                                                  \
  if (bm == BM_ && tgt == TGT_ && mode == MODE_) {                                                                 \
    gv::launch<BM_, TGT_, MODE_>(x.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K, (int)stages, (int)cl, kt, es, \
                                 sideb);                                                                           \
    return;                                                                                                        \
  }
#define GV_BM(TGT_, MODE_) GV_CASE(1, TGT_, MODE_) GV_CASE(8, TGT_, MODE_) GV_CASE(16, TGT_, MODE_) GV_CASE(32, TGT_, MODE_)
  GV_BM(8, 0) GV_BM(4, 0) GV_BM(2, 0) GV_BM(1, 0)
  GV_BM(8, 2) GV_BM(4, 2) GV_BM(2, 2) GV_BM(1, 2)
  GV_BM(8, 1) GV_BM(4, 1) GV_BM(2, 1) GV_BM(1, 1)
#ifdef GV_W12K
  GV_BM(4, 3) GV_BM(2, 3) GV_BM(1, 3)
#endif
  GV_CASE(1, 1, 4) GV_CASE(8, 1, 4) GV_CASE(16, 1, 4)
#undef GV_BM
#undef GV_CASE
  TORCH_CHECK(false, "gv_fwd: unsupported mode / tgt");
}
#ifdef GV_EC
void gve_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t mode, int64_t tgt, int64_t stages,
             torch::Tensor ktab, torch::Tensor esc, torch::Tensor elist, torch::Tensor etab, torch::Tensor vbuf,
             torch::Tensor flags) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  const int bm = M <= 1 ? 1 : M <= 8 ? 8 : M <= 16 ? 16 : 32;
  const int groups = mode == 4 ? N / 18 : N / (16 * (int)tgt);
  TORCH_CHECK((mode == 1 || mode == 4) && M <= 32 && K % 1024 == 0 && N % (16 * tgt) == 0, "gve_fwd: mode / shape");
  TORCH_CHECK(mode != 4 || (tgt == 1 && M <= 16 && N % 18 == 0 && ktab.numel() == N / 18 * 2 &&
              esc.numel() == (int64_t)N / 18 * 256 && W.numel() == (int64_t)K / 512 * (N / 18) * 9 * 1536),
              "gve_fwd: mode 4 shapes");
  const int nl = mode == 4 ? 2 : (int)tgt;
  TORCH_CHECK(vbuf.numel() >= esc.numel() / 128 * 64 * gv::ec_sbh(bm) && flags.numel() >= groups &&
              elist.dtype() == torch::kInt32 && vbuf.element_size() == 2 && flags.dtype() == torch::kInt32 &&
              etab.dtype() == torch::kUInt8 && etab.numel() == (int64_t)groups * gv::ec_etb(nl),
              "gve_fwd: elist / etab / vbuf / flags");
  const gv::EscCta ec = {reinterpret_cast<const uint32_t*>(elist.data_ptr<int>()), etab.data_ptr<uint8_t>(),
                         reinterpret_cast<unsigned short*>(vbuf.data_ptr()),
                         reinterpret_cast<unsigned*>(flags.data_ptr<int>()), 0};
  const uint32_t* kt = reinterpret_cast<const uint32_t*>(ktab.data_ptr<int>());
  const uint2* es = reinterpret_cast<const uint2*>(esc.data_ptr<int>());
#define GVE_CASE(BM_, TGT_, MODE_)                                                                                 \
  if (bm == BM_ && tgt == TGT_ && mode == MODE_) {                                                                \
    gv::launch<BM_, TGT_, MODE_, 4>(x.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K, (int)stages, 1, kt, es, 0, \
                                    ec);                                                                          \
    return;                                                                                                       \
  }
  GVE_CASE(16, 2, 1) GVE_CASE(32, 2, 1) GVE_CASE(16, 4, 1) GVE_CASE(1, 1, 4) GVE_CASE(8, 1, 4) GVE_CASE(16, 1, 4)
#undef GVE_CASE
  TORCH_CHECK(false, "gve_fwd: unsupported bm / tgt / mode");
}
#endif
#ifdef GV_TRACE
torch::Tensor gv_trace_read(int64_t n) {
  auto t = torch::empty({n, 16}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr(), gv::gv_trace_buf, (size_t)n * 128));
  return t;
}
#endif
#include <cuda.h>
#include <cudaTypedefs.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define WGA_DEVICE_OK 0
#else
#define WGA_DEVICE_OK 1
#endif
namespace wga {
constexpr int BK = 64;
constexpr int NTHR = 384;
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
#if WGA_DEVICE_OK
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nWAIT_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra WAIT_%=;\n\t}" ::"r"(
          su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nWAITC_%=:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t@!p bra "
      "WAITC_%=;\n\t}" ::"r"(su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_cluster_v4(uint32_t a, float x, float y, float z, float w) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t remote_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote_bar) : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   su32(dst)),
               "l"(src), "r"(bytes), "r"(su32(bar))
               : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          su32(dst)),
      "l"(map), "r"(c0), "r"(c1), "r"(su32(bar))
      : "memory");
}
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void wgmma_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n48(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n96(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\nwgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n192(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\nwgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n256(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
               : "l"(da), "l"(db), "r"(1));
}
template <int BN>
__device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db) {
  if constexpr (BN == 32) wgmma_n32(d, da, db);
  else if constexpr (BN == 48) wgmma_n48(d, da, db);
  else if constexpr (BN == 64) wgmma_n64(d, da, db);
  else if constexpr (BN == 96) wgmma_n96(d, da, db);
  else if constexpr (BN == 128) wgmma_n128(d, da, db);
  else if constexpr (BN == 192) wgmma_n192(d, da, db);
  else wgmma_n256(d, da, db);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
#endif
template <int NQ, int SPLIT>
__host__ __device__ constexpr int q_owner(int q) {
  int p = 0;
  while (p + 1 < SPLIT && (p + 1) * NQ / SPLIT <= q) ++p;
  return p;
}
template <int BN, int MS, int KS, int SW, int SX, int SPLIT, int RED>
__global__ void __launch_bounds__(NTHR, 1) wga_kernel(const __grid_constant__ CUtensorMap tmx,
                                                      const unsigned char* __restrict__ wp,
                                                      __nv_bfloat16* __restrict__ out, float4* __restrict__ ws,
                                                      unsigned* __restrict__ cnt, int M, int N, int K) {
#if WGA_DEVICE_OK
  constexpr int BM = 128 * MS;
  constexpr int W_ST = KS * BN * 128;
  constexpr int X_BOX = BM * 128;
  constexpr int X_ST = KS * X_BOX;
  constexpr int NACC = MS * BN / 2;
  static_assert(NACC % 4 == 0, "float4 pushes");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  unsigned char* wbuf = smem;
  unsigned char* xbuf = wbuf + SW * W_ST;
  constexpr bool CL = RED == 0 && SPLIT == 2;
  float4* recv = reinterpret_cast<float4*>(xbuf + SX * X_ST);
  uint64_t* full_w = reinterpret_cast<uint64_t*>(reinterpret_cast<unsigned char*>(recv) + (CL ? NACC * 128 * 4 : 0));
  uint64_t* empty_w = full_w + SW;
  uint64_t* full_x = empty_w + SW;
  uint64_t* empty_x = full_x + SX;
  uint64_t* red_bar = empty_x + SX;
  const int tid = threadIdx.x;
  const int wgi = tid / 128;
  const int rank = (int)(blockIdx.x % SPLIT);
  const int nt = blockIdx.x / SPLIT;
  const int n0 = nt * BN;
  const int m0 = blockIdx.y * BM;
  const int KB = K / BK;
  const int kb0 = rank * KB / SPLIT;
  const int nst = ((rank + 1) * KB / SPLIT - kb0) / KS;
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) {
      mbar_init(&full_w[s], 1);
      mbar_init(&empty_w[s], 2);
    }
    for (int s = 0; s < SX; ++s) {
      mbar_init(&full_x[s], 1);
      mbar_init(&empty_x[s], 2);
    }
    mbar_init(red_bar, 128);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (CL) cluster_arrive();
  if (wgi == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (tid == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const unsigned char* src = wp + ((size_t)nt * KB + kb0) * (BN * 128);
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < nst; ++i) {
        mbar_wait(&empty_w[s], ph ^ 1);
        mbar_expect_tx(&full_w[s], W_ST);
        bulk_load(wbuf + s * W_ST, src + (size_t)i * W_ST, W_ST, &full_w[s]);
        if (++s == SW) {
          s = 0;
          ph ^= 1;
        }
      }
    } else if (tid == 32) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < nst; ++i) {
        mbar_wait(&empty_x[s], ph ^ 1);
        mbar_expect_tx(&full_x[s], X_ST);
#pragma unroll
        for (int kb = 0; kb < KS; ++kb) {
          const int kk = (kb0 + i * KS + kb) * BK;
          if constexpr (BM <= 256) {
            tma_load_2d(xbuf + s * X_ST + kb * X_BOX, &tmx, kk, m0, &full_x[s]);
          }
        }
        if (++s == SX) {
          s = 0;
          ph ^= 1;
        }
      }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if constexpr (CL) cluster_wait();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
  const int c = wgi - 1;
  const int t = tid & 127;
  float acc[MS][BN / 2];
#pragma unroll
  for (int ms = 0; ms < MS; ++ms)
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) acc[ms][i] = 0.f;
  {
    int sw = 0, sx = 0;
    uint32_t pw = 0, px = 0;
    int psw = 0, psx = 0;
    for (int i = 0; i < nst; ++i) {
      mbar_wait(&full_w[sw], pw);
      mbar_wait(&full_x[sx], px);
      const uint32_t a_base = su32(xbuf + sx * X_ST) + c * MS * 64 * 128;
      const uint32_t b_base = su32(wbuf + sw * W_ST);
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < KS; ++kb) {
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
          const uint64_t db = make_desc(b_base + kb * BN * 128 + k16 * 32);
#pragma unroll
          for (int ms = 0; ms < MS; ++ms)
            wgmma_bn<BN>(acc[ms], make_desc(a_base + kb * X_BOX + ms * 64 * 128 + k16 * 32), db);
        }
      }
      wg_commit();
      wg_wait<1>();
      if (i > 0 && t == 0) {
        mbar_arrive(&empty_w[psw]);
        mbar_arrive(&empty_x[psx]);
      }
      psw = sw;
      psx = sx;
      if (++sw == SW) {
        sw = 0;
        pw ^= 1;
      }
      if (++sx == SX) {
        sx = 0;
        px ^= 1;
      }
    }
    wg_wait<0>();
  }
  if constexpr (RED == 1 && SPLIT > 1) {
    constexpr int NQ = MS * BN / 8;
    const int tile = blockIdx.y * (N / BN) + nt;
    const float4* base = ws + (size_t)tile * SPLIT * 2 * NQ * 128;
    float4* mine = ws + (((size_t)tile * SPLIT + rank) * 2 + c) * NQ * 128 + t;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      const int ms = q / (BN / 8), j = q % (BN / 8);
      if (q_owner<NQ, SPLIT>(q) != rank)
        __stcg(mine + q * 128, make_float4(acc[ms][j * 4], acc[ms][j * 4 + 1], acc[ms][j * 4 + 2], acc[ms][j * 4 + 3]));
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (t == 0 && c == 0) {
      __threadfence();
      const unsigned old = atomicAdd(cnt + tile, 1u);
      const unsigned target = (old / SPLIT + 1) * SPLIT;
      unsigned v;
      uint64_t t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + tile) : "memory");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 1000000000ull) __trap();
      } while ((int)(v - target) < 0);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    const int w = t >> 5, l = t & 31;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      if (q_owner<NQ, SPLIT>(q) != rank) continue;
      const int ms = q / (BN / 8), j = q % (BN / 8);
      float4 p[SPLIT];
#pragma unroll
      for (int r = 0; r < SPLIT; ++r)
        p[r] = r == rank ? make_float4(acc[ms][j * 4], acc[ms][j * 4 + 1], acc[ms][j * 4 + 2], acc[ms][j * 4 + 3])
                         : __ldcg(base + ((size_t)r * 2 + c) * NQ * 128 + q * 128 + t);
      float4 sum = p[0];
#pragma unroll
      for (int r = 1; r < SPLIT; ++r) {
        sum.x += p[r].x;
        sum.y += p[r].y;
        sum.z += p[r].z;
        sum.w += p[r].w;
      }
      const int r0 = m0 + (c * MS + ms) * 64 + w * 16 + (l >> 2);
      __nv_bfloat16* o0 = out + (size_t)r0 * N + n0 + j * 8 + 2 * (l & 3);
      if (r0 < M) *reinterpret_cast<uint32_t*>(o0) = pack_bf16x2(sum.x, sum.y);
      if (r0 + 8 < M) *reinterpret_cast<uint32_t*>(o0 + (size_t)8 * N) = pack_bf16x2(sum.z, sum.w);
    }
    return;
  }
  if constexpr (CL) {
    cluster_wait();
    if (c != rank) {
      const uint32_t dst = mapa(su32(recv), (uint32_t)c) + t * 16;
#pragma unroll
      for (int ms = 0; ms < MS; ++ms)
#pragma unroll
        for (int q = 0; q < BN / 8; ++q)
          st_cluster_v4(dst + (ms * (BN / 8) + q) * 128 * 16, acc[ms][q * 4], acc[ms][q * 4 + 1], acc[ms][q * 4 + 2],
                        acc[ms][q * 4 + 3]);
      mbar_arrive_cluster(mapa(su32(red_bar), (uint32_t)c));
      return;
    }
    mbar_wait_cluster(red_bar, 0);
#pragma unroll
    for (int ms = 0; ms < MS; ++ms)
#pragma unroll
      for (int q = 0; q < BN / 8; ++q) {
        const float4 p = recv[(ms * (BN / 8) + q) * 128 + t];
        acc[ms][q * 4] += p.x;
        acc[ms][q * 4 + 1] += p.y;
        acc[ms][q * 4 + 2] += p.z;
        acc[ms][q * 4 + 3] += p.w;
      }
  }
  const int w = t >> 5, l = t & 31;
#pragma unroll
  for (int ms = 0; ms < MS; ++ms) {
    const int r0 = m0 + (c * MS + ms) * 64 + w * 16 + (l >> 2);
    __nv_bfloat16* o0 = out + (size_t)r0 * N + n0 + 2 * (l & 3);
    __nv_bfloat16* o1 = o0 + (size_t)8 * N;
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      if (r0 < M) *reinterpret_cast<uint32_t*>(o0 + j * 8) = pack_bf16x2(acc[ms][j * 4], acc[ms][j * 4 + 1]);
      if (r0 + 8 < M) *reinterpret_cast<uint32_t*>(o1 + j * 8) = pack_bf16x2(acc[ms][j * 4 + 2], acc[ms][j * 4 + 3]);
    }
  }
#else
  __trap();
#endif
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {(cuuint32_t)BK, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
template <int BN, int MS, int KS, int SW, int SX, int SPLIT, int RED>
size_t smem_bytes() {
  constexpr bool CL = RED == 0 && SPLIT == 2;
  return (size_t)SW * KS * BN * 128 + (size_t)SX * KS * 128 * MS * 128 + (CL ? (size_t)MS * BN / 2 * 128 * 4 : 0) +
         (2 * SW + 2 * SX + 1) * 8 + 1024;
}
template <int BN, int MS, int KS, int SW, int SX, int SPLIT, int RED>
void launch(const void* x, const void* W, void* out, float* ws, unsigned* cnt, int M, int N, int K) {
  constexpr int BM = 128 * MS;
  constexpr bool CL = RED == 0 && SPLIT == 2;
  const size_t smem = smem_bytes<BN, MS, KS, SW, SX, SPLIT, RED>();
  auto kern = wga_kernel<BN, MS, KS, SW, SX, SPLIT, RED>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const CUtensorMap tmx = make_xmap(x, M, K, BM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / BN * SPLIT, (M + BM - 1) / BM);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = SPLIT;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = CL ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W),
                                    static_cast<__nv_bfloat16*>(out), reinterpret_cast<float4*>(ws), cnt, M, N, K));
}
}
void wga_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t bn,
             int64_t ms, int64_t ks, int64_t sw, int64_t sx, int64_t split, int64_t red) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  const int64_t tiles = N / bn * ((M + 128 * ms - 1) / (128 * ms));
  TORCH_CHECK(N % bn == 0 && K % (wga::BK * ks) == 0 && (ks == 1 || K % (wga::BK * ks * split) == 0),
              "wga_fwd: N % bn, K slices % 64 ks");
  TORCH_CHECK(red == 0 || (ws.numel() >= tiles * split * 128 * ms * bn && cnt.numel() >= tiles), "wga_fwd: ws / cnt");
  TORCH_CHECK(red == 0 || tiles * split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
              "wga_fwd: red = 1 needs tiles * split <= SMs");
  float* wsp = red ? ws.data_ptr<float>() : nullptr;
  unsigned* cp = red ? reinterpret_cast<unsigned*>(cnt.data_ptr<int>()) : nullptr;
#define WGA_CASE(BN_, MS_, KS_, SW_, SX_, SP_, RED_)                                                             \
  if (bn == BN_ && ms == MS_ && ks == KS_ && sw == SW_ && sx == SX_ && split == SP_ && red == RED_) {            \
    wga::launch<BN_, MS_, KS_, SW_, SX_, SP_, RED_>(x.data_ptr(), W.data_ptr(), out.data_ptr(), wsp, cp, M, N, K); \
    return;                                                                                                      \
  }
  WGA_CASE(128, 1, 1, 4, 4, 4, 1)
  WGA_CASE(96, 1, 1, 6, 4, 5, 1)
#undef WGA_CASE
  TORCH_CHECK(false, "wga_fwd: unsupported bn/ms/ks/sw/sx/split/red");
}
#include <cuda.h>
#include <cudaTypedefs.h>
#include <string.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define RT_DEVICE_OK 0
#else
#define RT_DEVICE_OK 1
#endif
namespace rt {
constexpr int KC = 64;
constexpr int WTILE = 64 * 128;
constexpr int WCHUNK = 2 * WTILE;
constexpr int NROW = 256;
constexpr int NCHUNK = 128;
template <int V>
struct IC {
  static constexpr int value = V;
};
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
#if RT_DEVICE_OK
__device__ __forceinline__ void red_add_v4(float* p, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w)
               : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
#if OKC_NOWCOPY
  okc::complete_tx(su32(bar), bytes);
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(su32(bar))
               : "memory");
#endif
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(map), "r"(c0), "r"(c1), "r"(su32(bar))
      : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_cluster_v4(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t remote_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote_bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t@!p bra "
      "W_%=;\n\t}" ::"r"(su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
}
__device__ __forceinline__ void st_async_v4(uint32_t remote, float4 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(
                   remote),
               "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar)
               : "memory");
}
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void wgmma_n32(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %18, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n\t}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n64(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %34, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n\t}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n128(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %66, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n\t}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n256(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %130, 0;\n\t"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n\t}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(1));
}
template <int N>
__device__ __forceinline__ void wgmma_t(float (&d)[N / 2], uint64_t da, uint64_t db) {
#if OKC_NOMATH
#pragma unroll
  for (int i = 0; i < N / 2; ++i) asm volatile("" : "+f"(d[i]) : "l"(db));
  return;
#endif
  if constexpr (N == 32) wgmma_n32(d, da, db);
  else if constexpr (N == 64) wgmma_n64(d, da, db);
  else if constexpr (N == 128) wgmma_n128(d, da, db);
  else wgmma_n256(d, da, db);
}
#endif
constexpr uint32_t SENT = 0xFFFFFFFFu;
__device__ __forceinline__ void st_cg_v4(float4* p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
__device__ __forceinline__ float4 ld_poll_v4(const float4* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_u32(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
#ifndef RT_FLAG_NS
#define RT_FLAG_NS 64
#endif
__device__ __forceinline__ bool landed(float4 v) {
  return __float_as_uint(v.x) != SENT && __float_as_uint(v.y) != SENT && __float_as_uint(v.z) != SENT &&
         __float_as_uint(v.w) != SENT;
}
__device__ __forceinline__ void store_out(float* __restrict__ out, float4 a, int f, int rb, int tok0, int M) {
  const int t = f & 127, v = f >> 7;
  const int w = t >> 5, l = t & 31;
  const int row = rb * 64 + 16 * w + (l >> 2);
  const int tk = tok0 + 8 * v + 2 * (l & 3);
  if (tk < M) {
    out[(size_t)tk * NROW + row] = a.x;
    out[(size_t)tk * NROW + row + 8] = a.z;
  }
  if (tk + 1 < M) {
    out[(size_t)(tk + 1) * NROW + row] = a.y;
    out[(size_t)(tk + 1) * NROW + row + 8] = a.w;
  }
}
template <int T, int TW, int NC, int S, int RED>
__global__ void __launch_bounds__(128 * (T / TW) + 32 + (RED == 7 ? 32 : 0), 1) rt_main(const __grid_constant__ CUtensorMap tmx,
#ifdef RT_WMAP
                                                                 const __grid_constant__ CUtensorMap tmw,
#endif
                                                                 const unsigned char* __restrict__ Wp,
                                                                 float* __restrict__ ws, float* __restrict__ out,
                                                                 unsigned* __restrict__ flags,
                                                                 const __nv_bfloat16* __restrict__ xg, int M) {
  constexpr int NWC = T / TW;
  constexpr int NCT = 128 * NWC;
  constexpr int XB = T * 128;
  constexpr int SB = WCHUNK + XB;
  constexpr int NVW = TW / 8;
  constexpr int F = T / 8 * 128;
  constexpr int C = (NCHUNK + NC - 1) / NC;
  constexpr bool UNEV = NCHUNK % NC != 0;
  constexpr int FS = F / C;
  static_assert((RED != 1 && RED != 6) || (F % C == 0 && FS <= NCT), "share layout");
  const int tid = threadIdx.x;
  const int rb = blockIdx.x, mb = blockIdx.y, kz = blockIdx.z;
  const int c0 = UNEV ? kz * NCHUNK / C : kz * NC;
  const int nk = UNEV ? (kz + 1) * NCHUNK / C - c0 : NC;
  const int ntiles = gridDim.x * gridDim.y;
  const int tile = mb * gridDim.x + rb;
#if RT_DEVICE_OK
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  constexpr int OWNB = RED == 1 || RED == 2 ? FS * 16 : RED == 6 ? F * 16 : 0;
  float4* own = reinterpret_cast<float4*>(smem + S * SB);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * SB + OWNB);
  uint64_t* empty = full + S;
  [[maybe_unused]] uint64_t* rbar = empty + S;
#ifdef RT_INLINE
  constexpr bool INL = NWC == 1;
#else
  constexpr bool INL = false;
#endif
  const unsigned char* wsrc = Wp + ((size_t)rb * NCHUNK + c0) * WCHUNK;
  const uint32_t sbase = su32(smem);
  const int NPRE = nk < S ? nk : S;
#ifdef RT_WMAP
#define RT_WLOAD(dst, i, bar) tma_load_2d(dst, &tmw, 0, (rb * NCHUNK + c0 + (i)) * 128, bar)
#else
#define RT_WLOAD(dst, i, bar) bulk_load(dst, wsrc + (size_t)(i) * WCHUNK, WCHUNK, bar)
#endif
  auto issue = [&](int i, int s) {
    mbar_expect_tx(&full[s], SB);
    RT_WLOAD(sbase + s * SB, i, &full[s]);
    tma_load_2d(sbase + s * SB + WCHUNK, &tmx, (c0 + i) * KC, mb * T, &full[s]);
  };
  if (tid == 0) {
    for (int s = 0; s < S; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], NWC);
    }
    if constexpr (RED == 6) {
      mbar_init(rbar, 1);
      mbar_expect_tx(rbar, (C - 1) * FS * 16);
    }
    if constexpr (RED == 7) *reinterpret_cast<uint32_t*>(rbar) = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (INL) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
      for (int i = 0; i < NPRE; ++i) issue(i, i);
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
  }
  __syncthreads();
  if constexpr (RED == 6) cluster_arrive_relaxed();
  if constexpr (RED == 7) {
    if (tid >= NCT + 32) {
      unsigned long long* zc = reinterpret_cast<unsigned long long*>(flags);
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const int z = tid - (NCT + 32), i0 = kz * (T * 16) / C, i1 = (kz + 1) * (T * 16) / C;
      for (int i = i0 + z; i < i1; i += 32) {
        const int tk = mb * T + (i >> 4);
        if (tk < M)
          reinterpret_cast<float4*>(out + (size_t)tk * NROW + rb * 64)[i & 15] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __threadfence();
      __syncwarp();
      if (z == 0) {
        unsigned long long old, v;
        asm volatile("atom.release.gpu.global.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(zc + tile) : "memory");
        const unsigned long long want = (old / C + 1) * C;
        do {
          asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zc + tile) : "memory");
        } while (v < want);
        asm volatile("st.release.cta.shared.u32 [%0], 1;" ::"r"(su32(rbar)) : "memory");
      }
      return;
    }
  }
  if constexpr (!INL) {
    if (tid >= NCT) {
      if (tid == NCT) {
        asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
#ifdef RT_WMAP
        asm volatile("prefetch.tensormap [%0];" ::"l"(&tmw) : "memory");
#endif
#ifndef RT_WFIRST
        asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
        for (int i = 0; i < NPRE; ++i) issue(i, i);
#else
#pragma unroll 1
        for (int i = 0; i < NPRE; ++i) {
          mbar_expect_tx(&full[i], SB);
          RT_WLOAD(sbase + i * SB, i, &full[i]);
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
        for (int i = 0; i < NPRE; ++i) tma_load_2d(sbase + i * SB + WCHUNK, &tmx, (c0 + i) * KC, mb * T, &full[i]);
#endif
#pragma unroll 1
        for (int i = NPRE; i < nk; ++i) {
          const int s = i % S;
          mbar_wait(&empty[s], ((i / S) - 1) & 1);
          issue(i, s);
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
      if constexpr (RED == 6) cluster_wait();
      return;
    }
  }
#undef RT_WLOAD
  const int g = tid >> 7, t = tid & 127;
  [[maybe_unused]] unsigned long long* zc = reinterpret_cast<unsigned long long*>(flags);
  [[maybe_unused]] unsigned long long call = 0;
  if constexpr (RED >= 3 && RED != 7) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (RED == 3) {
      if (kz == 0) {
        for (int i = tid; i < T * 16; i += NCT) {
          const int tk = mb * T + (i >> 4);
          if (tk < M)
            reinterpret_cast<float4*>(out + (size_t)tk * NROW + rb * 64)[i & 15] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
        if (tid == 0) {
          __threadfence();
          atomicAdd(zc + tile, 1ull);
        }
      } else if (tid == 0) {
        call = atomicAdd(zc + 64 + tile, 1ull) / (C - 1);
      }
    }
  }
  float acc[TW / 2];
#pragma unroll
  for (int i = 0; i < TW / 2; ++i) acc[i] = 0.f;
  const uint32_t sb = su32(smem);
#pragma unroll 1
  for (int i = 0; i < nk; ++i) {
    const int s = i % S;
    mbar_wait(&full[s], (i / S) & 1);
    const uint32_t wa = sb + s * SB, xa = wa + WCHUNK + g * TW * 128;
    wg_fence();
#ifndef RT_NO_MMA
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const uint64_t db = make_desc(xa + k16 * 32);
      wgmma_t<TW>(acc, make_desc(wa + k16 * 32), db);
      wgmma_t<TW>(acc, make_desc(wa + WTILE + k16 * 32), db);
    }
#endif
    wg_commit();
    wg_wait<1>();
    if constexpr (INL) {
      if (S < NC && i > 0 && i - 1 + S < nk && t == 0) issue(i - 1 + S, (i - 1) % S);
    } else if (S < NC && i > 0 && i - 1 + S < nk && t == 0) {
      mbar_arrive(&empty[(i - 1) % S]);
    }
  }
  wg_wait<0>();
#ifdef RT_NO_EPI
  if (acc[0] == 1234.5f) ws[tid] = acc[1];
  return;
#endif
  if constexpr (RED == 6) {
    cluster_wait();
    const uint32_t rcv = su32(own), rb_a = su32(rbar);
#pragma unroll
    for (int v = 0; v < NVW; ++v) {
      const int f = (g * NVW + v) * 128 + t;
      const int q = f / FS, e = f - q * FS;
      const float4 a = make_float4(acc[4 * v], acc[4 * v + 1], acc[4 * v + 2], acc[4 * v + 3]);
      if (q == kz) own[kz * FS + e] = a;
      else st_async_v4(mapa(rcv + (kz * FS + e) * 16, q), a, mapa(rb_a, q));
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    mbar_wait_cluster(rbar, 0);
    if (tid >= FS) return;
    float4 a = own[tid];
#pragma unroll
    for (int j = 1; j < C; ++j) {
      const float4 b = own[j * FS + tid];
      a.x += b.x;
      a.y += b.y;
      a.z += b.z;
      a.w += b.w;
    }
    store_out(out, a, kz * FS + tid, rb, mb * T, M);
    return;
  }
  if constexpr (RED >= 3) {
    asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    float* stg = reinterpret_cast<float*>(smem);
    const int w = t >> 5, l = t & 31, r = 16 * w + (l >> 2);
#pragma unroll
    for (int v = 0; v < NVW; ++v) {
      const int tk = 8 * (g * NVW + v) + 2 * (l & 3);
      stg[tk * 68 + r] = acc[4 * v];
      stg[(tk + 1) * 68 + r] = acc[4 * v + 1];
      stg[tk * 68 + r + 8] = acc[4 * v + 2];
      stg[(tk + 1) * 68 + r + 8] = acc[4 * v + 3];
    }
    if constexpr (RED == 7) {
      if (tid == 0) {
        uint32_t z;
        do {
          asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(z) : "r"(su32(rbar)) : "memory");
        } while (!z);
      }
    }
    if (RED == 3 && kz != 0 && tid == 0) {
      unsigned long long z;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(z) : "l"(zc + tile) : "memory");
      } while (z <= call);
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
#ifdef RT_NO_RED
    return;
#endif
#ifdef RT_ROT
    constexpr int ROT = RT_ROT;
#else
    constexpr int ROT = 0;
#endif
    if constexpr (ROT != 0) {
      constexpr int J = T * 16 / NCT;
      for (int n = 0; n < J; ++n) {
        const int i = tid + NCT * ((n + kz * ROT) % J);
        const int tk = mb * T + (i >> 4), r4 = (i & 15) * 4;
        if (tk < M)
          red_add_v4(out + (size_t)tk * NROW + rb * 64 + r4,
                     *reinterpret_cast<const float4*>(stg + (i >> 4) * 68 + r4));
      }
      return;
    }
    for (int i = tid; i < T * 16; i += NCT) {
      const int tk = mb * T + (i >> 4), r4 = (i & 15) * 4;
      if (tk < M)
        red_add_v4(out + (size_t)tk * NROW + rb * 64 + r4,
                   *reinterpret_cast<const float4*>(stg + (i >> 4) * 68 + r4));
    }
    return;
  }
  float4* ws4 = reinterpret_cast<float4*>(ws);
  if constexpr (RED == 0) {
#ifdef RT_BULK_EPI
    float4* stg = reinterpret_cast<float4*>(smem);
#pragma unroll
    for (int v = 0; v < NVW; ++v)
      stg[(g * NVW + v) * 128 + t] = make_float4(acc[4 * v], acc[4 * v + 1], acc[4 * v + 2], acc[4 * v + 3]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    if (tid == 0) {
      float4* dst = ws4 + ((size_t)kz * ntiles + tile) * F;
      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(su32(stg)),
                   "n"(F * 16)
                   : "memory");
      asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;" ::: "memory");
    }
#else
    float4* dst = ws4 + ((size_t)kz * ntiles + tile) * F + g * NVW * 128 + t;
#pragma unroll
    for (int v = 0; v < NVW; ++v)
      __stcg(dst + v * 128, make_float4(acc[4 * v], acc[4 * v + 1], acc[4 * v + 2], acc[4 * v + 3]));
#endif
    return;
  } else {
    float4* tb = ws4 + (size_t)tile * C * F;
#pragma unroll
    for (int v = 0; v < NVW; ++v) {
      const int f = (g * NVW + v) * 128 + t;
      const int q = f / FS, e = f - q * FS;
      const float4 a = make_float4(acc[4 * v], acc[4 * v + 1], acc[4 * v + 2], acc[4 * v + 3]);
      if (q == kz) own[e] = a;
      else st_cg_v4(tb + ((size_t)q * C + kz) * FS + e, a);
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    const float4* src = tb + (size_t)kz * C * FS + tid;
    float4 p[C];
    if constexpr (RED == 2) {
      unsigned* fl = flags + (size_t)tile * C * C;
      if (tid < 32) {
#if defined(RT_FENCE_ACQREL)
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
#elif !defined(RT_NO_FENCE)
        __threadfence();
#endif
        const bool lane_j = tid < C && tid != kz;
        if (lane_j) st_relaxed_u32(fl + tid * C + kz, 1u);
        unsigned v = 1;
#pragma unroll 1
        while (true) {
#ifdef RT_NO_WAIT
          break;
#endif
          if (lane_j) v = ld_acquire_u32(fl + kz * C + tid);
          if (__all_sync(0xffffffffu, v != 0)) break;
#ifndef RT_SPIN
          __nanosleep(RT_FLAG_NS);
#endif
        }
        if (lane_j) fl[kz * C + tid] = 0u;
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
      if (tid >= FS) return;
#pragma unroll
      for (int j = 0; j < C; ++j)
        if (j != kz) p[j] = __ldcg(src + j * FS);
      const float4 mine = own[tid];
      float4 a = kz == 0 ? mine : p[0];
#pragma unroll
      for (int j = 1; j < C; ++j) {
        const float4 b = j == kz ? mine : p[j];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
      }
      store_out(out, a, kz * FS + tid, rb, mb * T, M);
      return;
    }
    if (tid >= FS) return;
    uint32_t pend = (C == 32 ? 0xFFFFFFFFu : ((1u << C) - 1)) & ~(1u << kz);
#ifdef RT_FIRST_SLEEP
    __nanosleep(RT_FIRST_SLEEP);
#endif
    do {
#pragma unroll
      for (int j = 0; j < C; ++j)
        if (pend >> j & 1) p[j] = ld_poll_v4(src + j * FS);
#pragma unroll
      for (int j = 0; j < C; ++j)
        if ((pend >> j & 1) && landed(p[j])) pend &= ~(1u << j);
#ifdef RT_POLL_NS
      if (pend) __nanosleep(RT_POLL_NS);
#endif
    } while (pend);
    const float4 mine = own[tid];
    float4 a = kz == 0 ? mine : p[0];
#pragma unroll
    for (int j = 1; j < C; ++j) {
      const float4 b = j == kz ? mine : p[j];
      a.x += b.x;
      a.y += b.y;
      a.z += b.z;
      a.w += b.w;
    }
    const float4 sent = make_float4(__uint_as_float(SENT), __uint_as_float(SENT), __uint_as_float(SENT),
                                    __uint_as_float(SENT));
    float4* rs = tb + (size_t)kz * C * FS + tid;
#pragma unroll
    for (int j = 0; j < C; ++j)
      if (j != kz) st_cg_v4(rs + j * FS, sent);
    store_out(out, a, kz * FS + tid, rb, mb * T, M);
  }
#else
  if (tid >= NCT) return;
  const int g = tid >> 7, t = tid & 127;
  const int w = t >> 5, l = t & 31;
  __shared__ float4 own[FS];
  float4* ws4 = reinterpret_cast<float4*>(ws);
  float4* tb = ws4 + (size_t)tile * C * F;
  for (int v = 0; v < NVW; ++v) {
    float e4[4];
    for (int q = 0; q < 4; ++q) {
      const int r = 16 * w + (l >> 2) + 8 * (q >> 1);
      const int tk = mb * T + g * TW + 8 * v + 2 * (l & 3) + (q & 1);
      float s = 0.f;
      if (tk < M) {
        for (int c = c0; c < c0 + nk; ++c) {
          const unsigned char* tl = Wp + ((size_t)rb * NCHUNK + c) * WCHUNK;
          for (int kk = 0; kk < KC; ++kk) {
            const int off = r * 128 + ((((kk >> 3) ^ (r & 7))) << 4) + (kk & 7) * 2;
            const float hi = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(tl + off));
            const float lo = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(tl + WTILE + off));
            const float xv = __bfloat162float(xg[(size_t)tk * (NCHUNK * KC) + c * KC + kk]);
            s = fmaf(xv, hi, s);
            s = fmaf(xv, lo, s);
          }
        }
      }
      e4[q] = s;
    }
    const float4 a = make_float4(e4[0], e4[1], e4[2], e4[3]);
    const int f = (g * NVW + v) * 128 + t;
    if (RED == 0) {
      ws4[((size_t)kz * ntiles + tile) * F + f] = a;
    } else {
      const int q = f / FS, e = f - q * FS;
      if (q == kz) own[e] = a;
      else tb[((size_t)q * C + kz) * FS + e] = a;
    }
  }
  if (RED == 0) return;
  __threadfence();
  __syncthreads();
  if (RED == 2) {
    volatile unsigned* fl = flags + (size_t)tile * C * C;
    if (tid < C && tid != kz) {
      fl[tid * C + kz] = 1u;
      while (fl[kz * C + tid] == 0u) {
      }
      fl[kz * C + tid] = 0u;
    }
    __threadfence();
    __syncthreads();
  }
  if (tid >= FS) return;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
  for (int j = 0; j < C; ++j) {
    float4 b = own[tid];
    if (j != kz && RED == 2) {
      volatile float4* pj = tb + ((size_t)kz * C + j) * FS + tid;
      b.x = pj->x;
      b.y = pj->y;
      b.z = pj->z;
      b.w = pj->w;
    } else if (j != kz) {
      volatile float4* pj = tb + ((size_t)kz * C + j) * FS + tid;
      do {
        b.x = pj->x;
        b.y = pj->y;
        b.z = pj->z;
        b.w = pj->w;
      } while (!(__float_as_uint(b.x) != SENT && __float_as_uint(b.y) != SENT && __float_as_uint(b.z) != SENT &&
                 __float_as_uint(b.w) != SENT));
      pj->x = __uint_as_float(SENT);
      pj->y = __uint_as_float(SENT);
      pj->z = __uint_as_float(SENT);
      pj->w = __uint_as_float(SENT);
    }
    if (j == 0) a = b;
    else {
      a.x += b.x;
      a.y += b.y;
      a.z += b.z;
      a.w += b.w;
    }
  }
  store_out(out, a, kz * FS + tid, rb, mb * T, M);
#endif
}
template <int T, int NC, int S, int OSW>
__global__ void __launch_bounds__(128 + 64, 1) rt8_main(const __grid_constant__ CUtensorMap tmx,
                                                        const __grid_constant__ CUtensorMap tmo,
                                                        const unsigned char* __restrict__ Wp, float* __restrict__ out,
                                                        unsigned long long* __restrict__ zc, int M) {
#if RT_DEVICE_OK
  constexpr int NCT = 128, XB = T * 128, SB = WCHUNK + XB, C = (NCHUNK + NC - 1) / NC;
  constexpr bool UNEV = NCHUNK % NC != 0;
  const int tid = threadIdx.x, rb = blockIdx.x, mb = blockIdx.y, kz = blockIdx.z;
  const int c0 = UNEV ? kz * NCHUNK / C : kz * NC, nk = UNEV ? (kz + 1) * NCHUNK / C - c0 : NC;
  const int tile = mb * gridDim.x + rb;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((2048 - (su32(smem_raw) & 2047)) & 2047);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * SB);
  uint64_t* empty = full + S;
  const uint32_t flag = su32(empty + S), sbase = su32(smem);
  const unsigned char* wsrc = Wp + ((size_t)rb * NCHUNK + c0) * WCHUNK;
  const int NPRE = nk < S ? nk : S;
  if (tid == 0) {
    for (int s = 0; s < S; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 1);
    }
    *reinterpret_cast<uint32_t*>(empty + S) = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid >= NCT + 32) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int z = tid - (NCT + 32), i0 = kz * (T * 16) / C, i1 = (kz + 1) * (T * 16) / C;
    for (int i = i0 + z; i < i1; i += 32) {
      const int tk = mb * T + (i >> 4);
      if (tk < M)
        reinterpret_cast<float4*>(out + (size_t)tk * NROW + rb * 64)[i & 15] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __threadfence();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncwarp();
    if (z == 0) {
      unsigned long long old, v;
      asm volatile("atom.release.gpu.global.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(zc + tile) : "memory");
      const unsigned long long want = (old / C + 1) * C;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zc + tile) : "memory");
      } while (v < want);
      asm volatile("st.release.cta.shared.u32 [%0], 1;" ::"r"(flag) : "memory");
    }
    return;
  }
  auto issue = [&](int i, int s) {
    mbar_expect_tx(&full[s], SB);
    bulk_load(sbase + s * SB, wsrc + (size_t)i * WCHUNK, WCHUNK, &full[s]);
    tma_load_2d(sbase + s * SB + WCHUNK, &tmx, (c0 + i) * KC, mb * T, &full[s]);
  };
  if (tid >= NCT) {
    if (tid == NCT) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
      for (int i = 0; i < NPRE; ++i) issue(i, i);
#pragma unroll 1
      for (int i = NPRE; i < nk; ++i) {
        const int s = i % S;
        mbar_wait(&empty[s], ((i / S) - 1) & 1);
        issue(i, s);
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    return;
  }
  const int t = tid;
  float acc[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; ++i) acc[i] = 0.f;
#pragma unroll 1
  for (int i = 0; i < nk; ++i) {
    const int s = i % S;
    mbar_wait(&full[s], (i / S) & 1);
    const uint32_t wa = sbase + s * SB, xa = wa + WCHUNK;
    wg_fence();
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      const uint64_t db = make_desc(xa + k16 * 32);
      wgmma_t<T>(acc, make_desc(wa + k16 * 32), db);
      wgmma_t<T>(acc, make_desc(wa + WTILE + k16 * 32), db);
    }
    wg_commit();
    wg_wait<1>();
    if (S < NC && i > 0 && i - 1 + S < nk && t == 0) mbar_arrive(&empty[(i - 1) % S]);
  }
  wg_wait<0>();
  asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
  const int w = t >> 5, l = t & 31, r0 = 16 * w + (l >> 2);
  auto slab = [&](int tk, int r) -> float* {
    uint32_t a;
    if constexpr (OSW) a = (r >> 5) * XB + tk * 128 + ((((r >> 2) & 7) ^ (tk & 7)) << 4) + (r & 3) * 4;
    else a = tk * 256 + r * 4;
    return reinterpret_cast<float*>(smem + a);
  };
#pragma unroll
  for (int v = 0; v < T / 8; ++v) {
    const int tk = 8 * v + 2 * (l & 3);
    *slab(tk, r0) = acc[4 * v];
    *slab(tk + 1, r0) = acc[4 * v + 1];
    *slab(tk, r0 + 8) = acc[4 * v + 2];
    *slab(tk + 1, r0 + 8) = acc[4 * v + 3];
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
  if (t == 0) {
    uint32_t f;
    do {
      asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(f) : "r"(flag) : "memory");
    } while (!f);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                 ::"l"(&tmo), "r"(rb * 64), "r"(mb * T), "r"(sbase) : "memory");
    if constexpr (OSW)
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                   ::"l"(&tmo), "r"(rb * 64 + 32), "r"(mb * T), "r"(sbase + XB) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
#else
  __trap();
#endif
}
template <int T, int CP>
__global__ void __launch_bounds__(256) rt_reduce(const float4* __restrict__ part, float* __restrict__ out, int M,
                                                  int ntx, int Q) {
  constexpr int RW = 8;
  constexpr int PW = (CP + RW - 1) / RW;
  __shared__ float4 red[RW][32];
  const int lane = threadIdx.x & 31, wj = threadIdx.x >> 5;
  const int i = blockIdx.x * 32 + lane;
#if RT_DEVICE_OK
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#ifdef RT_RED_EMPTY
  if (M > 0) return;
#endif
  float4 p[PW];
#pragma unroll
  for (int u = 0; u < PW; ++u)
    p[u] = (wj + u * RW < CP) ? __ldcg(part + (size_t)(wj + u * RW) * Q + i) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 a = p[0];
#pragma unroll
  for (int u = 1; u < PW; ++u) {
    a.x += p[u].x;
    a.y += p[u].y;
    a.z += p[u].z;
    a.w += p[u].w;
  }
  red[wj][lane] = a;
  __syncthreads();
  if (wj != 0) return;
#pragma unroll
  for (int j = 1; j < RW; ++j) {
    const float4 b = red[j][lane];
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
  }
  constexpr int F = T / 8 * 128;
  const int tile = i / F, f = i % F;
  store_out(out, a, f, tile % ntx, (tile / ntx) * T, M);
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
#ifndef RT_XPROMO
#define RT_XPROMO CU_TENSOR_MAP_L2_PROMOTION_L2_256B
#endif
CUtensorMap make_xmap(const void* ptr, int M, int K, int t) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {(cuuint32_t)KC, (cuuint32_t)t};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, RT_XPROMO,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
#ifdef RT_WMAP
#ifndef RT_WPROMO
#define RT_WPROMO CU_TENSOR_MAP_L2_PROMOTION_L2_256B
#endif
CUtensorMap make_wmap(const void* ptr) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)KC, (cuuint64_t)4 * NCHUNK * 128};
  const cuuint64_t strides[1] = {(cuuint64_t)KC * 2};
  const cuuint32_t box[2] = {(cuuint32_t)KC, 128};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, RT_WPROMO,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (W) failed: ", (int)r);
  return m;
}
#endif
bool is_hopper() {
  static int major = -1;
  if (major < 0) {
    int dev;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  }
  return major >= 9;
}
#ifdef RT_DEV
__global__ void __launch_bounds__(256) rt_zero(float4* __restrict__ out, int n4) {
#if RT_DEVICE_OK
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += gridDim.x * 256) out[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
#endif
template <int T, int CP>
void launch_reduce(const float* part, float* out, int M, int ntx, int Q) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(Q / 32);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
#ifdef RT_RED_NOPDL
  cfg.numAttrs = 0;
#else
  cfg.numAttrs = is_hopper() ? 1 : 0;
#endif
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, rt_reduce<T, CP>, reinterpret_cast<const float4*>(part), out, M, ntx, Q));
}
template <int T, int NC, int S, int OSW>
void launch8(const void* x, const void* Wp, float* out, unsigned* flags, int M, int K) {
  constexpr int C = (NCHUNK + NC - 1) / NC;
  const size_t smem = (size_t)S * (WCHUNK + T * 128) + 2 * S * 8 + 8 + 2048;
  static_assert(T * 256 <= S * (WCHUNK + T * 128), "the slab reuses the dead stages");
  auto kern = rt8_main<T, NC, S, OSW>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  CUtensorMap tmx = make_xmap(x, M, K, T), tmo;
  const cuuint64_t dims[2] = {(cuuint64_t)NROW, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)NROW * 4};
  const cuuint32_t box[2] = {OSW ? 32u : 64u, (cuuint32_t)T};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&tmo, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, out, dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE,
                            OSW ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                            CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rt8: out's cuTensorMapEncodeTiled failed: ", (int)r);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NROW / 64, (M + T - 1) / T, C);
  cfg.blockDim = dim3(128 + 64);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, tmo, static_cast<const unsigned char*>(Wp), out,
                                    reinterpret_cast<unsigned long long*>(flags), M));
}
template <int T, int TW, int NC, int S, int RED>
void launch(const void* x, const void* Wp, float* ws, unsigned* flags, float* out, int M, int K) {
  constexpr int SB = WCHUNK + T * 128;
  constexpr int C = (NCHUNK + NC - 1) / NC;
  constexpr int FS = T / 8 * 128 / C;
  const size_t smem = (size_t)S * SB + (RED == 1 || RED == 2 ? FS * 16 : RED == 6 ? C * FS * 16 : 0) + 2 * S * 8 + 8 +
                      1024;
  static_assert(RED < 3 || T * 68 * 4 <= S * SB, "RED 3-5 stage the tile in the dead stages");
  const int ntx = NROW / 64, nty = (M + T - 1) / T;
  auto kern = rt_main<T, TW, NC, S, RED>;
  const bool hop = is_hopper();
#ifdef RT_DEV
  if constexpr (RED == 4) {
    cudaLaunchConfig_t zc = {};
    zc.gridDim = dim3((M * 64 + 255) / 256);
    zc.blockDim = dim3(256);
    zc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute za[1];
    za[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    za[0].val.programmaticStreamSerializationAllowed = 1;
    zc.attrs = za;
    zc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&zc, rt_zero, reinterpret_cast<float4*>(out), M * 64));
  }
#endif
  if (hop) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  if constexpr (RED == 6) {
    TORCH_CHECK(hop, "rt_fwd: red 6 (clusters) needs sm_90");
    if constexpr (C > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  }
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (hop) tmx = make_xmap(x, M, K, T);
#ifdef RT_WMAP
  CUtensorMap tmw;
  memset(&tmw, 0, sizeof(tmw));
  if (hop) tmw = make_wmap(Wp);
#endif
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ntx, nty, C);
#ifdef RT_INLINE
  cfg.blockDim = dim3(128 * (T / TW) + (T == TW ? 0 : 32));
#else
  cfg.blockDim = dim3(128 * (T / TW) + 32 + (RED == 7 ? 32 : 0));
#endif
  cfg.dynamicSmemBytes = hop ? smem : 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  int na = 0;
#ifndef RT_NO_PDL
  attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[na++].val.programmaticStreamSerializationAllowed = 1;
#endif
  if constexpr (RED == 6) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = 1;
    attr[na].val.clusterDim.y = 1;
    attr[na++].val.clusterDim.z = C;
  }
  cfg.attrs = attr;
  cfg.numAttrs = hop ? na : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx,
#ifdef RT_WMAP
                                    tmw,
#endif
                                    static_cast<const unsigned char*>(Wp), ws, out, flags,
                                    static_cast<const __nv_bfloat16*>(x), M));
  if constexpr (RED == 0) {
#ifdef RT_NO_REDUCE
    return;
#endif
    launch_reduce<T, C>(ws, out, M, ntx, ntx * nty * (T / 8) * 128);
  }
}
}
int64_t rt_ws_floats(int64_t m, int64_t t, int64_t nc) {
  return ((128 + nc - 1) / nc) * 4 * ((m + t - 1) / t) * t * 64;
}
void rt_fwd(torch::Tensor x, torch::Tensor Wp, torch::Tensor out, torch::Tensor ws, torch::Tensor flags, int64_t t,
            int64_t tw, int64_t nc, int64_t s, int64_t red) {
  const int M = x.size(0), K = x.size(1);
  TORCH_CHECK(K == rt::NCHUNK * rt::KC && out.size(1) == rt::NROW && out.size(0) == M && x.is_contiguous() &&
                  out.is_contiguous(), "rt_fwd: shape");
  TORCH_CHECK(Wp.numel() * Wp.element_size() == (int64_t)4 * rt::NCHUNK * rt::WCHUNK, "rt_fwd: packed W size");
  TORCH_CHECK(ws.numel() >= rt_ws_floats(M, t, nc), "rt_fwd: workspace too small");
  const int64_t ntiles = 4 * ((M + t - 1) / t), c = (128 + nc - 1) / nc;
  TORCH_CHECK(ntiles * c <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
              "rt_fwd: grid must fit on the GPU at once (one CTA per SM)");
  TORCH_CHECK(red != 2 || flags.numel() >= ntiles * c * c, "rt_fwd: flags too small");
  TORCH_CHECK((red != 3 && red < 7) || (flags.numel() >= 256 && ntiles <= 64), "rt_fwd: red 3 needs 2 x 64 u64 counters");
  unsigned* fl = reinterpret_cast<unsigned*>(flags.data_ptr<int>());
#ifdef RT_Z8
#define RT_CASE_R8(T_, NC_, S_)                                                                               \
  if (t == T_ && tw == T_ && nc == NC_ && s == S_ && red >= 8) {                                               \
    if (red == 8) rt::launch8<T_, NC_, S_, 128>(x.data_ptr(), Wp.data_ptr(), out.data_ptr<float>(), fl, M, K);  \
    else rt::launch8<T_, NC_, S_, 0>(x.data_ptr(), Wp.data_ptr(), out.data_ptr<float>(), fl, M, K);             \
    return;                                                                                                    \
  }
  RT_CASE_R8(64, 8, 6) RT_CASE_R8(64, 8, 8) RT_CASE_R8(64, 16, 8) RT_CASE_R8(64, 12, 7)
  RT_CASE_R8(128, 8, 5) RT_CASE_R8(128, 8, 6) RT_CASE_R8(128, 4, 3) RT_CASE_R8(128, 4, 4)
#undef RT_CASE_R8
#endif
#define RT_CASE_ZS(T_, TW_, NC_, S_)                                                                          \
  if (red == 7 && t == T_ && tw == TW_ && nc == NC_ && s == S_) {                                              \
    rt::launch<T_, TW_, NC_, S_, 7>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), M, \
                                    K);                                                                        \
    return;                                                                                                    \
  }
  RT_CASE_ZS(64, 64, 16, 8) RT_CASE_ZS(64, 64, 12, 7) RT_CASE_ZS(64, 64, 8, 6) RT_CASE_ZS(128, 128, 8, 5)
#ifdef RT_Z7
  RT_CASE_ZS(128, 128, 8, 4) RT_CASE_ZS(128, 128, 8, 3) RT_CASE_ZS(64, 64, 16, 7)
  RT_CASE_ZS(64, 64, 16, 6) RT_CASE_ZS(64, 64, 16, 5) RT_CASE_ZS(64, 64, 16, 4) RT_CASE_ZS(64, 64, 8, 5)
  RT_CASE_ZS(64, 64, 8, 4) RT_CASE_ZS(64, 64, 12, 6) RT_CASE_ZS(32, 32, 8, 5) RT_CASE_ZS(64, 64, 16, 9)
  RT_CASE_ZS(64, 64, 12, 8) RT_CASE_ZS(64, 64, 8, 8) RT_CASE_ZS(128, 128, 8, 6) RT_CASE_ZS(128, 128, 8, 7)
  RT_CASE_ZS(32, 32, 8, 4) RT_CASE_ZS(32, 32, 8, 6) RT_CASE_ZS(32, 32, 8, 3) RT_CASE_ZS(32, 32, 4, 3) RT_CASE_ZS(32, 32, 4, 4)
  RT_CASE_ZS(128, 64, 8, 4) RT_CASE_ZS(128, 64, 8, 5) RT_CASE_ZS(128, 64, 8, 6) RT_CASE_ZS(128, 64, 8, 7)
  RT_CASE_ZS(64, 32, 8, 5) RT_CASE_ZS(64, 32, 8, 6) RT_CASE_ZS(64, 32, 8, 7) RT_CASE_ZS(64, 32, 8, 8)
#endif
#undef RT_CASE_ZS
#define RT_CASE(T_, TW_, NC_, S_)                                                                              \
  if (t == T_ && tw == TW_ && nc == NC_ && s == S_) {                                                         \
    if (red == 2)                                                                                              \
      rt::launch<T_, TW_, NC_, S_, 2>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), \
                                      M, K);                                                                   \
    else if (red == 1)                                                                                         \
      rt::launch<T_, TW_, NC_, S_, 1>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), \
                                      M, K);                                                                   \
    else                                                                                                       \
      rt::launch<T_, TW_, NC_, S_, 0>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), \
                                      M, K);                                                                   \
    return;                                                                                                    \
  }
#ifdef RT_DEV
  RT_CASE(128, 128, 4, 4) RT_CASE(128, 64, 4, 4)
  RT_CASE(64, 64, 8, 8)
  RT_CASE(256, 256, 4, 4) RT_CASE(256, 128, 4, 4)
  RT_CASE(128, 128, 8, 6) RT_CASE(128, 64, 8, 6) RT_CASE(128, 128, 8, 7) RT_CASE(128, 64, 8, 7)
  RT_CASE(64, 32, 8, 8)
  RT_CASE(32, 32, 4, 4) RT_CASE(64, 64, 4, 4)
#define RT_CASE_R0(T_, TW_, NC_, S_)               \
  if (red == 0 && t == T_ && tw == TW_ && nc == NC_ && s == S_) {                                              \
    rt::launch<T_, TW_, NC_, S_, 0>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), M, \
                                    K);                                                                        \
    return;                                                                                                    \
  }
  RT_CASE_R0(64, 64, 16, 8) RT_CASE_R0(64, 64, 16, 6) RT_CASE_R0(128, 128, 16, 6) RT_CASE_R0(128, 128, 16, 5)
#undef RT_CASE_R0
#define RT_CASE_A(T_, TW_, NC_, S_)          \
  if (red >= 3 && red <= 5 && t == T_ && tw == TW_ && nc == NC_ && s == S_) {                                  \
    if (red == 3)                                                                                              \
      rt::launch<T_, TW_, NC_, S_, 3>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), \
                                      M, K);                                                                   \
    else if (red == 4)                                                                                         \
      rt::launch<T_, TW_, NC_, S_, 4>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), \
                                      M, K);                                                                   \
    else                                                                                                       \
      rt::launch<T_, TW_, NC_, S_, 5>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), \
                                      M, K);                                                                   \
    return;                                                                                                    \
  }
  RT_CASE_A(64, 64, 8, 8) RT_CASE_A(128, 128, 8, 6) RT_CASE_A(64, 64, 16, 8) RT_CASE_A(128, 128, 16, 6)
  RT_CASE_A(64, 64, 4, 4)
#undef RT_CASE_A
#define RT_CASE_Z(T_, TW_, NC_, S_)    \
  if (red == 3 && t == T_ && tw == TW_ && nc == NC_ && s == S_) {                                              \
    rt::launch<T_, TW_, NC_, S_, 3>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), M, \
                                    K);                                                                        \
    return;                                                                                                    \
  }
  RT_CASE_Z(64, 64, 8, 3) RT_CASE_Z(64, 64, 8, 4) RT_CASE_Z(64, 64, 8, 5) RT_CASE_Z(64, 64, 8, 6)
  RT_CASE_Z(64, 64, 12, 4) RT_CASE_Z(64, 64, 12, 5) RT_CASE_Z(64, 64, 12, 6) RT_CASE_Z(64, 64, 12, 7)
  RT_CASE_Z(64, 64, 16, 4) RT_CASE_Z(64, 64, 16, 5) RT_CASE_Z(64, 64, 16, 6) RT_CASE_Z(64, 64, 16, 7)
  RT_CASE_Z(128, 128, 8, 3) RT_CASE_Z(128, 128, 8, 4) RT_CASE_Z(128, 128, 8, 5) RT_CASE_Z(128, 64, 8, 4)
  RT_CASE_Z(64, 64, 11, 6) RT_CASE_Z(64, 64, 13, 6)
  RT_CASE_Z(32, 32, 4, 3) RT_CASE_Z(32, 32, 4, 4) RT_CASE_Z(32, 32, 8, 5) RT_CASE_Z(32, 32, 6, 4)
  RT_CASE_Z(64, 64, 4, 3) RT_CASE_Z(64, 64, 5, 4) RT_CASE_Z(64, 64, 6, 4)
  RT_CASE_Z(32, 32, 8, 4) RT_CASE_Z(32, 32, 8, 6) RT_CASE_Z(32, 32, 16, 4) RT_CASE_Z(32, 32, 16, 5)
  RT_CASE_Z(32, 32, 16, 6) RT_CASE_Z(32, 32, 9, 5) RT_CASE_Z(32, 32, 7, 5)
#undef RT_CASE_Z
#define RT_CASE_C(T_, TW_, NC_, S_)    \
  if (red == 6 && t == T_ && tw == TW_ && nc == NC_ && s == S_) {                                              \
    rt::launch<T_, TW_, NC_, S_, 6>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), M, \
                                    K);                                                                        \
    return;                                                                                                    \
  }
  RT_CASE_C(64, 64, 16, 8) RT_CASE_C(64, 64, 16, 6) RT_CASE_C(64, 64, 16, 4) RT_CASE_C(64, 64, 8, 8)
  RT_CASE_C(64, 64, 8, 4) RT_CASE_C(64, 32, 16, 8) RT_CASE_C(128, 64, 16, 5)
  RT_CASE_C(32, 32, 16, 8)
#undef RT_CASE_C
#else
  if (red == 0) {
#define RT_CASE0(T_, TW_, NC_, S_)                                                                             \
  if (t == T_ && tw == TW_ && nc == NC_ && s == S_) {                                                         \
    rt::launch<T_, TW_, NC_, S_, 0>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), M, \
                                    K);                                                                        \
    return;                                                                                                    \
  }
    RT_CASE0(32, 32, 4, 4) RT_CASE0(64, 64, 4, 4) RT_CASE0(64, 64, 8, 8) RT_CASE0(128, 128, 8, 6)
#undef RT_CASE0
  }
  if (red == 3) {
#define RT_CASE3(T_, TW_, NC_, S_)                                                                             \
  if (t == T_ && tw == TW_ && nc == NC_ && s == S_) {                                                         \
    rt::launch<T_, TW_, NC_, S_, 3>(x.data_ptr(), Wp.data_ptr(), ws.data_ptr<float>(), fl, out.data_ptr<float>(), M, \
                                    K);                                                                        \
    return;                                                                                                    \
  }
    RT_CASE3(64, 64, 16, 8) RT_CASE3(64, 64, 8, 5) RT_CASE3(64, 64, 12, 6) RT_CASE3(128, 128, 8, 4)
    RT_CASE3(32, 32, 8, 5)
#undef RT_CASE3
  }
#endif
#undef RT_CASE
  TORCH_CHECK(false, "rt_fwd: unsupported config");
}
#include <cuda.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define SL_DEVICE_OK 0
#else
#define SL_DEVICE_OK 1
#endif
namespace sl {
#ifdef SL_TRACE
__device__ unsigned long long sl_trace_buf[1024 * 16];
__device__ __forceinline__ unsigned long long sl_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define SL_TR(who, slot) \
  if (threadIdx.x == (who)) sl_trace_buf[blockIdx.x * 16 + (slot)] = sl_now()
#else
#define SL_TR(who, slot) ((void)0)
#endif
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(su32(bar))
               : "memory");
}
__device__ __forceinline__ void lds128(uint32_t (&d)[4], uint32_t a) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void decode_w12(uint32_t (&a)[4], uint32_t L0, uint32_t L1, uint32_t C, uint32_t K) {
  const uint32_t h0 = ((C & 0x07070707u) + K) | ((C << 4) & 0x80808080u);
  const uint32_t h1 = (((C >> 4) & 0x07070707u) + K) | (C & 0x80808080u);
  a[0] = __byte_perm(L0, h0, 0x5140);
  a[1] = __byte_perm(L0, h0, 0x7362);
  a[2] = __byte_perm(L1, h1, 0x5140);
  a[3] = __byte_perm(L1, h1, 0x7362);
}
__device__ __forceinline__ void red_add_v4(float* p, float4 v) {
#if SL_DEVICE_OK
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w)
               : "memory");
#endif
}
__device__ __forceinline__ void issue_all(uint64_t* bar, int nb, uint32_t dst, const unsigned char* src,
                                          uint32_t piece) {
  for (int i = 0; i < nb; ++i) mbar_init(&bar[i], 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  for (int i = 0; i < nb; ++i) {
    mbar_expect_tx(&bar[i], piece);
#if OKC_NOWCOPY
    okc::complete_tx(su32(&bar[i]), piece);
#else
    bulk_load(dst + i * piece, src + (size_t)i * piece, piece, &bar[i]);
#endif
  }
}
template <int BM, int T, int KC, bool XS = false, bool W12 = false, int NB = 0>
__global__ void __launch_bounds__(256, T == 2 ? 2 : 1) sl_kernel(const unsigned char* __restrict__ W,
                                                    const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out, int M, int N, int nb,
                                                    const uint32_t* __restrict__ ktab, const uint2* __restrict__ esc) {
#if SL_DEVICE_OK
#if OKC_NOMATH
  okc::clock_hold();
#endif
  constexpr int NJ = BM == 1 ? 1 : BM / 8;
  constexpr int REC = W12 ? 1536 : 2048, K = KC * 64, ROWS = T * 16;
  static_assert(!W12 || (T <= 2 && !XS), "W12: one or two tiles per CTA, x in registers");
  constexpr uint32_t CTA_BYTES = T * KC * REC;
  const int nbv = NB ? NB : nb;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  unsigned char* sm = smem_raw + ((128 - (su32(smem_raw) & 127)) & 127);
  unsigned long long* emask = reinterpret_cast<unsigned long long*>(sm + CTA_BYTES + (XS ? BM * K * 2 : 0));
  uint32_t* xq = reinterpret_cast<uint32_t*>(emask + (W12 ? T * 16 : 0));
  float* ed = reinterpret_cast<float*>(xq + (W12 ? T * 64 * BM : 0));
  int* eodd = reinterpret_cast<int*>(ed + (W12 ? T * 64 : 0));
  uint64_t* bar = reinterpret_cast<uint64_t*>(eodd + (W12 ? T * 64 : 0));
  const uint32_t wsm = su32(sm), xsm = wsm + CTA_BYTES;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
#ifdef SL_TRACE
  if (tid == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    sl_trace_buf[blockIdx.x * 16] = smid;
  }
#endif
  SL_TR(0, 1);
  if (tid == 0) {
    if (XS) {
      mbar_init(&bar[nbv], 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      mbar_expect_tx(&bar[nbv], M * K * 2);
      bulk_load(xsm, x, M * K * 2, &bar[nbv]);
    }
    issue_all(bar, nbv, wsm, W + (size_t)blockIdx.x * CTA_BYTES, CTA_BYTES / nbv);
  }
  SL_TR(0, 2);
  [[maybe_unused]] uint2 ent = make_uint2(0, 0);
  [[maybe_unused]] int ecnt = 0;
  [[maybe_unused]] uint32_t kw[T];
  if constexpr (W12) {
#pragma unroll
    for (int tt = 0; tt < T; ++tt) kw[tt] = __ldg(ktab + blockIdx.x * T + tt);
    if (tid < T * 64) {
      const uint2* l = esc + (size_t)(blockIdx.x * T + (tid >> 6)) * 64;
      ecnt = (int)__ldg(&l[0].x);
      ent = __ldg(&l[tid & 63]);
    }
    if (tid < T * 16) emask[tid] = 0;
  }
  uint32_t b[KC / 8][NJ][8];
  if (!XS) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
    for (int j = 0; j < KC / 8; ++j)
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        const int tok = nj * 8 + g;
        uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
        if (tok < M) {
          const uint4* p = reinterpret_cast<const uint4*>(x + (size_t)tok * K + (warp + 8 * j) * 64 + t * 16);
#ifdef SL_XCG
          v0 = __ldcg(p);
          v1 = __ldcg(p + 1);
#else
          v0 = __ldg(p);
          v1 = __ldg(p + 1);
#endif
        }
        b[j][nj][0] = v0.x, b[j][nj][1] = v0.y, b[j][nj][2] = v0.z, b[j][nj][3] = v0.w;
        b[j][nj][4] = v1.x, b[j][nj][5] = v1.y, b[j][nj][6] = v1.z, b[j][nj][7] = v1.w;
      }
  }
  __syncthreads();
  if constexpr (W12) {
    if (tid < T * 64 && (tid & 63) >= 1 && (tid & 63) <= ecnt) {
      const __nv_bfloat16* xk = x + (ent.x & 0xFFFE);
      for (int tok = 0; tok < M; ++tok)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su32(xq + tid * BM + tok)),
                     "l"(xk + (size_t)tok * K)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    SL_TR(1, 3);
  }
  if (XS) {
    mbar_wait(&bar[nbv], 0);
#pragma unroll
    for (int j = 0; j < KC / 8; ++j)
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        const int tok = nj * 8 + g;
        uint32_t v[4] = {0, 0, 0, 0}, w[4] = {0, 0, 0, 0};
        if (tok < M) {
          const uint32_t a = xsm + (tok * K + (warp + 8 * j) * 64 + t * 16) * 2;
          lds128(v, a);
          lds128(w, a + 16);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) b[j][nj][i] = v[i], b[j][nj][4 + i] = w[i];
      }
  }
  float acc[T][NJ][4];
#pragma unroll
  for (int i = 0; i < T * NJ; ++i)
    acc[i / NJ][i % NJ][0] = acc[i / NJ][i % NJ][1] = acc[i / NJ][i % NJ][2] = acc[i / NJ][i % NJ][3] = 0.f;
  const int L = T * KC / nbv;
#pragma unroll
  for (int tt = 0; tt < T; ++tt)
#pragma unroll
    for (int j = 0; j < KC / 8; ++j) {
      const int r = tt * KC + warp + 8 * j;
      mbar_wait(&bar[r / L], 0);
      if (tt == 0 && j == 0) {
        SL_TR(1, 4);
        SL_TR(224, 7);
      }
      if (tt == T - 1 && j == KC / 8 - 1) {
        SL_TR(1, 5);
        SL_TR(224, 8);
      }
#if OKC_NOMATH
#pragma unroll
      for (int kt = 0; kt < 4; ++kt)
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) okc::fold_mma2(acc[tt][nj], b[j][nj][2 * kt], b[j][nj][2 * kt + 1]);
      if constexpr (false) {
#else
      if constexpr (W12) {
#endif
        uint32_t l01[4], l23[4], cw[4];
        lds128(l01, wsm + r * REC + lane * 16);
        lds128(l23, wsm + r * REC + 512 + lane * 16);
        lds128(cw, wsm + r * REC + 1024 + lane * 16);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          uint32_t a[4];
#ifdef SL_W12_NODEC
          a[0] = l01[kt], a[1] = l23[kt], a[2] = cw[kt], a[3] = kw[tt];
#else
          decode_w12(a, kt < 2 ? l01[2 * kt] : l23[2 * kt - 4], kt < 2 ? l01[2 * kt + 1] : l23[2 * kt - 3], cw[kt],
                     kw[tt]);
#endif
#pragma unroll
          for (int nj = 0; nj < NJ; ++nj) mma16816(acc[tt][nj], a, b[j][nj][2 * kt], b[j][nj][2 * kt + 1]);
        }
#if OKC_NOMATH
      }
#else
      } else {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          uint32_t a[4];
          lds128(a, wsm + r * REC + kt * 512 + lane * 16);
#pragma unroll
          for (int nj = 0; nj < NJ; ++nj) mma16816(acc[tt][nj], a, b[j][nj][2 * kt], b[j][nj][2 * kt + 1]);
        }
      }
#endif
    }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  SL_TR(1, 6);
  SL_TR(224, 9);
  if constexpr (W12) {
    if (tid < T * 64) {
      const int e = tid & 63;
      const uint32_t k0 = T == 1 || (tid >> 6) == 0 ? kw[0] : kw[T - 1];
      ed[tid] = __uint_as_float(ent.y << 16) - __uint_as_float((k0 & 0xFFu) << 24);
      eodd[tid] = ent.x & 1;
#ifndef SL_W12_NOESC
      if (e >= 1 && e <= ecnt) atomicOr(emask + (tid >> 6) * 16 + (ent.x >> 16), 1ull << e);
#endif
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    SL_TR(1, 12);
  }
  __syncthreads();
  float* red = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int tt = 0; tt < T; ++tt)
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      const int c0 = nj * 8 + 2 * t, r0 = tt * 16 + g;
      float* p = red + (warp * BM) * ROWS;
      if (BM == 1) {
        if (t == 0) p[r0] = acc[tt][nj][0], p[r0 + 8] = acc[tt][nj][2];
      } else {
        p[c0 * ROWS + r0] = acc[tt][nj][0];
        p[(c0 + 1) * ROWS + r0] = acc[tt][nj][1];
        p[c0 * ROWS + r0 + 8] = acc[tt][nj][2];
        p[(c0 + 1) * ROWS + r0 + 8] = acc[tt][nj][3];
      }
    }
  __syncthreads();
  SL_TR(0, 10);
#pragma unroll
  for (int q = 0; q < (ROWS * BM + 255) / 256; ++q) {
    const int i = tid + q * 256, tok = i / ROWS, row = i % ROWS;
    if (tok < M) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += red[(w * BM + tok) * ROWS + row];
      if constexpr (W12) {
        for (unsigned long long msk = emask[row]; msk; msk &= msk - 1) {
          const int e = (row >> 4) * 64 + __ffsll((long long)msk) - 1;
          const uint32_t xw = xq[e * BM + tok];
          s += __uint_as_float(eodd[e] ? xw & 0xFFFF0000u : xw << 16) * ed[e];
        }
      }
      out[(size_t)tok * N + blockIdx.x * ROWS + row] = __float2bfloat16(s);
    }
  }
  SL_TR(0, 11);
#else
  __trap();
#endif
}
__global__ void __launch_bounds__(256, 1) sl_router1_kernel(const float* __restrict__ W,
                                                            const __nv_bfloat16* __restrict__ x,
                                                            float* __restrict__ out, int nb) {
#if SL_DEVICE_OK
  constexpr int K = 8192;
  constexpr uint32_t W_BYTES = 2 * K * 4, X_BYTES = K * 2;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  unsigned char* sm = smem_raw + ((128 - (su32(smem_raw) & 127)) & 127);
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + W_BYTES + X_BYTES);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    issue_all(bar, nb, su32(sm), reinterpret_cast<const unsigned char*>(W + (size_t)blockIdx.x * 2 * K), W_BYTES / nb);
    mbar_init(&bar[nb], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    mbar_expect_tx(&bar[nb], X_BYTES);
    bulk_load(su32(sm + W_BYTES), x, X_BYTES, &bar[nb]);
  }
  __syncthreads();
  const float* w = reinterpret_cast<const float*>(sm);
  const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(sm + W_BYTES);
  mbar_wait(&bar[nb], 0);
  float acc[2] = {0.f, 0.f};
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int k = (s * 256 + tid) * 4;
      if (s == 0 || s == 4) mbar_wait(&bar[(r * K + s * 1024) * 4 / (W_BYTES / nb)], 0);
      const float4 wv = *reinterpret_cast<const float4*>(w + r * K + k);
      const uint2 xr = *reinterpret_cast<const uint2*>(xs + k);
      const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
      const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
      acc[r] += x01.x * wv.x + x01.y * wv.y + x23.x * wv.z + x23.y * wv.w;
    }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
  for (int o = 16; o > 0; o /= 2) {
    acc[0] += __shfl_down_sync(0xffffffffu, acc[0], o);
    acc[1] += __shfl_down_sync(0xffffffffu, acc[1], o);
  }
  __syncthreads();
  float* red = reinterpret_cast<float*>(sm);
  if (lane == 0) red[warp] = acc[0], red[8 + warp] = acc[1];
  __syncthreads();
  if (tid < 2) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += red[tid * 8 + i];
    out[blockIdx.x * 2 + tid] = s;
  }
#else
  __trap();
#endif
}
template <int BM, int S, int RM = 0, int NB = 0>
__global__ void __launch_bounds__(256, S >= 16 ? 2 : 1) sl_router_kernel(const unsigned char* __restrict__ W,
                                                                         const __nv_bfloat16* __restrict__ x,
                                                                         float* __restrict__ out,
                                                                         float* __restrict__ ws, int* __restrict__ cnt,
                                                                         int M, int nb) {
#if SL_DEVICE_OK
#if OKC_NOMATH
  okc::clock_hold();
#endif
  constexpr int NJ = BM / 8;
  constexpr int REC = 4096, KC = 128 / S, K = 8192, N = 256;
  constexpr uint32_t CTA_BYTES = KC * REC;
  const int nbv = NB ? NB : nb;
  static_assert(KC % 8 == 0, "every warp takes KC / 8 chunks");
  extern __shared__ __align__(128) unsigned char smem_raw[];
  __shared__ int s_last;
  unsigned char* sm = smem_raw + ((128 - (su32(smem_raw) & 127)) & 127);
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + CTA_BYTES);
  const uint32_t wsm = su32(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x / S, split = blockIdx.x % S;
  if (tid == 0) issue_all(bar, nbv, wsm, W + ((size_t)tile * 128 + split * KC) * REC, CTA_BYTES / nbv);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  [[maybe_unused]] unsigned long long* zc = reinterpret_cast<unsigned long long*>(cnt);
  [[maybe_unused]] unsigned long long call = 0;
  if constexpr (RM == 2) {
    if (split == 0) {
      if (tid < 4 * M)
        reinterpret_cast<float4*>(out + (size_t)(tid >> 2) * N + tile * 16)[tid & 3] = make_float4(0.f, 0.f, 0.f, 0.f);
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicAdd(zc + tile, 1ull);
      }
    } else if (tid == 0) {
      call = atomicAdd(zc + 16 + tile, 1ull) / (S - 1);
    }
  }
  uint32_t b[KC / 8][NJ][8];
#pragma unroll
  for (int j = 0; j < KC / 8; ++j)
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      const int tok = nj * 8 + g;
      uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
      if (tok < M) {
        const uint4* p =
            reinterpret_cast<const uint4*>(x + (size_t)tok * K + (split * KC + warp + 8 * j) * 64 + t * 16);
        v0 = __ldg(p);
        v1 = __ldg(p + 1);
      }
      b[j][nj][0] = v0.x, b[j][nj][1] = v0.y, b[j][nj][2] = v0.z, b[j][nj][3] = v0.w;
      b[j][nj][4] = v1.x, b[j][nj][5] = v1.y, b[j][nj][6] = v1.z, b[j][nj][7] = v1.w;
    }
  __syncthreads();
  float acc[2][NJ][4];
#pragma unroll
  for (int i = 0; i < 2 * NJ; ++i)
    acc[i / NJ][i % NJ][0] = acc[i / NJ][i % NJ][1] = acc[i / NJ][i % NJ][2] = acc[i / NJ][i % NJ][3] = 0.f;
  const int L = KC / nbv;
#pragma unroll
  for (int j = 0; j < KC / 8; ++j) {
    const int r = warp + 8 * j;
    mbar_wait(&bar[r / L], 0);
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
#if OKC_NOMATH
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        okc::fold_mma2(acc[0][nj], b[j][nj][2 * kt], b[j][nj][2 * kt + 1]);
        okc::fold_mma2(acc[1][nj], b[j][nj][2 * kt], b[j][nj][2 * kt + 1]);
      }
#else
      uint32_t ah[4], al[4];
      lds128(ah, wsm + r * REC + kt * 512 + lane * 16);
      lds128(al, wsm + r * REC + 2048 + kt * 512 + lane * 16);
#pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        mma16816(acc[0][nj], ah, b[j][nj][2 * kt], b[j][nj][2 * kt + 1]);
        mma16816(acc[1][nj], al, b[j][nj][2 * kt], b[j][nj][2 * kt + 1]);
      }
#endif
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();
  float* red = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int nj = 0; nj < NJ; ++nj) {
    const int c0 = nj * 8 + 2 * t;
    float* p = red + warp * BM * 16;
    p[c0 * 16 + g] = acc[0][nj][0] + acc[1][nj][0];
    p[(c0 + 1) * 16 + g] = acc[0][nj][1] + acc[1][nj][1];
    p[c0 * 16 + g + 8] = acc[0][nj][2] + acc[1][nj][2];
    p[(c0 + 1) * 16 + g + 8] = acc[0][nj][3] + acc[1][nj][3];
  }
  if constexpr (RM >= 2) {
    if (RM == 2 && split != 0 && tid == 0) {
      unsigned long long v;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zc + tile) : "memory");
      } while (v <= call);
    }
    __syncthreads();
    if (tid < 4 * M) {
      const int tok = tid >> 2, r4 = (tid & 3) * 4;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float4 a = *reinterpret_cast<const float4*>(red + w * BM * 16 + tok * 16 + r4);
        v.x += a.x;
        v.y += a.y;
        v.z += a.z;
        v.w += a.w;
      }
      red_add_v4(out + (size_t)tok * N + tile * 16 + r4, v);
    }
    return;
  }
  __syncthreads();
  float* part = ws + (size_t)(tile * S + split) * BM * 16;
#pragma unroll
  for (int q = 0; q < (16 * BM + 255) / 256; ++q) {
    const int i = tid + q * 256;
    if (i < 16 * M) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += red[w * BM * 16 + i];
      part[i] = s;
    }
  }
  if constexpr (RM == 1) return;
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(cnt + tile, 1) == S - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid == 0) cnt[tile] = 0;
  const float* base = ws + (size_t)tile * S * BM * 16;
#pragma unroll
  for (int q = 0; q < (16 * BM + 255) / 256; ++q) {
    const int i = tid + q * 256;
    if (i < 16 * M) {
      float v[S];
#pragma unroll
      for (int sp = 0; sp < S; ++sp) v[sp] = __ldcg(base + (size_t)sp * BM * 16 + i);
      float s = 0.f;
#pragma unroll
      for (int sp = 0; sp < S; ++sp) s += v[sp];
      out[(size_t)(i >> 4) * N + tile * 16 + (i & 15)] = s;
    }
  }
#else
  __trap();
#endif
}
template <int M, int NT>
__global__ void __launch_bounds__(NT, 1) sl_routerm_kernel(const float* __restrict__ W,
                                                           const __nv_bfloat16* __restrict__ x,
                                                           float* __restrict__ out, int nb) {
#if SL_DEVICE_OK
  constexpr int K = 8192, NS = K / 4 / NT, NW = NT / 32;
  constexpr uint32_t W_BYTES = 2 * K * 4, X_BYTES = M * K * 2;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  unsigned char* sm = smem_raw + ((128 - (su32(smem_raw) & 127)) & 127);
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + W_BYTES + X_BYTES);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t piece = W_BYTES / nb;
  if (tid == 0) {
    issue_all(bar, nb, su32(sm), reinterpret_cast<const unsigned char*>(W + (size_t)blockIdx.x * 2 * K), piece);
    for (int q = 0; q < 4; ++q) mbar_init(&bar[nb + q], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int q = 0; q < 4; ++q) {
      mbar_expect_tx(&bar[nb + q], M * K / 2);
      for (int t = 0; t < M; ++t)
        bulk_load(su32(sm + W_BYTES + t * K * 2 + q * K / 2), x + (size_t)t * K + q * K / 4, K / 2, &bar[nb + q]);
    }
  }
  __syncthreads();
  const float* w = reinterpret_cast<const float*>(sm);
  const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(sm + W_BYTES);
  float acc[2][M];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int t = 0; t < M; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      const int k = (s * NT + tid) * 4;
      if (r == 0 && (s * NT * 4) % (K / 4) == 0) mbar_wait(&bar[nb + s * NT * 4 / (K / 4)], 0);
      mbar_wait(&bar[(r * K + s * NT * 4) * 4 / piece], 0);
      const float4 wv = *reinterpret_cast<const float4*>(w + r * K + k);
#pragma unroll
      for (int t = 0; t < M; ++t) {
        const uint2 xr = *reinterpret_cast<const uint2*>(xs + t * K + k);
        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
        const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
        acc[r][t] += x01.x * wv.x + x01.y * wv.y + x23.x * wv.z + x23.y * wv.w;
      }
    }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int t = 0; t < M; ++t)
#pragma unroll
      for (int o = 16; o > 0; o /= 2) acc[r][t] += __shfl_down_sync(0xffffffffu, acc[r][t], o);
  __syncthreads();
  float* red = reinterpret_cast<float*>(sm);
  if (lane == 0)
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int t = 0; t < M; ++t) red[warp * 2 * M + r * M + t] = acc[r][t];
  __syncthreads();
  if (tid < 2 * M) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) s += red[i * 2 * M + tid];
    out[(tid % M) * 256 + blockIdx.x * 2 + tid / M] = s;
  }
#else
  __trap();
#endif
}
template <typename Kern>
void launch_pdl(Kern kern, dim3 grid, size_t smem, const void* W, const void* x, void* out, int M, int N, int nb,
                const uint32_t* ktab = nullptr, const uint2* esc = nullptr) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<const unsigned char*>(W),
                                    static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), M, N, nb,
                                    ktab, esc));
}
#ifdef SL_DEV
__global__ void __launch_bounds__(256) sl_zero_kernel(float4* __restrict__ out, int n4) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += gridDim.x * 256) out[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
#endif
}
void sl_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t t, int64_t nb) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  const int bm = M <= 1 ? 1 : M <= 8 ? 8 : M <= 16 ? 16 : 32;
  const bool xs = nb >= 100;
  nb %= 100;
  TORCH_CHECK(M <= 32 && N % (16 * t) == 0 && (t * (K / 64)) % nb == 0 && nb <= 16, "sl_fwd: shape");
#define SL_CASE(BM_, T_, KC_, XS_)                                                                                  \
  if (bm == BM_ && t == T_ && K == KC_ * 64 && xs == XS_) {                                                        \
    sl::launch_pdl(sl::sl_kernel<BM_, T_, KC_, XS_>, dim3(N / (16 * T_)),                                         \
                   (size_t)T_ * KC_ * 2048 + (XS_ ? BM_ * KC_ * 128 : 0) + 128 + 17 * 8, W.data_ptr(), x.data_ptr(), \
                   out.data_ptr(), M, N, (int)nb);                                                                  \
    return;                                                                                                         \
  }
#define SL_BM(T_, KC_, XS_) SL_CASE(1, T_, KC_, XS_) SL_CASE(8, T_, KC_, XS_) SL_CASE(16, T_, KC_, XS_) \
  SL_CASE(32, T_, KC_, XS_)
#ifndef SL_NBC_OFF
  if (nb == 8 && t == 1 && K == 4096 && !xs && (bm == 1 || bm == 8)) {
    sl::launch_pdl(bm == 1 ? sl::sl_kernel<1, 1, 64, false, false, 8> : sl::sl_kernel<8, 1, 64, false, false, 8>,
                   dim3(N / 16), (size_t)64 * 2048 + 128 + 17 * 8, W.data_ptr(), x.data_ptr(), out.data_ptr(), M, N,
                   (int)nb);
    return;
  }
#endif
  SL_CASE(1, 1, 64, false) SL_CASE(8, 1, 64, false)
  SL_CASE(1, 2, 16, false)
#ifdef SL_DEV
  SL_BM(4, 16, false) SL_BM(2, 16, false)
  SL_BM(4, 16, true) SL_CASE(1, 2, 16, true) SL_CASE(8, 2, 16, true) SL_CASE(16, 2, 16, true)
  SL_CASE(1, 2, 12, false) SL_CASE(8, 2, 12, false) SL_CASE(1, 1, 48, false) SL_CASE(8, 1, 48, false)
#endif
#undef SL_BM
#undef SL_CASE
  TORCH_CHECK(false, "sl_fwd: unsupported (m, t, K)");
}
#ifdef SL_DEV
void sl12_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ktab, torch::Tensor esc, int64_t t,
              int64_t nb) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  const int bm = M <= 1 ? 1 : 8;
  TORCH_CHECK(M <= 8 && N % (16 * t) == 0 && (t * (K / 64)) % nb == 0 && nb <= 16 && ktab.numel() >= N / 16 &&
              esc.numel() >= (int64_t)N / 16 * 128, "sl12_fwd: shape");
  const uint32_t* kt = reinterpret_cast<const uint32_t*>(ktab.data_ptr<int>());
  const uint2* es = reinterpret_cast<const uint2*>(esc.data_ptr<int>());
#define SL12_CASE(BM_, T_, KC_)                                                                                    \
  if (bm == BM_ && t == T_ && K == KC_ * 64) {                                                                     \
    sl::launch_pdl(sl::sl_kernel<BM_, T_, KC_, false, true>, dim3(N / (16 * T_)),                                  \
                   (size_t)T_ * KC_ * 1536 + T_ * (128 + 64 * BM_ * 4 + 512) + 128 + 17 * 8, W.data_ptr(), x.data_ptr(), \
                   out.data_ptr(), M, N, (int)nb, kt, es);                                                           \
    return;                                                                                                          \
  }
  SL12_CASE(1, 1, 64) SL12_CASE(8, 1, 64)
  SL12_CASE(1, 2, 16) SL12_CASE(8, 2, 16)
#undef SL12_CASE
  TORCH_CHECK(false, "sl12_fwd: unsupported (m, t, K)");
}
#endif
void sl_router1_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t nb) {
  TORCH_CHECK(x.size(0) == 1 && x.size(1) == 8192 && W.size(0) == 256 && (nb == 1 || nb == 2 || nb == 4),
              "sl_router1_fwd: shape");
  auto kern = sl::sl_router1_kernel;
  const size_t smem = 2 * 8192 * 4 + 8192 * 2 + 128 + 8 * 8;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, W.data_ptr<float>(),
                                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(),
                                    (int)nb));
}
void sl_router_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t s,
                   int64_t nb) {
  const int M = x.size(0);
  const int bm = M <= 8 ? 8 : M <= 16 ? 16 : 32;
  TORCH_CHECK(M >= 2 && M <= 32 && x.size(1) == 8192 && out.size(1) == 256 && (128 / s) % nb == 0 &&
              ws.numel() >= 16 * s * 32 * 16 && cnt.numel() >= 64, "sl_router_fwd: shape");
#ifdef SL_NBCR
#define SLR_KERN(BM_, S_) (nb == 4 ? sl::sl_router_kernel<BM_, S_, 2, 4> : sl::sl_router_kernel<BM_, S_, 2>)
#else
#define SLR_KERN(BM_, S_) sl::sl_router_kernel<BM_, S_, 2>
#endif
#define SLR_CASE(BM_, S_)                                                                                         \
  if (bm == BM_ && s == S_) {                                                                                     \
    auto kern = SLR_KERN(BM_, S_);                                                                                \
    const size_t smem = (size_t)(128 / S_) * 4096 + 128 + 16 * 8;                                                 \
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));            \
    cudaLaunchConfig_t cfg = {};                                                                                  \
    cfg.gridDim = dim3(16 * S_);                                                                                  \
    cfg.blockDim = dim3(256);                                                                                     \
    cfg.dynamicSmemBytes = smem;                                                                                  \
    cfg.stream = at::cuda::getCurrentCUDAStream();                                                                \
    cudaLaunchAttribute attr[1];                                                                                  \
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;                                              \
    attr[0].val.programmaticStreamSerializationAllowed = 1;                                                       \
    cfg.attrs = attr;                                                                                             \
    cfg.numAttrs = 1;                                                                                             \
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<const unsigned char*>(W.data_ptr()),                 \
                                      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), \
                                      ws.data_ptr<float>(), cnt.data_ptr<int>(), M, (int)nb));                     \
    return;                                                                                                       \
  }
  SLR_CASE(8, 8) SLR_CASE(16, 8) SLR_CASE(32, 8)
#undef SLR_CASE
#undef SLR_KERN
  TORCH_CHECK(false, "sl_router_fwd: unsupported (m, s)");
}
#ifdef SL_DEV
void sl_router_dev_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                       int64_t s, int64_t nb, int64_t rm) {
  const int M = x.size(0);
  const int bm = M <= 8 ? 8 : M <= 16 ? 16 : 32;
  TORCH_CHECK(M >= 2 && M <= 32 && x.size(1) == 8192 && out.size(1) == 256 && (128 / s) % nb == 0 &&
              ws.numel() >= 16 * s * 32 * 16 && cnt.numel() >= 64 && rm >= 0 && rm <= 4, "sl_router_dev_fwd: shape");
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  if (rm == 3) {
    cudaLaunchConfig_t zc = {};
    zc.gridDim = dim3((M * 64 + 255) / 256);
    zc.blockDim = dim3(256);
    zc.stream = at::cuda::getCurrentCUDAStream();
    zc.attrs = attr;
    zc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&zc, sl::sl_zero_kernel, reinterpret_cast<float4*>(out.data_ptr<float>()),
                                      M * 64));
  }
#define SLRD_CASE(BM_, S_, RM_)                                                                                   \
  if (bm == BM_ && s == S_ && rm == RM_) {                                                                        \
    auto kern = sl::sl_router_kernel<BM_, S_, RM_>;                                                               \
    const size_t smem = (size_t)(128 / S_) * 4096 + 128 + 16 * 8;                                                 \
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));            \
    cudaLaunchConfig_t cfg = {};                                                                                  \
    cfg.gridDim = dim3(16 * S_);                                                                                  \
    cfg.blockDim = dim3(256);                                                                                     \
    cfg.dynamicSmemBytes = smem;                                                                                  \
    cfg.stream = at::cuda::getCurrentCUDAStream();                                                                \
    cfg.attrs = attr;                                                                                             \
    cfg.numAttrs = 1;                                                                                             \
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<const unsigned char*>(W.data_ptr()),                 \
                                      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), \
                                      ws.data_ptr<float>(), cnt.data_ptr<int>(), M, (int)nb));                     \
    return;                                                                                                       \
  }
#define SLRD_RM(BM_, S_) SLRD_CASE(BM_, S_, 0) SLRD_CASE(BM_, S_, 1) SLRD_CASE(BM_, S_, 2) SLRD_CASE(BM_, S_, 3) \
  SLRD_CASE(BM_, S_, 4)
  SLRD_RM(8, 8) SLRD_RM(16, 8) SLRD_RM(32, 8) SLRD_RM(8, 16) SLRD_RM(16, 16) SLRD_RM(32, 16)
#undef SLRD_RM
#undef SLRD_CASE
  TORCH_CHECK(false, "sl_router_dev_fwd: unsupported (m, s, rm)");
}
#endif
void sl_routerm_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t nb, int64_t nt) {
  const int M = x.size(0);
  TORCH_CHECK(M >= 2 && M <= 8 && x.size(1) == 8192 && W.size(0) == 256 && out.size(1) == 256 &&
                  (nb == 1 || nb == 2 || nb == 4 || nb == 8) && (nt == 256 || nt == 512),
              "sl_routerm_fwd: shape");
#define SLM_CASE(M_, NT_)                                                                                         \
  if (M == M_ && nt == NT_) {                                                                                     \
    auto kern = sl::sl_routerm_kernel<M_, NT_>;                                                                   \
    const size_t smem = 2 * 8192 * 4 + (size_t)M_ * 8192 * 2 + 128 + 12 * 8;                                     \
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));            \
    cudaLaunchConfig_t cfg = {};                                                                                  \
    cfg.gridDim = dim3(128);                                                                                      \
    cfg.blockDim = dim3(NT_);                                                                                     \
    cfg.dynamicSmemBytes = smem;                                                                                  \
    cfg.stream = at::cuda::getCurrentCUDAStream();                                                                \
    cudaLaunchAttribute attr[1];                                                                                  \
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;                                              \
    attr[0].val.programmaticStreamSerializationAllowed = 1;                                                       \
    cfg.attrs = attr;                                                                                             \
    cfg.numAttrs = 1;                                                                                             \
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, W.data_ptr<float>(),                                            \
                                      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), \
                                      (int)nb));                                                                  \
    return;                                                                                                       \
  }
#ifdef SL_DEV
  SLM_CASE(2, 256) SLM_CASE(3, 256) SLM_CASE(4, 256) SLM_CASE(5, 256) SLM_CASE(6, 256) SLM_CASE(7, 256)
  SLM_CASE(8, 256)
  SLM_CASE(2, 512) SLM_CASE(3, 512) SLM_CASE(4, 512) SLM_CASE(5, 512) SLM_CASE(6, 512) SLM_CASE(7, 512)
  SLM_CASE(8, 512)
#endif
#undef SLM_CASE
  TORCH_CHECK(false, "sl_routerm_fwd: unsupported (m, nt)");
}
#ifdef SL_TRACE
torch::Tensor sl_trace_read(int64_t n) {
  auto t = torch::empty({n, 16}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr(), sl::sl_trace_buf, (size_t)n * 128));
  auto z = torch::zeros({n, 16}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(sl::sl_trace_buf, z.data_ptr(), (size_t)n * 128));
  return t;
}
#endif
#include <cuda.h>
#include <cudaTypedefs.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define GW_DEVICE_OK 0
#else
#define GW_DEVICE_OK 1
#endif
#ifndef GW_PREF_MAX
#define GW_PREF_MAX 16
#endif
#ifndef GW_PF_MUL
#define GW_PF_MUL 1
#endif
namespace gw {
constexpr int BK = 64;
constexpr int WT = 64 * 128;
constexpr int NTHR = 256;
__host__ __device__ constexpr int xe_words(int bm) { return (65 * bm + 1) & ~1; }
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
#if GW_DEVICE_OK
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
#if OKC_NOWCOPY
  okc::complete_tx(su32(bar), bytes);
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   su32(dst)),
               "l"(src), "r"(bytes), "r"(su32(bar))
               : "memory");
#endif
}
#ifdef GW_TRACE
__device__ unsigned long long gw_trace_buf[1024 * 16];
__device__ __forceinline__ unsigned long long gw_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define GW_TR(cond, slot, v) \
  if (cond) gw_trace_buf[blockIdx.x * 16 + (slot)] = (v)
#else
#define GW_TR(cond, slot, v) ((void)0)
#endif
#ifdef GW_CLK
__device__ unsigned long long gw_clk_buf[1024 * 2];
__device__ __forceinline__ unsigned long long gw_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#endif
__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_load_3d(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
          su32(dst)),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(bar))
      : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          su32(dst)),
      "l"(map), "r"(c0), "r"(c1), "r"(su32(bar))
      : "memory");
}
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
#ifdef GW_CL
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ float4 ld_dsmem(const void* p, int rank) {
  uint32_t r;
  float4 v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(su32(p)), "r"(rank));
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(r)
               : "memory");
  return v;
}
#endif
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async(uint32_t dst, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar)
               : "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void wgmma_n8(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n256(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
                 "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
                 "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
                 "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
                 "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
                 "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
                 "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
                 "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
                 "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
               : "l"(da), "l"(db), "r"(1));
}
template <int BM>
__device__ __forceinline__ void wgmma_bm(float* d, uint64_t da, uint64_t db) {
#if OKC_NOMATH
#pragma unroll
  for (int i = 0; i < BM / 2; ++i) asm volatile("" : "+f"(d[i]) : "l"(db));
  return;
#endif
  if constexpr (BM == 8) wgmma_n8(d, da, db);
  else if constexpr (BM == 16) wgmma_n16(d, da, db);
  else if constexpr (BM == 32) wgmma_n32(d, da, db);
  else if constexpr (BM == 64) wgmma_n64(d, da, db);
  else if constexpr (BM == 128) wgmma_n128(d, da, db);
  else wgmma_n256(d, da, db);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void wgmma_rs_n8(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_rs_n16(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, "
               "p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_rs_n32(float* d, const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <int BM>
__device__ __forceinline__ void wgmma_rs_bm(float* d, const uint32_t (&a)[4], uint64_t db) {
  if constexpr (BM == 8) wgmma_rs_n8(d, a, db);
  else if constexpr (BM == 16) wgmma_rs_n16(d, a, db);
  else wgmma_rs_n32(d, a, db);
}
__device__ __forceinline__ void lds128(uint32_t (&v)[4], uint32_t addr) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}
__device__ __forceinline__ void stmatrix_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1)
               : "memory");
}
__device__ __forceinline__ uint4 lds128_t(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
template <int ID, int N>
__device__ __forceinline__ void bar_sync_n() {
  asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(N) : "memory");
}
template <int NT>
__device__ __forceinline__ void stage_copy_out(uint32_t tile, __nv_bfloat16* __restrict__ out, int rb, int ti, int M,
                                               int N, int sh) {
  constexpr int R = 1024 / NT;
  uint4 v[R];
  int tok[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int q = ti + r * NT;
    tok[r] = q >> 3;
    const int col = tok[r] + (tok[r] >= 64 ? sh : 0);
    v[r] = lds128_t(tile + col * 144 + (q & 7) * 16);
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
    if (tok[r] < M) *reinterpret_cast<uint4*>(out + (size_t)tok[r] * N + rb * 64 + (((ti + r * NT) & 7) << 3)) = v[r];
}
__device__ __forceinline__ void decode_w12(uint32_t (&a)[4], uint32_t L0, uint32_t L1, uint32_t C, uint32_t K) {
  const uint32_t h0 = ((C & 0x07070707u) + K) | ((C << 4) & 0x80808080u);
  const uint32_t h1 = (((C >> 4) & 0x07070707u) + K) | (C & 0x80808080u);
  a[0] = __byte_perm(L0, h0, 0x5140);
  a[1] = __byte_perm(L0, h0, 0x7362);
  a[2] = __byte_perm(L1, h1, 0x5140);
  a[3] = __byte_perm(L1, h1, 0x7362);
}
#endif
template <int BM>
__device__ __forceinline__ void store_out(const float (&acc)[BM / 2], __nv_bfloat16* __restrict__ out, int rb, int t,
                                          int M, int N, int sh = 0, int jlo = 0, int jhi = BM / 8) {
#if GW_DEVICE_OK
  const int w = t >> 5, l = t & 31, g = l >> 2, odd = g & 1;
#ifdef GW_EPI8
  const int hi = (g >> 1) & 1, cb = rb * 64 + w * 16 + (g & 4) + 8 * hi;
#pragma unroll
  for (int j = 0; j < BM / 8; ++j) {
    uint32_t pr[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float v0 = acc[4 * j + 2 * h], v1 = acc[4 * j + 2 * h + 1];
      const float o = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
      pr[h] = odd ? pack_bf16x2(o, v1) : pack_bf16x2(v0, o);
    }
    const uint32_t q = __shfl_xor_sync(0xffffffffu, hi ? pr[0] : pr[1], 8);
    const uint2 v = hi ? make_uint2(q, pr[1]) : make_uint2(pr[0], q);
    const int c = 8 * j + 2 * (l & 3) + odd;
    const int tok = 8 * j >= BM / 2 ? c - sh : c;
    if (j >= jlo && j < jhi && tok < M && (8 * j < BM / 2 || tok >= BM / 2))
      *reinterpret_cast<uint2*>(out + (size_t)tok * N + cb) = v;
  }
  return;
#endif
  const int r0 = rb * 64 + w * 16 + (g & ~1);
#pragma unroll
  for (int j = 0; j < BM / 8; ++j) {
    if (j < jlo || j >= jhi) continue;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float v0 = acc[4 * j + 2 * h], v1 = acc[4 * j + 2 * h + 1];
      const float o = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
      const int c = 8 * j + 2 * (l & 3) + odd;
      const int tok = 8 * j >= BM / 2 ? c - sh : c;
      const uint32_t pr = odd ? pack_bf16x2(o, v1) : pack_bf16x2(v0, o);
      if (tok < M && (8 * j < BM / 2 || tok >= BM / 2))
        *reinterpret_cast<uint32_t*>(out + (size_t)tok * N + r0 + 8 * h) = pr;
    }
  }
#endif
}
template <int BMC>
__device__ __forceinline__ void store_out_wg(const float (&acc)[BMC / 2], __nv_bfloat16* __restrict__ out, int rb,
                                             int t, int M, int N, int tok0, int cmin) {
#if GW_DEVICE_OK
  const int w = t >> 5, l = t & 31, g = l >> 2, odd = g & 1;
  const int r0 = rb * 64 + w * 16 + (g & ~1);
#pragma unroll
  for (int j = 0; j < BMC / 8; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float v0 = acc[4 * j + 2 * h], v1 = acc[4 * j + 2 * h + 1];
      const float o = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
      const int c = 8 * j + 2 * (l & 3) + odd, tok = tok0 + c;
      const uint32_t pr = odd ? pack_bf16x2(o, v1) : pack_bf16x2(v0, o);
      if (c >= cmin && tok < M) *reinterpret_cast<uint32_t*>(out + (size_t)tok * N + r0 + 8 * h) = pr;
    }
  }
#endif
}
template <int BM, int KS, int SW, int SPLIT, int NC = 1, bool X3 = false, int WSW = 0, bool FS = false,
          bool RS = false, int CL = 0, int EP = 0>
__global__ void __launch_bounds__(128 * (1 + NC), 1) gw_kernel(const __grid_constant__ CUtensorMap tmx,
                                                     const unsigned char* __restrict__ wp,
                                                     __nv_bfloat16* __restrict__ out, float4* __restrict__ ws,
                                                     unsigned* __restrict__ cnt, int M, int N, int K, int skew,
                                                     int pollb) {
#if GW_DEVICE_OK
  constexpr int XB = BM * 128;
  constexpr int WTS = FS ? 2 * WT : WT;
  constexpr int ST = KS * (WTS + XB);
  constexpr bool HALVES = BM >= 64;
  const int sh = HALVES ? BM - M : 0;
  static_assert(NC == 1 || (NC == 2 && (HALVES || FS)), "two consumer warpgroups take one x box each");
  static_assert(!FS || NC == 2, "FS: one consumer warpgroup per 64-row half of the W tile");
  static_assert(!(EP & 8) || (EP & 2), "EP bit 3 modifies the ramp");
  static_assert(EP == 0 || (BM == 128 && NC == 1 && SPLIT == 1 && !X3 && WSW == 0 && !FS && !RS && CL == 0 &&
                            BM * 144 <= KS * (WT + BM * 128)),
                "EP: BM 128, one consumer warpgroup, split 1, one ring, the tile fits the first stage");
  constexpr int BMC = FS ? BM : BM / NC;
  constexpr int NA = BMC / 2;
  constexpr int NQ = BMC / 8;
  constexpr int NCT = 128 * NC;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  constexpr int NWS = WSW > 0 ? WSW : SW;
  unsigned char* wbuf = smem;
  unsigned char* xbuf = wbuf + NWS * KS * WTS;
  uint64_t* full = reinterpret_cast<uint64_t*>(xbuf + SW * KS * XB);
  uint64_t* empty = full + SW;
  [[maybe_unused]] uint64_t* fullw = empty + SW;
  [[maybe_unused]] uint64_t* emptyw = fullw + WSW;
  [[maybe_unused]] uint64_t* rbar = emptyw + WSW;
  [[maybe_unused]] float4* rbuf =
      reinterpret_cast<float4*>((reinterpret_cast<uintptr_t>(rbar + 1) + 127) & ~static_cast<uintptr_t>(127));
  const int tid = threadIdx.x;
#ifdef GW_TRACE
  if (tid == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    gw_trace_buf[blockIdx.x * 16] = smid;
    gw_trace_buf[blockIdx.x * 16 + 1] = gw_now();
  }
#endif
#ifdef GW_CLK
  const unsigned long long clk0 = clock64(), gt0 = gw_gtime();
#define GW_CLK_END()                                                                        \
  if (tc == 0) {                                                                            \
    gw_clk_buf[blockIdx.x * 2] = clock64() - clk0;                                          \
    gw_clk_buf[blockIdx.x * 2 + 1] = gw_gtime() - gt0;                                      \
  }
#else
#define GW_CLK_END()
#endif
  const int rb = blockIdx.x / SPLIT, sp = blockIdx.x % SPLIT;
  const int KB = K / BK, NU = KB / KS, base = (NU - skew) / SPLIT;
  const int kb0 = sp * base * KS, nst = sp == SPLIT - 1 ? NU - sp * base : base;
#ifdef L2PF_BULK
  if (tid == 0) prefetch_l2(wp + ((size_t)rb * KB + kb0) * WTS, (uint32_t)(min(nst, SW * GW_PF_MUL) * KS * WT));
#elif defined(L2PF_LSU)
  for (int l = tid; l < min(nst, SW * GW_PF_MUL) * KS * WT / 128; l += NTHR)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(wp + ((size_t)rb * KB + kb0) * WTS + (size_t)l * 128));
#endif
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], NC);
    }
    for (int s = 0; s < WSW; ++s) {
      mbar_init(&fullw[s], 1);
      mbar_init(&emptyw[s], NC);
    }
    if constexpr (CL == 4) mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (EP & 2) {
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      const unsigned char* src0 = wp + ((size_t)rb * KB + kb0) * WTS;
      const int n0 = min(nst, SW);
      auto issue_w = [&](int i) {
        mbar_expect_tx(&full[i], (uint32_t)ST);
        bulk_load(wbuf + i * KS * WTS, src0 + (size_t)i * KS * WTS, (uint32_t)(KS * WTS), &full[i]);
      };
      auto issue_x = [&](int i) {
#pragma unroll
        for (int kb = 0; kb < KS; ++kb) {
          tma_load_2d(xbuf + (i * KS + kb) * XB, &tmx, (kb0 + i * KS + kb) * BK, 0, &full[i]);
          tma_load_2d(xbuf + (i * KS + kb) * XB + XB / 2, &tmx, (kb0 + i * KS + kb) * BK, M - BM / 2, &full[i]);
        }
      };
      if constexpr (EP & 8) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        issue_w(0);
      } else {
        issue_w(0);
        asm volatile("griddepcontrol.wait;" ::: "memory");
      }
      issue_x(0);
#pragma unroll 1
      for (int i = 1; i < n0; ++i) {
        issue_w(i);
        issue_x(i);
      }
    }
  }
  __syncthreads();
  if constexpr (CL == 4 && SPLIT > 1) {
    if (tid == 0)
      mbar_expect_tx(rbar, (uint32_t)((SPLIT - 1) * ((sp + 1) * (BM / NC / 8) / SPLIT - sp * (BM / NC / 8) / SPLIT) *
                                      128 * NC * 16));
    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if constexpr (WSW > 0) {
    if (tid == 0) {
      const unsigned char* src = wp + ((size_t)rb * KB + kb0) * WTS;
      for (int i = 0; i < nst; ++i) {
        const int s = i % WSW;
        if (i >= WSW) mbar_wait(&emptyw[s], (uint32_t)((i / WSW - 1) & 1));
        mbar_expect_tx(&fullw[s], (uint32_t)(KS * WTS));
        bulk_load(wbuf + s * KS * WTS, src + (size_t)i * KS * WTS, (uint32_t)(KS * WTS), &fullw[s]);
      }
    } else if (tid == 32) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < nst; ++i) {
        const int s = i % SW;
        if (i >= SW) mbar_wait(&empty[s], (uint32_t)((i / SW - 1) & 1));
#ifdef GW_NO_XLD
        mbar_arrive(&full[s]);
#else
        mbar_expect_tx(&full[s], (uint32_t)(KS * XB));
#pragma unroll
        for (int kb = 0; kb < (X3 ? 0 : KS); ++kb) {
          tma_load_2d(xbuf + (s * KS + kb) * XB, &tmx, (kb0 + i * KS + kb) * BK, 0, &full[s]);
          if constexpr (HALVES)
            tma_load_2d(xbuf + (s * KS + kb) * XB + XB / 2, &tmx, (kb0 + i * KS + kb) * BK, M - BM / 2, &full[s]);
        }
        if constexpr (X3) tma_load_3d(xbuf + s * KS * XB, &tmx, 0, 0, kb0 + i * KS, &full[s]);
#endif
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    if (tid < 128) return;
  }
  if (tid < 128) {
    if (tid == 0) {
      if constexpr (!(EP & 2)) {
        asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
        asm volatile("griddepcontrol.wait;" ::: "memory");
      }
      GW_TR(true, 2, gw_now());
#ifdef GW_TRACE
      unsigned long long pw = 0;
#endif
      const unsigned char* src = wp + ((size_t)rb * KB + kb0) * WTS;
      for (int i = (EP & 2) ? min(nst, SW) : 0; i < nst; ++i) {
        const int s = i % SW;
#ifdef GW_TRACE
        const unsigned long long ta = gw_now();
#endif
        if (i >= SW) mbar_wait(&empty[s], (uint32_t)((i / SW - 1) & 1));
#ifdef GW_TRACE
        if (i >= SW) pw += gw_now() - ta;
#endif
#ifdef GW_NO_XLD
        mbar_expect_tx(&full[s], (uint32_t)(KS * WTS));
        bulk_load(wbuf + s * KS * WTS, src + (size_t)i * KS * WTS, (uint32_t)(KS * WTS), &full[s]);
#pragma unroll
        for (int kb = 0; kb < 0; ++kb) {
#else
        mbar_expect_tx(&full[s], (uint32_t)ST);
        bulk_load(wbuf + s * KS * WTS, src + (size_t)i * KS * WTS, (uint32_t)(KS * WTS), &full[s]);
#pragma unroll
        for (int kb = 0; kb < (X3 ? 0 : KS); ++kb) {
#endif
          tma_load_2d(xbuf + (s * KS + kb) * XB, &tmx, (kb0 + i * KS + kb) * BK, 0, &full[s]);
          if constexpr (HALVES)
            tma_load_2d(xbuf + (s * KS + kb) * XB + XB / 2, &tmx, (kb0 + i * KS + kb) * BK, M - BM / 2, &full[s]);
        }
        if constexpr (X3) tma_load_3d(xbuf + s * KS * XB, &tmx, 0, 0, kb0 + i * KS, &full[s]);
      }
      GW_TR(true, 3, gw_now());
      GW_TR(true, 4, pw);
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#ifdef GW_CL
    if constexpr (CL > 0 && CL < 4) {
      __syncwarp();
      cl_arrive();
      cl_wait();
      cl_arrive();
      cl_wait();
    }
#endif
    if constexpr (EP & 1) {
      __syncwarp();
      bar_sync_n<0, 256>();
      stage_copy_out<256>(su32(smem), out, rb, tid, M, N, sh);
    }
    return;
  }
  const int tc = tid - 128, wg = NC > 1 ? tc >> 7 : 0, t = NC > 1 ? tc & 127 : tc;
  float acc[NA];
#pragma unroll
  for (int j = 0; j < NA; ++j) acc[j] = 0.f;
  constexpr int NP = SPLIT > 1 ? SPLIT - 1 : 1;
  constexpr bool PREF = NP * NQ <= GW_PREF_MAX;
  float4 part[PREF ? NP : 1][PREF ? NQ : 1];
  float4* slots = ws + (size_t)rb * NP * NQ * NCT + tc;
#ifdef GW_NOX
  const int ipoll = -1;
#else
  const int ipoll = SPLIT > 1 && sp == SPLIT - 1 && !RS && CL == 0 ? max(0, nst - 1 - pollb) : -1;
#endif
  int ps = 0, psw = 0;
#ifdef GW_TRACE
  unsigned long long cw = 0, cf = 0, cl = 0;
#endif
  for (int i = 0; i < nst; ++i) {
    const int s = i % SW, sw_ = WSW > 0 ? i % (WSW > 0 ? WSW : 1) : s;
#ifdef GW_TRACE
    const unsigned long long ta = gw_now();
#endif
    if constexpr (WSW > 0) mbar_wait(&fullw[sw_], (uint32_t)((i / (WSW > 0 ? WSW : 1)) & 1));
    mbar_wait(&full[s], (uint32_t)((i / SW) & 1));
#ifdef GW_TRACE
    cl = gw_now();
    cw += cl - ta;
    cf = i == 0 ? cl : cf;
#endif
    const uint32_t a0 = su32(wbuf + sw_ * KS * WTS) + (FS ? wg * WT : 0),
                   b0 = su32(xbuf + s * KS * XB) + (FS ? 0 : wg * BMC * 128);
    wg_fence();
#ifndef GW_NO_MMA
#pragma unroll
    for (int kb = 0; kb < KS; ++kb)
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16)
        wgmma_bm<BMC>(acc, make_desc(a0 + kb * WTS + k16 * 32), make_desc(b0 + kb * XB + k16 * 32));
#endif
    wg_commit();
    if (SPLIT > 1 && i == ipoll) {
      if (tc == 0) {
        unsigned v;
        uint64_t t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + rb) : "memory");
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
          if (t1 - t0 > 1000000000ull) __trap();
        } while ((int)v < SPLIT - 1);
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
      GW_TR(tc == 0, 9, gw_now());
      if constexpr (PREF) {
#pragma unroll
        for (int r = 0; r < NP; ++r)
#pragma unroll
          for (int q = 0; q < NQ; ++q) part[r][q] = __ldcg(slots + ((size_t)r * NQ + q) * NCT);
      }
    }
    wg_wait<1>();
    if (i > 0 && t == 0) {
      mbar_arrive(&empty[ps]);
      if constexpr (WSW > 0) mbar_arrive(&emptyw[psw]);
    }
    ps = s;
    psw = sw_;
  }
  wg_wait<0>();
#ifdef GW_TRACE
  if (tc == 0) {
    gw_trace_buf[blockIdx.x * 16 + 5] = cf;
    gw_trace_buf[blockIdx.x * 16 + 6] = cl;
    gw_trace_buf[blockIdx.x * 16 + 7] = gw_now();
    gw_trace_buf[blockIdx.x * 16 + 8] = cw;
  }
#endif
  if constexpr (EP & 1) {
    const uint32_t tile = su32(smem);
    bar_sync_n<1, NCT>();
    const int w = t >> 5, l = t & 31;
    const uint32_t row = tile + (l & 7) * 144 + ((l >> 3) & 1) * 16 + w * 32;
#pragma unroll
    for (int j = 0; j < BM / 8; ++j)
      stmatrix_x2_t(row + j * 8 * 144, pack_bf16x2(acc[4 * j], acc[4 * j + 1]), pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3]));
    bar_sync_n<0, 256>();
    stage_copy_out<256>(tile, out, rb, tid, M, N, sh);
    GW_CLK_END()
    GW_TR(tc == 0, 15, gw_now());
    return;
  }
  if constexpr (CL == 4 && SPLIT > 1) {
    static_assert(NC == 1 && !FS && WSW == 0 && !RS && SPLIT <= 3, "CL 4: one consumer warpgroup, one ring");
    constexpr int S = SPLIT, QS = (NQ + S - 1) / S;
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    auto push = [&](auto rank) {
      constexpr int P = decltype(rank)::value, lo = P * NQ / S, hi = (P + 1) * NQ / S;
      if (P == sp) return;
      const int slot = sp < P ? sp : sp - 1;
      const uint32_t dst = mapa_u32(su32(rbuf + slot * QS * NCT + tc), P), bar = mapa_u32(su32(rbar), P);
#pragma unroll
      for (int j = 0; j < hi - lo; ++j)
        st_async(dst + j * NCT * 16,
                 make_float4(acc[4 * (lo + j)], acc[4 * (lo + j) + 1], acc[4 * (lo + j) + 2], acc[4 * (lo + j) + 3]),
                 bar);
    };
    push(std::integral_constant<int, 0>{});
    push(std::integral_constant<int, 1>{});
    if constexpr (S > 2) push(std::integral_constant<int, 2>{});
    mbar_wait(rbar, 0);
    GW_TR(tc == 0, 9, gw_now());
    auto red = [&](auto rank) {
      constexpr int P = decltype(rank)::value, lo = P * NQ / S, hi = (P + 1) * NQ / S;
#pragma unroll
      for (int j = 0; j < hi - lo; ++j) {
        float4 v[S];
#pragma unroll
        for (int r = 0; r < S; ++r)
          v[r] = r == P ? make_float4(acc[4 * (lo + j)], acc[4 * (lo + j) + 1], acc[4 * (lo + j) + 2],
                                      acc[4 * (lo + j) + 3])
                        : rbuf[((r < P ? r : r - 1) * QS + j) * NCT + tc];
        float4 sum = v[0];
#pragma unroll
        for (int r = 1; r < S - 1; ++r) {
          sum.x += v[r].x;
          sum.y += v[r].y;
          sum.z += v[r].z;
          sum.w += v[r].w;
        }
        acc[4 * (lo + j)] = v[S - 1].x + sum.x;
        acc[4 * (lo + j) + 1] = v[S - 1].y + sum.y;
        acc[4 * (lo + j) + 2] = v[S - 1].z + sum.z;
        acc[4 * (lo + j) + 3] = v[S - 1].w + sum.w;
      }
    };
    if (sp == 0) red(std::integral_constant<int, 0>{});
    else if (sp == 1) red(std::integral_constant<int, 1>{});
    else if constexpr (S > 2) red(std::integral_constant<int, S - 1>{});
    GW_TR(tc == 0, 10, gw_now());
    store_out<BM>(acc, out, rb, t, M, N, sh, sp * NQ / S, (sp + 1) * NQ / S);
    GW_CLK_END()
    GW_TR(tc == 0, 15, gw_now());
    return;
  }
#ifdef GW_CL
  if constexpr (CL > 0 && CL < 4 && SPLIT > 1) {
    static_assert(NC == 1 && !FS && WSW == 0 && !RS, "CL: one consumer warpgroup, one ring");
    static_assert(NQ * NCT * 16 <= SW * KS * (WT + XB), "CL: the partial fits in the ring");
    constexpr int S = SPLIT;
    float4* park = reinterpret_cast<float4*>(smem);
#pragma unroll
    for (int q = 0; q < NQ; ++q)
      park[q * NCT + tc] = make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]);
    cl_arrive();
    cl_wait();
    GW_TR(tc == 0, 9, gw_now());
    const int qlo = sp * NQ / S, qhi = (sp + 1) * NQ / S;
    if constexpr (CL == 1) {
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
        if (q < qlo || q >= qhi) continue;
        float4 v[S];
#pragma unroll
        for (int r = 0; r < S; ++r)
          v[r] = r == sp ? make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3])
                         : ld_dsmem(park + q * NCT + tc, r);
        float4 sum = v[0];
#pragma unroll
        for (int r = 1; r < S - 1; ++r) {
          sum.x += v[r].x;
          sum.y += v[r].y;
          sum.z += v[r].z;
          sum.w += v[r].w;
        }
        acc[4 * q] = v[S - 1].x + sum.x;
        acc[4 * q + 1] = v[S - 1].y + sum.y;
        acc[4 * q + 2] = v[S - 1].z + sum.z;
        acc[4 * q + 3] = v[S - 1].w + sum.w;
      }
    } else {
      auto red = [&](auto rank) {
        constexpr int P = decltype(rank)::value, lo = P * NQ / S, hi = (P + 1) * NQ / S;
        float4 v[hi - lo][S];
#pragma unroll
        for (int j = 0; j < hi - lo; ++j)
#pragma unroll
          for (int r = 0; r < S; ++r)
            v[j][r] = r == P ? make_float4(acc[4 * (lo + j)], acc[4 * (lo + j) + 1], acc[4 * (lo + j) + 2],
                                           acc[4 * (lo + j) + 3])
                             : ld_dsmem(park + (lo + j) * NCT + tc, r);
#pragma unroll
        for (int j = 0; j < hi - lo; ++j) {
          float4 sum = v[j][0];
#pragma unroll
          for (int r = 1; r < S - 1; ++r) {
            sum.x += v[j][r].x;
            sum.y += v[j][r].y;
            sum.z += v[j][r].z;
            sum.w += v[j][r].w;
          }
          acc[4 * (lo + j)] = v[j][S - 1].x + sum.x;
          acc[4 * (lo + j) + 1] = v[j][S - 1].y + sum.y;
          acc[4 * (lo + j) + 2] = v[j][S - 1].z + sum.z;
          acc[4 * (lo + j) + 3] = v[j][S - 1].w + sum.w;
        }
      };
      if (sp == 0) red(std::integral_constant<int, 0>{});
      else if (sp == 1) red(std::integral_constant<int, 1>{});
      else if constexpr (S > 2) red(std::integral_constant<int, S - 1>{});
      static_assert(S <= 3, "CL 2 / 3: split 2 or 3");
    }
    if constexpr (CL == 3)
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    else
      cl_arrive();
    GW_TR(tc == 0, 10, gw_now());
    store_out<BM>(acc, out, rb, t, M, N, sh, qlo, qhi);
    cl_wait();
    GW_CLK_END()
    GW_TR(tc == 0, 15, gw_now());
    return;
  }
#endif
#ifdef GW_RS
  if constexpr (RS && SPLIT > 1) {
    static_assert(NC == 1 && !FS, "RS: one consumer warpgroup");
    constexpr int S = SPLIT;
    const int qlo = sp * NQ / S, qhi = (sp + 1) * NQ / S;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      int d = 0;
#pragma unroll
      for (int s2 = 1; s2 < S; ++s2) d = s2 * NQ / S <= q ? s2 : d;
      if (d != sp)
        __stcg(slots + ((size_t)(sp < d ? sp : sp - 1) * NQ + q) * NCT,
               make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]));
    }
    __threadfence();
    asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    if (tc == 0) {
      unsigned long long* c64 = reinterpret_cast<unsigned long long*>(cnt) + rb;
      const unsigned long long old = atomicAdd(c64, 1ull), tgt = (old / S + 1) * S;
      unsigned long long v = old + 1;
      uint64_t t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      while (v < tgt) {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(c64) : "memory");
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 1000000000ull) __trap();
      }
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
    GW_TR(tc == 0, 9, gw_now());
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      if (q < qlo || q >= qhi) continue;
      float4 v[S];
#pragma unroll
      for (int r = 0; r < S; ++r)
        v[r] = r == sp ? make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3])
                       : __ldcg(slots + ((size_t)(r < sp ? r : r - 1) * NQ + q) * NCT);
      float4 sum = v[0];
#pragma unroll
      for (int r = 1; r < S - 1; ++r) {
        sum.x += v[r].x;
        sum.y += v[r].y;
        sum.z += v[r].z;
        sum.w += v[r].w;
      }
      acc[4 * q] = v[S - 1].x + sum.x;
      acc[4 * q + 1] = v[S - 1].y + sum.y;
      acc[4 * q + 2] = v[S - 1].z + sum.z;
      acc[4 * q + 3] = v[S - 1].w + sum.w;
    }
    GW_TR(tc == 0, 10, gw_now());
    store_out<BM>(acc, out, rb, t, M, N, sh, qlo, qhi);
    GW_CLK_END()
    GW_TR(tc == 0, 15, gw_now());
    return;
  }
#endif
#ifdef GW_NOX
  if constexpr (false) {
#else
  if constexpr (SPLIT > 1) {
#endif
    if (sp < SPLIT - 1) {
#pragma unroll
      for (int q = 0; q < NQ; ++q)
        __stcg(slots + ((size_t)sp * NQ + q) * NCT,
               make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]));
      __threadfence();
      GW_TR(tc == 0, 12, gw_now());
      asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory");
      if (tc == 0) atomicAdd(cnt + rb, 1u);
      GW_CLK_END()
      GW_TR(tc == 0, 15, gw_now());
      return;
    }
    if (tc == 0) cnt[rb] = 0u;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float4 sum = PREF ? part[0][PREF ? q : 0] : __ldcg(slots + (size_t)q * NCT);
#pragma unroll
      for (int r = 1; r < NP; ++r) {
        const float4 v = PREF ? part[PREF ? r : 0][PREF ? q : 0] : __ldcg(slots + ((size_t)r * NQ + q) * NCT);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      acc[4 * q] += sum.x;
      acc[4 * q + 1] += sum.y;
      acc[4 * q + 2] += sum.z;
      acc[4 * q + 3] += sum.w;
    }
    GW_TR(tc == 0, 10, gw_now());
  }
  if constexpr (FS) store_out<BM>(acc, out, 2 * rb + wg, t, M, N, sh);
  else if constexpr (NC == 1) store_out<BM>(acc, out, rb, t, M, N, sh);
  else store_out_wg<BMC>(acc, out, rb, t, M, N, wg ? M - BMC : 0, wg ? sh : 0);
  GW_CLK_END()
  GW_TR(tc == 0, 15, gw_now());
#undef GW_CLK_END
#else
  __trap();
#endif
}
#ifdef GW_DEV
template <int BM, int KS, int SW, int SPLIT>
__global__ void __launch_bounds__(NTHR, 1) gw12_kernel(const __grid_constant__ CUtensorMap tmx,
                                                       const unsigned char* __restrict__ wp,
                                                       const uint32_t* __restrict__ ktab,
                                                       const uint2* __restrict__ esc,
                                                       const __nv_bfloat16* __restrict__ xg,
                                                       __nv_bfloat16* __restrict__ out, float4* __restrict__ ws,
                                                       unsigned* __restrict__ cnt, int M, int N, int K, int skew,
                                                       int pollb) {
#if GW_DEVICE_OK
  constexpr int RB = 4 * 1536;
  constexpr int XB = BM * 128;
  constexpr int ST = KS * (RB + XB);
  constexpr int NA = BM / 2;
  constexpr int NQ = BM / 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  unsigned char* wbuf = smem;
  unsigned char* xbuf = wbuf + SW * KS * RB;
  float* corr = reinterpret_cast<float*>(xbuf + SW * KS * XB);
  uint2* lst = reinterpret_cast<uint2*>(corr + 4 * BM * 16);
  uint32_t* xe = reinterpret_cast<uint32_t*>(lst + 4 * 64);
  uint32_t* einfo = xe + xe_words(BM);
  float* ed = reinterpret_cast<float*>(einfo + 64);
  uint64_t* full = reinterpret_cast<uint64_t*>(ed + 64);
  uint64_t* empty = full + SW;
  uint64_t* lbar = empty + SW;
  uint64_t* ebar = lbar + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x / SPLIT, sp = blockIdx.x % SPLIT;
  const int KB = K / BK, NU = KB / KS, base = (NU - skew) / SPLIT;
  const int kb0 = sp * base * KS, nst = sp == SPLIT - 1 ? NU - sp * base : base;
  const bool owner = sp == SPLIT - 1;
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 1);
    }
    mbar_init(lbar, 1);
    mbar_init(ebar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid < 128) {
    if (tid == 0) {
      if (owner) {
        mbar_expect_tx(lbar, 4 * 512);
        bulk_load(lst, esc + (size_t)rb * 4 * 64, 4 * 512, lbar);
      }
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const unsigned char* src = wp + ((size_t)rb * KB + kb0) * RB;
      for (int i = 0; i < nst; ++i) {
        const int s = i % SW;
        if (i >= SW) mbar_wait(&empty[s], (uint32_t)((i / SW - 1) & 1));
        mbar_expect_tx(&full[s], (uint32_t)ST);
        bulk_load(wbuf + s * KS * RB, src + (size_t)i * KS * RB, (uint32_t)(KS * RB), &full[s]);
#pragma unroll
        for (int kb = 0; kb < KS; ++kb)
          tma_load_2d(xbuf + (s * KS + kb) * XB, &tmx, (kb0 + i * KS + kb) * BK, 0, &full[s]);
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    } else if (warp == 1 && owner) {
      for (int i = lane; i < 4 * BM * 16; i += 32) corr[i] = 0.f;
      __syncwarp();
      asm volatile("griddepcontrol.wait;" ::: "memory");
      mbar_wait(lbar, 0);
      int cum[5];
      cum[0] = 0;
#pragma unroll
      for (int tt = 0; tt < 4; ++tt) cum[tt + 1] = cum[tt] + (int)lst[tt * 64].x;
#ifdef GW_NO_ESC
      cum[4] = 0;
#endif
      const uint32_t xe0 = su32(xe);
#pragma unroll 1
      for (int p0 = 0; p0 < cum[4]; p0 += 64) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int idx = p0 + h * 32 + lane;
          if (idx < cum[4]) {
            int tt = 0;
#pragma unroll
            for (int q = 1; q < 4; ++q) tt += idx >= cum[q];
            const uint2 e = lst[tt * 64 + 1 + idx - cum[tt]];
            const int k = e.x & 0xFFFF;
            einfo[h * 32 + lane] = (uint32_t)(tt * 16 + (e.x >> 16)) | (uint32_t)(k & 1) << 16;
            ed[h * 32 + lane] =
                __uint_as_float(e.y << 16) - __uint_as_float((__ldg(ktab + rb * 4 + tt) & 0xFFu) << 24);
            for (int tk = 0; tk < M; ++tk)
              asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(xe0 + (tk * 65 + h * 32 + lane) * 4),
                           "l"(xg + (size_t)tk * K + (k & ~1))
                           : "memory");
          }
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
        __syncwarp();
        const int ne = min(64, cum[4] - p0);
        if (lane < M) {
#pragma unroll 4
          for (int i = 0; i < ne; ++i) {
            const uint32_t inf = einfo[i];
            const uint32_t xw = xe[lane * 65 + i];
            const float xv = __uint_as_float((inf >> 16) ? (xw & 0xFFFF0000u) : (xw << 16));
            const int tr = inf & 0xFFFF, tt = tr >> 4, row = tr & 15;
            corr[(tt * 16 + row) * BM + lane] += xv * ed[i];
          }
        }
        __syncwarp();
      }
      if (lane == 0) mbar_arrive(ebar);
    }
    return;
  }
  const int t = tid - 128, w = t >> 5;
  const uint32_t kw = __ldg(ktab + rb * 4 + w);
  float acc[NA];
#pragma unroll
  for (int j = 0; j < NA; ++j) acc[j] = 0.f;
  constexpr int NP = SPLIT > 1 ? SPLIT - 1 : 1;
  float4 part[NP][NQ];
  float4* slots = ws + (size_t)rb * NP * NQ * 128 + t;
  const int ipoll = SPLIT > 1 && owner ? max(0, nst - 1 - pollb) : -1;
  const uint32_t rec0 = su32(wbuf) + w * 1536 + lane * 16;
#ifdef GW12_RING
  for (int i = 0; i < nst; ++i) {
    mbar_wait(&full[i % SW], (uint32_t)((i / SW) & 1));
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (t == 0) mbar_arrive(&empty[i % SW]);
  }
#else
  uint32_t rl[KS][3][4];
  uint32_t a0[KS][4][4], a1[KS][4][4];
  mbar_wait(&full[0], 0);
#pragma unroll
  for (int kb = 0; kb < KS; ++kb)
#pragma unroll
    for (int r = 0; r < 3; ++r) lds128(rl[kb][r], rec0 + kb * RB + r * 512);
  int ps = 0;
#define GW12_STAGE(AS)                                                                                             \
  {                                                                                                                \
    const int s = i % SW;                                                                                          \
    _Pragma("unroll") for (int kb = 0; kb < KS; ++kb) _Pragma("unroll") for (int j = 0; j < 4; ++j)                 \
        decode_w12(AS[kb][j], j < 2 ? rl[kb][0][2 * j] : rl[kb][1][2 * j - 4],                                      \
                   j < 2 ? rl[kb][0][2 * j + 1] : rl[kb][1][2 * j - 3], rl[kb][2][j], kw);                          \
    const uint32_t b0 = su32(xbuf + s * KS * XB);                                                                  \
    wg_fence();                                                                                                    \
    _Pragma("unroll") for (int kb = 0; kb < KS; ++kb) _Pragma("unroll") for (int j = 0; j < 4; ++j)                 \
        wgmma_rs_bm<BM>(acc, AS[kb][j], make_desc(b0 + kb * XB + j * 32));                                         \
    wg_commit();                                                                                                   \
    if (i + 1 < nst) {                                                                                             \
      const int s1 = (i + 1) % SW;                                                                                 \
      mbar_wait(&full[s1], (uint32_t)(((i + 1) / SW) & 1));                                                        \
      _Pragma("unroll") for (int kb = 0; kb < KS; ++kb) _Pragma("unroll") for (int r = 0; r < 3; ++r)               \
          lds128(rl[kb][r], rec0 + (s1 * KS + kb) * RB + r * 512);                                                 \
    }                                                                                                              \
    if (SPLIT > 1 && i == ipoll) {                                                                                 \
      if (t == 0) {                                                                                                \
        unsigned v;                                                                                                \
        uint64_t t0, t1;                                                                                           \
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));                                                     \
        do {                                                                                                       \
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + rb) : "memory");                \
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));                                                   \
          if (t1 - t0 > 1000000000ull) __trap();                                                                   \
        } while ((int)v < SPLIT - 1);                                                                              \
      }                                                                                                            \
      asm volatile("bar.sync 1, 128;" ::: "memory");                                                               \
      _Pragma("unroll") for (int r = 0; r < NP; ++r) _Pragma("unroll") for (int q = 0; q < NQ; ++q)                 \
          part[r][q] = __ldcg(slots + ((size_t)r * NQ + q) * 128);                                                 \
    }                                                                                                              \
    wg_wait<1>();                                                                                                  \
    if (i > 0 && t == 0) mbar_arrive(&empty[ps]);                                                                  \
    ps = s;                                                                                                        \
    ++i;                                                                                                           \
  }
  for (int i = 0;;) {
    GW12_STAGE(a0)
    if (i >= nst) break;
    GW12_STAGE(a1)
    if (i >= nst) break;
  }
#undef GW12_STAGE
#endif
  wg_wait<0>();
  if constexpr (SPLIT > 1) {
    if (!owner) {
#pragma unroll
      for (int q = 0; q < NQ; ++q)
        __stcg(slots + ((size_t)sp * NQ + q) * 128,
               make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]));
      __threadfence();
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (t == 0) atomicAdd(cnt + rb, 1u);
      return;
    }
    if (t == 0) cnt[rb] = 0u;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float4 sum = part[0][q];
#pragma unroll
      for (int r = 1; r < NP; ++r) {
        sum.x += part[r][q].x;
        sum.y += part[r][q].y;
        sum.z += part[r][q].z;
        sum.w += part[r][q].w;
      }
      acc[4 * q] += sum.x;
      acc[4 * q + 1] += sum.y;
      acc[4 * q + 2] += sum.z;
      acc[4 * q + 3] += sum.w;
    }
  }
  mbar_wait(ebar, 0);
  {
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int j = 0; j < BM / 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int tok = 8 * j + 2 * t4 + e;
          if (tok < BM) acc[4 * j + 2 * h + e] += corr[(w * 16 + g + 8 * h) * BM + tok];
        }
  }
  store_out<BM>(acc, out, rb, t, M, N);
#else
  __trap();
#endif
}
#endif
#ifdef GWD_NO_XCHG
#define GWD_XCHG_OFF 1
#else
#define GWD_XCHG_OFF 0
#endif
template <int BM, int KS, int SR, int SD, int SPLIT, int DW>
__global__ void __launch_bounds__((9 + DW) * 32, 1) gwd_kernel(const __grid_constant__ CUtensorMap tmx,
                                                              const unsigned char* __restrict__ rec,
                                                              const uint32_t* __restrict__ ktab,
                                                              const uint2* __restrict__ esc,
                                                              __nv_bfloat16* __restrict__ out, float4* __restrict__ ws,
                                                              unsigned* __restrict__ cnt, int M, int N, int K, int skew,
                                                              int pollb) {
#if GW_DEVICE_OK
  static_assert(DW % 4 == 0 && DW <= 16, "DW = 4 x the decoder groups");
  constexpr int RB = 4 * 1536;
  constexpr int XB = BM * 128;
  constexpr bool HALVES = BM >= 64;
  const int sh = HALVES ? BM - M : 0;
  constexpr int NA = BM / 2;
  constexpr int NQ = BM / 8;
#ifdef GWD_PATCH
  constexpr bool DEFER = false;
#else
  constexpr bool DEFER = BM <= 32;
#endif
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  unsigned char* dbuf = smem;
  unsigned char* xbuf = dbuf + SD * KS * WT;
  unsigned char* rbuf = xbuf + SR * KS * XB;
  uint2* lst = reinterpret_cast<uint2*>(rbuf + SR * KS * RB);
  float* corr = reinterpret_cast<float*>(lst + 4 * 64);
  uint64_t* full = reinterpret_cast<uint64_t*>(corr + (DEFER ? 64 * BM : 0));
  uint64_t* rempty = full + SR;
  uint64_t* dfull = rempty + SR;
  uint64_t* dempty = dfull + SD;
  uint64_t* lbar = dempty + SD;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x / SPLIT, sp = blockIdx.x % SPLIT;
  const int KB = K / BK, NU = KB / KS, base = (NU - skew) / SPLIT;
  const int kb0 = sp * base * KS, nst = sp == SPLIT - 1 ? NU - sp * base : base;
  if (tid == 0) {
    for (int s = 0; s < SR; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&rempty[s], DEFER ? 5 : 1);
    }
    for (int s = 0; s < SD; ++s) {
      mbar_init(&dfull[s], 4);
      mbar_init(&dempty[s], 1);
    }
    mbar_init(lbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 4) {
    if (lane == 0) {
      mbar_expect_tx(lbar, 4 * 512);
      bulk_load(lst, esc + (size_t)rb * 4 * 64, 4 * 512, lbar);
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const unsigned char* src = rec + ((size_t)rb * KB + kb0) * RB;
      for (int i = 0; i < nst; ++i) {
        const int s = i % SR;
        if (i >= SR) mbar_wait(&rempty[s], (uint32_t)((i / SR - 1) & 1));
#ifdef GWD_NO_X
        mbar_expect_tx(&full[s], (uint32_t)(KS * RB));
        bulk_load(rbuf + s * KS * RB, src + (size_t)i * KS * RB, (uint32_t)(KS * RB), &full[s]);
#pragma unroll
        for (int kb = 0; kb < 0; ++kb) {
#else
        mbar_expect_tx(&full[s], (uint32_t)(KS * (RB + XB)));
        bulk_load(rbuf + s * KS * RB, src + (size_t)i * KS * RB, (uint32_t)(KS * RB), &full[s]);
#pragma unroll
        for (int kb = 0; kb < KS; ++kb) {
#endif
          tma_load_2d(xbuf + (s * KS + kb) * XB, &tmx, (kb0 + i * KS + kb) * BK, 0, &full[s]);
          if constexpr (HALVES)
            tma_load_2d(xbuf + (s * KS + kb) * XB + XB / 2, &tmx, (kb0 + i * KS + kb) * BK, M - BM / 2, &full[s]);
        }
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    return;
  }
  if (warp >= 5 + DW) {
    if constexpr (DEFER) {
      const int tt = warp - 5 - DW;
      for (int v = tt * 16 * BM + lane; v < (tt + 1) * 16 * BM; v += 32) corr[v] = 0.f;
      mbar_wait(lbar, 0);
#if !defined(GWD_NO_ESC) && !defined(GWD_NO_DEC)
      const uint32_t xsb = su32(xbuf);
      const uint2* tl = lst + tt * 64;
      const int ne = (int)tl[0].x;
      const float wdec = __uint_as_float((__ldg(ktab + rb * 4 + tt) & 0xFFu) << 24);
      int w0 = 1;
      uint2 en = 1 + lane <= ne ? tl[1 + lane] : make_uint2(0xFFFFu, 0u);
      int ep = 1;
      int nxc = __shfl_sync(0xffffffffu, (int)(en.x & 0xFFFFu) >> 6, 0);
      if (ne < 1) nxc = 1 << 30;
      for (int i = 0; i < nst; ++i) {
        const int s = i % SR, kc0 = kb0 + i * KS;
        mbar_wait(&full[s], (uint32_t)((i / SR) & 1));
        while (nxc < kc0 + KS) {
          const int e = w0 + lane, ec = (int)(en.x & 0xFFFFu) >> 6;
          const bool past = e <= ne && ec < kc0 + KS;
          unsigned mine = __ballot_sync(0xffffffffu, past && e >= ep && ec >= kc0);
          while (mine) {
            const int j = __ffs(mine) - 1;
            mine &= mine - 1;
            const uint32_t ex = __shfl_sync(0xffffffffu, en.x, j), ey = __shfl_sync(0xffffffffu, en.y, j);
            if (lane < BM) {
              const int col = ex & 63, rr = tt * 16 + (int)(ex >> 16);
              unsigned short xv;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xv) : "r"(xsb + (s * KS + (int)((ex & 0xFFFFu) >> 6) -
                                                                            kc0) * XB + lane * 128 +
                                                                 (((col >> 3) ^ (lane & 7)) << 4) + (col & 7) * 2));
              corr[rr * BM + lane] += __uint_as_float((uint32_t)xv << 16) * (__uint_as_float(ey << 16) - wdec);
            }
          }
          ep = w0 + __popc(__ballot_sync(0xffffffffu, past));
          if (ep > ne) {
            nxc = 1 << 30;
          } else if (ep == w0 + 32) {
            w0 = ep;
            en = w0 + lane <= ne ? tl[w0 + lane] : make_uint2(0xFFFFu, 0u);
            nxc = __shfl_sync(0xffffffffu, (int)(en.x & 0xFFFFu) >> 6, 0);
          } else {
            nxc = __shfl_sync(0xffffffffu, (int)(en.x & 0xFFFFu) >> 6, ep - w0);
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&rempty[s]);
      }
#else
      for (int i = 0; i < nst; ++i) {
        mbar_wait(&full[i % SR], (uint32_t)((i / SR) & 1));
        if (lane == 0) mbar_arrive(&rempty[i % SR]);
      }
#endif
      asm volatile("bar.arrive 3, 256;" ::: "memory");
    }
    return;
  }
  if (warp >= 5) {
    constexpr int NG = DW / 4;
    const int d = warp - 5, tile = d & 3, grp = d >> 2;
    const int g = lane >> 2, q = lane & 3;
    const uint32_t kw = __ldg(ktab + rb * 4 + tile);
    const int r0 = tile * 16 + g;
    const uint32_t o00 = r0 * 128 + (((2 * q) ^ g) << 4), o01 = r0 * 128 + (((2 * q + 1) ^ g) << 4);
    const uint32_t rl = su32(rbuf) + tile * 1536 + lane * 16;
    const uint32_t db = su32(dbuf);
    mbar_wait(lbar, 0);
    const uint2* tl = lst + tile * 64;
    const int ne = (int)tl[0].x;
    int ep = 1;
    int nxc = ne >= 1 ? (int)(tl[1].x & 0xFFFFu) >> 6 : 1 << 30;
    for (int i = grp; i < nst; i += NG) {
      const int s = i % SR, ds = i % SD;
      mbar_wait(&full[s], (uint32_t)((i / SR) & 1));
      if (i >= SD) mbar_wait(&dempty[ds], (uint32_t)((i / SD - 1) & 1));
#ifndef GWD_NO_DEC
      uint32_t r[KS][3][4];
#pragma unroll
      for (int j = 0; j < KS; ++j)
#pragma unroll
        for (int h = 0; h < 3; ++h) lds128(r[j][h], rl + (s * KS + j) * RB + h * 512);
#pragma unroll
      for (int j = 0; j < KS; ++j) {
        uint32_t a[4][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt)
          decode_w12(a[kt], r[j][kt >> 1][(2 * kt) & 3], r[j][kt >> 1][(2 * kt + 1) & 3], r[j][2][kt], kw);
        const uint32_t dk = db + (ds * KS + j) * WT;
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(dk + o00), "r"(a[0][0]), "r"(a[0][2]),
                     "r"(a[1][0]), "r"(a[1][2]) : "memory");
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(dk + o01), "r"(a[2][0]), "r"(a[2][2]),
                     "r"(a[3][0]), "r"(a[3][2]) : "memory");
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(dk + o00 + 1024), "r"(a[0][1]), "r"(a[0][3]),
                     "r"(a[1][1]), "r"(a[1][3]) : "memory");
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(dk + o01 + 1024), "r"(a[2][1]), "r"(a[2][3]),
                     "r"(a[3][1]), "r"(a[3][3]) : "memory");
      }
#ifndef GWD_NO_ESC
      if constexpr (!DEFER) {
        const int kc0 = kb0 + i * KS;
        if (nxc < kc0 + KS) {
          while (ep <= ne) {
            const int e = ep + lane;
            const uint2 en = e <= ne ? tl[e] : make_uint2(0xFFFFu, 0u);
            const int ec = (int)(en.x & 0xFFFFu) >> 6;
            const bool past = e <= ne && ec < kc0 + KS;
            const bool mine = past && ec >= kc0;
            if (__any_sync(0xffffffffu, mine)) {
              __syncwarp();
              if (mine) {
                const int col = en.x & 63, rr = tile * 16 + (int)(en.x >> 16);
                asm volatile("st.shared.u16 [%0], %1;" ::"r"(db + (ds * KS + ec - kc0) * WT + rr * 128 +
                                                             (((col >> 3) ^ (rr & 7)) << 4) + (col & 7) * 2),
                             "h"((unsigned short)en.y) : "memory");
              }
            }
            const int adv = __popc(__ballot_sync(0xffffffffu, past));
            ep += adv;
            if (adv < 32) break;
          }
          nxc = ep <= ne ? (int)(tl[ep].x & 0xFFFFu) >> 6 : 1 << 30;
        }
      }
#endif
#ifndef GWD_NO_FENCE
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(&dfull[ds]);
    }
    return;
  }
  const int t = tid;
  float acc[NA];
#pragma unroll
  for (int j = 0; j < NA; ++j) acc[j] = 0.f;
  constexpr int NP = SPLIT > 1 ? SPLIT - 1 : 1;
  constexpr bool PREF = NP * NQ <= 8;
  float4 part[PREF ? NP : 1][PREF ? NQ : 1];
  float4* slots = ws + (size_t)rb * NP * NQ * 128 + t;
  const int ipoll = SPLIT > 1 && sp == SPLIT - 1 ? max(0, nst - 1 - pollb) : -1;
  int ps = 0, pd = 0;
  for (int i = 0; i < nst; ++i) {
    const int s = i % SR, ds = i % SD;
    mbar_wait(&full[s], (uint32_t)((i / SR) & 1));
    mbar_wait(&dfull[ds], (uint32_t)((i / SD) & 1));
    const uint32_t a0 = su32(dbuf + ds * KS * WT), b0 = su32(xbuf + s * KS * XB);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < KS; ++kb)
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16)
        wgmma_bm<BM>(acc, make_desc(a0 + kb * WT + k16 * 32), make_desc(b0 + kb * XB + k16 * 32));
    wg_commit();
    if (SPLIT > 1 && !GWD_XCHG_OFF && i == ipoll) {
      if (t == 0) {
        unsigned v;
        uint64_t t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + rb) : "memory");
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
          if (t1 - t0 > 1000000000ull) __trap();
        } while ((int)v < SPLIT - 1);
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if constexpr (PREF) {
#pragma unroll
        for (int r = 0; r < NP; ++r)
#pragma unroll
          for (int q = 0; q < NQ; ++q) part[r][q] = __ldcg(slots + ((size_t)r * NQ + q) * 128);
      }
    }
    wg_wait<1>();
    if (i > 0 && t == 0) {
      mbar_arrive(&rempty[ps]);
      mbar_arrive(&dempty[pd]);
    }
    ps = s;
    pd = ds;
  }
  wg_wait<0>();
  if constexpr (DEFER) {
    asm volatile("bar.sync 3, 256;" ::: "memory");
    const int w = t >> 5, g = (t & 31) >> 2, t4 = t & 3;
#pragma unroll
    for (int j = 0; j < BM / 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) acc[4 * j + 2 * h + e] += corr[(w * 16 + g + 8 * h) * BM + 8 * j + 2 * t4 + e];
  }
  if constexpr (SPLIT > 1 && !GWD_XCHG_OFF) {
    if (sp < SPLIT - 1) {
#pragma unroll
      for (int q = 0; q < NQ; ++q)
        __stcg(slots + ((size_t)sp * NQ + q) * 128,
               make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]));
      __threadfence();
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (t == 0) atomicAdd(cnt + rb, 1u);
      return;
    }
    if (t == 0) cnt[rb] = 0u;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float4 sum = PREF ? part[0][PREF ? q : 0] : __ldcg(slots + (size_t)q * 128);
#pragma unroll
      for (int r = 1; r < NP; ++r) {
        const float4 v = PREF ? part[PREF ? r : 0][PREF ? q : 0] : __ldcg(slots + ((size_t)r * NQ + q) * 128);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      acc[4 * q] += sum.x;
      acc[4 * q + 1] += sum.y;
      acc[4 * q + 2] += sum.z;
      acc[4 * q + 3] += sum.w;
    }
  }
  store_out<BM>(acc, out, rb, t, M, N, sh);
#else
  __trap();
#endif
}
#ifdef GW_DEV
template <int BM, int KS, int SW>
__global__ void __launch_bounds__(256, 1) gwb_kernel(const __grid_constant__ CUtensorMap tmx,
                                                     const unsigned char* __restrict__ wp,
                                                     __nv_bfloat16* __restrict__ out, int M, int N, int K) {
#if GW_DEVICE_OK
  static_assert(BM >= 64, "x by two half boxes");
  constexpr int XB = BM * 128, ST = KS * (WT + XB), NA = BM / 2;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  unsigned char* wbuf = smem;
  unsigned char* xbuf = wbuf + SW * KS * WT;
  uint64_t* full = reinterpret_cast<uint64_t*>(xbuf + SW * KS * XB);
  uint64_t* empty = full + SW;
  const int tid = threadIdx.x;
  const int KB = K / BK, NU = KB / KS, T = N / 64 * NU;
  const int u0 = (int)((long long)blockIdx.x * T / gridDim.x), u1 = (int)((long long)(blockIdx.x + 1) * T / gridDim.x);
  const int nst = u1 - u0;
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid < 128) {
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < nst; ++i) {
        const int s = i % SW, u = u0 + i, rb = u / NU, kb0 = (u % NU) * KS;
        if (i >= SW) mbar_wait(&empty[s], (uint32_t)((i / SW - 1) & 1));
        mbar_expect_tx(&full[s], (uint32_t)ST);
        bulk_load(wbuf + s * KS * WT, wp + ((size_t)rb * KB + kb0) * WT, (uint32_t)(KS * WT), &full[s]);
#pragma unroll
        for (int kb = 0; kb < KS; ++kb) {
          tma_load_2d(xbuf + (s * KS + kb) * XB, &tmx, (kb0 + kb) * BK, 0, &full[s]);
          tma_load_2d(xbuf + (s * KS + kb) * XB + XB / 2, &tmx, (kb0 + kb) * BK, M - BM / 2, &full[s]);
        }
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    return;
  }
  const int t = tid - 128;
  float acc[NA];
#pragma unroll
  for (int j = 0; j < NA; ++j) acc[j] = 0.f;
  int ps = 0;
  for (int i = 0; i < nst; ++i) {
    const int s = i % SW;
    if (i > 0 && (u0 + i) % NU == 0) {
      wg_wait<0>();
#pragma unroll
      for (int j = 0; j < NA; ++j) acc[j] = 0.f;
    }
    mbar_wait(&full[s], (uint32_t)((i / SW) & 1));
    const uint32_t a0 = su32(wbuf + s * KS * WT), b0 = su32(xbuf + s * KS * XB);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < KS; ++kb)
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16)
        wgmma_bm<BM>(acc, make_desc(a0 + kb * WT + k16 * 32), make_desc(b0 + kb * XB + k16 * 32));
    wg_commit();
    wg_wait<1>();
    if (i > 0 && t == 0) mbar_arrive(&empty[ps]);
    ps = s;
  }
  wg_wait<0>();
  store_out<BM>(acc, out, (u1 - 1) / NU, t, M, N, BM - M);
#else
  __trap();
#endif
}
#if GW_DEVICE_OK
__device__ __forceinline__ void wgmma_n40(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %22, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
               : "l"(da), "l"(db), "r"(1));
}
#endif
template <int TT, int KS, int SW>
__global__ void __launch_bounds__(256, 1) gn_kernel(const __grid_constant__ CUtensorMap tmx,
                                                    const unsigned char* __restrict__ wp,
                                                    __nv_bfloat16* __restrict__ out, int M, int N, int K) {
#if GW_DEVICE_OK
  constexpr int WB = 40 * 128, XB = TT * 128, ST = KS * (WB + XB), NMT = TT / 64;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  unsigned char* wbuf = smem;
  unsigned char* xbuf = wbuf + SW * KS * WB;
  uint64_t* full = reinterpret_cast<uint64_t*>(xbuf + SW * KS * XB);
  uint64_t* empty = full + SW;
  const int tid = threadIdx.x, ft = blockIdx.x >> 1, tt = blockIdx.x & 1, tok0 = tt ? M - TT : 0;
  const int KB = K / BK, NU = KB / KS;
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid < 128) {
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const unsigned char* src = wp + (size_t)ft * KB * WB;
      for (int i = 0; i < NU; ++i) {
        const int s = i % SW;
        if (i >= SW) mbar_wait(&empty[s], (uint32_t)((i / SW - 1) & 1));
        mbar_expect_tx(&full[s], (uint32_t)ST);
        bulk_load(wbuf + s * KS * WB, src + (size_t)i * KS * WB, (uint32_t)(KS * WB), &full[s]);
#pragma unroll
        for (int kb = 0; kb < KS; ++kb) tma_load_2d(xbuf + (s * KS + kb) * XB, &tmx, (i * KS + kb) * BK, tok0, &full[s]);
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    return;
  }
  const int t = tid - 128;
  float acc[NMT][20];
#pragma unroll
  for (int mt = 0; mt < NMT; ++mt)
#pragma unroll
    for (int j = 0; j < 20; ++j) acc[mt][j] = 0.f;
  int ps = 0;
  for (int i = 0; i < NU; ++i) {
    const int s = i % SW;
    mbar_wait(&full[s], (uint32_t)((i / SW) & 1));
    const uint32_t a0 = su32(xbuf + s * KS * XB), b0 = su32(wbuf + s * KS * WB);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < KS; ++kb)
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16)
#pragma unroll
        for (int mt = 0; mt < NMT; ++mt)
          wgmma_n40(acc[mt], make_desc(a0 + kb * XB + mt * 64 * 128 + k16 * 32), make_desc(b0 + kb * WB + k16 * 32));
    wg_commit();
    wg_wait<1>();
    if (i > 0 && t == 0) mbar_arrive(&empty[ps]);
    ps = s;
  }
  wg_wait<0>();
  const int w = t >> 5, l = t & 31;
#pragma unroll
  for (int mt = 0; mt < NMT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = tok0 + 64 * mt + 16 * w + (l >> 2) + 8 * h;
      if (tt == 0 || r >= TT) {
        __nv_bfloat16* o = out + (size_t)r * N + ft * 36 + 2 * (l & 3);
#pragma unroll
        for (int j = 0; j < 5; ++j)
          if (8 * j + 2 * (l & 3) < 36)
            *reinterpret_cast<uint32_t*>(o + 8 * j) = pack_bf16x2(acc[mt][4 * j + 2 * h], acc[mt][4 * j + 2 * h + 1]);
      }
    }
#else
  __trap();
#endif
}
#endif
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {(cuuint32_t)BK, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
CUtensorMap make_xmap3(const void* ptr, int M, int K, int bm, int ks) {
  CUtensorMap m;
  const cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)bm, (cuuint32_t)ks};
  const cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
template <int BM, int KS, int SW, int SPLIT, int NC = 1, bool X3 = false, int WSW = 0, bool FS = false,
          bool RS = false, int CL = 0, int EP = 0>
void launch(const void* x, const void* W, void* out, float* ws, unsigned* cnt, int M, int N, int K, int skew,
            int pollb) {
  const size_t smem = (size_t)(WSW > 0 ? WSW : SW) * KS * WT * (FS ? 2 : 1) + (size_t)SW * KS * BM * 128 +
                      2 * (SW + WSW) * 8 + 1024 +
                      (CL == 4 ? 256 + (size_t)(SPLIT - 1) * ((BM / 8 + SPLIT - 1) / SPLIT) * 128 * 16 : 0);
  auto kern = gw_kernel<BM, KS, SW, SPLIT, NC, X3, WSW, FS, RS, CL, EP>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const CUtensorMap tmx = X3 ? make_xmap3(x, M, K, BM, KS) : make_xmap(x, M, K, BM >= 64 ? BM / 2 : BM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / (FS ? 128 : 64) * SPLIT);
  cfg.blockDim = dim3(128 * (1 + NC));
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = SPLIT;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = CL ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W),
                                    static_cast<__nv_bfloat16*>(out), reinterpret_cast<float4*>(ws), cnt, M, N, K,
                                    skew, pollb));
}
#ifdef GW_DEV
template <int BM, int KS, int SW>
void launchb(const void* x, const void* W, void* out, int M, int N, int K, int grid) {
  const size_t smem = (size_t)SW * KS * (WT + BM * 128) + 2 * SW * 8 + 1024;
  auto kern = gwb_kernel<BM, KS, SW>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const CUtensorMap tmx = make_xmap(x, M, K, BM / 2);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W),
                                    static_cast<__nv_bfloat16*>(out), M, N, K));
}
template <int TT, int KS, int SW>
void launchn(const void* x, const void* W, void* out, int M, int N, int K) {
  const size_t smem = (size_t)SW * KS * (40 * 128 + TT * 128) + 2 * SW * 8 + 1024;
  TORCH_CHECK(smem <= (size_t)at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin, "gn: shared memory");
  auto kern = gn_kernel<TT, KS, SW>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const CUtensorMap tmx = make_xmap(x, M, K, TT);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 36 * 2);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W),
                                    static_cast<__nv_bfloat16*>(out), M, N, K));
}
template <int BM, int KS, int SW, int SPLIT>
void launch12(const void* x, const void* W, const void* ktab, const void* esc, void* out, float* ws, unsigned* cnt,
              int M, int N, int K, int skew, int pollb) {
  const size_t smem = (size_t)SW * KS * (4 * 1536 + BM * 128) + 4 * BM * 16 * 4 + 4 * 64 * 8 + xe_words(BM) * 4 +
                      64 * 8 + (2 * SW + 2) * 8 + 1024;
  auto kern = gw12_kernel<BM, KS, SW, SPLIT>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const CUtensorMap tmx = make_xmap(x, M, K, BM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64 * SPLIT);
  cfg.blockDim = dim3(NTHR);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W),
                                    static_cast<const uint32_t*>(ktab), static_cast<const uint2*>(esc),
                                    static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out),
                                    reinterpret_cast<float4*>(ws), cnt, M, N, K, skew, pollb));
}
#endif
template <int BM, int KS, int SR, int SD, int SPLIT, int DW>
void launchd(const void* x, const void* rec, const void* ktab, const void* esc, void* out, float* ws, unsigned* cnt,
             int M, int N, int K, int skew, int pollb) {
#ifdef GWD_PATCH
  constexpr size_t CORR = 0;
#else
  constexpr size_t CORR = BM <= 32 ? 64 * BM * 4 : 0;
#endif
  const size_t smem = (size_t)SD * KS * WT + (size_t)SR * KS * (BM * 128 + 4 * 1536) + 4 * 64 * 8 + CORR +
                      (2 * SR + 2 * SD + 1) * 8 + 1024;
  TORCH_CHECK(smem <= (size_t)at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin,
              "gwd: shared memory ", smem, " B over the limit");
  auto kern = gwd_kernel<BM, KS, SR, SD, SPLIT, DW>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const CUtensorMap tmx = make_xmap(x, M, K, BM >= 64 ? BM / 2 : BM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64 * SPLIT);
  cfg.blockDim = dim3((9 + DW) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(rec),
                                    static_cast<const uint32_t*>(ktab), static_cast<const uint2*>(esc),
                                    static_cast<__nv_bfloat16*>(out), reinterpret_cast<float4*>(ws), cnt, M, N, K,
                                    skew, pollb));
}
}
void gw_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t ks,
            int64_t sw, int64_t split, int64_t skew, int64_t pollb) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  const int wsw = (int)(sw / 1000);
  sw %= 1000;
  const int nc = sw >= 300 ? 4 : sw >= 200 ? 3 : sw >= 100 ? 2 : 1;
  sw %= 100;
#ifdef GW_DEV
  if (split >= 100) {
    TORCH_CHECK(M > 64 && M <= 128 && N % 64 == 0 && K % (64 * ks) == 0 &&
                    split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
                "gwb: 64 < M <= 128, one wave");
    if (ks == 2 && sw == 4) gw::launchb<128, 2, 4>(x.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K, (int)split);
    else if (ks == 1 && sw == 8) gw::launchb<128, 1, 8>(x.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K, (int)split);
    else if (ks == 1 && sw == 6) gw::launchb<128, 1, 6>(x.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K, (int)split);
    else TORCH_CHECK(false, "gwb: ks / sw");
    return;
  }
#endif
  TORCH_CHECK(M >= 1 && M <= 256 && N % 64 == 0 && K % (64 * ks) == 0 && skew >= 0 &&
                  (K / (64 * ks) - skew) / split >= 1,
              "gw_fwd: M <= 256, N % 64, K % 64 ks, (K / 64 ks - skew) / split >= 1");
  const int bm = M <= 8 ? 8 : M <= 16 ? 16 : M <= 32 ? 32 : M <= 64 ? 64 : M <= 128 ? 128 : 256;
  TORCH_CHECK(split == 1 || (ws.numel() >= (int64_t)N / 64 * (split - 1) * 64 * bm && cnt.numel() >= N / 64),
              "gw_fwd: ws / cnt");
  TORCH_CHECK(N / (nc == 4 ? 128 : 64) * split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
              "gw_fwd: one wave (the owner waits for its row block's other CTAs)");
  float* wsp = split > 1 ? ws.data_ptr<float>() : nullptr;
  unsigned* cp = split > 1 ? reinterpret_cast<unsigned*>(cnt.data_ptr<int>()) : nullptr;
#define GW_LAUNCH(BM_, KS_, SW_, SP_) \
  gw::launch<BM_, KS_, SW_, SP_>(x.data_ptr(), W.data_ptr(), out.data_ptr(), wsp, cp, M, N, K, (int)skew, (int)pollb)
#define GW_CASE(KS_, SW_, SP_)                              \
  if (wsw == 0 && nc == 1 && bm <= 32 && ks == KS_ && sw == SW_ && split == SP_) { \
    if (bm == 8) GW_LAUNCH(8, KS_, SW_, SP_);               \
    else if (bm == 16) GW_LAUNCH(16, KS_, SW_, SP_);        \
    else GW_LAUNCH(32, KS_, SW_, SP_);                      \
    return;                                                 \
  }
#define GW_CASE1(BM_, KS_, SW_, SP_)                                    \
  if (wsw == 0 && nc == 1 && bm == BM_ && ks == KS_ && sw == SW_ && split == SP_) { \
    GW_LAUNCH(BM_, KS_, SW_, SP_);                                      \
    return;                                                             \
  }
#define GW_CASE2(BM_, KS_, SW_, SP_)                                                                           \
  if (wsw == 0 && nc == 2 && bm == BM_ && ks == KS_ && sw == SW_ && split == SP_) {                                    \
    gw::launch<BM_, KS_, SW_, SP_, 2>(x.data_ptr(), W.data_ptr(), out.data_ptr(), wsp, cp, M, N, K, (int)skew, \
                                      (int)pollb);                                                         \
    return;                                                                                                \
  }
  if (pollb >= 301 && pollb <= 311) {
    TORCH_CHECK(split == 1 && wsw == 0 && nc == 1 && bm == 128 && ks == 2 && sw == 4 && skew == 0 &&
                    reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && N % 8 == 0,
                "gw_fwd EP: BM 128, ks 2, sw 4, split 1, skew 0, out 16 B aligned");
#define GW_EP(E_)                                                                                           \
  gw::launch<128, 2, 4, 1, 1, false, 0, false, false, 0, E_>(x.data_ptr(), W.data_ptr(), out.data_ptr(), \
                                                             nullptr, nullptr, M, N, K, 0, 0)
    switch (pollb - 300) {
      case 3: GW_EP(3); break;
#ifdef GW_T4
      case 1: GW_EP(1); break;
      case 2: GW_EP(2); break;
      case 11: GW_EP(11); break;
#endif
      default: TORCH_CHECK(false, "gw_fwd EP: pollb 303 (301, 302, 311 under GW_T4)");
    }
#undef GW_EP
    return;
  }
  if (pollb == 203 && ks == 2 && sw == 4) {
    TORCH_CHECK(split > 1 && split <= 3 && wsw == 0 && nc == 1 && bm == 128, "gw_fwd CL 4: BM 128, split 2 or 3");
    if (split == 2)
      gw::launch<128, 2, 4, 2, 1, false, 0, false, false, 4>(x.data_ptr(), W.data_ptr(), out.data_ptr(), nullptr,
                                                             nullptr, M, N, K, (int)skew, 0);
    else
      gw::launch<128, 2, 4, 3, 1, false, 0, false, false, 4>(x.data_ptr(), W.data_ptr(), out.data_ptr(), nullptr,
                                                             nullptr, M, N, K, (int)skew, 0);
    return;
  }
#ifdef GW_CL
  if (pollb >= 200) {
    TORCH_CHECK(split > 1 && wsw == 0 && nc == 1 && bm == 128 && pollb <= 203 &&
                    ((ks == 2 && sw == 4 && split <= 3) || (ks == 1 && sw == 8 && split == 3)),
                "gw_fwd CL: BM 128; ks 2 sw 4 split 2 / 3 or ks 1 sw 8 split 3; pollb 200..203");
#define GW_CLL(KS_, SW_, SP_)                                                                                \
  {                                                                                                          \
    auto f = pollb == 200   ? gw::launch<128, KS_, SW_, SP_, 1, false, 0, false, false, 1>                   \
             : pollb == 201 ? gw::launch<128, KS_, SW_, SP_, 1, false, 0, false, false, 2>                   \
             : pollb == 202 ? gw::launch<128, KS_, SW_, SP_, 1, false, 0, false, false, 3>                   \
                            : gw::launch<128, KS_, SW_, SP_, 1, false, 0, false, false, 4>;                  \
    f(x.data_ptr(), W.data_ptr(), out.data_ptr(), nullptr, nullptr, M, N, K, (int)skew, 0);                 \
  }
    if (ks == 2 && split == 2) GW_CLL(2, 4, 2)
    else if (ks == 2) GW_CLL(2, 4, 3)
    else GW_CLL(1, 8, 3)
#undef GW_CLL
    return;
  }
#endif
#ifdef GW_RS
  if (pollb >= 100) {
    TORCH_CHECK(split > 1 && cnt.numel() >= 2 * (N / 64) && wsw == 0 && nc == 1 && bm == 128 && ks == 2 && sw == 4,
                "gw_fwd RS: split > 1, BM 128 ks 2 sw 4, cnt 2 x N / 64 int32");
    if (split == 2) gw::launch<128, 2, 4, 2, 1, false, 0, false, true>(x.data_ptr(), W.data_ptr(), out.data_ptr(), wsp,
                                                                          cp, M, N, K, (int)skew, 0);
    else if (split == 3) gw::launch<128, 2, 4, 3, 1, false, 0, false, true>(x.data_ptr(), W.data_ptr(), out.data_ptr(),
                                                                               wsp, cp, M, N, K, (int)skew, 0);
    else TORCH_CHECK(false, "gw_fwd RS: split 2 or 3");
    return;
  }
#endif
  GW_CASE(2, 6, 1)
  GW_CASE(2, 6, 3)
  GW_CASE1(64, 2, 6, 1)
  GW_CASE1(64, 2, 6, 2)
  GW_CASE1(64, 1, 8, 3)
  GW_CASE1(128, 2, 4, 1)
  GW_CASE1(128, 2, 4, 2)
  GW_CASE1(128, 2, 4, 3)
#ifdef GW_DEV
  GW_CASE(2, 8, 1)
  GW_CASE(1, 8, 1)
  GW_CASE(2, 6, 2)
  GW_CASE(1, 8, 3)
  GW_CASE(1, 12, 3)
  GW_CASE(4, 4, 3)
  GW_CASE1(64, 2, 6, 3) GW_CASE1(128, 1, 8, 2) GW_CASE1(128, 1, 8, 3)
  GW_CASE1(256, 1, 5, 1) GW_CASE1(256, 1, 5, 2) GW_CASE1(256, 1, 5, 3)
  GW_CASE1(256, 1, 4, 1) GW_CASE1(256, 2, 2, 1)
  GW_CASE2(128, 2, 4, 1) GW_CASE2(128, 2, 4, 2) GW_CASE2(128, 2, 4, 3)
  GW_CASE2(128, 1, 8, 2) GW_CASE2(128, 1, 8, 3)
  GW_CASE2(256, 1, 5, 1) GW_CASE2(256, 1, 5, 2) GW_CASE2(256, 1, 5, 3) GW_CASE2(256, 1, 4, 1)
  GW_CASE2(64, 2, 6, 1) GW_CASE2(64, 2, 6, 2) GW_CASE2(64, 1, 8, 3)
#endif
#define GW_CASE3(BM_, KS_, SW_, SP_)                                                                           \
  if (wsw == 0 && nc == 3 && bm == BM_ && M == BM_ && ks == KS_ && sw == SW_ && split == SP_) {                        \
    gw::launch<BM_, KS_, SW_, SP_, 1, true>(x.data_ptr(), W.data_ptr(), out.data_ptr(), wsp, cp, M, N, K,     \
                                            (int)skew, (int)pollb);                                         \
    return;                                                                                                \
  }
#ifdef GW_DEV
#define GW_CASE4(BM_, KS_, SW_, SP_, WSW_)                                                                     \
  if (wsw == WSW_ && nc == 1 && bm == BM_ && ks == KS_ && sw == SW_ && split == SP_) {                         \
    gw::launch<BM_, KS_, SW_, SP_, 1, false, WSW_>(x.data_ptr(), W.data_ptr(), out.data_ptr(), wsp, cp, M, N, K, \
                                                   (int)skew, (int)pollb);                                     \
    return;                                                                                                    \
  }
  GW_CASE4(128, 2, 3, 1, 8) GW_CASE4(128, 2, 3, 2, 8) GW_CASE4(128, 2, 3, 3, 8)
  GW_CASE4(128, 1, 6, 1, 16) GW_CASE4(128, 1, 6, 2, 16) GW_CASE4(128, 1, 6, 3, 16)
  GW_CASE4(128, 1, 4, 1, 20) GW_CASE4(128, 1, 4, 2, 20) GW_CASE4(128, 1, 4, 3, 20)
#undef GW_CASE4
#define GW_CASE5(BM_, KS_, SW_, SP_)                                                                           \
  if (wsw == 0 && nc == 4 && bm == BM_ && ks == KS_ && sw == SW_ && split == SP_) {                            \
    gw::launch<BM_, KS_, SW_, SP_, 2, false, 0, true>(x.data_ptr(), W.data_ptr(), out.data_ptr(), wsp, cp, M, N, \
                                                      K, (int)skew, (int)pollb);                                 \
    return;                                                                                                      \
  }
  GW_CASE5(128, 1, 6, 1) GW_CASE5(128, 1, 6, 2) GW_CASE5(128, 1, 6, 3) GW_CASE5(128, 1, 6, 4) GW_CASE5(128, 1, 6, 7)
  GW_CASE5(128, 2, 3, 1) GW_CASE5(128, 2, 3, 2) GW_CASE5(128, 2, 3, 4) GW_CASE5(128, 2, 3, 7)
#undef GW_CASE5
  GW_CASE3(128, 2, 4, 1) GW_CASE3(128, 2, 4, 2) GW_CASE3(128, 2, 4, 3)
  GW_CASE3(128, 1, 8, 1) GW_CASE3(128, 1, 8, 2) GW_CASE3(128, 1, 8, 3)
#endif
#undef GW_CASE3
#undef GW_CASE2
#undef GW_CASE1
#undef GW_CASE
#undef GW_LAUNCH
  TORCH_CHECK(false, "gw_fwd: unsupported ks/sw/split");
}
#ifdef GW_DEV
void gw12_fwd(torch::Tensor x, torch::Tensor rec, torch::Tensor ktab, torch::Tensor esc, torch::Tensor out,
              torch::Tensor ws, torch::Tensor cnt, int64_t ks, int64_t sw, int64_t split, int64_t skew, int64_t pollb) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(M >= 1 && M <= 32 && N % 64 == 0 && K % (64 * ks) == 0 && skew >= 0 &&
                  (K / (64 * ks) - skew) / split >= 1,
              "gw12_fwd: M <= 32, N % 64, K % 64 ks, (K / 64 ks - skew) / split >= 1");
  TORCH_CHECK(rec.numel() >= (int64_t)N * K * 3 / 2 && ktab.numel() >= N / 16 && esc.numel() >= (int64_t)N / 16 * 128,
              "gw12_fwd: rec / ktab / esc sizes");
  TORCH_CHECK(split == 1 || (ws.numel() >= (int64_t)N / 64 * (split - 1) * 2048 && cnt.numel() >= N / 64),
              "gw12_fwd: ws / cnt");
  TORCH_CHECK(N / 64 * split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
              "gw12_fwd: one wave (the owner waits for its row block's other CTAs)");
  float* wsp = split > 1 ? ws.data_ptr<float>() : nullptr;
  unsigned* cp = split > 1 ? reinterpret_cast<unsigned*>(cnt.data_ptr<int>()) : nullptr;
  const int bm = M <= 8 ? 8 : M <= 16 ? 16 : 32;
#define GW12_LAUNCH(BM_, KS_, SW_, SP_)                                                                           \
  gw::launch12<BM_, KS_, SW_, SP_>(x.data_ptr(), rec.data_ptr(), ktab.data_ptr(), esc.data_ptr(), out.data_ptr(), \
                                   wsp, cp, M, N, K, (int)skew, (int)pollb)
#define GW12_CASE(KS_, SW_, SP_)                     \
  if (ks == KS_ && sw == SW_ && split == SP_) {      \
    if (bm == 8) GW12_LAUNCH(8, KS_, SW_, SP_);      \
    else if (bm == 16) GW12_LAUNCH(16, KS_, SW_, SP_); \
    else GW12_LAUNCH(32, KS_, SW_, SP_);             \
    return;                                          \
  }
  GW12_CASE(2, 6, 1)
  GW12_CASE(2, 8, 1)
  GW12_CASE(2, 6, 2)
  GW12_CASE(2, 8, 2)
  GW12_CASE(2, 6, 3)
  GW12_CASE(4, 4, 3)
  GW12_CASE(4, 4, 1)
  GW12_CASE(4, 4, 2)
#undef GW12_CASE
#undef GW12_LAUNCH
  TORCH_CHECK(false, "gw12_fwd: unsupported ks/sw/split");
}
void gn_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t tt, int64_t ks, int64_t sw) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % 36 == 0 && K % (64 * ks) == 0 && M > tt && M <= 2 * tt && W.numel() == (int64_t)N / 36 * 40 * K,
              "gn_fwd: N % 36, K % 64 ks, tt < M <= 2 tt, W padded to 40 rows per 36");
#define GN_CASE(TT_, KS_, SW_)                                                                      \
  if (tt == TT_ && ks == KS_ && sw == SW_) {                                                        \
    gw::launchn<TT_, KS_, SW_>(x.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K);                \
    return;                                                                                         \
  }
  GN_CASE(64, 2, 4) GN_CASE(64, 2, 6) GN_CASE(64, 4, 3) GN_CASE(64, 1, 8)
  GN_CASE(64, 2, 8) GN_CASE(128, 2, 4) GN_CASE(128, 1, 8) GN_CASE(128, 2, 5) GN_CASE(128, 1, 10)
#undef GN_CASE
  TORCH_CHECK(false, "gn_fwd: unsupported tt / ks / sw");
}
#endif
void gwd_fwd(torch::Tensor x, torch::Tensor rec, torch::Tensor ktab, torch::Tensor esc, torch::Tensor out,
             torch::Tensor ws, torch::Tensor cnt, int64_t ks, int64_t sr, int64_t sd, int64_t split, int64_t skew,
             int64_t pollb, int64_t dw) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(M >= 1 && M <= 128 && N % 64 == 0 && K % (64 * ks) == 0 && skew >= 0 &&
                  (K / (64 * ks) - skew) / split >= 1,
              "gwd_fwd: M <= 128, N % 64, K % 64 ks, (K / 64 ks - skew) / split >= 1");
  TORCH_CHECK(rec.numel() >= (int64_t)N * K * 3 / 2 && ktab.numel() >= N / 16 && esc.numel() >= (int64_t)N / 16 * 128,
              "gwd_fwd: rec / ktab / esc sizes");
  const int bm = M <= 8 ? 8 : M <= 16 ? 16 : M <= 32 ? 32 : M <= 64 ? 64 : 128;
  TORCH_CHECK(split == 1 || (ws.numel() >= (int64_t)N / 64 * (split - 1) * 64 * bm && cnt.numel() >= N / 64),
              "gwd_fwd: ws / cnt");
  TORCH_CHECK(N / 64 * split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
              "gwd_fwd: one wave (the owner waits for its row block's other CTAs)");
  float* wsp = split > 1 ? ws.data_ptr<float>() : nullptr;
  unsigned* cp = split > 1 ? reinterpret_cast<unsigned*>(cnt.data_ptr<int>()) : nullptr;
#define GWD_LAUNCH(BM_, KS_, SR_, SD_, SP_, DW_)                                                                  \
  gw::launchd<BM_, KS_, SR_, SD_, SP_, DW_>(x.data_ptr(), rec.data_ptr(), ktab.data_ptr(), esc.data_ptr(),         \
                                            out.data_ptr(), wsp, cp, M, N, K, (int)skew, (int)pollb)
#define GWD_CASE(KS_, SR_, SD_, SP_, DW_)                                                \
  if (bm <= 32 && ks == KS_ && sr == SR_ && sd == SD_ && split == SP_ && dw == DW_) {   \
    if (bm == 8) GWD_LAUNCH(8, KS_, SR_, SD_, SP_, DW_);                                 \
    else if (bm == 16) GWD_LAUNCH(16, KS_, SR_, SD_, SP_, DW_);                          \
    else GWD_LAUNCH(32, KS_, SR_, SD_, SP_, DW_);                                        \
    return;                                                                              \
  }
#define GWD_CASE1(BM_, KS_, SR_, SD_, SP_, DW_)                                                  \
  if (bm == BM_ && ks == KS_ && sr == SR_ && sd == SD_ && split == SP_ && dw == DW_) {          \
    GWD_LAUNCH(BM_, KS_, SR_, SD_, SP_, DW_);                                                    \
    return;                                                                                      \
  }
  GWD_CASE1(32, 2, 7, 4, 1, 12)
#ifdef GW_DEV
  GWD_CASE(2, 8, 3, 1, 4)
  GWD_CASE(2, 9, 4, 1, 12)
  GWD_CASE(2, 8, 3, 1, 8)
  GWD_CASE(2, 7, 4, 1, 8)
  GWD_CASE(2, 7, 4, 1, 12)
  GWD_CASE(2, 7, 4, 1, 16)
  GWD_CASE(1, 12, 6, 1, 8)
  GWD_CASE(1, 12, 6, 1, 16)
  GWD_CASE(2, 8, 3, 2, 8)
  GWD_CASE(2, 7, 4, 2, 8)
  GWD_CASE(2, 7, 4, 2, 12)
  GWD_CASE(2, 7, 4, 2, 16)
  GWD_CASE(1, 12, 6, 2, 8)
  GWD_CASE(1, 12, 6, 2, 16)
  GWD_CASE1(128, 1, 6, 3, 1, 4)
  GWD_CASE1(128, 1, 6, 3, 2, 4)
  GWD_CASE1(128, 2, 4, 2, 1, 4)
  GWD_CASE1(128, 2, 4, 2, 2, 4)
  GWD_CASE1(128, 1, 6, 3, 1, 8)
  GWD_CASE1(128, 1, 6, 3, 2, 8)
  GWD_CASE(2, 7, 4, 3, 12)
  GWD_CASE(2, 7, 4, 3, 8)
  GWD_CASE(2, 6, 4, 3, 12)
#endif
#undef GWD_CASE1
#undef GWD_CASE
#undef GWD_LAUNCH
  TORCH_CHECK(false, "gwd_fwd: unsupported ks/sr/sd/split/dw");
}
#ifdef GW_TRACE
torch::Tensor gw_trace_read(int64_t n) {
  auto t = torch::empty({n, 16}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr(), gw::gw_trace_buf, (size_t)n * 128));
  auto z = torch::zeros({n, 16}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(gw::gw_trace_buf, z.data_ptr(), (size_t)n * 128));
  return t;
}
#endif
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <array>
#include <type_traits>
namespace dr {
__device__ __forceinline__ int4 ldw(const int4* p) {
  int4 v;
#if OKC_NOWCOPY
  const uint4 u = okc::opq4((uint32_t)(size_t)p);
  v.x = (int)u.x, v.y = (int)u.y, v.z = (int)u.z, v.w = (int)u.w;
#else
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}
__device__ __forceinline__ uint4 ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dec_step(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t e03 = prmt(T0, T1, cm), e47 = prmt(T0, T1, cm >> 16);
  a[0] = prmt(L0, e03, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = prmt(L0, e03, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = prmt(L1, e47, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = prmt(L1, e47, 0x7362u) | (C & 0x80008000u);
}
__device__ __forceinline__ void dec_step9(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hlo = (C & 0x87878787u) + Tb, hhi = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = prmt(L0, hlo, 0x5140u);
  a[1] = prmt(L0, hlo, 0x7362u);
  a[2] = prmt(L1, hhi, 0x5140u);
  a[3] = prmt(L1, hhi, 0x7362u);
}
template <int FMT> constexpr bool HILO = FMT == 2 || FMT == 3;
template <int FMT> struct Fmt {
  static constexpr int NP = FMT == 0 ? 4 : FMT == 2 ? 8 : FMT == 3 ? 6 : 3, NA = HILO<FMT> ? 32 : 16;
};
template <int FMT>
__device__ __forceinline__ void decode(const int4 (&w)[Fmt<FMT>::NP], uint32_t (&A)[Fmt<FMT>::NA], uint32_t T0,
                                       uint32_t T1, uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 4) {
    dec_step9(w[0].x, w[0].y, w[2].x, T0, A + 0);
    dec_step9(w[0].z, w[0].w, w[2].y, T0, A + 4);
    dec_step9(w[1].x, w[1].y, w[2].z, T0, A + 8);
    dec_step9(w[1].z, w[1].w, w[2].w, T0, A + 12);
  } else if constexpr (FMT == 1 || FMT == 3) {
#pragma unroll
    for (int h = 0; h < (FMT == 3 ? 2 : 1); ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      dec_step(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      dec_step(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      dec_step(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      dec_step(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  } else {
#pragma unroll
    for (int p = 0; p < Fmt<FMT>::NP; ++p) {
      A[4 * p + 0] = w[p].x; A[4 * p + 1] = w[p].y; A[4 * p + 2] = w[p].z; A[4 * p + 3] = w[p].w;
    }
  }
}
template <int NA>
__device__ __forceinline__ void patch(uint32_t (&A)[NA], uint32_t e) {
  const uint32_t r = (e >> 8) & (NA - 1u), xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int i = 0; i < NA; ++i)
    if (r == (uint32_t)i) A[i] ^= xr;
}
constexpr int ESC_CAP = 32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define DR_CLUSTER_OK 0
#else
#define DR_CLUSTER_OK 1
#endif
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int N, int K, int VAR = 0>
__global__ void __launch_bounds__(WR * WK * 32) dr_kernel(const int4* __restrict__ wp,
                                                          const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
                                                          const uint32_t* __restrict__ esc, int m, uint32_t T0,
                                                          uint32_t T1, uint32_t U0, uint32_t U1) {
  static_assert(K == S * WK * KU * 64 && N % (16 * WR) == 0 && KU >= ST, "dr: geometry");
#if OKC_NOMATH
  okc::clock_hold();
#endif
  constexpr bool W12 = FMT == 1 || FMT == 3 || FMT == 4;
  constexpr bool XL = VAR & 1, EF = VAR & 2;
  constexpr int RED = (VAR >> 2) & 1;
  static_assert((VAR & 3) == 0 || (W12 && S == 1), "dr: VAR");
  if constexpr (FMT == 4) T0 = (T0 & 0xFFu) * 0x01010101u;
  constexpr int NP = Fmt<FMT>::NP, NA = Fmt<FMT>::NA, NW = WR * WK, G = N / 16 * WK * S, NI = WR * MT * 32;
  using OutT = typename std::conditional<HILO<FMT>, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  constexpr size_t SSTR = (size_t)G * NP * 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wr = warp % WR, wk = warp / WR;
  const int ky = S > 1 ? (int)blockIdx.y : 0;
  const int gw = (ky * (int)gridDim.x + blockIdx.x) * NW + warp;
  const int4* wq = wp + (size_t)gw * (NP * 32) + lane;
  const __nv_bfloat16* xq[MT];
#pragma unroll
  for (int n = 0; n < MT; ++n)
    xq[n] = x + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + (ky * WK + wk) * KU * 64 + (lane & 3) * 16;
#ifdef DR_CP
  extern __shared__ __align__(16) unsigned char dr_ring[];
  constexpr int SLOT = (NP + 2 * MT) * 512;
  const uint32_t r0 = su32(dr_ring) + warp * ST * SLOT + lane * 16;
  auto load = [&](int slot, int s) {
    if (s < KU) {
#pragma unroll
      for (int p = 0; p < NP; ++p)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(r0 + slot * SLOT + p * 512),
                     "l"(wq + (size_t)s * SSTR + p * 32) : "memory");
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(r0 + slot * SLOT + (NP + 2 * n + hh) * 512),
                       "l"(xq[n] + s * 64 + 8 * hh) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  auto lds = [&](uint32_t a) {
    int4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
  };
#else
  int4 w[ST][NP];
  uint4 xv[ST][MT][2];
  auto loadw = [&](int slot, int s) {
#pragma unroll
    for (int p = 0; p < NP; ++p) w[slot][p] = ldw(wq + (size_t)s * SSTR + p * 32);
  };
  auto loadx = [&](int slot, int s) {
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      xv[slot][n][0] = ldx(xq[n] + s * 64);
      xv[slot][n][1] = ldx(xq[n] + s * 64 + 8);
    }
  };
  auto load = [&](int slot, int s) {
    loadw(slot, s);
    if constexpr (!XL) loadx(slot, s);
  };
#endif
  uint32_t my_e = ~0u, head = ~0u;
  int ep = 0;
  if constexpr (W12 && EF) my_e = lde(esc + (size_t)gw * ESC_CAP + lane);
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  static_assert(S == 1 || NI % S == 0, "dr: reduce-scatter share");
  constexpr int SH = NI / S;
  static_assert(RED == 0 || (RED == 1 && S > 1), "dr: gather needs a cluster");
  constexpr int RSH = RED == 1 ? NI : SH;
  __shared__ __align__(16) float4 recv[S > 1 ? S * RSH : 1];
  __shared__ __align__(8) uint64_t bar;
  if constexpr (S > 1) {
#if DR_CLUSTER_OK
    if (threadIdx.x == 0 && (RED == 0 || blockIdx.y == 0)) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(su32(&bar)) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(&bar)),
                   "r"((uint32_t)((S - 1) * RSH * 16)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
  }
  if constexpr (W12) {
    if constexpr (!EF) my_e = __ldg(esc + (size_t)gw * ESC_CAP + lane);
    head = __shfl_sync(0xffffffffu, my_e, 0);
  }
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  float acl[HILO<FMT> ? MT : 1][4];
#pragma unroll
  for (int n = 0; n < (HILO<FMT> ? MT : 1); ++n) acl[n][0] = acl[n][1] = acl[n][2] = acl[n][3] = 0.f;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      if (KU % ST && si >= KU) break;
      uint32_t A[NA];
      uint32_t B[MT][8];
#ifdef DR_CP
      asm volatile("cp.async.wait_group %0;" ::"n"(ST - 1) : "memory");
      {
        int4 wv[NP];
#pragma unroll
        for (int p = 0; p < NP; ++p) wv[p] = lds(r0 + s * SLOT + p * 512);
        decode<FMT>(wv, A, T0, T1, U0, U1);
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const int4 b0 = lds(r0 + s * SLOT + (NP + 2 * n) * 512), b1 = lds(r0 + s * SLOT + (NP + 2 * n + 1) * 512);
          B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w;
          B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;
        }
      }
      load(s, si + ST);
#else
#if OKC_NOMATH
#pragma unroll
      for (int p = 0; p < NP; ++p)
        okc::fold(acc[0][p & 3], (uint32_t)(w[s][p].x ^ w[s][p].y ^ w[s][p].z ^ w[s][p].w));
#else
      decode<FMT>(w[s], A, T0, T1, U0, U1);
#endif
      if constexpr (XL) {
        if (si + ST < KU) loadw(s, si + ST);
        loadx(s, si);
      }
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        B[n][0] = xv[s][n][0].x; B[n][1] = xv[s][n][0].y; B[n][2] = xv[s][n][0].z; B[n][3] = xv[s][n][0].w;
        B[n][4] = xv[s][n][1].x; B[n][5] = xv[s][n][1].y; B[n][6] = xv[s][n][1].z; B[n][7] = xv[s][n][1].w;
      }
      if constexpr (!XL) {
        if (si + ST < KU) load(s, si + ST);
      }
#endif
#if OKC_NOMATH
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          okc::fold_mma2(acc[n], B[n][2 * q], B[n][2 * q + 1]);
          if constexpr (HILO<FMT>) okc::fold_mma2(acl[n], B[n][2 * q], B[n][2 * q + 1]);
        }
#else
      if constexpr (W12) {
        while ((head >> 18) == (uint32_t)si) {
          if (lane == (int)((head >> 13) & 31u)) patch(A, head);
          ++ep;
          head = ep < ESC_CAP ? __shfl_sync(0xffffffffu, my_e, ep) : ~0u;
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          mma(acc[n], A + 4 * q, B[n][2 * q], B[n][2 * q + 1]);
          if constexpr (HILO<FMT>) mma(acl[n], A + 16 + 4 * q, B[n][2 * q], B[n][2 * q + 1]);
        }
#endif
    }
  }
  if constexpr (HILO<FMT>) {
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[n][c] += acl[n][c];
  }
  auto emit = [&](int n, int ln, int t, const float (&v)[4]) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      if (tok < m) {
        OutT* o = out + (size_t)tok * N + t * 16 + (ln >> 2) + 8 * (c >> 1);
        if constexpr (HILO<FMT>) *o = v[c];
        else *o = __float2bfloat16_rn(v[c]);
      }
    }
  };
  if constexpr (WK == 1 && S == 1) {
#pragma unroll
    for (int n = 0; n < MT; ++n) emit(n, lane, blockIdx.x * WR + wr, acc[n]);
  } else {
    __shared__ float4 part[WK > 1 ? NW * MT * 32 : 1];
    if constexpr (WK > 1) {
#pragma unroll
      for (int n = 0; n < MT; ++n)
        part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
      __syncthreads();
    }
    auto csum = [&](int idx, float (&v)[4]) {
      const int ln = idx & 31, n = (idx >> 5) % MT, r = idx / (32 * MT);
      v[0] = v[1] = v[2] = v[3] = 0.f;
#pragma unroll
      for (int j = 0; j < WK; ++j) {
        const float4 p = part[((j * WR + r) * MT + n) * 32 + ln];
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
      }
    };
    if constexpr (S == 1) {
      for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
        float v[4];
        csum(idx, v);
        emit((idx >> 5) % MT, idx & 31, blockIdx.x * WR + idx / (32 * MT), v);
      }
    } else {
#if DR_CLUSTER_OK
      const uint32_t rank = blockIdx.y;
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      auto route = [&](int idx, const float (&v)[4]) {
        const int own = RED == 1 ? 0 : idx / SH;
        float4* dst = &recv[rank * RSH + (RED == 1 ? idx : idx % SH)];
        if (own == (int)rank) {
          *dst = make_float4(v[0], v[1], v[2], v[3]);
        } else {
          uint32_t ra, rb;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(su32(dst)), "r"(own));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(su32(&bar)), "r"(own));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       ::"r"(ra), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(rb) : "memory");
        }
      };
      if constexpr (WK == 1) {
#pragma unroll
        for (int n = 0; n < MT; ++n) route((wr * MT + n) * 32 + lane, acc[n]);
      } else {
        for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
          float v[4];
          csum(idx, v);
          route(idx, v);
        }
      }
      if constexpr (RED == 1) {
        if (rank != 0) return;
        if constexpr (WK == 1) __syncthreads();
      } else {
        __syncthreads();
      }
      {
        uint32_t ok = 0;
        while (!ok)
          asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                       " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(su32(&bar)) : "memory");
      }
      for (int i = threadIdx.x; i < (RED == 1 ? NI : SH); i += NW * 32) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int r = 0; r < S; ++r) {
          const float4 p = recv[r * RSH + i];
          v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
        }
        const int idx = RED == 1 ? i : rank * SH + i;
        emit((idx >> 5) % MT, idx & 31, blockIdx.x * WR + idx / (32 * MT), v);
      }
#endif
    }
  }
}
template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int XU, int N, int K>
__global__ void __launch_bounds__(WR * WK * 32, 1) dx_kernel(const __grid_constant__ CUtensorMap tmx,
                                                             const int4* __restrict__ wp,
                                                             const __nv_bfloat16* __restrict__ x,
                                                             void* __restrict__ outp, const uint32_t* __restrict__ esc,
                                                             int m, uint32_t T0, uint32_t T1, uint32_t U0, uint32_t U1) {
  static_assert(K == S * WK * KU * 64 && N % (16 * WR) == 0 && KU >= ST && KU % XU == 0, "dx: geometry");
  constexpr bool W12 = FMT == 1 || FMT == 3 || FMT == 4;
  constexpr int NP = Fmt<FMT>::NP, NA = Fmt<FMT>::NA, NW = WR * WK, G = N / 16 * WK * S, NI = WR * MT * 32;
  constexpr int UB = MT * 1024, NB = KU / XU;
  using OutT = typename std::conditional<HILO<FMT>, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  constexpr size_t SSTR = (size_t)G * NP * 32;
  extern __shared__ __align__(1024) unsigned char dx_smem[];
  const uint32_t xs = (su32(dx_smem) + 1023u) & ~1023u;
  float4* part = reinterpret_cast<float4*>(dx_smem + (xs - su32(dx_smem)));
  __shared__ __align__(8) uint64_t xb[WK * NB];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wr = warp % WR, wk = warp / WR;
  const int ky = S > 1 ? (int)blockIdx.y : 0;
  const int gw = (ky * (int)gridDim.x + blockIdx.x) * NW + warp;
  const int4* wq = wp + (size_t)gw * (NP * 32) + lane;
  int4 w[ST][NP];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int p = 0; p < NP; ++p) w[slot][p] = ldw(wq + (size_t)s * SSTR + p * 32);
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  static_assert(S == 1 || NI % S == 0, "dx: reduce-scatter share");
  constexpr int SH = NI / S;
  __shared__ __align__(16) float4 recv[S > 1 ? NI : 1];
  __shared__ __align__(8) uint64_t bar;
#if DR_CLUSTER_OK
  if (threadIdx.x == 0) {
    for (int i = 0; i < WK * NB; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(su32(&xb[i])) : "memory");
    if constexpr (S > 1) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(su32(&bar)) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(&bar)),
                   "r"((uint32_t)((S - 1) * SH * 16)) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int b = 0; b < NB; ++b)
      for (int j = 0; j < WK; ++j) {
        uint64_t* mb = &xb[j * NB + b];
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(mb)), "r"(XU * UB)
                     : "memory");
        asm volatile(
            "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
            "[%5];" ::"r"(xs + (j * KU + b * XU) * UB), "l"(&tmx), "r"(0), "r"(0), "r"((ky * WK + j) * KU + b * XU),
            "r"(su32(mb))
            : "memory");
      }
  }
  if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#else
  for (int i = threadIdx.x; i < WK * KU * 8 * MT * 8; i += NW * 32) {
    const int c = i & 7, r = (i >> 3) % (8 * MT), ju = (i >> 3) / (8 * MT), j = ju / KU, u = ju % KU;
    const __nv_bfloat16* src = x + (size_t)min(r, m - 1) * K + ((ky * WK + j) * KU + u) * 64 + c * 8;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(xs + ju * UB + r * 128 + ((c ^ (r & 7)) * 16)),
                 "l"(src), "r"(r < m ? 16 : 0) : "memory");
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
#endif
  uint32_t my_e = ~0u, head = ~0u;
  int ep = 0;
  if constexpr (W12) {
    my_e = __ldg(esc + (size_t)gw * ESC_CAP + lane);
    head = __shfl_sync(0xffffffffu, my_e, 0);
  }
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  const uint32_t xl = xs + wk * KU * UB + (lane >> 2) * 128;
  const uint32_t xo0 = (((lane & 3) * 2) ^ (lane >> 2)) * 16, xo1 = (((lane & 3) * 2 + 1) ^ (lane >> 2)) * 16;
#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      if (KU % ST && si >= KU) break;
#if DR_CLUSTER_OK
      if (si % XU == 0) {
        const uint32_t mb = su32(&xb[wk * NB + si / XU]);
        uint32_t ok = 0;
        while (!ok)
          asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n"
                       " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(mb) : "memory");
      }
#endif
      uint32_t A[NA];
      uint32_t B[MT][8];
      decode<FMT>(w[s], A, T0, T1, U0, U1);
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const uint32_t a = xl + si * UB + n * 1024;
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(B[n][0]), "=r"(B[n][1]), "=r"(B[n][2]), "=r"(B[n][3]) : "r"(a + xo0) : "memory");
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(B[n][4]), "=r"(B[n][5]), "=r"(B[n][6]), "=r"(B[n][7]) : "r"(a + xo1) : "memory");
      }
      if (si + ST < KU) load(s, si + ST);
      if constexpr (W12) {
        while ((head >> 18) == (uint32_t)si) {
          if (lane == (int)((head >> 13) & 31u)) patch(A, head);
          ++ep;
          head = ep < ESC_CAP ? __shfl_sync(0xffffffffu, my_e, ep) : ~0u;
        }
      }
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          mma(acc[n], A + 4 * q, B[n][2 * q], B[n][2 * q + 1]);
          if constexpr (HILO<FMT>) mma(acc[n], A + 16 + 4 * q, B[n][2 * q], B[n][2 * q + 1]);
        }
    }
  }
  auto emit = [&](int n, int ln, int t, const float (&v)[4]) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      if (tok < m) {
        OutT* o = out + (size_t)tok * N + t * 16 + (ln >> 2) + 8 * (c >> 1);
        if constexpr (HILO<FMT>) *o = v[c];
        else *o = __float2bfloat16_rn(v[c]);
      }
    }
  };
  if constexpr (WK == 1 && S == 1) {
#pragma unroll
    for (int n = 0; n < MT; ++n) emit(n, lane, blockIdx.x * WR + wr, acc[n]);
  } else {
    if constexpr (WK > 1) {
      __syncthreads();
#pragma unroll
      for (int n = 0; n < MT; ++n)
        part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
      __syncthreads();
    }
    auto csum = [&](int idx, float (&v)[4]) {
      const int ln = idx & 31, n = (idx >> 5) % MT, r = idx / (32 * MT);
      v[0] = v[1] = v[2] = v[3] = 0.f;
#pragma unroll
      for (int j = 0; j < WK; ++j) {
        const float4 p = part[((j * WR + r) * MT + n) * 32 + ln];
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
      }
    };
    if constexpr (S == 1) {
      for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
        float v[4];
        csum(idx, v);
        emit((idx >> 5) % MT, idx & 31, blockIdx.x * WR + idx / (32 * MT), v);
      }
    } else {
#if DR_CLUSTER_OK
      const uint32_t rank = blockIdx.y;
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      auto route = [&](int idx, const float (&v)[4]) {
        const int own = idx / SH;
        float4* dst = &recv[rank * SH + idx % SH];
        if (own == (int)rank) {
          *dst = make_float4(v[0], v[1], v[2], v[3]);
        } else {
          uint32_t ra, rb;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(su32(dst)), "r"(own));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(su32(&bar)), "r"(own));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       ::"r"(ra), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(rb) : "memory");
        }
      };
      if constexpr (WK == 1) {
#pragma unroll
        for (int n = 0; n < MT; ++n) route((wr * MT + n) * 32 + lane, acc[n]);
      } else {
        for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
          float v[4];
          csum(idx, v);
          route(idx, v);
        }
      }
      __syncthreads();
      {
        uint32_t ok = 0;
        while (!ok)
          asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                       " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(su32(&bar)) : "memory");
      }
      for (int i = threadIdx.x; i < SH; i += NW * 32) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int r = 0; r < S; ++r) {
          const float4 p = recv[r * SH + i];
          v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
        }
        const int idx = rank * SH + i;
        emit((idx >> 5) % MT, idx & 31, blockIdx.x * WR + idx / (32 * MT), v);
      }
#endif
    }
  }
}
__device__ __noinline__ void ring_trap() { asm volatile("trap;"); }
template <int FEN>
__device__ __forceinline__ void order_fence(int m) {
  if constexpr (FEN) {
    uint32_t c;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(c));
    if ((c & (uint32_t)m) == 0xFFFFFFFFu) {
      if constexpr (FEN == 2) ring_trap();
      else asm volatile("trap;");
    }
  }
}
template <int FMT, int MT, int WR, int WK, int KU, int FEN, int N, int K>
__global__ void __launch_bounds__(WR * WK * 32) dr_ring_kernel(const int4* __restrict__ wp,
                                                               const __nv_bfloat16* __restrict__ x,
                                                               __nv_bfloat16* __restrict__ out,
                                                               const uint32_t* __restrict__ esc, int m, uint32_t T0,
                                                               uint32_t T1) {
  static_assert((FMT == 1 || FMT == 4) && K == WK * KU * 64 && N % (16 * WR) == 0 && KU % 2 == 0 && KU >= 2,
                "ring: geometry");
#if OKC_NOMATH
  okc::clock_hold();
#endif
  constexpr int NP = 3, NW = WR * WK, G = N / 16 * WK, NI = WR * MT * 32;
  constexpr size_t SSTR = (size_t)G * NP * 32;
  constexpr int SLOT = NW * NP * 512;
  if constexpr (FMT == 4) T0 = (T0 & 0xFFu) * 0x01010101u;
  extern __shared__ __align__(16) unsigned char ring[];
  float4* part = reinterpret_cast<float4*>(ring + 2 * SLOT);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wk = warp / WR;
  const int gw = blockIdx.x * NW + warp;
  const int4* wq = wp + (size_t)gw * (NP * 32) + lane;
  const uint32_t rb = su32(ring) + warp * (NP * 512) + lane * 16;
  const __nv_bfloat16* xq[MT];
#pragma unroll
  for (int n = 0; n < MT; ++n)
    xq[n] = x + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + wk * KU * 64 + (lane & 3) * 16;
  uint32_t my_e = lde(esc + (size_t)gw * ESC_CAP + lane);
  auto issue = [&](int slot, int s) {
    if (s < KU) {
#pragma unroll
      for (int p = 0; p < NP; ++p)
#if OKC_NOWCOPY
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" ::"r"(rb + slot * SLOT + p * 512),
                     "l"(wq + (size_t)s * SSTR + p * 32) : "memory");
#else
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(rb + slot * SLOT + p * 512),
                     "l"(wq + (size_t)s * SSTR + p * 32) : "memory");
#endif
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  uint4 xv[2][MT][2];
  auto loadx = [&](int slot, int s) {
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      xv[slot][n][0] = ldx(xq[n] + s * 64);
      xv[slot][n][1] = ldx(xq[n] + s * 64 + 8);
    }
  };
  auto lds = [&](uint32_t a) {
    int4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)
                 : "memory");
    return v;
  };
  issue(0, 0);
  issue(1, 1);
  loadx(0, 0);
  loadx(1, 1);
  order_fence<FEN>(m);
  uint32_t head = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll 1
  for (int i = 0; i < KU; i += 2) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int si = i + s;
      asm volatile("cp.async.wait_group 1;" ::: "memory");
      uint32_t A[16];
#if !OKC_NOMATH
      int4 wv[NP];
#pragma unroll
      for (int p = 0; p < NP; ++p) wv[p] = lds(rb + s * SLOT + p * 512);
      decode<FMT>(wv, A, T0, T1, 0u, 0u);
#endif
      issue(s, si + 2);
      uint32_t B[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        B[n][0] = xv[s][n][0].x; B[n][1] = xv[s][n][0].y; B[n][2] = xv[s][n][0].z; B[n][3] = xv[s][n][0].w;
        B[n][4] = xv[s][n][1].x; B[n][5] = xv[s][n][1].y; B[n][6] = xv[s][n][1].z; B[n][7] = xv[s][n][1].w;
      }
      if (si + 2 < KU) loadx(s, si + 2);
      order_fence<FEN>(m);
#if OKC_NOMATH
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int n = 0; n < MT; ++n) okc::fold_mma2(acc[n], B[n][2 * q], B[n][2 * q + 1]);
#else
      while ((head >> 18) == (uint32_t)si) {
        if (lane == (int)((head >> 13) & 31u)) patch(A, head);
        ++ep;
        head = ep < ESC_CAP ? __shfl_sync(0xffffffffu, my_e, ep) : ~0u;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int n = 0; n < MT; ++n) mma(acc[n], A + 4 * q, B[n][2 * q], B[n][2 * q + 1]);
#endif
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll
  for (int n = 0; n < MT; ++n)
    part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
    const int ln = idx & 31, n = (idx >> 5) % MT, r = idx / (32 * MT);
    float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < WK; ++j) {
      const float4 pp = part[((j * WR + r) * MT + n) * 32 + ln];
      v[0] += pp.x; v[1] += pp.y; v[2] += pp.z; v[3] += pp.w;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      if (tok < m)
        out[(size_t)tok * N + (blockIdx.x * WR + r) * 16 + (ln >> 2) + 8 * (c >> 1)] = __float2bfloat16_rn(v[c]);
    }
  }
}
template <int FMT, int MT, int WR, int WK, int KU, int FEN, int N, int K>
void ring_launch(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out, const torch::Tensor& esc,
                 int64_t t01) {
  const int m = x.size(0);
  constexpr int SMEM = 2 * WR * WK * 3 * 512 + WR * WK * MT * 32 * 16;
  TORCH_CHECK(m >= 1 && m <= 8 * MT && x.size(1) == K && out.size(1) == N && out.size(0) == m, "ring: shapes");
  TORCH_CHECK(W.numel() * W.element_size() == (int64_t)N / 16 * (K / 64) * 3 * 512, "ring: weights");
  TORCH_CHECK(esc.numel() == (int64_t)N / 16 * WK * ESC_CAP, "ring: escapes");
  TORCH_CHECK(out.element_size() == 2, "ring: output dtype");
  auto kern = dr_ring_kernel<FMT, MT, WR, WK, KU, FEN, N, K>;
  if constexpr (SMEM > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  kern<<<N / (16 * WR), WR * WK * 32, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const int4*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<const uint32_t*>(esc.data_ptr()), m,
      (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int N, int K, int VAR = 0>
void launch(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out, const torch::Tensor& esc,
            int64_t t01, int64_t u01) {
  const int m = x.size(0);
  TORCH_CHECK(m >= 1 && m <= 8 * MT && x.size(1) == K && out.size(1) == N && out.size(0) == m, "dr: shapes");
  TORCH_CHECK(W.numel() * W.element_size() == (int64_t)N / 16 * (K / 64) * Fmt<FMT>::NP * 512, "dr: weights");
  TORCH_CHECK((FMT != 1 && FMT != 3 && FMT != 4) || esc.numel() == (int64_t)N / 16 * WK * S * ESC_CAP, "dr: escapes");
  TORCH_CHECK(out.element_size() == (HILO<FMT> ? 4 : 2), "dr: output dtype");
  auto kern = dr_kernel<FMT, MT, ST, WR, WK, KU, S, N, K, VAR>;
  constexpr bool W12L = FMT == 1 || FMT == 3 || FMT == 4;
#ifndef DR_CP
  if constexpr (S == 1) {
    kern<<<N / (16 * WR), WR * WK * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const int4*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        out.data_ptr(), W12L ? reinterpret_cast<const uint32_t*>(esc.data_ptr()) : nullptr, m,
        (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
        (uint32_t)((uint64_t)u01 >> 32));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#endif
  cudaLaunchConfig_t lc = {};
#ifdef DR_CP
  lc.dynamicSmemBytes = (size_t)WR * WK * ST * (Fmt<FMT>::NP + 2 * MT) * 512;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)lc.dynamicSmemBytes));
#endif
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / (16 * WR), S, 1);
  lc.blockDim = dim3(WR * WK * 32, 1, 1);
  lc.stream = at::cuda::getCurrentCUDAStream();
  if (S > 1) {
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device());
    TORCH_CHECK(major >= 9, "dr: S > 1 needs sm_90");
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    if constexpr (S > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(W.data_ptr()),
                                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr(),
                                    W12L ? reinterpret_cast<const uint32_t*>(esc.data_ptr()) : nullptr,
                                    m, (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32),
                                    (uint32_t)(u01 & 0xffffffff), (uint32_t)((uint64_t)u01 >> 32)));
}
template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int N, int K, int VAR = 0>
std::array<int64_t, 5> occupancy() {
  auto kern = dr_kernel<FMT, MT, ST, WR, WK, KU, S, N, K, VAR>;
  cudaFuncAttributes fa;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, kern));
  int per_sm = 0, clusters = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, WR * WK * 32, 0));
  if constexpr (S > 1) {
    if constexpr (S > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    cudaLaunchConfig_t lc = {};
    cudaLaunchAttribute at[1];
    lc.gridDim = dim3(N / (16 * WR), S, 1);
    lc.blockDim = dim3(WR * WK * 32, 1, 1);
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&clusters, kern, &lc));
  } else {
    int sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    clusters = per_sm * sms;
  }
  return {clusters, fa.numRegs, (int64_t)fa.sharedSizeBytes, (int64_t)fa.localSizeBytes, per_sm};
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int bm, int xu) {
  CUtensorMap mp;
  const cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)bm, (cuuint32_t)xu};
  const cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return mp;
}
template <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int XU, int N, int K>
void dx_launch(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out, const torch::Tensor& esc,
               int64_t t01, int64_t u01) {
  const int m = x.size(0);
  TORCH_CHECK(m >= 1 && m <= 8 * MT && x.size(1) == K && out.size(1) == N && out.size(0) == m, "dx: shapes");
  TORCH_CHECK(W.numel() * W.element_size() == (int64_t)N / 16 * (K / 64) * Fmt<FMT>::NP * 512, "dx: weights");
  TORCH_CHECK((FMT != 1 && FMT != 3 && FMT != 4) || esc.numel() == (int64_t)N / 16 * WK * S * ESC_CAP, "dx: escapes");
  TORCH_CHECK(out.element_size() == (HILO<FMT> ? 4 : 2), "dx: output dtype");
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device());
  TORCH_CHECK(major >= 9 || S == 1, "dx: S > 1 needs sm_90");
  CUtensorMap tmx = {};
  if (major >= 9) tmx = make_xmap(x.data_ptr(), m, K, 8 * MT, XU);
  auto kern = dx_kernel<FMT, MT, ST, WR, WK, KU, S, XU, N, K>;
  constexpr size_t XB = (size_t)WK * KU * MT * 1024, PB = (size_t)WR * WK * MT * 32 * 16;
  cudaLaunchConfig_t lc = {};
  lc.dynamicSmemBytes = (XB > PB ? XB : PB) + 1024;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)lc.dynamicSmemBytes));
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / (16 * WR), S, 1);
  lc.blockDim = dim3(WR * WK * 32, 1, 1);
  lc.stream = at::cuda::getCurrentCUDAStream();
  if (S > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, tmx, reinterpret_cast<const int4*>(W.data_ptr()),
                                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr(),
                                    FMT == 1 || FMT == 3 || FMT == 4 ? reinterpret_cast<const uint32_t*>(esc.data_ptr()) : nullptr,
                                    m, (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32),
                                    (uint32_t)(u01 & 0xffffffff), (uint32_t)((uint64_t)u01 >> 32)));
}
}
#ifdef TS2_GRID
#define DR_GRID_PLAIN(X)                                                                                  \
  X(200, 2, 1, 1, 1, 8, 2, 8, 256, 8192) X(201, 2, 1, 2, 1, 4, 4, 8, 256, 8192)                         \
  X(202, 2, 1, 3, 1, 4, 4, 8, 256, 8192) X(203, 2, 1, 2, 2, 4, 2, 16, 256, 8192)                        \
  X(205, 2, 2, 1, 1, 8, 2, 8, 256, 8192) X(206, 2, 2, 2, 1, 8, 2, 8, 256, 8192)                         \
  X(207, 2, 2, 1, 1, 4, 2, 16, 256, 8192) X(208, 2, 2, 2, 1, 4, 2, 16, 256, 8192)                       \
  X(209, 2, 2, 1, 1, 4, 4, 8, 256, 8192)
#else
#define DR_GRID_PLAIN(X)
#endif
#define DR_CONFIGS(X)                        \
  X(0, 1, 1, 2, 1, 8, 16, 1, 4096, 8192)     \
  X(1, 1, 2, 2, 1, 8, 16, 1, 4096, 8192)     \
  X(2, 1, 1, 2, 1, 8, 2, 1, 8192, 1024)      \
  X(3, 1, 2, 2, 1, 4, 4, 1, 8192, 1024)      \
  X(4, 1, 2, 2, 1, 4, 16, 1, 8192, 4096)     \
  X(5, 2, 1, 2, 1, 8, 2, 8, 256, 8192)      \
  X(16, 2, 2, 1, 1, 8, 1, 16, 256, 8192)    \
  X(17, 2, 1, 1, 1, 8, 1, 16, 256, 8192)    \
  DR_GRID_PLAIN(X)
#ifdef TS2_GRID
#define DR_GRID_VAR(X)                                                                                              \
  X(125, 0, 4, 2, 3, 1, 4, 4, 1, 8192, 1024) X(126, 2, 4, 2, 2, 1, 4, 4, 1, 8192, 1024)                           \
  X(127, 1, 4, 2, 2, 1, 4, 4, 1, 8192, 1024) \
  X(129, 2, 4, 1, 2, 1, 8, 2, 1, 8192, 1024) X(130, 1, 4, 1, 2, 1, 8, 2, 1, 8192, 1024)                           \
  X(204, 4, 2, 1, 2, 1, 8, 2, 8, 256, 8192)
#define DR_GRID_RING(X)
#else
#define DR_GRID_VAR(X)
#define DR_GRID_RING(X)
#endif
#define DR_VAR_CONFIGS(X)                   \
  X(6, 3, 1, 1, 1, 2, 16, 8, 1, 4096, 8192) \
  X(7, 0, 1, 1, 1, 2, 16, 8, 1, 4096, 8192) \
  X(8, 2, 4, 2, 2, 1, 8, 16, 1, 4096, 8192) \
  X(9, 3, 4, 1, 1, 2, 16, 8, 1, 4096, 8192) \
  X(14, 1, 1, 1, 1, 2, 16, 8, 1, 4096, 8192) \
  X(15, 2, 1, 1, 1, 2, 16, 8, 1, 4096, 8192) \
  X(18, 4, 2, 2, 1, 1, 8, 1, 16, 256, 8192)  \
  X(19, 4, 2, 1, 1, 1, 8, 1, 16, 256, 8192)  \
  X(123, 0, 4, 1, 2, 1, 8, 2, 1, 8192, 1024) \
  X(124, 0, 4, 2, 2, 1, 4, 4, 1, 8192, 1024) \
  DR_GRID_VAR(X)
#define DR_RING_CONFIGS(X)       \
  X(10, 4, 2, 1, 8, 16, 1, 4096, 8192) \
  X(11, 1, 2, 1, 8, 16, 1, 4096, 8192) \
  X(12, 4, 2, 1, 8, 16, 0, 4096, 8192) \
  X(13, 4, 2, 1, 8, 16, 2, 4096, 8192) \
  DR_GRID_RING(X)
void dr_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, int64_t t01,
            int64_t u01) {
#define DR_CASE(ID, FMT, MT, ST, WR, WK, KU, S, N, K) \
  if (id == ID) return dr::launch<FMT, MT, ST, WR, WK, KU, S, N, K>(x, W, out, esc, t01, u01);
  DR_CONFIGS(DR_CASE)
#ifdef DR_EXTRA
  DR_EXTRA(DR_CASE)
#endif
#undef DR_CASE
#define DR_CASE(ID, VAR, FMT, MT, ST, WR, WK, KU, S, N, K) \
  if (id == ID) return dr::launch<FMT, MT, ST, WR, WK, KU, S, N, K, VAR>(x, W, out, esc, t01, u01);
  DR_VAR_CONFIGS(DR_CASE)
#undef DR_CASE
#define DR_CASE(ID, FMT, MT, WR, WK, KU, FEN, N, K) \
  if (id == ID) return dr::ring_launch<FMT, MT, WR, WK, KU, FEN, N, K>(x, W, out, esc, t01);
  DR_RING_CONFIGS(DR_CASE)
#undef DR_CASE
  TORCH_CHECK(false, "dr_fwd: unknown config ", id);
}
torch::Tensor dr_occ(int64_t id) {
  std::array<int64_t, 5> r{};
#define DR_CASE(ID, FMT, MT, ST, WR, WK, KU, S, N, K) \
  if (id == ID) r = dr::occupancy<FMT, MT, ST, WR, WK, KU, S, N, K>();
  DR_CONFIGS(DR_CASE)
#ifdef DR_EXTRA
  DR_EXTRA(DR_CASE)
#endif
#undef DR_CASE
#define DR_CASE(ID, VAR, FMT, MT, ST, WR, WK, KU, S, N, K) \
  if (id == ID) r = dr::occupancy<FMT, MT, ST, WR, WK, KU, S, N, K, VAR>();
  DR_VAR_CONFIGS(DR_CASE)
#undef DR_CASE
  return torch::tensor(std::vector<int64_t>(r.begin(), r.end()), torch::kInt64);
}
#define DX_CONFIGS(X)
void dx_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, int64_t t01,
            int64_t u01) {
#define DX_CASE(ID, FMT, MT, ST, WR, WK, KU, S, XU, N, K) \
  if (id == ID) return dr::dx_launch<FMT, MT, ST, WR, WK, KU, S, XU, N, K>(x, W, out, esc, t01, u01);
  DX_CONFIGS(DX_CASE)
#ifdef DX_EXTRA
  DX_EXTRA(DX_CASE)
#endif
#undef DX_CASE
  TORCH_CHECK(false, "dx_fwd: unknown config ", id);
}
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define TS_TMA 0
#else
#define TS_TMA 1
#endif
#ifndef TS_UNROLL
#define TS_UNROLL 2
#endif
#ifndef TS_NACC
#define TS_NACC 1
#endif
namespace ts {
#ifdef TS_TRACE
__device__ unsigned long long ts_trace_buf[1024 * 32];
__device__ __forceinline__ unsigned long long ts_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define TS_TR(cond, slot, v) \
  if (cond) ts_trace_buf[blockIdx.x * 32 + (slot)] = (v)
#else
#define TS_TR(cond, slot, v) ((void)0)
#endif
constexpr int TU = 768;
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void lds128(uint32_t (&d)[4], uint32_t a) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void lds64(uint32_t (&d)[2], uint32_t a) {
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
#if TS_TMA && !defined(TS_TESTWAIT)
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          bar), "r"(parity) : "memory");
#else
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          bar), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void dec8(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* b) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t e03 = prmt(T0, T1, cm), e47 = prmt(T0, T1, cm >> 16);
  b[0] = prmt(L0, e03, 0x5140u) | ((C << 12) & 0x80008000u);
  b[1] = prmt(L0, e03, 0x7362u) | ((C << 8) & 0x80008000u);
  b[2] = prmt(L1, e47, 0x5140u) | ((C << 4) & 0x80008000u);
  b[3] = prmt(L1, e47, 0x7362u) | (C & 0x80008000u);
}
template <int MT, int NT, int NWR, int WSK, int UPW, int NS, int N, int K, int NESC = 1>
struct Geo {
  static constexpr int NW = NWR * WSK, R = NWR * NT * 8, UPS = WSK * UPW, NST = K / (64 * UPS), NCTA = N / R;
  static constexpr int WBY = NW * UPW * NT * TU;
  static constexpr int XMAX = UPS * MT * 16 * 128;
  static constexpr int SST = (XMAX + WBY + 1023) / 1024 * 1024;
  static constexpr int RP = R + (40 - R % 32) % 32;
  static constexpr int RED = WSK * MT * 16 * RP * 4;
  static constexpr int CP = R + 1;
  static constexpr int CSZ = (MT * 16 * CP + 3) / 4 * 4;
  static constexpr int SMEM = 1024 + NS * SST + 16 * NS + 16 + 128 + NESC * CSZ * 4;
  static_assert(K % (64 * UPS) == 0 && N % R == 0 && NST >= NS && R <= 256 && K < (1 << 23), "ts: geometry");
  static_assert(RED <= NS * SST, "ts: the reduction reuses the ring");
  static_assert(NESC >= 1 && NESC <= 8, "ts: escape warps");
};
template <int MT, int NT, int NWR, int WSK, int UPW, int NS, int N, int K, int NACC, int NESC>
__global__ void __launch_bounds__((NWR * WSK + 1 + NESC) * 32, 1)
    ts_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wst,
              const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, const int2* __restrict__ esc,
              int ecap, int m, uint32_t T0, uint32_t T1) {
  using G = Geo<MT, NT, NWR, WSK, UPW, NS, N, K, NESC>;
  constexpr int NW = G::NW, R = G::R, UPS = G::UPS, NST = G::NST, WBY = G::WBY, XMAX = G::XMAX, SST = G::SST;
  constexpr int CP = G::CP, CSZ = G::CSZ;
#if defined(TS_ESCG) || defined(TS_ESCREL)
  static_assert(NESC == 1, "ts: the dev escape paths TS_ESCG / TS_ESCREL take one escape warp");
#endif
  constexpr int NTHR = (NW + NESC) * 32;
#if OKC_NOMATH
  okc::clock_hold();
#endif
  extern __shared__ unsigned char smem_raw[];
  const uint32_t sraw = su32(smem_raw), ring = (sraw + 1023u) & ~1023u;
  const uint32_t full0 = ring + NS * SST, empty0 = full0 + 8 * NS, ebar = empty0 + 8 * NS, zrow = ebar + 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, cta = blockIdx.x;
  const uint32_t xby = (uint32_t)(UPS * m * 128);
  float* corr0 = reinterpret_cast<float*>(smem_raw + (zrow + 128 - sraw));
  int4* es4 = reinterpret_cast<int4*>(corr0 + NESC * CSZ);
  const uint32_t zmask = (uint32_t)m >> 31;
#ifdef TS_TRACE
  if (threadIdx.x == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    ts_trace_buf[cta * 32] = smid;
    ts_trace_buf[cta * 32 + 1] = ts_now();
  }
#endif
#if TS_TMA
  auto issue = [&](int st) {
    const uint32_t s0 = ring + (st % NS) * SST, fb = full0 + 8 * (st % NS);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(fb), "r"(WBY + xby) : "memory");
#if OKC_NOWCOPY
    okc::complete_tx(fb, WBY);
#else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     s0 + XMAX), "l"(wst + ((size_t)st * G::NCTA + cta) * WBY), "r"(WBY), "r"(fb) : "memory");
#endif
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
        "[%5];" ::"r"(s0), "l"(&xmap), "r"(0), "r"(0), "r"(st * UPS), "r"(fb) : "memory");
  };
#ifdef TS_LATE
  constexpr int NEARLY = 0;
#else
  constexpr int NEARLY = NS;
#endif
#ifndef TS_LIST_AT
#define TS_LIST_AT 1
#endif
#endif
  if (threadIdx.x == 0) {
#if TS_TMA
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
#endif
    for (int i = 0; i < NS; ++i) {
      mbar_init(full0 + 8 * i, TS_TMA ? 1 : 32);
#ifdef TS_ESCG
      mbar_init(empty0 + 8 * i, NW);
#else
      mbar_init(empty0 + 8 * i, NW + NESC);
#endif
    }
#if TS_TMA
    mbar_init(ebar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
    for (int st = 0; st <= NEARLY; ++st) {
      if (st == (TS_LIST_AT < NEARLY ? TS_LIST_AT : NEARLY)) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(ebar), "r"(ecap * 8) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                         su32(es4)), "l"(esc + (size_t)cta * ecap), "r"(ecap * 8), "r"(ebar) : "memory");
      }
      if (st < NEARLY) issue(st);
    }
#endif
    TS_TR(true, 2, ts_now());
  }
  if (threadIdx.x < 32) asm volatile("st.shared.u32 [%0], %1;" ::"r"(zrow + 4 * threadIdx.x), "r"(0u) : "memory");
  __syncthreads();
  if (warp == NW) {
#if TS_TMA
    if (lane == 0) {
#ifdef TS_TRACE
      unsigned long long pw = 0;
#endif
      for (int st = NEARLY; st < NST; ++st) {
        if (st >= NS) {
#ifdef TS_TRACE
          const unsigned long long ta = ts_now();
#endif
          mbar_wait(empty0 + 8 * (st % NS), ((st / NS) - 1) & 1);
#ifdef TS_TRACE
          pw += ts_now() - ta;
#endif
        }
        issue(st);
      }
      TS_TR(true, 3, ts_now());
      TS_TR(true, 4, pw);
    }
#else
    for (int st = 0; st < NST; ++st) {
      const int slot = st % NS;
      const uint32_t s0 = ring + slot * SST;
      if (st >= NS) mbar_wait(empty0 + 8 * slot, ((st / NS) - 1) & 1);
      const int4* src = reinterpret_cast<const int4*>(wst + ((size_t)st * G::NCTA + cta) * WBY);
      for (int i = lane; i < WBY / 16; i += 32) {
        const int4 v = src[i];
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(s0 + XMAX + 16 * i), "r"(v.x), "r"(v.y), "r"(v.z),
                     "r"(v.w) : "memory");
      }
      for (int i = lane; i < UPS * m * 8; i += 32) {
        const int c = i & 7, p = i >> 3, u = p / m, r = p % m;
        const int4 v = *reinterpret_cast<const int4*>(x + (size_t)r * K + (st * UPS + u) * 64 + 8 * c);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(s0 + 128 * p + 16 * (c ^ (p & 7))), "r"(v.x),
                     "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      mbar_arrive(full0 + 8 * slot);
    }
#endif
    return;
  }
  constexpr int RP = G::RP;
  float* red = reinterpret_cast<float*>(smem_raw + (ring - sraw));
  if (NESC == 1 ? warp == NW + 1 : warp > NW) {
    const int eid = NESC == 1 ? 0 : warp - NW - 1;
    float* corr = corr0 + eid * CSZ;
    for (int i = lane; i < MT * 16 * CP; i += 32) corr[i] = 0.f;
#if TS_TMA
    mbar_wait(ebar, 0);
#else
    const int4* eq = reinterpret_cast<const int4*>(esc + (size_t)cta * ecap);
    for (int i = lane; i < ecap / 2; i += 32) es4[i] = __ldg(eq + i);
#endif
    __syncwarp();
    const int2* es = reinterpret_cast<const int2*>(es4);
#ifdef TS_ESCG
    if (lane < m) {
      const unsigned short* xr = reinterpret_cast<const unsigned short*>(x) + (size_t)lane * K;
#ifdef TS_ESCB32
      constexpr int EB = 32;
#else
      constexpr int EB = 8;
#endif
      for (int i = 0;; i += EB) {
        unsigned short xv[EB];
#pragma unroll
        for (int j = 0; j < EB; ++j) {
          const int k = es[i + j].x >> 8;
          xv[j] = k < K ? __ldcg(xr + k) : (unsigned short)0;
        }
        bool more = true;
#pragma unroll
        for (int j = 0; j < EB; ++j) {
          const int2 eb = es[i + j];
          if ((eb.x >> 8) < K)
            corr[lane * CP + (eb.x & 255)] += __int_as_float(eb.y) * __uint_as_float((uint32_t)xv[j] << 16);
          else
            more = false;
        }
        if (!more) break;
      }
    }
    TS_TR(lane == 0, 13, ts_now());
    __syncwarp();
#else
    int2 e = es[0];
    int ep = 0;
#ifdef TS_TRACE
    unsigned long long ew = 0, eb = 0, et = ts_now();
#define TS_EREL() (eb += ts_now() - et)
#else
#define TS_EREL() ((void)0)
#endif
    for (int st = 0; st < NST; ++st) {
      const int slot = st % NS, kend = (st + 1) * UPS * 64;
      mbar_wait(full0 + 8 * slot, (st / NS) & 1);
#ifdef TS_TRACE
      {
        const unsigned long long t1 = ts_now();
        ew += t1 - et;
        et = t1;
      }
#endif
      const uint32_t s0 = ring + slot * SST;
      uint32_t dep = 0;
#ifdef TS_ESCREL
      unsigned short* xs = reinterpret_cast<unsigned short*>(es4 + ecap / 2);
      const int ep0 = ep;
      while ((e.x >> 8) < kend) {
        if (lane < m) {
          const int kl = (e.x >> 8) - st * UPS * 64, c = kl & 63, p = (kl >> 6) * m + lane;
          unsigned short xv;
          asm volatile("ld.shared.u16 %0, [%1];"
                       : "=h"(xv) : "r"(s0 + 128 * p + (((c >> 3) ^ (p & 7)) << 4) + 2 * (c & 7)));
          dep ^= xv;
          xs[(ep - ep0) * 32 + lane] = xv;
        }
        e = es[++ep];
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot + (dep & zmask));
      TS_EREL();
      if (lane < m)
        for (int i = ep0; i < ep; ++i) {
          const int2 ei = es[i];
          corr[lane * CP + (ei.x & 255)] +=
              __int_as_float(ei.y) * __uint_as_float((uint32_t)xs[(i - ep0) * 32 + lane] << 16);
        }
      __syncwarp();
#ifdef TS_TRACE
      et = ts_now();
#endif
      continue;
#endif
      while ((e.x >> 8) < kend) {
        const int2 en = es[++ep];
#ifndef TS_NOESC
        if (lane < m && (NESC == 1 || (ep - 1) % NESC == eid)) {
          const int kl = (e.x >> 8) - st * UPS * 64, c = kl & 63, p = (kl >> 6) * m + lane;
          unsigned short xv;
          asm volatile("ld.shared.u16 %0, [%1];"
                       : "=h"(xv) : "r"(s0 + 128 * p + (((c >> 3) ^ (p & 7)) << 4) + 2 * (c & 7)));
          dep ^= xv;
          corr[lane * CP + (e.x & 255)] += __int_as_float(e.y) * __uint_as_float((uint32_t)xv << 16);
        }
#endif
        e = en;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot + (dep & zmask));
      TS_EREL();
#ifdef TS_TRACE
      et = ts_now();
#endif
    }
#undef TS_EREL
    TS_TR(lane == 0, 13, ts_now());
    TS_TR(lane == 0, 16, ew);
    TS_TR(lane == 0, 17, eb);
#endif
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
  } else {
  const int wr = warp / WSK, wk = warp % WSK;
  int tok[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) tok[mt] = mt * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int chi = lane >> 4;
  constexpr int NA = NACC;
  float acc[NA][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NA; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
  constexpr int UNR = TS_UNROLL;
#ifdef TS_TRACE
  unsigned long long cw = 0, cf = 0, cl = 0;
#endif
#pragma unroll UNR
  for (int st = 0; st < NST; ++st) {
    const int slot = st % NS;
#ifdef TS_TRACE
    const unsigned long long ta = ts_now();
#endif
    mbar_wait(full0 + 8 * slot, (st / NS) & 1);
#ifdef TS_TRACE
    cl = ts_now();
    cw += cl - ta;
    cf = st == 0 ? cl : cf;
#endif
    const uint32_t s0 = ring + slot * SST, wb = s0 + XMAX + warp * (UPW * NT * TU) + lane * 16;
    uint32_t dep = 0;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int u = wk * UPW + uu;
      uint32_t lw[NT][4], cw[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
#if OKC_NOMATH
        lw[nt][0] = lw[nt][1] = lw[nt][2] = lw[nt][3] = cw[nt][0] = cw[nt][1] = 0u;
#else
        lds128(lw[nt], wb + (uu * NT + nt) * TU);
        lds64(cw[nt], wb + (uu * NT + nt) * TU + 512 - lane * 8);
#endif
        dep ^= lw[nt][0] ^ cw[nt][0];
      }
      uint32_t a[4][MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int p = u * m + tok[mt];
        const uint32_t rb = s0 + 128 * p, sw = (uint32_t)(p & 7);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ldsm4(a[j][mt], tok[mt] < m ? rb + ((((uint32_t)(2 * j + chi)) ^ sw) << 4) : zrow);
          dep ^= a[j][mt][0];
        }
      }
      if (uu == UPW - 1) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot + (dep & zmask));
      }
#if OKC_NOMATH
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            okc::keep_mma(acc[(uu * 4 + j) % NA][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
#else
      uint32_t b[NT][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        dec8(lw[nt][0], lw[nt][1], cw[nt][0], T0, T1, &b[nt][0]);
        dec8(lw[nt][2], lw[nt][3], cw[nt][1], T0, T1, &b[nt][4]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma(acc[(uu * 4 + j) % NA][mt][nt], a[j][mt], b[nt][2 * j], b[nt][2 * j + 1]);
#endif
    }
  }
#ifdef TS_TRACE
  if (lane == 0 && (warp == 0 || warp == NW - 1)) {
    const int b = warp == 0 ? 5 : 9;
    ts_trace_buf[cta * 32 + b] = cf;
    ts_trace_buf[cta * 32 + b + 1] = cl;
    ts_trace_buf[cta * 32 + b + 2] = ts_now();
    ts_trace_buf[cta * 32 + b + 3] = cw;
  }
#endif
#pragma unroll
  for (int c = 1; c < NA; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[0][mt][nt][e] += acc[c][mt][nt][e];
  const int g = lane >> 2, t = lane & 3;
  asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        *reinterpret_cast<float2*>(red + (wk * MT * 16 + mt * 16 + g + 8 * h) * RP + (wr * NT + nt) * 8 + 2 * t) =
            make_float2(acc[0][mt][nt][2 * h], acc[0][mt][nt][2 * h + 1]);
  asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
  TS_TR(threadIdx.x == 0, 14, ts_now());
  }
  for (int i = warp > NW ? threadIdx.x - 32 : threadIdx.x; i < m * (R / 8); i += NTHR) {
    const int tk = i / (R / 8), c8 = (i % (R / 8)) * 8;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = 0.f;
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p0 = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + c8);
      const float4 p1 = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + c8 + 4);
      v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
      v[4] += p1.x; v[5] += p1.y; v[6] += p1.z; v[7] += p1.w;
    }
#pragma unroll
    for (int w = 0; w < NESC; ++w)
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] += corr0[w * CSZ + tk * CP + c8 + e];
    uint4 o;
    __nv_bfloat162 q0 = __floats2bfloat162_rn(v[0], v[1]), q1 = __floats2bfloat162_rn(v[2], v[3]),
                   q2 = __floats2bfloat162_rn(v[4], v[5]), q3 = __floats2bfloat162_rn(v[6], v[7]);
    o.x = *reinterpret_cast<uint32_t*>(&q0); o.y = *reinterpret_cast<uint32_t*>(&q1);
    o.z = *reinterpret_cast<uint32_t*>(&q2); o.w = *reinterpret_cast<uint32_t*>(&q3);
    *reinterpret_cast<uint4*>(out + (size_t)tk * N + cta * R + c8) = o;
  }
  TS_TR(threadIdx.x == 0, 15, ts_now());
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int ups) {
  CUtensorMap mp;
  const cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)M, (cuuint32_t)ups};
  const cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return mp;
}
template <int MT, int NT, int NWR, int WSK, int UPW, int NS, int N, int K, int NACC, int NESC>
void launch(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out, const torch::Tensor& esc, int64_t ecap,
            int64_t t01) {
  using G = Geo<MT, NT, NWR, WSK, UPW, NS, N, K, NESC>;
  const int m = x.size(0);
  TORCH_CHECK(m >= 1 && m <= 16 * MT && x.size(1) == K && out.size(1) == N && out.size(0) == m, "ts: shapes");
  TORCH_CHECK(W.numel() == (int64_t)N * K * 3 / 2 && esc.numel() == (int64_t)G::NCTA * ecap * 2, "ts: packs");
  auto kern = ts_kernel<MT, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC>;
#ifdef TS_ESCREL
  const int smem = G::SMEM + (int)ecap * 8 + (int)ecap * 64;
#else
  const int smem = G::SMEM + (int)ecap * 8;
#endif
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device());
  CUtensorMap xm = {};
  if (major >= 9) xm = make_xmap(x.data_ptr(), m, K, G::UPS);
  kern<<<G::NCTA, (G::NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      xm, reinterpret_cast<const uint8_t*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<const int2*>(esc.data_ptr()), (int)ecap, m,
      (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
#ifdef TS_CAND
#define TS_CANDS(X)                                  \
  X(6, 1, 3, 1, 4, 2, 4, 2304, 8192, 2, 4)           \
  X(7, 1, 3, 1, 4, 2, 4, 2304, 8192, 2, 1)           \
  X(8, 1, 3, 1, 4, 2, 4, 2304, 8192, 1, 4)           \
  X(9, 1, 3, 1, 4, 2, 4, 2304, 8192, 2, 2)           \
  X(10, 1, 3, 1, 4, 2, 5, 2304, 8192, 2, 4)          \
  X(11, 1, 3, 1, 4, 2, 6, 2304, 8192, 2, 4)          \
  X(12, 2, 3, 1, 4, 2, 4, 2304, 8192, 1, 1)          \
  X(13, 2, 3, 1, 4, 2, 3, 2304, 8192, 1, 1)          \
  X(14, 2, 3, 1, 4, 2, 4, 2304, 8192, 2, 1)          \
  X(15, 2, 3, 1, 4, 2, 4, 2304, 8192, 1, 2)          \
  X(16, 2, 3, 1, 4, 2, 4, 2304, 8192, 2, 4)          \
  X(17, 2, 3, 1, 4, 1, 8, 2304, 8192, 1, 1)
#endif
#define TS_CONFIGS(X)                     \
  X(0, 2, 4, 1, 4, 2, 3, 4096, 8192)      \
  X(1, 2, 4, 2, 2, 2, 3, 8192, 4096)      \
  X(2, 2, 3, 1, 8, 1, 4, 2304, 8192)      \
  X(3, 1, 3, 1, 4, 2, 4, 2304, 8192)      \
  X(4, 1, 2, 2, 2, 4, 3, 4096, 8192)      \
  X(5, 1, 4, 2, 2, 2, 3, 8192, 4096)
void ts_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, int64_t ecap,
            int64_t t01) {
#define TS_CASE(ID, MT, NT, NWR, WSK, UPW, NS, N, K) \
  if (id == ID) return ts::launch<MT, NT, NWR, WSK, UPW, NS, N, K, TS_NACC, 1>(x, W, out, esc, ecap, t01);
#define TS_CASE2(ID, MT, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC) \
  if (id == ID) return ts::launch<MT, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC>(x, W, out, esc, ecap, t01);
  TS_CONFIGS(TS_CASE)
#ifdef TS_EXTRA
  TS_EXTRA(TS_CASE)
#endif
#ifdef TS_EXTRA2
  TS_EXTRA2(TS_CASE2)
#endif
#ifdef TS_CAND
  TS_CANDS(TS_CASE2)
#endif
#undef TS_CASE
#undef TS_CASE2
  TORCH_CHECK(false, "ts_fwd: unknown config ", id);
}
#ifdef TS_TRACE
torch::Tensor ts_trace_read(int64_t n) {
  auto t = torch::empty({n, 32}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr(), ts::ts_trace_buf, (size_t)n * 256));
  auto z = torch::zeros({n, 32}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(ts::ts_trace_buf, z.data_ptr(), (size_t)n * 256));
  return t;
}
#endif
#include <cuda_bf16.h>
namespace fv {
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ float lo_f(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float hi_f(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) fv12_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
                                                        const __nv_bfloat16* __restrict__ x,
                                                        const int2* __restrict__ esc, int ecap, uint32_t b4,
                                                        __nv_bfloat16* __restrict__ out) {
  constexpr int PER = K / (16 * NTH), NWARP = NTH / 32;
  static_assert(PER >= 1 && K % (16 * NTH) == 0 && NTH % 32 == 0 && K < 65536, "fv12: geometry");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    const int2* e = esc + (size_t)blockIdx.x * ecap;
    int2 en = __ldg(e + lane);
    const int cnt = __shfl_sync(0xffffffffu, en.x, 0);
    float a[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) a[r] = 0.f;
    for (int i = lane; i <= cnt; i += 32) {
      if (i >= 32) en = __ldg(e + i);
      if (i >= 1) {
        const float c = __int_as_float(en.y) * __bfloat162float(x[en.x & 0xFFFF]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) a[r] += (en.x >> 16) == r ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = a[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER];
  uint2 cw[ROWS][PER];
  uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t g = (size_t)(r0 + r) * K + 16 * (j * NTH + tid);
#if OKC_NOWCOPY
      lw[r][j] = okc::opq4((uint32_t)g);
      cw[r][j] = make_uint2(okc::opq((uint32_t)g ^ 4u), okc::opq((uint32_t)g ^ 5u));
#else
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + g));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + g / 2));
#endif
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const uint4* xp = reinterpret_cast<const uint4*>(x + 16 * (j * NTH + tid));
    xv[j][0] = __ldg(xp);
    xv[j][1] = __ldg(xp + 1);
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#if OKC_NOMATH
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    okc::fold(acc[0], xv[j][0].x ^ xv[j][0].y ^ xv[j][0].z ^ xv[j][0].w ^ xv[j][1].x ^ xv[j][1].y ^ xv[j][1].z ^ xv[j][1].w);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) okc::fold(acc[r], lw[r][j].x ^ lw[r][j].y ^ lw[r][j].z ^ lw[r][j].w ^ cw[r][j].x ^ cw[r][j].y);
  }
#else
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const uint32_t xw[8] = {xv[j][0].x, xv[j][0].y, xv[j][0].z, xv[j][0].w,
                            xv[j][1].x, xv[j][1].y, xv[j][1].z, xv[j][1].w};
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lo[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w}, cd[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        const uint32_t c = cd[w];
        const uint32_t h0 = ((c & 0x07070707u) + b4) | ((c << 4) & 0x80808080u);
        const uint32_t h1 = (((c >> 4) & 0x07070707u) + b4) | (c & 0x80808080u);
        const uint32_t p0 = prmt(lo[2 * w], h0, 0x5140u), p1 = prmt(lo[2 * w], h0, 0x7362u);
        const uint32_t p2 = prmt(lo[2 * w + 1], h1, 0x5140u), p3 = prmt(lo[2 * w + 1], h1, 0x7362u);
        v = fmaf(lo_f(p0), lo_f(xw[4 * w]), v);
        v = fmaf(hi_f(p0), hi_f(xw[4 * w]), v);
        v = fmaf(lo_f(p1), lo_f(xw[4 * w + 1]), v);
        v = fmaf(hi_f(p1), hi_f(xw[4 * w + 1]), v);
        v = fmaf(lo_f(p2), lo_f(xw[4 * w + 2]), v);
        v = fmaf(hi_f(p2), hi_f(xw[4 * w + 2]), v);
        v = fmaf(lo_f(p3), lo_f(xw[4 * w + 3]), v);
        v = fmaf(hi_f(p3), hi_f(xw[4 * w + 3]), v);
      }
      acc[r] = v;
    }
  }
#endif
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH) fvf_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                  float* __restrict__ out) {
  constexpr int PER = K / (8 * NTH), NWARP = NTH / 32;
  static_assert(PER >= 1 && K % (8 * NTH) == 0 && NTH % 32 == 0, "fvf: geometry");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP];
  float4 wv[ROWS][PER][2];
  uint4 xv[PER];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + 8 * (j * NTH + tid));
#if OKC_NOWCOPY
      const uint32_t s = (uint32_t)(size_t)p;
      const uint4 u0 = okc::opq4(s), u1 = okc::opq4(s ^ 16u);
      wv[r][j][0] = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
      wv[r][j][1] = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
#else
      wv[r][j][0] = __ldg(p);
      wv[r][j][1] = __ldg(p + 1);
#endif
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + 8 * (j * NTH + tid)));
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#if OKC_NOMATH
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    okc::fold(acc[0], xv[j].x ^ xv[j].y ^ xv[j].z ^ xv[j].w);
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        okc::fold(acc[r], __float_as_uint(wv[r][j][h].x) ^ __float_as_uint(wv[r][j][h].y) ^
                              __float_as_uint(wv[r][j][h].z) ^ __float_as_uint(wv[r][j][h].w));
  }
#else
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const float xf[8] = {lo_f(xv[j].x), hi_f(xv[j].x), lo_f(xv[j].y), hi_f(xv[j].y),
                         lo_f(xv[j].z), hi_f(xv[j].z), lo_f(xv[j].w), hi_f(xv[j].w)};
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const float4 a = wv[r][j][0], b = wv[r][j][1];
      float v = acc[r];
      v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);
      v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);
      acc[r] = v;
    }
  }
#endif
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = v;
  }
}
template <int ROWS, int NTH, int K>
void launch12(const torch::Tensor& x, const torch::Tensor& L, const torch::Tensor& Cc, const torch::Tensor& esc,
              torch::Tensor& out, int64_t ecap, int64_t b4) {
  const int n = out.size(1);
  TORCH_CHECK(x.size(0) == 1 && x.size(1) == K && x.is_contiguous() && n % ROWS == 0 && L.size(0) >= n &&
                  L.size(1) == K && Cc.size(1) == K / 2 && ecap >= 32 && esc.numel() >= (int64_t)(n / ROWS) * ecap * 2,
              "fv12: shapes");
  fv12_kernel<ROWS, NTH, K><<<n / ROWS, NTH + 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      L.data_ptr<uint8_t>(), Cc.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const int2*>(esc.data_ptr()), (int)ecap, (uint32_t)b4,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int ROWS, int NTH, int K>
void launchf(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out) {
  const int n = out.size(1);
  TORCH_CHECK(x.size(0) == 1 && x.size(1) == K && x.is_contiguous() && n % ROWS == 0 && W.size(0) >= n &&
                  W.size(1) == K && W.is_contiguous(), "fvf: shapes");
  fvf_kernel<ROWS, NTH, K><<<n / ROWS, NTH, 0, at::cuda::getCurrentCUDAStream()>>>(
      W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#ifdef FVFM_DEV
template <int M, int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH, 1) fvfm_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                      float* __restrict__ out, int n) {
  constexpr int PER = K / (8 * NTH), NWARP = NTH / 32, V = ROWS * M;
  constexpr int VP = V <= 1 ? 1 : V <= 2 ? 2 : V <= 4 ? 4 : V <= 8 ? 8 : V <= 16 ? 16 : 32;
  static_assert(PER >= 1 && K % (8 * NTH) == 0 && NTH % 32 == 0 && V <= 32, "fvfm: geometry");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.x * ROWS;
  __shared__ float red[VP][NWARP];
  float4 wv[ROWS][PER][2];
  uint4 xv[M][PER];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + 8 * (j * NTH + tid));
      wv[r][j][0] = __ldg(p);
      wv[r][j][1] = __ldg(p + 1);
    }
#pragma unroll
  for (int t = 0; t < M; ++t)
#pragma unroll
    for (int j = 0; j < PER; ++j)
      xv[t][j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + 8 * (j * NTH + tid)));
  float acc[VP];
#pragma unroll
  for (int v = 0; v < VP; ++v) acc[v] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j)
#pragma unroll
    for (int t = 0; t < M; ++t) {
      const float xf[8] = {lo_f(xv[t][j].x), hi_f(xv[t][j].x), lo_f(xv[t][j].y), hi_f(xv[t][j].y),
                           lo_f(xv[t][j].z), hi_f(xv[t][j].z), lo_f(xv[t][j].w), hi_f(xv[t][j].w)};
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float4 a = wv[r][j][0], b = wv[r][j][1];
        float v = acc[r * M + t];
        v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);
        v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);
        acc[r * M + t] = v;
      }
    }
  int idx = 0;
#pragma unroll
  for (int q = 0; q < 5; ++q) {
    const int s = 16 >> q, c = VP >> q;
    if (c > 1) {
      const bool up = lane & s;
#pragma unroll
      for (int i = 0; i < c / 2; ++i) {
        const float keep = up ? acc[i + c / 2] : acc[i], send = up ? acc[i] : acc[i + c / 2];
        acc[i] = keep + __shfl_xor_sync(0xffffffffu, send, s);
      }
      idx += up ? c / 2 : 0;
    } else {
      acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], s);
    }
  }
  if ((lane & (32 / VP - 1)) == 0) red[idx][warp] = acc[0];
  __syncthreads();
  if (tid < V) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[tid][q];
    out[(size_t)(tid % M) * n + r0 + tid / M] = v;
  }
}
template <int M, int ROWS, int NTH, int K>
void launchfm(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out) {
  const int n = out.size(1);
  TORCH_CHECK(x.size(0) == M && x.size(1) == K && x.is_contiguous() && n % ROWS == 0 && W.size(0) >= n &&
                  W.size(1) == K && W.is_contiguous() && out.is_contiguous(), "fvfm: shapes");
  fvfm_kernel<M, ROWS, NTH, K><<<n / ROWS, NTH, 0, at::cuda::getCurrentCUDAStream()>>>(
      W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
}
#ifdef TS2_GRID
#define FV_EXTRA(X) X(2, 1, 512, 8192) X(3, 4, 512, 8192) X(4, 2, 256, 8192) X(5, 1, 256, 4096) X(6, 4, 256, 4096) X(7, 2, 128, 4096)
#define FVF_EXTRA(X) X(1, 2, 512, 8192) X(2, 1, 1024, 8192) X(3, 1, 256, 8192)
#endif
#define FV_CONFIGS(X) \
  X(0, 2, 512, 8192)  \
  X(1, 2, 256, 4096)
#define FVF_CONFIGS(X) X(0, 1, 512, 8192)
void fv_fwd(torch::Tensor x, torch::Tensor L, torch::Tensor C, torch::Tensor esc, torch::Tensor out, int64_t id,
            int64_t ecap, int64_t b4) {
#define FV_CASE(ID, ROWS, NTH, K) \
  if (id == ID) return fv::launch12<ROWS, NTH, K>(x, L, C, esc, out, ecap, b4);
  FV_CONFIGS(FV_CASE)
#ifdef FV_EXTRA
  FV_EXTRA(FV_CASE)
#endif
#undef FV_CASE
  TORCH_CHECK(false, "fv_fwd: unknown config ", id);
}
void fvf_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t id) {
#define FVF_CASE(ID, ROWS, NTH, K) \
  if (id == ID) return fv::launchf<ROWS, NTH, K>(x, W, out);
  FVF_CONFIGS(FVF_CASE)
#ifdef FVF_EXTRA
  FVF_EXTRA(FVF_CASE)
#endif
#undef FVF_CASE
  TORCH_CHECK(false, "fvf_fwd: unknown config ", id);
}
#ifdef FVFM_DEV
void fvfm_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t rows, int64_t nth) {
  const int64_t m = x.size(0);
#define FVFM_CASE(M_, R_, T_) \
  if (m == M_ && rows == R_ && nth == T_) return fv::launchfm<M_, R_, T_, 8192>(x, W, out);
#define FVFM_M(R_, T_) \
  FVFM_CASE(1, R_, T_) FVFM_CASE(2, R_, T_) FVFM_CASE(3, R_, T_) FVFM_CASE(4, R_, T_) \
  FVFM_CASE(5, R_, T_) FVFM_CASE(6, R_, T_) FVFM_CASE(7, R_, T_) FVFM_CASE(8, R_, T_)
  FVFM_M(1, 512) FVFM_M(2, 512) FVFM_M(1, 256) FVFM_M(2, 256)
#undef FVFM_M
#undef FVFM_CASE
  TORCH_CHECK(false, "fvfm_fwd: no instance for m ", m, " rows ", rows, " nth ", nth);
}
#endif
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <type_traits>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define TS2_TMA 0
#else
#define TS2_TMA 1
#endif
namespace ts2 {
constexpr int TU = 768;
constexpr int EC = 4;
#ifdef TS2_TRACE
__device__ unsigned long long ts2_trace_buf[512 * 96];
__device__ __forceinline__ unsigned long long ts2_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define TS2_T(slot, v) (ts2_trace_buf[(size_t)blockIdx.x * 96 + (slot)] = (v))
#endif
#ifndef TS2_NOESC
#define TS2_NOESC 0
#endif
#ifndef OKC_NOXCOPY
#define OKC_NOXCOPY 0
#endif
#ifndef TS2_XHALF
#define TS2_XHALF 0
#endif
#ifndef TS2_XPF
#define TS2_XPF 0
#endif
#ifndef TS2_ESCLATE
#define TS2_ESCLATE 0
#endif
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void lds128(uint32_t (&d)[4], uint32_t a) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void lds64(uint32_t (&d)[2], uint32_t a) {
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, uint32_t pred) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0;\n\t@p mbarrier.arrive.shared::cta.b64 _, [%0];\n\t}" ::"r"(bar),
               "r"(pred) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
#if TS2_TMA
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          bar), "r"(parity) : "memory");
#else
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          bar), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void dec9(uint32_t L0, uint32_t L1, uint32_t C, uint32_t tb, uint32_t* b) {
  const uint32_t h0 = (C & 0x87878787u) + tb, h1 = (__funnelshift_r(C, C, 4) & 0x87878787u) + tb;
  b[0] = prmt(L0, h0, 0x5140u);
  b[1] = prmt(L0, h0, 0x7362u);
  b[2] = prmt(L1, h1, 0x5140u);
  b[3] = prmt(L1, h1, 0x7362u);
}
template <int UU, int NT, int MT, int NACC, int UPW>
__device__ __forceinline__ void unit_math(float (&acc)[NACC][MT][NT][4], const uint32_t (&lw)[UPW][NT][4],
                                          const uint32_t (&cw)[UPW][NT][2], const uint32_t (&a)[UPW][4][MT][4],
                                          uint32_t tb) {
#if OKC_NOMATH
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        okc::keep_mma(acc[(UU * 4 + j) % NACC][mt][nt], a[UU][j][mt][0], a[UU][j][mt][1], a[UU][j][mt][2], a[UU][j][mt][3]);
#else
  uint32_t b[NT][8];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    dec9(lw[UU][nt][0], lw[UU][nt][1], cw[UU][nt][0], tb, &b[nt][0]);
    dec9(lw[UU][nt][2], lw[UU][nt][3], cw[UU][nt][1], tb, &b[nt][4]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma(acc[(UU * 4 + j) % NACC][mt][nt], a[UU][j][mt], b[nt][2 * j], b[nt][2 * j + 1]);
#endif
}
template <int B, int E, int NT, int MT, int NACC, int UPW>
__device__ __forceinline__ void units_math(float (&acc)[NACC][MT][NT][4], const uint32_t (&lw)[UPW][NT][4],
                                           const uint32_t (&cw)[UPW][NT][2], const uint32_t (&a)[UPW][4][MT][4],
                                           uint32_t tb) {
  if constexpr (B < E) {
    unit_math<B>(acc, lw, cw, a, tb);
    units_math<B + 1, E>(acc, lw, cw, a, tb);
  }
}
template <int MT, int XM, int NT, int NWR, int WSK, int UPW, int NS, int N, int K, int NESC, int PERM>
struct Geo {
  static constexpr int NW = NWR * WSK, R = NWR * NT * 8, UPS = WSK * UPW, NST = K / (64 * UPS), NCTA = N / R;
  static constexpr int WBY = NW * UPW * NT * TU;
  static constexpr int XMAX = UPS * XM * 128;
  static constexpr int FOFF = XMAX + WBY;
  static constexpr int SST = (FOFF + 16 + 1023) / 1024 * 1024;
  static constexpr int RP = R + (40 - R % 32) % 32;
  static constexpr int RED = WSK * MT * 16 * RP * 4;
  static constexpr int CP = R + 1;
  static constexpr int CSZ = (MT * 16 * CP + 3) / 4 * 4;
  static constexpr int HB = PERM ? (R / 4 + 3) / 4 * 16 : 0;
  static constexpr int FIXED = 1024 + NS * SST + 16 + NESC * CSZ * 4;
  static_assert(K % (64 * UPS) == 0 && N % R == 0 && NST >= NS && R <= 256 && K < (1 << 23), "ts2: geometry");
  static_assert(RED <= NS * SST, "ts2: the reduction reuses the ring");
  static_assert(NESC >= 1 && NESC <= 8 && XM >= 8 && XM <= 16 * MT && (XM == 8 ? MT == 1 : XM == 16 * MT), "ts2: shape");
};
template <int MT, int XM, int NT, int NWR, int WSK, int UPW, int NS, int N, int K, int NACC, int NESC, int OFF, int PERM,
          int NB, int REL>
__global__ void __launch_bounds__((NWR * WSK + 1 + NESC) * 32, NB)
    ts2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wst,
               const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, const uint8_t* __restrict__ esc,
               int ecap, int m, uint32_t tb) {
  using G = Geo<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NESC, PERM>;
  constexpr int NW = G::NW, R = G::R, UPS = G::UPS, NST = G::NST, WBY = G::WBY, XMAX = G::XMAX, SST = G::SST;
  constexpr int CP = G::CP, CSZ = G::CSZ, RP = G::RP, HB = G::HB, FOFF = G::FOFF;
  constexpr int NTHR = (NW + NESC) * 32;
  static_assert(OFF || NS % NESC == 0, "ts2: a ring slot needs one owner");
#if OKC_NOMATH
  okc::clock_hold();
#endif
  extern __shared__ unsigned char smem_raw[];
  const uint32_t sraw = su32(smem_raw), ring = (sraw + 1023u) & ~1023u;
  const uint32_t ring_end = ring + NS * SST, ebar = ring_end, blob = ebar + 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, cta = blockIdx.x;
  const int blobB = HB + NESC * ecap * 8;
  unsigned char* const blobp = smem_raw + (blob - sraw);
  float* const corr0 = reinterpret_cast<float*>(blobp + blobB);
  const uint32_t xby = (uint32_t)(UPS * m * 128);
  const uint32_t zmask = (uint32_t)m >> 31;
#if TS2_TMA
  auto issue = [&](int st, uint32_t s0) {
    const uint32_t fb = s0 + FOFF;
#ifdef TS2_TRACE
    if (st < 32) TS2_T(64 + st, ts2_now());
#endif
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(fb), "r"((uint32_t)WBY + xby) : "memory");
#if OKC_NOWCOPY
    okc::complete_tx(fb, WBY);
#else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     s0 + XMAX), "l"(wst + ((size_t)st * G::NCTA + cta) * WBY), "r"(WBY), "r"(fb) : "memory");
#endif
#if OKC_NOXCOPY || TS2_XHALF
    asm volatile("mbarrier.complete_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(fb), "r"(OKC_NOXCOPY ? xby : xby / 2)
                 : "memory");
#endif
#if !OKC_NOXCOPY
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
        "[%5];" ::"r"(s0), "l"(&xmap), "r"(0), "r"(0), "r"(st * UPS), "r"(fb) : "memory");
#endif
  };
#endif
  if (threadIdx.x == 0) {
#ifdef TS2_TRACE
    {
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      TS2_T(0, smid);
      TS2_T(1, ts2_now());
    }
#endif
#if TS2_XPF
    {
      const uint32_t xb = (uint32_t)m * K * 2, sl = ((xb + G::NCTA - 1) / G::NCTA + 15) & ~15u, b0 = sl * cta;
      if (b0 < xb)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(reinterpret_cast<const char*>(x) + b0),
                     "r"(min(sl, xb - b0)) : "memory");
    }
#endif
#if TS2_TMA
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
#endif
    for (int i = 0; i < NS; ++i) {
      mbar_init(ring + i * SST + FOFF, TS2_TMA ? 1 : 32);
      mbar_init(ring + i * SST + FOFF + 8, OFF ? NW : NW + 1);
    }
    mbar_init(ebar, TS2_TMA ? 1 : 32);
#if TS2_TMA
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    issue(0, ring);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(ebar), "r"(blobB) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(blob),
                 "l"(esc + (size_t)cta * blobB), "r"(blobB), "r"(ebar) : "memory");
#pragma unroll 1
    for (int st = 1; st < NS; ++st) issue(st, ring + st * SST);
#endif
#ifdef TS2_TRACE
    TS2_T(2, ts2_now());
#endif
  }
  __syncthreads();
  if (warp == NW) {
#if TS2_TMA
    if (lane == 0) {
      uint32_t s0 = ring, ph = 0;
#ifdef TS2_TRACE
      unsigned long long pw = 0;
#endif
#pragma unroll 1
      for (int st = NS; st < NST; ++st) {
#ifdef TS2_TRACE
        const unsigned long long ta = ts2_now();
#endif
        mbar_wait(s0 + FOFF + 8, ph);
#ifdef TS2_TRACE
        pw += ts2_now() - ta;
#endif
        issue(st, s0);
        s0 += SST;
        if (s0 == ring_end) s0 = ring, ph ^= 1;
      }
#ifdef TS2_TRACE
      TS2_T(3, ts2_now());
      TS2_T(4, pw);
#endif
    }
#else
    {
      const int4* src = reinterpret_cast<const int4*>(esc + (size_t)cta * blobB);
      for (int i = lane; i < blobB / 16; i += 32) {
        const int4 v = src[i];
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(blob + 16 * i), "r"(v.x), "r"(v.y), "r"(v.z),
                     "r"(v.w) : "memory");
      }
      mbar_arrive(ebar);
    }
    for (int st = 0; st < NST; ++st) {
      const int slot = st % NS;
      const uint32_t s0 = ring + slot * SST;
      if (st >= NS) mbar_wait(s0 + FOFF + 8, ((st / NS) - 1) & 1);
      const int4* src = reinterpret_cast<const int4*>(wst + ((size_t)st * G::NCTA + cta) * WBY);
      for (int i = lane; i < WBY / 16; i += 32) {
        const int4 v = src[i];
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(s0 + XMAX + 16 * i), "r"(v.x), "r"(v.y), "r"(v.z),
                     "r"(v.w) : "memory");
      }
      for (int i = lane; i < UPS * m * 8; i += 32) {
        const int c = i & 7, p = i >> 3, u = p / m, r = p % m;
        const int4 v = *reinterpret_cast<const int4*>(x + (size_t)r * K + (st * UPS + u) * 64 + 8 * c);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(s0 + 128 * p + 16 * (c ^ (p & 7))), "r"(v.x),
                     "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      mbar_arrive(s0 + FOFF);
    }
#endif
    return;
  }
  float* const red = reinterpret_cast<float*>(smem_raw + (ring - sraw));
  if (warp > NW) {
    const int ow = warp - NW - 1;
    float* const corr = corr0 + ow * CSZ;
    for (int i = lane; i < m * CP; i += 32) corr[i] = 0.f;
    mbar_wait(ebar, 0);
    __syncwarp();
    const int2* const es = reinterpret_cast<const int2*>(blobp + HB) + (size_t)ow * ecap;
    if (OFF) {
#if TS2_ESCLATE
      mbar_wait(ring + (TS2_ESCLATE < NS ? TS2_ESCLATE : NS - 1) * SST + FOFF, 0);
#endif
      if (!TS2_NOESC && lane < m) {
        const unsigned short* const xr = reinterpret_cast<const unsigned short*>(x) + (size_t)lane * K;
        constexpr int EB = OFF == 1 ? 8 : OFF > 1 ? OFF : 1;
#pragma unroll 1
        for (int i = 0;; i += EB) {
          int2 e[EB];
          unsigned short xv[EB];
#pragma unroll
          for (int j = 0; j < EB; ++j) {
            e[j] = es[i + j];
            const int k = e[j].x >> 8;
            xv[j] = k < K ? __ldcg(xr + k) : (unsigned short)0;
          }
          bool more = true;
#pragma unroll
          for (int j = 0; j < EB; ++j) {
            if ((e[j].x >> 8) < K)
              corr[lane * CP + (e[j].x & 255)] += __int_as_float(e[j].y) * __uint_as_float((uint32_t)xv[j] << 16);
            else
              more = false;
          }
          if (!more) break;
        }
      }
    } else {
      int ep = 0;
      uint32_t sl = ow, ph = 0;
#ifdef TS2_TRACE
      unsigned long long ew = 0;
#endif
      for (int st = ow; st < NST; st += NESC) {
        const uint32_t s0 = ring + sl * SST;
#ifdef TS2_TRACE
        const unsigned long long ta = ts2_now();
#endif
        mbar_wait(s0 + FOFF, ph);
#ifdef TS2_TRACE
        ew += ts2_now() - ta;
#endif
        const int kbeg = st * UPS * 64, kend = kbeg + UPS * 64;
        uint32_t dep = 0;
        while (true) {
          if (TS2_NOESC) {
            mbar_arrive_if(s0 + FOFF + 8, lane == 0);
            break;
          }
          int2 e[EC];
          uint32_t xv[EC];
          int cnt = 0;
#pragma unroll
          for (int j = 0; j < EC; ++j) e[j] = es[ep + j];
#pragma unroll
          for (int j = 0; j < EC; ++j) {
            xv[j] = 0;
            if ((e[j].x >> 8) < kend) {
              ++cnt;
              if (lane < m) {
                const int kl = (e[j].x >> 8) - kbeg, c = kl & 63, p = (kl >> 6) * m + lane;
                xv[j] = lds16(s0 + 128 * p + ((((uint32_t)c >> 3) ^ (uint32_t)(p & 7)) << 4) + 2 * (c & 7));
                dep ^= xv[j];
              }
            }
          }
          if (cnt < EC) {
            mbar_arrive_if(s0 + FOFF + 8 + (dep & zmask), lane == 0);
          }
          if (lane < m) {
#pragma unroll
            for (int j = 0; j < EC; ++j)
              if (j < cnt)
                corr[lane * CP + (e[j].x & 255)] += __int_as_float(e[j].y) * __uint_as_float(xv[j] << 16);
          }
          ep += cnt;
          if (cnt < EC) break;
        }
        sl += NESC;
        if (sl >= NS) sl -= NS, ph ^= 1;
      }
#ifdef TS2_TRACE
      if (lane == 0 && ow == 0) TS2_T(17, ew);
#endif
    }
#ifdef TS2_TRACE
    if (lane == 0 && (ow == 0 || ow == NESC - 1)) TS2_T(ow == 0 ? 13 : 14, ts2_now());
#endif
    __syncwarp();
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
  } else {
    const int wr = warp / WSK, wk = warp % WSK;
    uint32_t xb[UPW];
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int tok = XM >= 16 ? (lane & 7) + 8 * ((lane >> 3) & 1) : (lane & 7);
      const int p = (wk * UPW + uu) * m + tok;
      xb[uu] = 128u * p + ((uint32_t)((lane >> 4) ^ (p & 7)) << 4);
    }
    uint32_t wo = XMAX + warp * (UPW * NT * TU) + lane * 16;
    uint32_t wc = XMAX + warp * (UPW * NT * TU) + 512 + lane * 8;
    uint32_t lane0 = lane == 0;
    uint32_t ringc = ring, ringe = ring_end;
    asm volatile("" : "+r"(wo), "+r"(wc), "+r"(lane0), "+r"(ringc), "+r"(ringe));
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) asm volatile("" : "+r"(xb[uu]));
    float acc[NACC][MT][NT][4];
#pragma unroll
    for (int c = 0; c < NACC; ++c)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
    uint32_t s0 = ringc, ph = 0;
#ifdef TS2_TRACE
    unsigned long long cwt = 0, cf = 0, cl = 0;
#endif
    for (int st = 0; st < NST; ++st) {
#ifdef TS2_TRACE
      const unsigned long long ta = ts2_now();
#endif
      mbar_wait(s0 + FOFF, ph);
#ifdef TS2_TRACE
      cl = ts2_now();
      cwt += cl - ta;
      cf = st == 0 ? cl : cf;
      if (warp == 0 && lane == 0 && st < 32) TS2_T(32 + st, cl);
#endif
      uint32_t lw[UPW][NT][4], cw[UPW][NT][2], a[UPW][4][MT][4];
      uint32_t dep = 0;
#pragma unroll
      for (int uu = 0; uu < UPW; ++uu) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#if OKC_NOMATH
          lw[uu][nt][0] = lw[uu][nt][1] = lw[uu][nt][2] = lw[uu][nt][3] = cw[uu][nt][0] = cw[uu][nt][1] = 0u;
#else
          lds128(lw[uu][nt], s0 + wo + (uu * NT + nt) * TU);
          lds64(cw[uu][nt], s0 + wc + (uu * NT + nt) * TU);
#endif
        }
        const uint32_t base = s0 + xb[uu];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ldsm4(a[uu][j][mt], (base ^ (uint32_t)(j << 5)) + mt * 2048);
      }
#pragma unroll
      for (int uu = 0; uu < UPW; ++uu) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) dep ^= lw[uu][nt][0] ^ cw[uu][nt][0];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) dep ^= a[uu][j][mt][0];
      }
      if constexpr (REL == 0) {
        mbar_arrive_if(s0 + FOFF + 8 + (dep & zmask), lane0);
        if (__builtin_expect(zmask == 0, 1)) units_math<0, UPW>(acc, lw, cw, a, tb);
      } else if constexpr (REL == 1) {
        units_math<0, UPW>(acc, lw, cw, a, tb);
        mbar_arrive_if(s0 + FOFF + 8 + (dep & zmask), lane0);
      } else {
        units_math<0, UPW - 1>(acc, lw, cw, a, tb);
        mbar_arrive_if(s0 + FOFF + 8 + (dep & zmask), lane0);
        if (__builtin_expect(zmask == 0, 1)) units_math<UPW - 1, UPW>(acc, lw, cw, a, tb);
      }
      s0 += SST;
      if (s0 == ringe) s0 = ringc, ph ^= 1;
    }
#pragma unroll
    for (int c = 1; c < NACC; ++c)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[0][mt][nt][e] += acc[c][mt][nt][e];
#ifdef TS2_TRACE
    {
      uint32_t dd = __float_as_uint(acc[0][MT - 1][NT - 1][3]);
      asm volatile("mov.b32 %0, %0;" : "+r"(dd));
      const unsigned long long td = ts2_now();
      if (lane == 0 && (warp == 0 || warp == NW - 1)) {
        const int b = warp == 0 ? 5 : 9;
        TS2_T(b, cf);
        TS2_T(b + 1, cl);
        TS2_T(b + 2, td + (dd == 0x7f812345u));
        TS2_T(b + 3, cwt);
      }
    }
#endif
    const int g = lane >> 2, t = lane & 3;
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          *reinterpret_cast<float2*>(red + (wk * MT * 16 + mt * 16 + g + 8 * h) * RP + (wr * NT + nt) * 8 + 2 * t) =
              make_float2(acc[0][mt][nt][2 * h], acc[0][mt][nt][2 * h + 1]);
#ifdef TS2_TRACE
    if (lane == 0 && (warp == 0 || warp == NW - 1)) TS2_T(warp == 0 ? 18 : 19, ts2_now());
#endif
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
  }
  const int tid2 = warp > NW ? (int)threadIdx.x - 32 : (int)threadIdx.x;
#ifdef TS2_TRACE
  if (threadIdx.x == 0) TS2_T(15, ts2_now());
#endif
  if (PERM) {
    const int* const rmap = reinterpret_cast<const int*>(blobp);
#pragma unroll 1
    for (int i = tid2; i < m * (R / 4); i += NTHR) {
      const int tk = i / (R / 4), gi = i % (R / 4);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < WSK; ++w) {
        const float4 p = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + gi * 4);
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
      }
#pragma unroll
      for (int w = 0; w < NESC; ++w) {
        const float* cs = corr0 + w * CSZ + tk * CP + gi * 4;
        v.x += cs[0]; v.y += cs[1]; v.z += cs[2]; v.w += cs[3];
      }
      __nv_bfloat162 q0 = __floats2bfloat162_rn(v.x, v.y), q1 = __floats2bfloat162_rn(v.z, v.w);
      uint2 o;
      o.x = *reinterpret_cast<uint32_t*>(&q0);
      o.y = *reinterpret_cast<uint32_t*>(&q1);
      *reinterpret_cast<uint2*>(out + (size_t)tk * N + rmap[gi] * 4) = o;
    }
  } else {
#pragma unroll 1
    for (int i = tid2; i < m * (R / 8); i += NTHR) {
      const int tk = i / (R / 8), c8 = (i % (R / 8)) * 8;
      float v[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] = 0.f;
#pragma unroll
      for (int w = 0; w < WSK; ++w) {
        const float4 p0 = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + c8);
        const float4 p1 = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + c8 + 4);
        v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
        v[4] += p1.x; v[5] += p1.y; v[6] += p1.z; v[7] += p1.w;
      }
#pragma unroll
      for (int w = 0; w < NESC; ++w)
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] += corr0[w * CSZ + tk * CP + c8 + e];
      uint4 o;
      __nv_bfloat162 q0 = __floats2bfloat162_rn(v[0], v[1]), q1 = __floats2bfloat162_rn(v[2], v[3]),
                     q2 = __floats2bfloat162_rn(v[4], v[5]), q3 = __floats2bfloat162_rn(v[6], v[7]);
      o.x = *reinterpret_cast<uint32_t*>(&q0); o.y = *reinterpret_cast<uint32_t*>(&q1);
      o.z = *reinterpret_cast<uint32_t*>(&q2); o.w = *reinterpret_cast<uint32_t*>(&q3);
      *reinterpret_cast<uint4*>(out + (size_t)tk * N + cta * R + c8) = o;
    }
  }
#ifdef TS2_TRACE
  if (threadIdx.x == 0) TS2_T(16, ts2_now());
#endif
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int ups, bool wide) {
  CUtensorMap mp;
  const cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)M, (cuuint32_t)ups};
  const cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            wide ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return mp;
}
template <int MT, int XM, int NT, int NWR, int WSK, int UPW, int NS, int N, int K, int NACC, int NESC, int OFF, int PERM,
          int NB, int REL, int XP>
void launch(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out, const torch::Tensor& esc, int64_t ecap,
            int64_t tb) {
  using G = Geo<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NESC, PERM>;
  const int m = x.size(0);
  const int64_t blobB = G::HB + (int64_t)NESC * ecap * 8;
  TORCH_CHECK(m >= 1 && m <= XM && x.size(1) == K && out.size(1) == N && out.size(0) == m, "ts2: shapes");
  TORCH_CHECK(W.numel() == (int64_t)N * K * 3 / 2 && (int64_t)esc.nbytes() == (int64_t)G::NCTA * blobB && ecap % 8 == 0, "ts2: packs");
  auto kern = ts2_kernel<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC, OFF, PERM, NB, REL>;
  const int smem = G::FIXED + (int)blobB;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device());
  CUtensorMap xm = {};
  if (major >= 9) xm = make_xmap(x.data_ptr(), m, K, TS2_XHALF ? G::UPS / 2 : G::UPS, XP != 0);
  kern<<<G::NCTA, (G::NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      xm, reinterpret_cast<const uint8_t*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<const uint8_t*>(esc.data_ptr()), (int)ecap, m,
      (uint32_t)tb);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
#ifdef TS2_TRACE
torch::Tensor ts2_trace_read(int64_t n) {
  auto t = torch::empty({n, 96}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(t.data_ptr(), ts2::ts2_trace_buf, (size_t)n * 768));
  auto z = torch::zeros({n, 96}, torch::dtype(torch::kInt64));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(ts2::ts2_trace_buf, z.data_ptr(), (size_t)n * 768));
  return t;
}
#endif
#define TS2_CONFIGS(X)                                               \
  X(0, 1, 8, 3, 1, 4, 2, 5, 2304, 8192, 2, 4, 1, 1, 1, 0, 0)               \
  X(1, 1, 16, 3, 1, 4, 2, 5, 2304, 8192, 2, 5, 0, 1, 1, 0, 0)              \
  X(2, 2, 32, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 0, 1, 1, 0, 0)              \
  X(3, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 1, 0, 0, 2, 0, 0)              \
  X(4, 1, 16, 3, 1, 4, 2, 5, 2304, 8192, 2, 4, 1, 1, 1, 0, 0)              \
  X(5, 1, 16, 3, 1, 4, 2, 6, 2304, 8192, 2, 3, 0, 1, 1, 0, 0)              \
  X(6, 1, 8, 3, 1, 4, 2, 7, 2304, 8192, 2, 4, 1, 1, 1, 0, 0)               \
  X(7, 2, 32, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 1, 1, 1, 0, 0)              \
  X(8, 1, 8, 3, 1, 4, 2, 5, 2304, 8192, 2, 5, 0, 1, 1, 0, 0)               \
  X(9, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 3, 0, 0, 2, 0, 0)              \
  X(10, 1, 8, 3, 1, 4, 2, 3, 2304, 8192, 2, 4, 1, 1, 1, 0, 0)              \
  X(11, 1, 16, 3, 1, 4, 2, 2, 2304, 8192, 2, 2, 0, 1, 1, 0, 0)             \
  X(12, 2, 32, 3, 1, 4, 2, 1, 2304, 8192, 1, 1, 0, 1, 1, 0, 0)                \
  X(40, 2, 32, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 0, 1, 1, 1, 0)             \
  X(41, 2, 32, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 0, 1, 1, 2, 0)             \
  X(42, 1, 16, 3, 1, 4, 2, 5, 2304, 8192, 2, 5, 0, 1, 1, 1, 0)             \
  X(43, 1, 16, 3, 1, 4, 2, 5, 2304, 8192, 2, 5, 0, 1, 1, 2, 0)             \
  X(44, 1, 8, 3, 1, 4, 2, 5, 2304, 8192, 2, 4, 1, 1, 1, 1, 0)              \
  X(45, 1, 8, 3, 1, 4, 2, 5, 2304, 8192, 2, 4, 1, 1, 1, 2, 0)              \
  X(46, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 3, 0, 0, 2, 1, 0)             \
  X(47, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 1, 0, 0, 2, 1, 0)             \
  X(48, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 3, 1, 0, 2, 0, 0)             \
  X(49, 1, 16, 2, 2, 2, 2, 4, 8192, 4096, 1, 4, 0, 0, 2, 0, 0)             \
  X(50, 1, 16, 2, 2, 2, 2, 4, 8192, 4096, 1, 2, 0, 0, 2, 0, 0)             \
  X(51, 2, 32, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 0, 1, 1, 0, 1)             \
  X(52, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 3, 0, 0, 2, 0, 1)             \
  X(53, 1, 16, 3, 1, 4, 2, 5, 2304, 8192, 2, 5, 0, 1, 1, 0, 1)             \
  X(66, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 2, 4, 1, 1, 1, 1, 0)              \
  X(90, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 1, 1, 1, 1, 0)             \
  X(97, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 3, 0, 1, 2, 1, 0)             \
  X(167, 2, 32, 2, 2, 2, 2, 5, 4096, 8192, 2, 5, 0, 0, 1, 1, 0)             \
  X(203, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 2, 2, 2, 1, 1, 1, 0)              \
  X(204, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 2, 2, 1, 1, 1, 0)             \
  X(13, 1, 8, 3, 1, 4, 2, 3, 2304, 8192, 2, 2, 2, 1, 1, 0, 0)               \
  X(14, 1, 16, 3, 1, 4, 2, 2, 2304, 8192, 1, 2, 2, 1, 1, 0, 0)              \
  TS2_TEST_CONFIGS(X)                                                        \
  TS2_GRID_CONFIGS(X)
#ifdef TS2_GRID
#define TS2_GRID_CONFIGS(X)                                                 \
  X(82, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 1, 1, 1, 1, 0) \
  X(85, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 2, 3, 1, 1, 1, 1, 0) \
  X(130, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 1, 3, 1, 1, 1, 1, 0) \
  X(131, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 2, 3, 1, 1, 1, 1, 1) \
  X(132, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 1, 1, 1, 1, 1) \
  X(133, 1, 8, 3, 1, 4, 1, 4, 2304, 8192, 2, 4, 1, 1, 1, 1, 0) \
  X(134, 1, 8, 3, 1, 8, 1, 4, 2304, 8192, 2, 4, 1, 1, 1, 1, 0) \
  X(135, 1, 8, 3, 1, 4, 4, 3, 2304, 8192, 2, 4, 1, 1, 1, 1, 0) \
  X(136, 1, 8, 3, 1, 2, 4, 4, 2304, 8192, 2, 4, 1, 1, 1, 1, 0) \
  X(138, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 3, 1, 1, 1, 1, 0) \
  X(139, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 5, 1, 1, 1, 1, 0) \
  X(140, 1, 16, 3, 1, 4, 2, 3, 2304, 8192, 1, 4, 1, 1, 1, 1, 0) \
  X(141, 1, 16, 3, 1, 4, 2, 5, 2304, 8192, 1, 4, 1, 1, 1, 1, 0) \
  X(142, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 1, 1, 1, 2, 0) \
  X(143, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 6, 1, 1, 1, 1, 0) \
  X(144, 2, 32, 3, 1, 4, 2, 4, 2304, 8192, 1, 2, 0, 1, 1, 1, 0) \
  X(145, 2, 32, 3, 1, 4, 2, 6, 2304, 8192, 1, 3, 0, 1, 1, 1, 0) \
  X(146, 2, 32, 3, 1, 4, 2, 6, 2304, 8192, 1, 6, 0, 1, 1, 1, 0) \
  X(147, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 3, 0, 1, 2, 2, 0) \
  X(148, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 1, 0, 1, 2, 1, 0) \
  X(149, 1, 16, 2, 2, 2, 2, 4, 8192, 4096, 1, 4, 0, 1, 2, 1, 0) \
  X(150, 1, 16, 2, 2, 2, 2, 4, 8192, 4096, 1, 2, 0, 1, 2, 1, 0) \
  X(151, 1, 16, 2, 2, 2, 2, 2, 8192, 4096, 1, 2, 0, 1, 2, 1, 0) \
  X(160, 2, 32, 2, 2, 2, 2, 4, 4096, 8192, 1, 4, 0, 0, 1, 1, 0) \
  X(161, 2, 32, 2, 2, 2, 2, 5, 4096, 8192, 1, 5, 0, 0, 1, 1, 0) \
  X(162, 2, 32, 2, 2, 2, 2, 6, 4096, 8192, 1, 3, 0, 0, 1, 1, 0) \
  X(163, 2, 32, 2, 2, 2, 2, 6, 4096, 8192, 1, 6, 0, 0, 1, 1, 0) \
  X(164, 2, 32, 2, 2, 2, 2, 4, 4096, 8192, 1, 2, 0, 0, 1, 1, 0) \
  X(165, 2, 32, 2, 2, 2, 2, 4, 4096, 8192, 1, 4, 0, 1, 1, 1, 0) \
  X(166, 2, 32, 2, 2, 2, 2, 5, 4096, 8192, 1, 5, 0, 0, 1, 0, 0) \
  X(168, 2, 32, 2, 2, 2, 2, 5, 4096, 8192, 1, 5, 0, 0, 2, 1, 0) \
  X(169, 2, 32, 2, 2, 2, 2, 5, 4096, 8192, 1, 4, 1, 0, 1, 1, 0) \
  X(170, 2, 32, 2, 2, 2, 2, 5, 4096, 8192, 1, 5, 0, 0, 1, 2, 0) \
  X(172, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 2, 3, 0, 1, 2, 1, 0) \
  X(173, 1, 16, 2, 2, 2, 2, 4, 8192, 4096, 2, 4, 0, 1, 2, 1, 0) \
  X(174, 2, 32, 4, 2, 2, 2, 3, 8192, 4096, 1, 3, 0, 0, 1, 1, 0) \
  X(175, 2, 32, 4, 2, 2, 2, 3, 8192, 4096, 2, 3, 0, 0, 1, 1, 0) \
  X(176, 2, 32, 4, 2, 2, 2, 4, 8192, 4096, 1, 4, 0, 0, 1, 1, 0) \
  X(177, 2, 32, 4, 2, 2, 2, 4, 8192, 4096, 2, 4, 0, 0, 1, 1, 0) \
  X(178, 2, 32, 4, 2, 2, 2, 3, 8192, 4096, 2, 3, 0, 1, 1, 1, 0) \
  X(180, 1, 16, 3, 1, 8, 1, 4, 2304, 8192, 1, 4, 1, 1, 1, 1, 0) \
  X(181, 1, 16, 3, 1, 8, 1, 4, 2304, 8192, 2, 4, 1, 1, 1, 1, 0) \
  X(182, 1, 16, 1, 3, 4, 2, 4, 2304, 8192, 1, 4, 1, 1, 1, 1, 0) \
  X(183, 1, 16, 3, 1, 8, 1, 5, 2304, 8192, 1, 4, 1, 1, 1, 1, 0) \
  X(184, 2, 32, 3, 1, 8, 1, 4, 2304, 8192, 1, 4, 0, 1, 1, 1, 0) \
  X(185, 2, 32, 3, 1, 8, 1, 4, 2304, 8192, 1, 2, 0, 1, 1, 1, 0) \
  X(186, 2, 32, 1, 3, 4, 2, 4, 2304, 8192, 1, 4, 0, 1, 1, 1, 0) \
  X(187, 2, 32, 2, 2, 4, 1, 5, 4096, 8192, 2, 5, 0, 0, 1, 1, 0) \
  X(188, 2, 32, 1, 4, 2, 2, 5, 4096, 8192, 2, 5, 0, 0, 1, 1, 0) \
  X(189, 1, 16, 2, 2, 4, 1, 3, 8192, 4096, 1, 3, 0, 1, 2, 1, 0) \
  X(190, 1, 16, 1, 4, 2, 2, 3, 8192, 4096, 1, 3, 0, 1, 2, 1, 0) \
  X(191, 1, 16, 2, 2, 2, 2, 5, 4096, 8192, 1, 5, 0, 0, 1, 1, 0) \
  X(192, 1, 16, 2, 2, 4, 1, 5, 4096, 8192, 1, 5, 0, 0, 1, 1, 0) \
  X(193, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 0, 1, 1, 1, 0) \
  X(194, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 2, 0, 1, 1, 1, 0) \
  X(196, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 2, 1, 1, 1, 0) \
  X(197, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 4, 1, 1, 1, 0) \
  X(198, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 2, 2, 1, 1, 1, 0) \
  X(199, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 3, 2, 1, 1, 1, 0) \
  X(200, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 2, 4, 2, 1, 1, 1, 0) \
  X(201, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 2, 2, 2, 1, 1, 1, 0) \
  X(202, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 6, 2, 1, 1, 1, 0)
#else
#define TS2_GRID_CONFIGS(X)
#endif
#ifdef TS2_TEST
#define TS2_TEST_CONFIGS(X)                                          \
  X(20, 1, 8, 3, 1, 4, 2, 3, 2304, 8192, 2, 3, 0, 1, 1, 0, 0)              \
  X(21, 1, 16, 2, 2, 2, 2, 4, 8192, 4096, 1, 2, 0, 0, 1, 0, 0)             \
  X(22, 1, 16, 2, 2, 2, 2, 4, 8192, 4096, 1, 4, 0, 0, 1, 0, 0)                \
  X(23, 1, 8, 3, 1, 4, 2, 3, 2304, 8192, 2, 3, 0, 1, 1, 2, 0)              \
  X(24, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 3, 0, 0, 1, 1, 0)             \
  X(25, 1, 16, 2, 2, 2, 2, 3, 8192, 4096, 1, 3, 1, 0, 1, 0, 0)             \
  X(26, 2, 32, 3, 1, 4, 2, 1, 2304, 8192, 1, 1, 0, 1, 1, 1, 0)             \
  X(27, 2, 32, 3, 1, 4, 2, 1, 2304, 8192, 1, 1, 0, 1, 1, 2, 0)
#else
#define TS2_TEST_CONFIGS(X)
#endif
int64_t ts2_smem(int64_t id, int64_t ecap) {
#define TS2_CASE(ID, MT, XM, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC, OFF, PERM, NB, REL, XP)                              \
  if (id == ID) {                                                                                                   \
    using G = ts2::Geo<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NESC, PERM>;                                            \
    return (int64_t)G::FIXED + G::HB + (int64_t)NESC * ecap * 8;                                                    \
  }
  TS2_CONFIGS(TS2_CASE)
#undef TS2_CASE
  return 1 << 30;
}
void ts2_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, int64_t ecap,
             int64_t tb) {
#define TS2_CASE(ID, MT, XM, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC, OFF, PERM, NB, REL, XP) \
  if (id == ID) return ts2::launch<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC, OFF, PERM, NB, REL, XP>(x, W, out, esc, ecap, tb);
  TS2_CONFIGS(TS2_CASE)
#ifdef TS2_EXTRA
  TS2_EXTRA(TS2_CASE)
#endif
#undef TS2_CASE
  TORCH_CHECK(false, "ts2_fwd: unknown config ", id);
}
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
namespace w12 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define W12_DEVICE_OK 0
#else
#define W12_DEVICE_OK 1
#endif
constexpr int UB = 6144, XB = 16384, ST = UB + XB, NCT = 256;
constexpr int ESC_CAP = 32;
constexpr int ESC_LANE = 4;
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
#if W12_DEVICE_OK
__device__ __forceinline__ void init_a(uint32_t a, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void wait_a(uint32_t a, uint32_t ph) {
  asm volatile("{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}"
               ::"r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void expect_a(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void arrive_a(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void bulk_a(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d_a(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void arrive_remote(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void st_async(uint32_t dst, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
template <int ID, int N>
__device__ __forceinline__ void bar_sync_n() {
  asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(N) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void dec9(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hlo = (C & 0x87878787u) + Tb, hhi = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = prmt(L0, hlo, 0x5140u);
  a[1] = prmt(L0, hlo, 0x7362u);
  a[2] = prmt(L1, hhi, 0x5140u);
  a[3] = prmt(L1, hhi, 0x7362u);
}
__device__ __forceinline__ void patch(uint32_t* A, uint32_t e, bool h) {
  const uint32_t r = h ? (e >> 8) & 15u : 16u, xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (r == (uint32_t)i) A[i] ^= xr;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void stmatrix_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1)
               : "memory");
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_rs64(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_rs32(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void bulk_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t pol_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(b), "f"(a));
  return d;
}
__device__ __forceinline__ uint32_t conv_f16x2(uint32_t h) {
  float a, b;
  asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"((unsigned short)(h & 0xFFFFu)));
  asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"((unsigned short)(h >> 16)));
  return pack_bf16x2(a, b);
}
__device__ __forceinline__ void rel_a(uint32_t a) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
template <bool NOESC>
__device__ __forceinline__ void dec_esc(const uint4& w0, const uint4& w1, const uint4& w2, uint32_t tb, int j, uint32_t& q0,
                                        uint32_t& q1, uint32_t& q2, uint32_t& q3, uint32_t* a) {
  uint32_t H[8];
  H[0] = (w2.x & 0x87878787u) + tb; H[1] = (__funnelshift_r(w2.x, w2.x, 4) & 0x87878787u) + tb;
  H[2] = (w2.y & 0x87878787u) + tb; H[3] = (__funnelshift_r(w2.y, w2.y, 4) & 0x87878787u) + tb;
  H[4] = (w2.z & 0x87878787u) + tb; H[5] = (__funnelshift_r(w2.z, w2.z, 4) & 0x87878787u) + tb;
  H[6] = (w2.w & 0x87878787u) + tb; H[7] = (__funnelshift_r(w2.w, w2.w, 4) & 0x87878787u) + tb;
  if constexpr (!NOESC) {
    while ((q0 >> 18) == (uint32_t)j) {
      const uint32_t r = (q0 >> 8) & 15u, xr = (q0 & 0x7Fu) << (16 * (r & 1u) + 8 * ((q0 >> 7) & 1u)), ri = r >> 1;
      asm volatile(
          "{\n\t.reg .pred p;\n\t"
          "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\tsetp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
          "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\tsetp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
          "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\tsetp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
          "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\tsetp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
          : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
          : "r"(ri), "r"(xr));
      q0 = q1; q1 = q2; q2 = q3; q3 = ~0u;
    }
  }
  a[0] = prmt(w0.x, H[0], 0x5140u); a[1] = prmt(w0.x, H[0], 0x7362u);
  a[2] = prmt(w0.y, H[1], 0x5140u); a[3] = prmt(w0.y, H[1], 0x7362u);
  a[4] = prmt(w0.z, H[2], 0x5140u); a[5] = prmt(w0.z, H[2], 0x7362u);
  a[6] = prmt(w0.w, H[3], 0x5140u); a[7] = prmt(w0.w, H[3], 0x7362u);
  a[8] = prmt(w1.x, H[4], 0x5140u); a[9] = prmt(w1.x, H[4], 0x7362u);
  a[10] = prmt(w1.y, H[5], 0x5140u); a[11] = prmt(w1.y, H[5], 0x7362u);
  a[12] = prmt(w1.z, H[6], 0x5140u); a[13] = prmt(w1.z, H[6], 0x7362u);
  a[14] = prmt(w1.w, H[7], 0x5140u); a[15] = prmt(w1.w, H[7], 0x7362u);
}
#endif
template <int SW, int VAR, int CL = 1>
__global__ void __launch_bounds__(NCT + 32, 1) w12_kernel(const __grid_constant__ CUtensorMap tmx,
                                                          const unsigned char* __restrict__ units,
                                                          const uint32_t* __restrict__ esc,
                                                          __nv_bfloat16* __restrict__ out, int M, int N, int nk, int S,
                                                          uint32_t tb) {
#if W12_DEVICE_OK
  constexpr bool NOEPI = VAR & 1, NOESC = VAR & 2, NOX = VAR & 8, XHALF = VAR & 4, XNONE = VAR & 16, NOW = VAR & 128,
                 TRACE = VAR & 512, HINT = VAR & 1024, CUR = VAR & 2048, RLX = VAR & 8192, ESCQ = VAR & 16384;
  static_assert(SW % 2 == 0 && SW >= 6, "two warpgroups splitting K: slot parity = k-block parity = warpgroup");
  static_assert(CL == 1 || (CL == 2 && !NOX), "CL 2: the K slices of a feature tile as a cluster pair");
  extern __shared__ __align__(1024) unsigned char sm_raw[];
  unsigned long long* tr = TRACE ? reinterpret_cast<unsigned long long*>(out + (size_t)M * N) + blockIdx.x * 16 : nullptr;
  auto gtime = []() { unsigned long long v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); return v; };
  if constexpr (TRACE)
    if (threadIdx.x == 0) { tr[0] = gtime(); tr[1] = clock64(); }
  unsigned char* ring = sm_raw + ((1024 - (su32(sm_raw) & 1023)) & 1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(ring + (size_t)SW * ST);
  uint64_t* empty = full + SW;
  const int tid = threadIdx.x, c = blockIdx.x, ft = c / S, sp = c % S;
  const uint32_t r0 = su32(ring), f0 = su32(full), e0 = su32(empty), rx0 = e0 + 8 * SW;
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) { init_a(su32(&full[s]), 1); init_a(su32(&empty[s]), 1); }
    if constexpr (CL == 2)
      for (int i = 0; i < 4; ++i) init_a(rx0 + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (CL == 2) { expect_a(rx0 + 16, 8192); expect_a(rx0 + 24, 8192); }
  }
  __syncthreads();
  if constexpr (CL == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (tid == NCT) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
    const unsigned char* src = units + (size_t)c * nk * UB;
    int s = 0, k0 = sp * nk * 64;
    uint32_t ph = 1;
    const uint64_t polw = HINT ? pol_first() : 0, polx = HINT ? pol_last() : 0;
    for (int i = 0; i < nk; ++i) {
      if (i >= SW) wait_a(e0 + 8 * s, ph);
      const uint32_t fb = f0 + 8 * s, st = r0 + s * ST;
      if constexpr (NOW && XNONE) arrive_a(fb);
      else expect_a(fb, ST - (NOW ? UB : 0) - (XNONE ? XB : XHALF ? 8192 : 0));
      if constexpr (HINT) {
        bulk_h(st, src, UB, fb, polw);
        tma2d_h(st + UB, &tmx, k0, 0, fb, polx);
        tma2d_h(st + UB + 8192, &tmx, k0, M - 64, fb, polx);
      } else {
      if constexpr (!NOW) bulk_a(st, src, UB, fb);
      if constexpr (!XNONE) tma2d_a(st + UB, &tmx, k0, 0, fb);
      if constexpr (!XHALF && !XNONE) tma2d_a(st + UB + 8192, &tmx, k0, M - 64, fb);
      }
      src += UB;
      k0 += 64;
      if (++s == SW) { s = 0; ph ^= 1; }
      if constexpr (TRACE)
        if (i == 0) tr[2] = gtime();
    }
    if constexpr (TRACE) tr[3] = gtime();
    return;
  }
  if (tid > NCT) return;
  const int g = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
  float acc[64];
#pragma unroll
  for (int j = 0; j < 64; ++j) acc[j] = 0.f;
  uint32_t A[2][16];
  const uint32_t wo = warp * 1536 + lane * 16;
  static_assert(ESC_LANE == 4, "the queue is q0..q3");
  uint32_t q0 = ~0u, q1 = ~0u, q2 = ~0u, q3 = ~0u;
  if constexpr (ESCQ && !NOESC) {
    const uint4 qe = __ldg(reinterpret_cast<const uint4*>(esc) + ((size_t)(c * 2 + g) * 4 + warp) * 32 + lane);
    q0 = qe.x; q1 = qe.y; q2 = qe.z; q3 = qe.w;
  } else if constexpr (!NOESC) {
    const uint32_t my_e = __ldg(esc + ((size_t)(c * 2 + g) * 4 + warp) * ESC_CAP + lane);
#pragma unroll
    for (int i = ESC_CAP - 1; i >= 0; --i) {
      const uint32_t v = __shfl_sync(0xffffffffu, my_e, i);
      if (v != ~0u && ((v >> 13) & 31u) == (uint32_t)lane) { q3 = q2; q2 = q1; q1 = q0; q0 = v; }
    }
  }
  if constexpr (CL == 2) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  const int jsig = (nk - SW) / 2 + 1;
  int s = g, sprev = -1, j = 0;
  uint32_t ph = 0;
  long long tclk = 0;
  if constexpr (TRACE)
    if (t == 0) { tr[4 + 5 * g] = gtime(); tclk = clock64(); }
  auto step = [&](uint32_t(&a)[16]) {
    wait_a(f0 + 8 * s, ph);
    if constexpr (TRACE)
      if (j == 0 && t == 0) tr[5 + 5 * g] = gtime();
    const uint32_t st = r0 + s * ST;
    const uint4 w0 = lds128(st + wo), w1 = lds128(st + wo + 512), w2 = lds128(st + wo + 1024);
    if constexpr (CUR) {
      dec_esc<NOESC>(w0, w1, w2, tb, j, q0, q1, q2, q3, a);
    } else {
    dec9(w0.x, w0.y, w2.x, tb, a + 0);
    dec9(w0.z, w0.w, w2.y, tb, a + 4);
    dec9(w1.x, w1.y, w2.z, tb, a + 8);
    dec9(w1.z, w1.w, w2.w, tb, a + 12);
    if constexpr (!NOESC) {
      bool h = (q0 >> 18) == (uint32_t)j;
      while (__any_sync(0xffffffffu, h)) {
        patch(a, q0, h);
        if (h) { q0 = q1; q1 = q2; q2 = q3; q3 = ~0u; }
        h = (q0 >> 18) == (uint32_t)j;
      }
    }
    }
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) wgmma_rs(acc, a + 4 * q, make_desc(st + UB + q * 32));
    wg_commit();
    wg_wait<1>();
    if (sprev >= 0 && t == 0) {
      if constexpr (RLX) rel_a(e0 + 8 * sprev); else arrive_a(e0 + 8 * sprev);
    }
    if constexpr (CL == 2 && !NOEPI)
      if (j == jsig && t == 0) arrive_remote(mapa_u32(rx0 + 8 * g, 1 - sp));
    sprev = s;
    ++j;
    s += 2;
    if (s >= SW) { s -= SW; ph ^= 1; }
  };
#pragma unroll 1
  for (int i = 0; i < nk / 2; i += 2) {
    step(A[0]);
    step(A[1]);
  }
  wg_wait<0>();
  if constexpr (TRACE)
    if (t == 0) { tr[6 + 5 * g] = gtime(); tr[8 + 5 * g] = clock64() - tclk; }
  if constexpr (NOEPI) {
    float q = 0.f;
#pragma unroll
    for (int j2 = 0; j2 < 64; ++j2) q += acc[j2];
    if (q == 1.2345e-30f) out[0] = __float2bfloat16_rn(q);
    if constexpr (TRACE)
      if (t == 0) tr[7 + 5 * g] = gtime();
    return;
  }
  const uint32_t tile = r0 + (2 + g) * ST;
  const uint32_t row = tile + (lane & 7) * 144 + ((lane >> 3) & 1) * 16 + warp * 32;
  auto finish = [&](auto own_c, auto qq_c) {
    constexpr int own = decltype(own_c)::value;
    if constexpr (!NOX) {
      constexpr int send = 32 - own;
      float4* xs = reinterpret_cast<float4*>(ring + (size_t)g * ST) + t;
      const float4* xr = reinterpret_cast<const float4*>(ring + (size_t)(1 - g) * ST) + t;
#pragma unroll
      for (int q = 0; q < 8; ++q)
        xs[q * 128] = make_float4(acc[send + 4 * q], acc[send + 4 * q + 1], acc[send + 4 * q + 2], acc[send + 4 * q + 3]);
      bar_sync_n<1, NCT>();
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float4 v = xr[q * 128];
        acc[own + 4 * q] += v.x; acc[own + 4 * q + 1] += v.y; acc[own + 4 * q + 2] += v.z; acc[own + 4 * q + 3] += v.w;
      }
    }
    if constexpr (CL == 2) {
      constexpr int qq = decltype(qq_c)::value, qs = own + 16 * (1 - qq), qo = own + 16 * qq;
      const uint32_t rs = r0 + ((nk - SW + g) % SW) * ST;
      wait_a(rx0 + 8 * g, 0);
      const uint32_t dst = mapa_u32(rs, 1 - sp) + t * 16, bar = mapa_u32(rx0 + 16 + 8 * g, 1 - sp);
#pragma unroll
      for (int q = 0; q < 4; ++q)
        st_async(dst + q * 2048, make_float4(acc[qs + 4 * q], acc[qs + 4 * q + 1], acc[qs + 4 * q + 2], acc[qs + 4 * q + 3]),
                 bar);
      wait_a(rx0 + 16 + 8 * g, 0);
      const float4* rv = reinterpret_cast<const float4*>(ring + (size_t)((nk - SW + g) % SW) * ST) + t;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 v = rv[q * 128];
        acc[qo + 4 * q] += v.x; acc[qo + 4 * q + 1] += v.y; acc[qo + 4 * q + 2] += v.z; acc[qo + 4 * q + 3] += v.w;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q)
        stmatrix_x2_t(row + q * 8 * 144, pack_bf16x2(acc[qo + 4 * q], acc[qo + 4 * q + 1]),
                      pack_bf16x2(acc[qo + 4 * q + 2], acc[qo + 4 * q + 3]));
    } else {
#pragma unroll
      for (int q = 0; q < 8; ++q)
        stmatrix_x2_t(row + q * 8 * 144, pack_bf16x2(acc[own + 4 * q], acc[own + 4 * q + 1]),
                      pack_bf16x2(acc[own + 4 * q + 2], acc[own + 4 * q + 3]));
    }
  };
  using I0 = std::integral_constant<int, 0>;
  using I1 = std::integral_constant<int, 1>;
  using I32 = std::integral_constant<int, 32>;
  if (g == 0) {
    if (CL == 2 && sp == 1) finish(I0{}, I1{});
    else finish(I0{}, I0{});
    bar_sync_n<2, 128>();
  } else {
    if (CL == 2 && sp == 1) finish(I32{}, I1{});
    else finish(I32{}, I0{});
    bar_sync_n<3, 128>();
  }
  const int sh = 128 - M, c0 = 64 * g + (CL == 2 ? 32 * sp : 0);
#pragma unroll
  for (int r = 0; r < 4 / CL; ++r) {
    const int p = t + r * 128, cc = c0 + (p >> 3), tk = cc >= 64 ? cc - sh : cc;
    const uint4 v = lds128(tile + (p >> 3) * 144 + (p & 7) * 16);
    if (g == 0 || tk >= 64) *reinterpret_cast<uint4*>(out + (size_t)tk * N + ft * 64 + ((p & 7) << 3)) = v;
  }
  if constexpr (TRACE)
    if (t == 0) tr[7 + 5 * g] = gtime();
#else
  __trap();
#endif
}
#ifdef W12_DEV
constexpr int STG = 64 * 144;
template <int NWG> constexpr int stw() { return NWG * UB + XB; }
template <int NWG> constexpr int ntw() { return NWG == 4 ? 640 : NWG * 128 + 32; }
template <int CLS> constexpr int rbw() { return CLS > 1 ? (CLS - 1) * (4 / CLS) * 8192 : 0; }
template <int SW, int VAR, int NWG, int CLS>
__global__ void __launch_bounds__(ntw<NWG>(), 1) w12w_kernel(const __grid_constant__ CUtensorMap tmx,
                                                             const unsigned char* __restrict__ units,
                                                             const uint32_t* __restrict__ esc,
                                                             __nv_bfloat16* __restrict__ out, int M, int N, int nk, int S,
                                                             uint32_t tb) {
#if W12_DEVICE_OK
  constexpr bool NOEPI = VAR & 1, NOESC = VAR & 2, ESCQ = VAR & 16384, ONE = NWG == 4;
  static_assert(NWG == 2 || (NOEPI && NOESC), "w12w: NWG 4 is timing only");
  static_assert(CLS == 1 || (NWG == 2 && !NOEPI), "w12w: clusters carry the exchange");
  constexpr int ST2 = stw<NWG>(), NC = NWG * 128, Q = 4 / CLS, RB = rbw<CLS>();
  extern __shared__ __align__(1024) unsigned char sm_raw[];
  unsigned char* ring = sm_raw + ((1024 - (su32(sm_raw) & 1023)) & 1023);
  unsigned char* stg = ring + (size_t)SW * ST2;
  unsigned char* rbuf = stg + 2 * STG;
  uint64_t* full = reinterpret_cast<uint64_t*>(rbuf + 2 * RB);
  uint64_t* empty = full + SW;
  const int tid = threadIdx.x, c = blockIdx.x, fp = c / S, sp = c % S;
  const uint32_t r0 = su32(ring), f0 = su32(full), e0 = su32(empty), rxa = e0 + 8 * SW;
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) { init_a(su32(&full[s]), 1); init_a(su32(&empty[s]), NWG); }
    if constexpr (CLS > 1) { init_a(rxa, 1); init_a(rxa + 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (CLS > 1) { expect_a(rxa, RB); expect_a(rxa + 8, RB); }
  }
  __syncthreads();
  if constexpr (CLS > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if constexpr (NWG == 4)
    if (tid >= NC) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
  if (tid == NC) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
    const unsigned char* src0 = units + ((size_t)(NWG * fp) * S + sp) * nk * UB;
    const size_t tstep = (size_t)S * nk * UB;
    int s = 0, k0 = sp * nk * 64;
    uint32_t ph = 1;
    for (int i = 0; i < nk; ++i) {
      if (i >= SW) wait_a(e0 + 8 * s, ph);
      const uint32_t fb = f0 + 8 * s, st = r0 + s * ST2;
      expect_a(fb, ST2);
#pragma unroll
      for (int u = 0; u < NWG; ++u) bulk_a(st + u * UB, src0 + u * tstep, UB, fb);
      tma2d_a(st + NWG * UB, &tmx, k0, 0, fb);
      tma2d_a(st + NWG * UB + 8192, &tmx, k0, M - 64, fb);
      src0 += UB;
      k0 += 64;
      if (++s == SW) { s = 0; ph ^= 1; }
    }
    return;
  }
  if (tid > NC) return;
  if constexpr (NWG == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  const int g = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
  float acc[64];
#pragma unroll
  for (int j = 0; j < 64; ++j) acc[j] = 0.f;
  uint32_t A[ONE ? 1 : 2][16];
  const uint32_t wo = g * UB + warp * 1536 + lane * 16;
  uint32_t a0 = ~0u, a1 = ~0u, a2 = ~0u, a3 = ~0u, b0 = ~0u, b1 = ~0u, b2 = ~0u, b3 = ~0u;
  if constexpr (ESCQ && !NOESC) {
    const size_t c0 = (size_t)(NWG * fp + g) * S + sp;
    const uint4 qa = __ldg(reinterpret_cast<const uint4*>(esc) + ((c0 * 2 + 0) * 4 + warp) * 32 + lane);
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(esc) + ((c0 * 2 + 1) * 4 + warp) * 32 + lane);
    a0 = qa.x; a1 = qa.y; a2 = qa.z; a3 = qa.w; b0 = qb.x; b1 = qb.y; b2 = qb.z; b3 = qb.w;
  } else if constexpr (!NOESC) {
    const size_t c0 = (size_t)(NWG * fp + g) * S + sp;
    const uint32_t e_0 = __ldg(esc + ((c0 * 2 + 0) * 4 + warp) * ESC_CAP + lane);
    const uint32_t e_1 = __ldg(esc + ((c0 * 2 + 1) * 4 + warp) * ESC_CAP + lane);
#pragma unroll
    for (int i = ESC_CAP - 1; i >= 0; --i) {
      const uint32_t v0 = __shfl_sync(0xffffffffu, e_0, i), v1 = __shfl_sync(0xffffffffu, e_1, i);
      if (v0 != ~0u && ((v0 >> 13) & 31u) == (uint32_t)lane) { a3 = a2; a2 = a1; a1 = a0; a0 = v0; }
      if (v1 != ~0u && ((v1 >> 13) & 31u) == (uint32_t)lane) { b3 = b2; b2 = b1; b1 = b0; b0 = v1; }
    }
  }
  if constexpr (CLS > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  int s = 0, sprev = -1;
  uint32_t ph = 0;
  auto step = [&](uint32_t(&a)[16], int jj, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3) {
    wait_a(f0 + 8 * s, ph);
    const uint32_t st = r0 + s * ST2;
    const uint4 w0 = lds128(st + wo), w1 = lds128(st + wo + 512), w2 = lds128(st + wo + 1024);
    dec_esc<NOESC>(w0, w1, w2, tb, jj, q0, q1, q2, q3, a);
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) wgmma_rs(acc, a + 4 * q, make_desc(st + NWG * UB + q * 32));
    wg_commit();
    if constexpr (ONE) {
      wg_wait<0>();
      if (t == 0) arrive_a(e0 + 8 * s);
    } else {
      wg_wait<1>();
      if (sprev >= 0 && t == 0) arrive_a(e0 + 8 * sprev);
      sprev = s;
    }
    if (++s == SW) { s = 0; ph ^= 1; }
  };
#pragma unroll 1
  for (int i = 0; i < nk; i += 2) {
    step(A[0], i >> 1, a0, a1, a2, a3);
    step(A[ONE ? 0 : 1], i >> 1, b0, b1, b2, b3);
  }
  wg_wait<0>();
  if constexpr (NOEPI) {
    float q = 0.f;
#pragma unroll
    for (int j2 = 0; j2 < 64; ++j2) q += acc[j2];
    if (q == 1.2345e-30f) out[0] = __float2bfloat16_rn(q);
    return;
  } else {
    const uint32_t tile = su32(stg) + g * STG;
    const uint32_t row = tile + (lane & 7) * 144 + ((lane >> 3) & 1) * 16 + warp * 32;
    const int sh = 128 - M, f = (NWG * fp + g) * 64;
    if constexpr (CLS == 1) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int q = 0; q < 8; ++q)
          stmatrix_x2_t(row + q * 8 * 144, pack_bf16x2(acc[32 * h + 4 * q], acc[32 * h + 4 * q + 1]),
                        pack_bf16x2(acc[32 * h + 4 * q + 2], acc[32 * h + 4 * q + 3]));
        if (g == 0) bar_sync_n<2, 128>(); else bar_sync_n<3, 128>();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int p = t + r * 128, cc = 64 * h + (p >> 3), tk = cc >= 64 ? cc - sh : cc;
          const uint4 v = lds128(tile + (p >> 3) * 144 + (p & 7) * 16);
          if (h == 0 || tk >= 64) *reinterpret_cast<uint4*>(out + (size_t)tk * N + f + ((p & 7) << 3)) = v;
        }
        if (g == 0) bar_sync_n<2, 128>(); else bar_sync_n<3, 128>();
      }
    } else {
      auto exch = [&](auto spc) {
        constexpr int SPc = decltype(spc)::value;
        const uint32_t rcv = su32(rbuf) + g * RB;
  #pragma unroll
        for (int d = 1; d < CLS; ++d) {
          const int p = (SPc + d) % CLS, slot = (SPc - p - 1 + 2 * CLS) % CLS;
          const uint32_t bar = mapa_u32(rxa + 8 * g, p);
  #pragma unroll
          for (int qi = 0; qi < Q; ++qi) {
            const int base = 16 * (Q * p + qi);
            const uint32_t dst = mapa_u32(rcv + (slot * Q + qi) * 8192 + t * 16, p);
  #pragma unroll
            for (int e = 0; e < 4; ++e)
              st_async(dst + e * 2048, make_float4(acc[base + 4 * e], acc[base + 4 * e + 1], acc[base + 4 * e + 2],
                                                   acc[base + 4 * e + 3]), bar);
          }
        }
        wait_a(rxa + 8 * g, 0);
  #pragma unroll
        for (int sl = 0; sl < CLS - 1; ++sl)
  #pragma unroll
          for (int qi = 0; qi < Q; ++qi) {
            const int base = 16 * (Q * SPc + qi);
  #pragma unroll
            for (int e = 0; e < 4; ++e) {
              const uint4 u = lds128(rcv + (sl * Q + qi) * 8192 + e * 2048 + t * 16);
              acc[base + 4 * e] += __uint_as_float(u.x); acc[base + 4 * e + 1] += __uint_as_float(u.y);
              acc[base + 4 * e + 2] += __uint_as_float(u.z); acc[base + 4 * e + 3] += __uint_as_float(u.w);
            }
          }
  #pragma unroll
        for (int qi = 0; qi < Q; ++qi)
  #pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int b = 16 * (Q * SPc + qi) + 4 * q;
            stmatrix_x2_t(row + (4 * qi + q) * 8 * 144, pack_bf16x2(acc[b], acc[b + 1]), pack_bf16x2(acc[b + 2], acc[b + 3]));
          }
        if (g == 0) bar_sync_n<2, 128>(); else bar_sync_n<3, 128>();
  #pragma unroll
        for (int r = 0; r < 2 * Q; ++r) {
          const int p = t + r * 128, cc = 32 * Q * SPc + (p >> 3), tk = cc >= 64 ? cc - sh : cc;
          const uint4 v = lds128(tile + (p >> 3) * 144 + (p & 7) * 16);
          if (cc < 64 || tk >= 64) *reinterpret_cast<uint4*>(out + (size_t)tk * N + f + ((p & 7) << 3)) = v;
        }
      };
      using I0 = std::integral_constant<int, 0>;
      using I1 = std::integral_constant<int, 1>;
      using I2 = std::integral_constant<int, 2 % CLS>;
      using I3 = std::integral_constant<int, 3 % CLS>;
      if (sp == 0) exch(I0{}); else if (CLS == 2 || sp == 1) exch(I1{}); else if (sp == 2) exch(I2{}); else exch(I3{});
    }
  }
#else
  __trap();
#endif
}
#endif
constexpr int XB32 = 4096, ST32 = UB + XB32;
template <int SW, int VAR>
__global__ void __launch_bounds__(NCT + 32, 1) w12s_kernel(const __grid_constant__ CUtensorMap tmx,
                                                           const unsigned char* __restrict__ units,
                                                           const uint32_t* __restrict__ esc,
                                                           __nv_bfloat16* __restrict__ out, int M, int N, int nk,
                                                           uint32_t tb) {
#if W12_DEVICE_OK
  constexpr bool NOEPI = VAR & 1, NOESC = VAR & 2, TRACE = VAR & 512, HINT = VAR & 1024, CUR = VAR & 2048, RLX = VAR & 8192;
  static_assert(SW % 2 == 0 && SW >= 4, "two warpgroups splitting K; the epilogue stages through slots 0..3");
  extern __shared__ __align__(1024) unsigned char sm_raw[];
  unsigned long long* tr = TRACE ? reinterpret_cast<unsigned long long*>(out + (size_t)M * N) + blockIdx.x * 16 : nullptr;
  auto gtime = []() { unsigned long long v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); return v; };
  if constexpr (TRACE)
    if (threadIdx.x == 0) { tr[0] = gtime(); tr[1] = clock64(); }
  unsigned char* ring = sm_raw + ((1024 - (su32(sm_raw) & 1023)) & 1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(ring + (size_t)SW * ST32);
  uint64_t* empty = full + SW;
  const int tid = threadIdx.x, c = blockIdx.x;
  const uint32_t r0 = su32(ring), f0 = su32(full), e0 = su32(empty);
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) { init_a(su32(&full[s]), 1); init_a(su32(&empty[s]), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == NCT) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
    const unsigned char* src = units + (size_t)c * nk * UB;
    int s = 0, k0 = 0;
    uint32_t ph = 1;
    const uint64_t polw = HINT ? pol_first() : 0, polx = HINT ? pol_last() : 0;
    for (int i = 0; i < nk; ++i) {
      if (i >= SW) wait_a(e0 + 8 * s, ph);
      const uint32_t fb = f0 + 8 * s, st = r0 + s * ST32;
      expect_a(fb, ST32);
      if constexpr (HINT) {
        bulk_h(st, src, UB, fb, polw);
        tma2d_h(st + UB, &tmx, k0, 0, fb, polx);
      } else {
        bulk_a(st, src, UB, fb);
        tma2d_a(st + UB, &tmx, k0, 0, fb);
      }
      src += UB;
      k0 += 64;
      if (++s == SW) { s = 0; ph ^= 1; }
      if constexpr (TRACE)
        if (i == 0) tr[2] = gtime();
    }
    if constexpr (TRACE) tr[3] = gtime();
    return;
  }
  if (tid > NCT) return;
  const int g = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
  float acc[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) acc[j] = 0.f;
  uint32_t A[2][16];
  const uint32_t wo = warp * 1536 + lane * 16;
  uint32_t q0 = ~0u, q1 = ~0u, q2 = ~0u, q3 = ~0u;
  if constexpr (!NOESC) {
    const uint4 qe = __ldg(reinterpret_cast<const uint4*>(esc) + ((size_t)(c * 2 + g) * 4 + warp) * 32 + lane);
    q0 = qe.x; q1 = qe.y; q2 = qe.z; q3 = qe.w;
  }
  int s = g, sprev = -1, j = 0;
  uint32_t ph = 0;
  long long tclk = 0;
  if constexpr (TRACE)
    if (t == 0) { tr[4 + 5 * g] = gtime(); tclk = clock64(); }
  auto step = [&](uint32_t(&a)[16]) {
    wait_a(f0 + 8 * s, ph);
    if constexpr (TRACE)
      if (j == 0 && t == 0) tr[5 + 5 * g] = gtime();
    const uint32_t st = r0 + s * ST32;
    const uint4 w0 = lds128(st + wo), w1 = lds128(st + wo + 512), w2 = lds128(st + wo + 1024);
    if constexpr (CUR) {
      dec_esc<NOESC>(w0, w1, w2, tb, j, q0, q1, q2, q3, a);
    } else {
    dec9(w0.x, w0.y, w2.x, tb, a + 0);
    dec9(w0.z, w0.w, w2.y, tb, a + 4);
    dec9(w1.x, w1.y, w2.z, tb, a + 8);
    dec9(w1.z, w1.w, w2.w, tb, a + 12);
    if constexpr (!NOESC) {
      bool h = (q0 >> 18) == (uint32_t)j;
      while (__any_sync(0xffffffffu, h)) {
        patch(a, q0, h);
        if (h) { q0 = q1; q1 = q2; q2 = q3; q3 = ~0u; }
        h = (q0 >> 18) == (uint32_t)j;
      }
    }
    }
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) wgmma_rs32(acc, a + 4 * q, make_desc(st + UB + q * 32));
    wg_commit();
    wg_wait<1>();
    if (sprev >= 0 && t == 0) {
      if constexpr (RLX) rel_a(e0 + 8 * sprev); else arrive_a(e0 + 8 * sprev);
    }
    sprev = s;
    ++j;
    s += 2;
    if (s >= SW) { s -= SW; ph ^= 1; }
  };
#pragma unroll 1
  for (int i = 0; i < nk / 2; i += 2) {
    step(A[0]);
    step(A[1]);
  }
  wg_wait<0>();
  if constexpr (TRACE)
    if (t == 0) { tr[6 + 5 * g] = gtime(); tr[8 + 5 * g] = clock64() - tclk; }
  if constexpr (NOEPI) {
    float q = 0.f;
#pragma unroll
    for (int j2 = 0; j2 < 16; ++j2) q += acc[j2];
    if (q == 1.2345e-30f) out[0] = __float2bfloat16_rn(q);
    if constexpr (TRACE)
      if (t == 0) tr[7 + 5 * g] = gtime();
    return;
  }
  const uint32_t tile = r0 + (2 + g) * ST32;
  const uint32_t row = tile + (lane & 7) * 144 + ((lane >> 3) & 1) * 16 + warp * 32;
  auto finish = [&](auto own_c) {
    constexpr int own = decltype(own_c)::value, send = 8 - own;
    float4* xs = reinterpret_cast<float4*>(ring + (size_t)g * ST32) + t;
    const float4* xr = reinterpret_cast<const float4*>(ring + (size_t)(1 - g) * ST32) + t;
#pragma unroll
    for (int q = 0; q < 2; ++q)
      xs[q * 128] = make_float4(acc[send + 4 * q], acc[send + 4 * q + 1], acc[send + 4 * q + 2], acc[send + 4 * q + 3]);
    bar_sync_n<1, NCT>();
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const float4 v = xr[q * 128];
      acc[own + 4 * q] += v.x; acc[own + 4 * q + 1] += v.y; acc[own + 4 * q + 2] += v.z; acc[own + 4 * q + 3] += v.w;
    }
#pragma unroll
    for (int q = 0; q < 2; ++q)
      stmatrix_x2_t(row + q * 8 * 144, pack_bf16x2(acc[own + 4 * q], acc[own + 4 * q + 1]),
                    pack_bf16x2(acc[own + 4 * q + 2], acc[own + 4 * q + 3]));
  };
  if (g == 0) {
    finish(std::integral_constant<int, 0>{});
    bar_sync_n<2, 128>();
  } else {
    finish(std::integral_constant<int, 8>{});
    bar_sync_n<3, 128>();
  }
  const int tk = 16 * g + (t >> 3);
  const uint4 v = lds128(tile + (t >> 3) * 144 + (t & 7) * 16);
  if (tk < M) *reinterpret_cast<uint4*>(out + (size_t)tk * N + c * 64 + ((t & 7) << 3)) = v;
  if constexpr (TRACE)
    if (t == 0) tr[7 + 5 * g] = gtime();
#else
  __trap();
#endif
}
#ifndef W12Q_LB
#define W12Q_LB 64
#endif
template <int SW, int VAR, int SS, int NT, int G = 2>
__global__ void __launch_bounds__(128 * G + W12Q_LB, 1) w12q_kernel(const __grid_constant__ CUtensorMap tmx,
                                                           const __grid_constant__ CUtensorMap tmo,
                                                           const unsigned char* __restrict__ units,
                                                           const uint32_t* __restrict__ esc,
                                                           __nv_bfloat16* __restrict__ out,
                                                           unsigned long long* __restrict__ cnt, int M, int N, int nk,
                                                           uint32_t tb) {
#if W12_DEVICE_OK
  constexpr bool NOEPI = VAR & 1, NOESC = VAR & 2, TRACE = VAR & 512, F16 = VAR & 4;
  constexpr int NCT = 128 * G, STR = G * UB + NT * 128, SLAB = NT * 128;
  extern __shared__ __align__(1024) unsigned char sm_raw[];
  const int tid = threadIdx.x, c = blockIdx.x, ft = c / SS, sp = c % SS;
  unsigned long long* tr = TRACE ? reinterpret_cast<unsigned long long*>(out + (size_t)M * N) + c * 16 : nullptr;
  auto gtime = []() { unsigned long long v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); return v; };
  if constexpr (TRACE)
    if (tid == 0) { tr[0] = gtime(); tr[1] = clock64(); }
  unsigned char* ring = sm_raw + ((1024 - (su32(sm_raw) & 1023)) & 1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(ring + (size_t)SW * STR);
  uint64_t* empty = full + SW;
  unsigned* flag = reinterpret_cast<unsigned*>(empty + SW);
  const int kb0 = sp * nk / SS, nkc = (sp + 1) * nk / SS - kb0;
  const uint32_t r0 = su32(ring), f0 = su32(full), e0 = su32(empty), fa = su32(flag);
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) { init_a(su32(&full[s]), 1); init_a(su32(&empty[s]), G); }
    *flag = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid >= NCT + 32) {
    const int z = tid - (NCT + 32), z0 = sp * M / SS, nz = (sp + 1) * M / SS - z0;
    __nv_bfloat16* zb = (F16 ? reinterpret_cast<__nv_bfloat16*>(cnt + 2 * (N / 128)) : out) + (size_t)z0 * N + ft * (64 * G);
    for (int p = z; p < nz * (8 * G); p += 32)
      *reinterpret_cast<uint4*>(zb + (size_t)(p / (8 * G)) * N + ((p % (8 * G)) << 3)) = make_uint4(0, 0, 0, 0);
    __threadfence();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncwarp();
    if (z == 0) {
      unsigned long long old, v;
      asm volatile("atom.release.gpu.global.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(cnt + ft) : "memory");
      const unsigned long long want = (old / SS + 1) * SS;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(cnt + ft) : "memory");
      } while (v < want);
      asm volatile("st.release.cta.shared.u32 [%0], 1;" ::"r"(fa) : "memory");
      if constexpr (TRACE) tr[14] = gtime();
    }
    return;
  }
  if (tid == NCT) {
    uint64_t polw, polx;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(polw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(polx));
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
    const unsigned char* src = units + ((size_t)ft * nk + kb0) * G * UB;
    const uint32_t bytes = G * UB + M * 128;
    int s = 0, k0 = kb0 * 64;
    uint32_t ph = 1;
    for (int i = 0; i < nkc; ++i) {
      if (i >= SW) wait_a(e0 + 8 * s, ph);
      const uint32_t fb = f0 + 8 * s, st = r0 + s * STR;
      expect_a(fb, bytes);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(st), "l"(src), "r"(G * UB), "r"(fb), "l"(polw) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                   ::"r"(st + G * UB), "l"(&tmx), "r"(k0), "r"(0), "r"(fb), "l"(polx) : "memory");
      src += G * UB;
      k0 += 64;
      if (++s == SW) { s = 0; ph ^= 1; }
      if constexpr (TRACE)
        if (i == 0) tr[2] = gtime();
    }
    if constexpr (TRACE) tr[3] = gtime();
    return;
  }
  if (tid > NCT) return;
  const int g = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
  auto bar_g = [&]() {
    if (g == 0) bar_sync_n<1, 128>();
    else if constexpr (G == 2) bar_sync_n<2, 128>();
    else if (g == 1) bar_sync_n<2, 128>();
    else if (g == 2) bar_sync_n<4, 128>();
    else bar_sync_n<5, 128>();
  };
  float acc[NT / 2];
#pragma unroll
  for (int j = 0; j < NT / 2; ++j) acc[j] = 0.f;
  uint32_t A[2][16];
  const uint32_t wo = g * UB + warp * 1536 + lane * 16;
  uint32_t q0 = ~0u, q1 = ~0u, q2 = ~0u, q3 = ~0u;
  if constexpr (!NOESC) {
    const uint4 eq = *reinterpret_cast<const uint4*>(esc + ((((size_t)(G * ft + g) * SS + sp) * 4 + warp) * 32 + lane) * 4);
    q0 = eq.x; q1 = eq.y; q2 = eq.z; q3 = eq.w;
  }
  int s = 0, sprev = -1, j = 0;
  uint32_t ph = 0;
  long long tclk = 0;
  if constexpr (TRACE)
    if (t == 0) { tr[4 + 5 * g] = gtime(); tclk = clock64(); }
  auto step = [&](uint32_t(&a)[16]) {
    wait_a(f0 + 8 * s, ph);
    if constexpr (TRACE)
      if (j == 0 && t == 0) tr[5 + 5 * g] = gtime();
    const uint32_t st = r0 + s * STR;
    const uint4 w0 = lds128(st + wo), w1 = lds128(st + wo + 512), w2 = lds128(st + wo + 1024);
    dec_esc<NOESC>(w0, w1, w2, tb, j, q0, q1, q2, q3, a);
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if constexpr (NT == 128) wgmma_rs(acc, a + 4 * q, make_desc(st + G * UB + q * 32));
      else wgmma_rs32(acc, a + 4 * q, make_desc(st + G * UB + q * 32));
    }
    wg_commit();
    wg_wait<1>();
    if (sprev >= 0 && t == 0)
      asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(e0 + 8 * sprev) : "memory");
    sprev = s;
    ++j;
    if (++s == SW) { s = 0; ph ^= 1; }
  };
#pragma unroll 1
  for (int i = 0; i + 1 < nkc; i += 2) {
    step(A[0]);
    step(A[1]);
  }
  if (nkc & 1) step(A[0]);
  wg_wait<0>();
  if constexpr (TRACE)
    if (t == 0) { tr[6 + 5 * g] = gtime(); tr[8 + 5 * g] = clock64() - tclk; }
  if constexpr (NOEPI) {
    float q = 0.f;
#pragma unroll
    for (int j2 = 0; j2 < NT / 2; ++j2) q += acc[j2];
    if (q == 1.2345e-30f) out[0] = __float2bfloat16_rn(q);
    if constexpr (TRACE)
      if (t == 0) tr[7 + 5 * g] = gtime();
    return;
  }
  bar_sync_n<3, NCT>();
  const uint32_t ch = warp * 2 + ((lane >> 3) & 1), slab = r0 + g * SLAB, row = slab + (lane & 7) * 128 + ((ch ^ (lane & 7)) << 4);
#pragma unroll
  for (int cg = 0; cg < NT / 8; ++cg)
    if constexpr (F16)
      stmatrix_x2_t(row + cg * 8 * 128, pack_f16x2(acc[4 * cg], acc[4 * cg + 1]), pack_f16x2(acc[4 * cg + 2], acc[4 * cg + 3]));
    else
      stmatrix_x2_t(row + cg * 8 * 128, pack_bf16x2(acc[4 * cg], acc[4 * cg + 1]), pack_bf16x2(acc[4 * cg + 2], acc[4 * cg + 3]));
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_g();
  if (t == 0) {
    unsigned f;
    do {
      asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(f) : "r"(fa) : "memory");
    } while (!f);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                 ::"l"(&tmo), "r"(ft * (64 * G) + g * 64), "r"(0), "r"(slab) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    if constexpr (F16) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    else asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if constexpr (TRACE) tr[15] = gtime();
  }
  bar_g();
  if constexpr (F16) {
    bar_sync_n<3, NCT>();
    if (tid == 0) {
      unsigned long long old, v;
      unsigned long long* c2 = cnt + N / 128 + ft;
      asm volatile("atom.release.gpu.global.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(c2) : "memory");
      const unsigned long long want = (old / SS + 1) * SS;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(c2) : "memory");
      } while (v < want);
    }
    bar_sync_n<3, NCT>();
    const int z0 = sp * M / SS, nz = (sp + 1) * M / SS - z0;
    const unsigned short* sc = reinterpret_cast<const unsigned short*>(cnt + 2 * (N / 128)) + (size_t)z0 * N + ft * 128;
    __nv_bfloat16* od = out + (size_t)z0 * N + ft * 128;
    for (int p = tid; p < nz * 16; p += NCT) {
      const size_t o = (size_t)(p >> 4) * N + ((p & 15) << 3);
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(sc + o));
      uint4 u;
      u.x = conv_f16x2(v.x); u.y = conv_f16x2(v.y); u.z = conv_f16x2(v.z); u.w = conv_f16x2(v.w);
      *reinterpret_cast<uint4*>(od + o) = u;
    }
  }
  if constexpr (TRACE)
    if (t == 0) tr[7 + 5 * g] = gtime();
#else
  __trap();
#endif
}
}
#ifndef W12_NO_HOST
static PFN_cuTensorMapEncodeTiled_v12000 w12_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
void w12_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, int64_t tb, int64_t S,
             int64_t var) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  const int ctas = N / 64 * (int)S, nk = K / 64 / (int)S;
  TORCH_CHECK(M >= 65 && M <= 128 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
              reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "w12: x [65..128][K] BF16, 16 B aligned");
  constexpr int SW = 10;
  TORCH_CHECK((var & 32768 ? S >= 1 && S <= 8 && nk >= 8 : (S == 1 || S == 2) && nk >= SW &&
               (S == 1 || ((nk - SW) % SW >= 4 && (nk - SW) % SW < SW - 1))) &&
              N % 64 == 0 && nk % 4 == 0 && K == nk * 64 * (int)S &&
              units.numel() == (int64_t)ctas * nk * w12::UB && esc.numel() == (int64_t)ctas * 8 * ((var & 16384) ? 128 : w12::ESC_CAP),
              "w12: geometry");
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, 64};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = w12_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "w12: cuTensorMapEncodeTiled failed: ", (int)r);
  const int smem = SW * w12::ST + 2 * SW * 8 + 32 + 1024;
#ifdef W12_DEV
  if (var & 32768) {
    const int sw = (var >> 16) & 15 ? (int)((var >> 16) & 15) : 6, dv = (int)(var & 0x5FFF), nwg = var & 0x2000 ? 4 : 2;
    const int cls = (dv & 1) ? 1 : (int)S;
    const int sm2 = sw * (nwg * w12::UB + w12::XB) + 2 * w12::STG + (cls > 1 ? 2 * (cls - 1) * (4 / cls) * 8192 : 0) +
                    2 * sw * 8 + 16 + 1024;
    auto go2 = [&](auto kern) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, sm2));
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(N / (64 * nwg) * (int)S);
      cfg.blockDim = dim3(nwg == 4 ? 640 : nwg * 128 + 32);
      cfg.dynamicSmemBytes = sm2;
      cfg.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeClusterDimension;
      attr[0].val.clusterDim.x = (unsigned)cls;
      attr[0].val.clusterDim.y = 1;
      attr[0].val.clusterDim.z = 1;
      cfg.attrs = attr;
      cfg.numAttrs = cls > 1 ? 1 : 0;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, m, static_cast<const unsigned char*>(units.data_ptr()),
                                        static_cast<const uint32_t*>(esc.data_ptr()),
                                        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, nk, (int)S, (uint32_t)tb));
    };
    TORCH_CHECK(N % (64 * nwg) == 0 && (cls == S || dv & 1) && (cls == 1 || cls == 2 || cls == 4),
                "w12w: N % 64 NWG; with the epilogue, clusters of S (1, 2 or 4)");
#define W12W_CASE(SWV, DV, NW, CL) if (sw == SWV && dv == DV && nwg == NW && cls == CL) go2(w12::w12w_kernel<SWV, DV, NW, CL>); else
    W12W_CASE(7, 3, 2, 1) W12W_CASE(7, 0, 2, 1) W12W_CASE(6, 0, 2, 2) W12W_CASE(6, 2, 2, 2) W12W_CASE(5, 0, 2, 4)
    W12W_CASE(5, 2, 2, 4) W12W_CASE(5, 3, 2, 1) W12W_CASE(4, 3, 4, 1) W12W_CASE(6, 16384, 2, 2)
    TORCH_CHECK(false, "w12w: no instance for sw ", sw, " var ", dv, " nwg ", nwg, " cls ", cls);
#undef W12W_CASE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
#endif
  auto go = [&](auto kern, bool cluster) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    const unsigned char* u = static_cast<const unsigned char*>(units.data_ptr());
    const uint32_t* e = static_cast<const uint32_t*>(esc.data_ptr());
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (!cluster) {
      kern<<<ctas, w12::NCT + 32, smem, at::cuda::getCurrentCUDAStream()>>>(m, u, e, o, M, N, nk, (int)S, (uint32_t)tb);
      return;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(w12::NCT + 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = (unsigned)S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, m, u, e, o, M, N, nk, (int)S, (uint32_t)tb));
  };
  if (S == 2) {
    if (var == 0) go(w12::w12_kernel<SW, 0, 2>, true);
    else if (var == 2048) go(w12::w12_kernel<SW, 2048, 2>, true);
#ifdef W12_DEV
    else if (var == 1) go(w12::w12_kernel<SW, 1, 2>, true);
    else if (var == 65) go(w12::w12_kernel<SW, 1, 1>, false);
    else if (var == 4) go(w12::w12_kernel<SW, 4, 2>, true);
    else if (var == 128) go(w12::w12_kernel<SW, 128, 2>, true);
    else if (var == 512) go(w12::w12_kernel<SW, 512, 2>, true);
    else if (var == 513) go(w12::w12_kernel<SW, 513, 2>, true);
#endif
    else TORCH_CHECK(false, "w12: no S 2 instance for var ", var);
  } else if (var == 0) go(w12::w12_kernel<SW, 0>, false);
  else if (var == 2048) go(w12::w12_kernel<SW, 2048>, false);
#ifdef W12_DEV
  else if (var == 1) go(w12::w12_kernel<SW, 1>, false);
  else if (var == 2) go(w12::w12_kernel<SW, 2>, false);
  else if (var == 8) go(w12::w12_kernel<SW, 8>, false);
  else if (var == 4) go(w12::w12_kernel<SW, 4>, false);
  else if (var == 16) go(w12::w12_kernel<SW, 16>, false);
  else if (var == 128) go(w12::w12_kernel<SW, 128>, false);
  else if (var == 132) go(w12::w12_kernel<SW, 132>, false);
  else if (var == 144) go(w12::w12_kernel<SW, 144>, false);
  else if (var == 512) go(w12::w12_kernel<SW, 512>, false);
  else if (var == 513) go(w12::w12_kernel<SW, 513>, false);
  else if (var == 656) go(w12::w12_kernel<SW, 656>, false);
  else if (var == 1024) go(w12::w12_kernel<SW, 1024>, false);
  else if (var == 11264) go(w12::w12_kernel<SW, 11264>, false);
  else if (var == 27648) go(w12::w12_kernel<SW, 27648>, false);
#endif
  else TORCH_CHECK(false, "w12: no instance for var ", var);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void w12s_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, int64_t tb, int64_t var) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  const int ctas = N / 64, nk = K / 64, sw = (int)(var >> 16) ? (int)(var >> 16) : 12, dv = (int)(var & 0xFFFF);
  TORCH_CHECK(M >= 1 && M <= 32 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
              reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "w12s: x [1..32][K] BF16, 16 B aligned");
  TORCH_CHECK(N % 64 == 0 && nk % 4 == 0 && K == nk * 64 && nk >= sw &&
              units.numel() == (int64_t)ctas * nk * w12::UB && esc.numel() == (int64_t)ctas * 8 * 32 * 4,
              "w12s: geometry");
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, 32};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = w12_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "w12s: cuTensorMapEncodeTiled failed: ", (int)r);
  const unsigned char* u = static_cast<const unsigned char*>(units.data_ptr());
  const uint32_t* e = static_cast<const uint32_t*>(esc.data_ptr());
  __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto go = [&](auto kern, int swv) {
    const int smem = swv * w12::ST32 + 2 * swv * 8 + 1024;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<ctas, w12::NCT + 32, smem, at::cuda::getCurrentCUDAStream()>>>(m, u, e, o, M, N, nk, (uint32_t)tb);
  };
#define W12S_CASE(SWV, DV) \
  if (sw == SWV && dv == DV) go(w12::w12s_kernel<SWV, DV>, SWV); else
#ifdef W12_DEV
#define W12S_DEV(SWV) W12S_CASE(SWV, 1024) W12S_CASE(SWV, 11264) W12S_CASE(SWV, 1) W12S_CASE(SWV, 2) W12S_CASE(SWV, 3) W12S_CASE(SWV, 512) W12S_CASE(SWV, 514)
#else
#define W12S_DEV(SWV)
#endif
  W12S_CASE(12, 0) W12S_CASE(12, 2048) W12S_DEV(12) W12S_DEV(16)
  TORCH_CHECK(false, "w12s: no instance for sw ", sw, " var ", dv);
#undef W12S_DEV
#undef W12S_CASE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
#ifndef W12_NO_HOST
void w12q_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, torch::Tensor cnt, int64_t tb,
              int64_t S, int64_t sw, int64_t var) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1), nk = K / 64;
  const int nt = ((var >> 16) & 255) ? (int)((var >> 16) & 255) : 128, dv = (int)(var & 0xFFFF);
  const int G = (var >> 24) ? (int)(var >> 24) : 2, STR = G * w12::UB + nt * 128;
  TORCH_CHECK(M >= 1 && M <= nt && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 &&
                  out.is_contiguous() && N % (64 * G) == 0 && K % 64 == 0 && nk / S >= sw &&
                  units.numel() == (int64_t)N / (64 * G) * nk * G * w12::UB && esc.numel() == (int64_t)N / 64 * S * 4 * 128 &&
                  cnt.numel() >= N / (64 * G),
              "w12q: geometry");
  CUtensorMap m, mo;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)M};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = w12_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "w12q: cuTensorMapEncodeTiled failed: ", (int)r);
  const cuuint64_t dimso[2] = {(cuuint64_t)N, (cuuint64_t)M};
  const cuuint64_t stro[1] = {(cuuint64_t)N * 2};
  void* odst = (dv & 4) ? static_cast<void*>(reinterpret_cast<unsigned long long*>(cnt.data_ptr()) + 2 * (N / 128)) : out.data_ptr();
  r = w12_encode()(&mo, (dv & 4) ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, odst, dimso, stro, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "w12q: out's cuTensorMapEncodeTiled failed: ", (int)r);
  auto go = [&](auto kern) {
    const int smem = sw * STR + 2 * sw * 8 + 16 + 1024;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / (64 * G) * (int)S, 128 * G + 64, smem, at::cuda::getCurrentCUDAStream()>>>(
        m, mo, static_cast<const unsigned char*>(units.data_ptr()), static_cast<const uint32_t*>(esc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<unsigned long long*>(cnt.data_ptr()), M, N, nk,
        (uint32_t)tb);
  };
#define W12Q_CASE(SV, SWV, DV, NTV) \
  if (S == SV && sw == SWV && dv == DV && nt == NTV && G == 2) go(w12::w12q_kernel<SWV, DV, SV, NTV>); else
#define W12Q_CASE_G(SV, SWV, GV) \
  if (S == SV && sw == SWV && dv == 0 && nt == 128 && G == GV) go(w12::w12q_kernel<SWV, 0, SV, 128, GV>); else
#ifdef W12Q_GDEV
#define W12Q_GROWS W12Q_CASE_G(14, 5, 4) W12Q_CASE_G(14, 4, 4) W12Q_CASE_G(11, 6, 3) W12Q_CASE_G(11, 5, 3) W12Q_CASE_G(8, 5, 4) W12Q_CASE_G(8, 4, 4) \
  W12Q_CASE(7, 4, 0, 128) W12Q_CASE(7, 3, 0, 128) W12Q_CASE(4, 5, 0, 128) W12Q_CASE(4, 4, 0, 128) W12Q_CASE(7, 4, 0, 32)
#else
#define W12Q_GROWS
#endif
#ifdef W12_DEV
#define W12Q_DEV W12Q_CASE(7, 5, 512, 128) W12Q_CASE(7, 8, 0, 32) W12Q_CASE(7, 12, 0, 32) \
  W12Q_CASE(4, 8, 0, 32) W12Q_CASE(4, 12, 0, 32) W12Q_CASE(2, 8, 0, 32) W12Q_CASE(2, 12, 0, 32) W12Q_CASE(7, 8, 512, 32) W12Q_CASE(7, 5, 4, 128) W12Q_CASE(4, 6, 4, 128)
#else
#define W12Q_DEV
#endif
  W12Q_CASE(7, 5, 0, 128) W12Q_CASE(4, 6, 0, 128) W12Q_CASE(7, 6, 0, 32) W12Q_CASE(7, 5, 0, 32) W12Q_DEV W12Q_GROWS
  TORCH_CHECK(false, "w12q: no instance for S ", S, " sw ", sw, " var ", var);
#undef W12Q_DEV
#undef W12Q_GROWS
#undef W12Q_CASE_G
#undef W12Q_CASE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
"""
_ext = None
def _arch_flag():
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) == (9, 0):
        return "-gencode=arch=compute_90a,code=sm_90a"
    return f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
def _get_ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        _ext = load_inline(
            "okc_bf16_proj_v87b",
            cpp_sources=(
                "void proj_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor part, "
                "int64_t M, int64_t N, int64_t K, int64_t is_router, "
                "int64_t bm, int64_t ntile, int64_t nr, int64_t ksplit, int64_t gks, int64_t stages, "
                "torch::Tensor ktab, torch::Tensor esc, int64_t flags);\n"
                "int64_t cublaslt_num_algos(int64_t M, int64_t N, int64_t K, int64_t is_tn);\n"
                "int64_t cublaslt_add_cfg(int64_t M, int64_t N, int64_t K, int64_t is_tn, int64_t base, int64_t algo_id, "
                "int64_t tile, int64_t stages, int64_t cluster, int64_t splitk, int64_t red, int64_t swz, "
                "int64_t custom, int64_t inner);\n"
                "void cublaslt_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor workspace, "
                "int64_t M, int64_t N, int64_t K, int64_t is_tn, int64_t algo_idx);\n"
                "void router_gemv_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t M, int64_t K);\n"
                "int64_t dev_counter(int64_t reset);\n"
                "void gv_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t mode, int64_t tgt, "
                "int64_t stages, int64_t cl, torch::Tensor ktab, torch::Tensor esc);\n"
                "void wga_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, "
                "int64_t bn, int64_t ms, int64_t ks, int64_t sw, int64_t sx, int64_t split, int64_t red);\n"
                "void rt_fwd(torch::Tensor x, torch::Tensor Wp, torch::Tensor out, torch::Tensor ws, torch::Tensor flags, "
                "int64_t t, int64_t tw, int64_t nc, int64_t s, int64_t red);\n"
                "void sl_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t t, int64_t nb);\n"
                "void sl_router1_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t nb);\n"
                "void sl_router_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, "
                "torch::Tensor cnt, int64_t s, int64_t nb);\n"
                "void gw_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, "
                "int64_t ks, int64_t sw, int64_t split, int64_t skew, int64_t pollb);\n"
                "void gwd_fwd(torch::Tensor x, torch::Tensor rec, torch::Tensor ktab, torch::Tensor esc, torch::Tensor out, "
                "torch::Tensor ws, torch::Tensor cnt, int64_t ks, int64_t sr, int64_t sd, int64_t split, int64_t skew, "
                "int64_t pollb, int64_t dw);\n"
                "void dr_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, "
                "int64_t t01, int64_t u01);\n"
                "void dx_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, "
                "int64_t t01, int64_t u01);\n"
                "torch::Tensor dr_occ(int64_t id);\n"
                "void ts_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, "
                "int64_t ecap, int64_t t01);\n"
                "void ts2_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, "
                "int64_t ecap, int64_t tb);\n"
                "int64_t ts2_smem(int64_t id, int64_t ecap);\n"
                "void fv_fwd(torch::Tensor x, torch::Tensor L, torch::Tensor C, torch::Tensor esc, torch::Tensor out, "
                "int64_t id, int64_t ecap, int64_t b4);\n"
                "void fvf_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t id);\n"
                "void w12_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, int64_t tb, "
                "int64_t S, int64_t var);\n"
                "void w12s_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, int64_t tb, "
                "int64_t var);\n"
                "void w12q_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, torch::Tensor cnt, "
                "int64_t tb, int64_t S, int64_t sw, int64_t var);"
            ),
            cuda_sources=CUDA_SRC,
            functions=["proj_fwd", "cublaslt_num_algos", "cublaslt_add_cfg", "cublaslt_fwd", "router_gemv_fwd",
                       "dev_counter", "gv_fwd", "wga_fwd", "rt_fwd", "sl_fwd", "sl_router1_fwd", "sl_router_fwd", "gw_fwd",
                       "gwd_fwd", "dr_fwd", "dx_fwd", "dr_occ", "ts_fwd", "ts2_fwd", "ts2_smem", "fv_fwd", "fvf_fwd",
                       "w12_fwd", "w12s_fwd", "w12q_fwd"],
            extra_cuda_cflags=["-O3", "-lineinfo", _arch_flag()],
            verbose=False,
        )
    return _ext
def _pack_w(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    return (
        w.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
        .permute(0, 3, 5, 2, 4, 6, 1, 7)
        .contiguous()
        .view(n // 16, k // 64, 4, 32, 8)
    )
def _gv_pack(rec: torch.Tensor, tgt: int) -> torch.Tensor:
    nt, kc = rec.shape[:2]
    tgk = 8 // tgt
    r = rec.reshape(nt, kc, -1)
    return r.view(nt // tgt, tgt, kc // tgk, tgk, r.shape[-1]).permute(2, 0, 1, 3, 4).contiguous()
W12_REC = 1536
W12_ESC_CAP = 63
def _compress_w12(w: torch.Tensor):
    p = _pack_w(w)
    nt, kc = p.shape[:2]
    u = p.view(torch.int16).to(torch.int32) & 0xFFFF
    hi, lo = u >> 8, u & 0xFF
    e7, sign = hi & 0x7F, hi >> 7
    tile = torch.arange(nt, device=w.device, dtype=torch.int64).view(nt, 1, 1, 1, 1)
    cnt = torch.bincount((tile * 128 + e7).flatten(), minlength=nt * 128).view(nt, 128)
    cs = F.pad(cnt.cumsum(1), (1, 0))
    e0 = (cs[:, 8:] - cs[:, :-8]).argmax(1).to(torch.int32)
    idx = e7 - e0.view(nt, 1, 1, 1, 1)
    ok = (idx >= 0) & (idx <= 7)
    esc = ~ok
    n_esc = esc.view(nt, -1).sum(-1)
    if int(n_esc.max()) > W12_ESC_CAP:
        return None
    code = torch.where(ok, (sign << 3) | idx, 0)
    lowb = torch.where(ok, lo, 0)
    lowp = lowb.view(nt, kc, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nt, kc, 1024)
    codep = (code[..., :4] | (code[..., 4:] << 4)).permute(0, 1, 3, 2, 4).reshape(nt, kc, 512)
    rec = torch.cat([lowp, codep], dim=2).to(torch.uint8).contiguous()
    tab = torch.zeros(nt, W12_ESC_CAP + 1, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = n_esc.to(torch.int32)
    ei = esc.nonzero()
    if len(ei):
        t_, c_, kt, ln, el = ei.unbind(1)
        rank = torch.arange(len(ei), device=w.device) - torch.searchsorted(t_, t_)
        row = 8 * ((el >> 1) & 1) + (ln >> 2)
        k = 64 * c_ + 16 * (ln & 3) + 4 * kt + 2 * (el >> 2) + (el & 1)
        tab[t_, 1 + rank, 0] = (k | (row << 16)).to(torch.int32)
        tab[t_, 1 + rank, 1] = u[t_, c_, kt, ln, el]
    return rec, (e0 * 0x01010101).contiguous(), tab
def _decode_w12_ref(rec: torch.Tensor, ktab: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
    nt, kc = rec.shape[:2]
    r = rec.to(torch.int32)
    low = r[:, :, :1024].view(nt, kc, 2, 32, 2, 8).permute(0, 1, 2, 4, 3, 5).reshape(nt, kc, 4, 32, 8)
    cb = r[:, :, 1024:].view(nt, kc, 32, 4, 4).permute(0, 1, 3, 2, 4)
    code = torch.cat([cb & 15, cb >> 4], dim=-1)
    e0 = (ktab & 0xFF).view(nt, 1, 1, 1, 1)
    u = ((code >> 3) << 15) | (((code & 7) + e0) << 8) | low
    w = (u.view(nt, kc, 4, 8, 4, 2, 2, 2).permute(0, 6, 3, 1, 4, 2, 5, 7).reshape(nt * 16, kc * 64))
    n_esc = tab[:, 0, 0]
    tt = torch.arange(nt, device=rec.device).repeat_interleave(n_esc.long())
    jj = torch.cat([torch.arange(int(n), device=rec.device) for n in n_esc.tolist()]) + 1 if len(tt) else tt
    if len(tt):
        ent = tab[tt, jj]
        w[tt * 16 + (ent[:, 0] >> 16), ent[:, 0] & 0xFFFF] = ent[:, 1]
    return w.to(torch.int16).view(torch.bfloat16)
def _w12_pair(w: torch.Tensor):
    n2, k = w.shape
    p = n2 // 2
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(p, 2, k // 64, 4, 16)
    hi, lo = u >> 8, u & 0xFF
    e7, sign = hi & 0x7F, hi >> 7
    pid = torch.arange(p, device=w.device, dtype=torch.int64).view(p, 1, 1, 1, 1)
    cnt = torch.bincount((pid * 128 + e7).flatten(), minlength=p * 128).view(p, 128)
    cs = F.pad(cnt.cumsum(1), (1, 0))
    e0 = (cs[:, 8:] - cs[:, :-8]).argmax(1).to(torch.int32)
    idx = e7 - e0.view(p, 1, 1, 1, 1)
    ok = (idx >= 0) & (idx <= 7)
    esc = ~ok
    n_esc = esc.view(p, -1).sum(-1)
    if int(n_esc.max()) > W12_ESC_CAP:
        return None
    code = torch.where(ok, (sign << 3) | idx, 0).view(p, 2, k // 64, 4, 2, 2, 4)
    low = torch.where(ok, lo, 0).permute(0, 2, 1, 3, 4).reshape(p, k // 64, 128)
    cw = (code[..., 0, :] | (code[..., 1, :] << 4)).permute(0, 2, 1, 3, 4, 5).reshape(p, k // 64, 64)
    rec = torch.cat([low, cw], dim=2).to(torch.uint8).reshape(p, k // 512, 1536).contiguous()
    tab = torch.zeros(p, W12_ESC_CAP + 1, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = n_esc.to(torch.int32)
    ei = esc.nonzero()
    if len(ei):
        p_, g_, c_, t_, e_ = ei.unbind(1)
        rank = torch.arange(len(ei), device=w.device) - torch.searchsorted(p_, p_)
        tab[p_, 1 + rank, 0] = (64 * c_ + 16 * t_ + e_ | (g_ << 16)).to(torch.int32)
        tab[p_, 1 + rank, 1] = u[p_, g_, c_, t_, e_]
    return rec, (e0 * 0x01010101).contiguous(), tab
def _decode_pair_ref(rec: torch.Tensor, ktab: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
    p, ku = rec.shape[:2]
    r = rec.to(torch.int32).view(p, ku * 8, 192)
    low = r[:, :, :128].view(p, ku * 8, 2, 4, 16)
    cb = r[:, :, 128:].view(p, ku * 8, 2, 4, 2, 4)
    code = torch.stack([cb & 15, cb >> 4], dim=-2).view(p, ku * 8, 2, 4, 16)
    e0 = (ktab & 0xFF).view(p, 1, 1, 1, 1)
    u = ((code >> 3) << 15) | (((code & 7) + e0) << 8) | low
    w = u.permute(0, 2, 1, 3, 4).reshape(2 * p, ku * 512)
    n_esc = tab[:, 0, 0]
    tt = torch.arange(p, device=rec.device).repeat_interleave(n_esc.long())
    jj = torch.cat([torch.arange(int(n), device=rec.device) for n in n_esc.tolist()]) + 1 if len(tt) else tt
    if len(tt):
        ent = tab[tt, jj]
        w[tt * 2 + (ent[:, 0] >> 16), ent[:, 0] & 0xFFFF] = ent[:, 1]
    return w.to(torch.int16).view(torch.bfloat16)
def _gvx_pack(w: torch.Tensor):
    n, k = w.shape
    if n % 18 or k % 512:
        return None
    g = n // 18
    r, q = _compress_w12(w[: 16 * g]), _w12_pair(w[16 * g:])
    if r is None or q is None:
        return None
    units = torch.cat([_gv_pack(r[0], 1).view(k // 512, g, 8 * 1536), q[0].permute(1, 0, 2)], dim=2).contiguous()
    return units, torch.stack([r[1], q[1]], 1).contiguous(), torch.stack([r[2], q[2]], 1).contiguous(), g
def _esc_ctas(esc: torch.Tensor, ktab: torch.Tensor, k: int, nl: int, ec: int = 4):
    dev = esc.device
    t = esc.reshape(-1, 64, 2)
    g = t.shape[0] // nl
    li, ji = (torch.arange(63, device=dev).view(1, -1) < t[:, 0, 0].view(-1, 1)).nonzero(as_tuple=True)
    ent = t[li, ji + 1]
    kk, gi, rr = (ent[:, 0] & 0xFFFF).long(), li // nl, (li % nl) * 16 + (ent[:, 0] >> 16).long()
    wb = ent[:, 1].long() << 16
    wb = (wb - (wb >= 1 << 31).long() * (1 << 32)).to(torch.int32).view(torch.float32)
    e0 = ((ktab.reshape(-1)[li].long() & 0xFF) << 24).to(torch.int32).view(torch.float32)
    ed = wb - e0
    o = torch.argsort(gi * 65536 + rr * 64 + ji, stable=True)
    kk, gi, rr, ed = kk[o], gi[o], rr[o], ed[o]
    rank = torch.arange(len(o), device=dev) - torch.searchsorted(gi, gi)
    slot = gi * nl * 64 + rank
    edt = torch.zeros(g, nl * 64, dtype=torch.float32, device=dev)
    edt[gi, rank] = ed
    etab = torch.zeros(g, nl * 320 + 32, dtype=torch.uint8, device=dev)
    etab[:, : nl * 256] = edt.view(torch.uint8).view(g, nl * 256)
    etab[gi, nl * 256 + rank] = rr.to(torch.uint8)
    qc = torch.bincount(gi * nl * 4 + rr // 4, minlength=g * nl * 4).view(g, nl * 4)
    etab[:, nl * 320 + 1: nl * 324 + 1] = qc.cumsum(1).to(torch.uint8)
    kq, nb = k // ec, k // ec // 256
    o = torch.argsort(kk, stable=True)
    kk, slot = kk[o], slot[o]
    hdr = torch.searchsorted(kk // 256, torch.arange(ec, device=dev).view(-1, 1) * nb +
                             torch.arange(nb + 1, device=dev).view(1, -1))
    hs = (ec * (nb + 1) + 3) // 4 * 4
    out = torch.zeros(hs + len(kk) + 4, dtype=torch.int64, device=dev)
    out[: ec * (nb + 1)] = hdr.flatten()
    out[hs: hs + len(kk)] = kk % kq | slot << 16
    return (out - (out >= 1 << 31).long() * (1 << 32)).to(torch.int32), etab
DR_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
DR_IDX_POS4 = (0, 8, 16, 24, 4, 12, 20, 28)
DR_SIGN_POS4 = (7, 15, 23, 31, 11, 19, 27, 3)
DR_ESC_CAP = 32
def _dr_units(w: torch.Tensor, nat: bool = False) -> torch.Tensor:
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if nat:
        u = u.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        u = u.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return u.reshape(n // 16, k // 64, 32, 32)
def _dr_code_pos(fmt: int):
    return (tuple(4 * i for i in range(8)), DR_SIGN_POS) if fmt == 1 else (DR_IDX_POS4, DR_SIGN_POS4)
def _dr_w12(v: torch.Tensor, fmt: int = 1):
    nt, kc = v.shape[:2]
    lo, sign, e7 = v & 255, v >> 15, (v >> 8) & 127
    cs = F.pad(torch.bincount(e7.flatten(), minlength=128).cumsum(0), (1, 0))
    base = int((cs[8:] - cs[:-8]).argmax())
    d = e7 - base
    ok = (d >= 0) & (d < 8)
    d = torch.where(ok, d, 0).view(nt, kc, 32, 4, 8).long()
    ipos, spos = _dr_code_pos(fmt)
    sh = torch.tensor(ipos, device=v.device)
    pos = torch.tensor(spos, device=v.device)
    code = ((d << sh) | (sign.view(nt, kc, 32, 4, 8).long() << pos)).sum(-1)
    code = (code - (code >= 1 << 31).long() * (1 << 32)).to(torch.int32).view(torch.uint8).view(nt, kc, 32, 16)
    lo8 = lo.to(torch.uint8)
    units = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(nt, kc, 1536)
    t01 = sum((base + i) << (8 * i) for i in range(8))
    er, ec, el, ev = (~ok).nonzero().unbind(1)
    return units, t01 - (1 << 64) if t01 >= 1 << 63 else t01, (er, ec, el, ev, (e7[er, ec, el, ev] ^ base).long())
def _dr_pack(w: torch.Tensor, wr: int, wk: int, ku: int, fmt: int = 1, s: int = 1, nat: bool = False):
    n, k = w.shape
    if n % (16 * wr) or k != s * wk * ku * 64:
        return None
    nt, kc = n // 16, k // 64
    g_all = nt * wk * s
    t01 = u01 = 0
    escs = []
    def bf16_units(v):
        u = v.to(torch.int32).view(nt, kc, 32, 4, 8).permute(0, 1, 3, 2, 4)
        u = (u - (u >= 1 << 15).int() * (1 << 16)).to(torch.int16).contiguous().view(torch.uint8)
        return u.view(nt, kc, 2048)
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        if fmt == 2:
            units = torch.cat([bf16_units(_dr_units(hi, nat)), bf16_units(_dr_units(lo, nat))], dim=2)
        else:
            uh, t01, eh = _dr_w12(_dr_units(hi, nat))
            ul, u01, el_ = _dr_w12(_dr_units(lo, nat))
            units = torch.cat([uh, ul], dim=2)
            escs = [eh + (0,), el_ + (16,)]
    elif fmt == 0:
        units = bf16_units(_dr_units(w, nat))
    else:
        units, t01, e1 = _dr_w12(_dr_units(w, nat), fmt)
        escs = [e1 + (0,)]
    def warp_of(r, c):
        return ((c // (wk * ku)) * (nt // wr) + r // wr) * (wr * wk) + ((c // ku) % wk) * wr + r % wr, c % ku
    r = torch.arange(nt, device=w.device).view(nt, 1)
    c = torch.arange(kc, device=w.device).view(1, kc)
    gw, st = warp_of(r, c)
    stream = torch.empty(ku, g_all, units.shape[-1], dtype=torch.uint8, device=w.device)
    stream[st.expand(nt, kc), gw.expand(nt, kc)] = units
    esc = torch.full((g_all, DR_ESC_CAP), -1, dtype=torch.int32, device=w.device)
    if escs:
        er = torch.cat([e[0] for e in escs])
        ec = torch.cat([e[1] for e in escs])
        el = torch.cat([e[2] for e in escs])
        ev = torch.cat([e[3] for e in escs])
        x7 = torch.cat([e[4] for e in escs])
        ro = torch.cat([torch.full_like(e[0], e[5]) for e in escs])
        if len(er):
            gwe, se = warp_of(er, ec)
            o = torch.argsort(gwe * 4096 + se, stable=True)
            gwe, se, el, ev, x7, ro = gwe[o], se[o], el[o], ev[o], x7[o], ro[o]
            rank = torch.arange(len(o), device=w.device) - torch.searchsorted(gwe, gwe)
            if int(rank.max()) >= DR_ESC_CAP:
                return None
            ent = (se.long() << 18) | (el << 13) | ((ev // 2 + ro) << 8) | ((ev % 2) << 7) | x7
            esc[gwe, rank] = (ent - (ent >= 1 << 31).long() * (1 << 32)).to(torch.int32)
    return stream, esc, t01, u01
def _dr_unpack(stream: torch.Tensor, esc: torch.Tensor, t01: int, n: int, k: int, wr: int, wk: int, ku: int,
               fmt: int = 1, s: int = 1, u01: int = 0, nat: bool = False) -> torch.Tensor:
    nt, kc = n // 16, k // 64
    r = torch.arange(nt, device=stream.device).view(nt, 1)
    c = torch.arange(kc, device=stream.device).view(1, kc)
    gw = ((c // (wk * ku)) * (nt // wr) + r // wr) * (wr * wk) + ((c // ku) % wk) * wr + r % wr
    units = stream[(c % ku).expand(nt, kc), gw.expand(nt, kc)].to(torch.int32)
    def to_w(u):
        w_ = u.view(nt, kc, 8, 4, 4, 2, 2, 2).permute(0, 6, 2, 1, 4, 5, 3, 7) if nat else \
            u.view(nt, kc, 8, 4, 4, 2, 2, 2).permute(0, 6, 2, 1, 3, 4, 5, 7)
        w_ = w_.reshape(n, k)
        return (w_ - (w_ >= 1 << 15).int() * (1 << 16)).to(torch.int16).view(torch.bfloat16)
    def bf16_vals(b):
        u = b.reshape(nt, kc, 4, 32, 8, 2)
        return (u[..., 0] | u[..., 1] << 8).view(nt, kc, 4, 32, 8).permute(0, 1, 3, 2, 4).reshape(nt, kc, 32, 32)
    if fmt == 2:
        return to_w(bf16_vals(units[..., :2048])).float() + to_w(bf16_vals(units[..., 2048:])).float()
    if fmt == 0:
        return to_w(bf16_vals(units))
    if fmt == 3:
        e = esc.long() & 0xFFFFFFFF
        hi_e = torch.where((e != 0xFFFFFFFF) & (((e >> 8) & 31) < 16), e, -1).to(torch.int64)
        lo_e = torch.where((e != 0xFFFFFFFF) & (((e >> 8) & 31) >= 16), e - (16 << 8), -1).to(torch.int64)
        hi = _dr_unpack(stream[..., :1536], hi_e, t01, n, k, wr, wk, ku, 1, s, nat=nat)
        lo = _dr_unpack(stream[..., 1536:], lo_e, u01, n, k, wr, wk, ku, 1, s, nat=nat)
        return hi.float() + lo.float()
    p = units.view(nt, kc, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1)
    cw = p[:, :, 2].view(nt, kc, 32, 4, 4)
    cw = (cw[..., 0] | cw[..., 1] << 8 | cw[..., 2] << 16 | cw[..., 3].long() << 24).long()
    ipos, spos = _dr_code_pos(fmt)
    sh = torch.tensor(ipos, device=stream.device)
    pos = torch.tensor(spos, device=stream.device)
    d = ((cw[..., None] >> sh) & 7).view(nt, kc, 32, 32)
    sg = ((cw[..., None] >> pos) & 1).view(nt, kc, 32, 32)
    base = t01 & 0xFF
    u = (sg << 15) | ((base + d) << 8) | lo
    e = esc.long() & 0xFFFFFFFF
    gi, ji = ((e != 0xFFFFFFFF) & (esc.long() != -1)).nonzero().unbind(1)
    if len(gi):
        ent = e[gi, ji]
        se, ln, rg, hf, x7 = ent >> 18, (ent >> 13) & 31, (ent >> 8) & 15, (ent >> 7) & 1, ent & 127
        cta, wi = gi // (wr * wk), gi % (wr * wk)
        rr = (cta % (nt // wr)) * wr + wi % wr
        cc = ((cta // (nt // wr)) * wk + wi // wr) * ku + se
        u[rr, cc, ln, 2 * rg + hf] ^= x7 << 8
    return to_w(u)
def _dr_roundtrip(w: torch.Tensor, r, wr: int, wk: int, ku: int, fmt: int) -> bool:
    n, k = w.shape
    back = _dr_unpack(r[0], r[1], r[2], n, k, wr, wk, ku, fmt)
    return bool(torch.equal(back.view(torch.int16), w.contiguous().view(torch.int16)))
def _w12rs_pack(w: torch.Tensor, s: int = 1, cap: int = 32, lane_cap: int = 4):
    n, k = w.shape
    nft, nk = n // 64, k // 64 // s
    units, t01, (er, ec, el, ev, x7) = _dr_w12(_dr_units(w, nat=True), 4)
    st = units.view(nft, 4, s, nk, 1536).permute(0, 2, 3, 1, 4).contiguous().view(-1)
    esc = torch.full((nft * s * 8, cap), -1, dtype=torch.int32, device=w.device)
    if len(er):
        sp, i = ec // nk, ec % nk
        lid = ((er // 4 * s + sp) * 2 + i % 2) * 4 + er % 4
        j = i // 2
        o = torch.argsort(lid * 4096 + j, stable=True)
        lid, j, el, ev, x7 = lid[o], j[o], el[o], ev[o], x7[o]
        rank = torch.arange(len(o), device=w.device) - torch.searchsorted(lid, lid)
        if int(rank.max()) >= cap or int(torch.bincount(lid.long() * 32 + el.long()).max()) > lane_cap:
            return None
        ent = (j.long() << 18) | (el.long() << 13) | ((ev // 2).long() << 8) | ((ev % 2).long() << 7) | x7.long()
        esc[lid, rank] = (ent - (ent >= 1 << 31).long() * (1 << 32)).to(torch.int32)
    return st, esc, (t01 & 255) * 0x01010101
def _w12rs_unpack(st: torch.Tensor, esc: torch.Tensor, tb: int, n: int, k: int, s: int = 1) -> torch.Tensor:
    nt, kc, nft = n // 16, k // 64, n // 64
    nk = kc // s
    u = st.view(nft, s, nk, 4, 3, 32, 16).to(torch.int32)
    lo = torch.cat([u[:, :, :, :, 0], u[:, :, :, :, 1]], dim=-1)
    cb = u[:, :, :, :, 2].view(nft, s, nk, 4, 32, 4, 4)
    cw = (cb[..., 0] | cb[..., 1] << 8 | cb[..., 2] << 16 | cb[..., 3].long() << 24).long()
    base = tb & 255
    vals = torch.empty(nft, s, nk, 4, 32, 32, dtype=torch.int64, device=st.device)
    for q in range(4):
        word = cw[..., q]
        rot = ((word >> 4) | (word << 28)) & 0xFFFFFFFF
        hl = ((word & 0x87878787) + base * 0x01010101) & 0xFFFFFFFF
        hh = ((rot & 0x87878787) + base * 0x01010101) & 0xFFFFFFFF
        for e in range(8):
            hb = ((hl if e < 4 else hh) >> (8 * (e % 4))) & 0xFF
            vals[..., 8 * q + e] = (hb << 8) | lo[..., 8 * q + e]
    li, ri = (esc != -1).nonzero().unbind(1)
    if len(li):
        ent = esc.long()[li, ri] & 0xFFFFFFFF
        jj, ln, rg, hf, xx = ent >> 18, (ent >> 13) & 31, (ent >> 8) & 15, (ent >> 7) & 1, ent & 127
        w_, g_, cta = li % 4, (li // 4) % 2, li // 8
        vals[cta // s, cta % s, 2 * jj + g_, w_, ln, 2 * rg + hf] ^= xx << 8
    v = vals.permute(0, 3, 1, 2, 4, 5).reshape(nt, kc, 32, 32)
    wv = v.view(nt, kc, 8, 4, 4, 2, 2, 2).permute(0, 6, 2, 1, 4, 5, 3, 7).reshape(n, k)
    return (wv - (wv >= 1 << 15).long() * (1 << 16)).to(torch.int16)
def _w12q_pack(w: torch.Tensor, s: int, g: int = 2):
    n, k = w.shape
    nk, nft = k // 64, n // 64
    units, t01, (er, ec, el, ev, x7) = _dr_w12(_dr_units(w, nat=True), 4)
    st = units.view(nft // g, g, 4, nk, 1536).permute(0, 3, 1, 2, 4).contiguous().view(-1)
    q = torch.full((nft * s * 4, 32, 4), -1, dtype=torch.int32, device=w.device)
    if len(er):
        kb = torch.tensor([sp * nk // s for sp in range(s + 1)], device=w.device)
        sp = torch.searchsorted(kb, ec.long(), right=True) - 1
        j = ec.long() - kb[sp]
        lid = (((er.long() // 4) * s + sp) * 4 + er.long() % 4) * 32 + el.long()
        o = torch.argsort(lid * 4096 + j, stable=True)
        lid, j, el, ev, x7 = lid[o], j[o], el[o], ev[o], x7[o]
        rank = torch.arange(len(o), device=w.device) - torch.searchsorted(lid, lid)
        if int(rank.max()) >= 4:
            return None
        ent = (j << 18) | (el.long() << 13) | ((ev // 2).long() << 8) | ((ev % 2).long() << 7) | x7.long()
        q[lid // 32, lid % 32, rank] = (ent - (ent >= 1 << 31).long() * (1 << 32)).to(torch.int32)
    return st, q, (t01 & 255) * 0x01010101
def _w12q_unpack(st: torch.Tensor, q: torch.Tensor, tb: int, n: int, k: int, s: int, g: int = 2) -> torch.Tensor:
    nk, nft = k // 64, n // 64
    st1 = st.view(nft // g, nk, g, 6144).permute(0, 2, 1, 3).contiguous().view(-1)
    li, ln, ri = (q != -1).nonzero().unbind(1)
    esc = torch.full((nft * 8, 512), -1, dtype=torch.int32, device=q.device)
    if len(li):
        ent = q.long()[li, ln, ri] & 0xFFFFFFFF
        tile, sp, wp = li // (4 * s), (li // 4) % s, li % 4
        kb = torch.tensor([s_ * nk // s for s_ in range(s)], device=q.device)
        i = kb[sp] + (ent >> 18)
        ent1 = ((i // 2) << 18) | (ent & ((1 << 18) - 1))
        l1 = (tile * 2 + i % 2) * 4 + wp
        o = torch.argsort(l1, stable=True)
        l1, ent1 = l1[o], ent1[o]
        rank = torch.arange(len(o), device=q.device) - torch.searchsorted(l1, l1)
        esc[l1, rank] = (ent1 - (ent1 >= 1 << 31).long() * (1 << 32)).to(torch.int32)
    return _w12rs_unpack(st1, esc, tb, n, k, 1)
def _w12s_esc(esc: torch.Tensor):
    nl = esc.shape[0]
    li, ri = (esc != -1).nonzero().unbind(1)
    q = torch.full((nl * 32, 4), -1, dtype=torch.int32, device=esc.device)
    if len(li):
        key = li * 32 + ((esc.long()[li, ri] & 0xFFFFFFFF) >> 13) % 32
        o = torch.argsort(key, stable=True)
        key, li, ri = key[o], li[o], ri[o]
        rank = torch.arange(len(o), device=esc.device) - torch.searchsorted(key, key)
        if int(rank.max()) >= 4:
            return None
        q[key, rank] = esc[li, ri]
    return q
def _w12s_esc_ok(q: torch.Tensor) -> bool:
    e, v = q.long() & 0xFFFFFFFF, q != -1
    lane = torch.arange(q.shape[0], device=q.device) % 32
    st = torch.where(v, e >> 18, torch.full_like(e, 1 << 40))
    return bool(((((e >> 13) & 31) == lane[:, None]) | ~v).all()) and bool((v[:, 1:] <= v[:, :-1]).all()) and \
        bool((st[:, 1:] >= st[:, :-1]).all())
def _ts_pack(w: torch.Tensor, nt: int, nwr: int, wsk: int, upw: int):
    n, k = w.shape
    r8, ups = nwr * nt, wsk * upw
    if n % (8 * r8) or k % (64 * ups) or 8 * r8 > 256:
        return None
    nr, kc, nw = n // 8, k // 64, nwr * wsk
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(nr, 8, kc, 4, 2, 4, 2)
    u = u.permute(0, 2, 1, 5, 3, 4, 6).reshape(nr, kc, 32, 16)
    lo, sign, e7 = u & 255, u >> 15, (u >> 8) & 127
    cs = F.pad(torch.bincount(e7.flatten(), minlength=128).cumsum(0), (1, 0))
    base = int((cs[8:] - cs[:-8]).argmax())
    d = e7 - base
    ok = (d >= 0) & (d < 8)
    d = torch.where(ok, d, 0).view(nr, kc, 32, 2, 8).long()
    sh = torch.arange(8, device=w.device) * 4
    pos = torch.tensor(DR_SIGN_POS, device=w.device)
    code = ((d << sh) | (sign.view(nr, kc, 32, 2, 8).long() << pos)).sum(-1)
    code = (code - (code >= 1 << 31).long() * (1 << 32)).to(torch.int32).view(torch.uint8).view(nr, kc, 256)
    units = torch.cat([lo.to(torch.uint8).reshape(nr, kc, 512), code], dim=2)
    t01 = sum((base + i) << (8 * i) for i in range(8))
    r = torch.arange(nr, device=w.device).view(nr, 1)
    c = torch.arange(kc, device=w.device).view(1, kc)
    cta, wr, ti = r // r8, (r % r8) // nt, r % nt
    st, wk, uu = c // ups, (c % ups) // upw, c % upw
    stream = torch.empty(kc // ups, n // (8 * r8), nw, upw, nt, 768, dtype=torch.uint8, device=w.device)
    sh_ = (nr, kc)
    stream[st.expand(sh_), cta.expand(sh_), (wr * wsk + wk).expand(sh_), uu.expand(sh_), ti.expand(sh_)] = units
    er, ec, el, ev = (~ok).nonzero().unbind(1)
    kk = ec * 64 + 16 * (ev // 4) + 8 * ((ev // 2) % 2) + 2 * (el % 4) + ev % 2
    row = er * 8 + el // 4
    dec = ((sign[er, ec, el, ev] << 15) | (base << 8) | lo[er, ec, el, ev]).to(torch.int16).view(torch.bfloat16)
    delta = (w[row, kk].double() - dec.double()).float()
    ncta = n // (8 * r8)
    ce = row // (8 * r8)
    cnt = torch.bincount(ce, minlength=ncta)
    ecap = (int(cnt.max()) + 1 + 31) // 32 * 32 if len(ce) else 32
    esc = torch.zeros((ncta, ecap, 2), dtype=torch.int32, device=w.device)
    esc[:, :, 0] = 0x7FFFFFFF
    if len(ce):
        o = torch.argsort(ce.long() * (1 << 24) + kk, stable=True)
        ce, kk, row, delta = ce[o], kk[o], row[o], delta[o]
        rank = torch.arange(len(o), device=w.device) - torch.searchsorted(ce, ce)
        esc[ce, rank, 0] = ((kk << 8) | (row % (8 * r8))).to(torch.int32)
        esc[ce, rank, 1] = delta.view(torch.int32)
    return stream.reshape(-1), esc, ecap, t01 - (1 << 64) if t01 >= 1 << 63 else t01
TS2_GEO = {
    167: (2, 2, 2, 2, 5, 0, 0),
    0: (3, 1, 4, 2, 4, 1, 1), 1: (3, 1, 4, 2, 5, 0, 1), 2: (3, 1, 4, 2, 4, 0, 1), 3: (2, 2, 2, 2, 1, 0, 0),
    4: (3, 1, 4, 2, 4, 1, 1), 5: (3, 1, 4, 2, 3, 0, 1), 6: (3, 1, 4, 2, 4, 1, 1), 7: (3, 1, 4, 2, 4, 1, 1),
    8: (3, 1, 4, 2, 5, 0, 1), 9: (2, 2, 2, 2, 3, 0, 0),
    40: (3, 1, 4, 2, 4, 0, 1), 41: (3, 1, 4, 2, 4, 0, 1), 42: (3, 1, 4, 2, 5, 0, 1), 43: (3, 1, 4, 2, 5, 0, 1),
    44: (3, 1, 4, 2, 4, 1, 1), 45: (3, 1, 4, 2, 4, 1, 1), 46: (2, 2, 2, 2, 3, 0, 0), 47: (2, 2, 2, 2, 1, 0, 0),
    48: (2, 2, 2, 2, 3, 1, 0), 49: (2, 2, 2, 2, 4, 0, 0), 50: (2, 2, 2, 2, 2, 0, 0), 51: (3, 1, 4, 2, 4, 0, 1),
    52: (2, 2, 2, 2, 3, 0, 0), 53: (3, 1, 4, 2, 5, 0, 1), 66: (3, 1, 4, 2, 4, 1, 1), 90: (3, 1, 4, 2, 4, 1, 1),
    97: (2, 2, 2, 2, 3, 0, 1), 203: (3, 1, 4, 2, 2, 2, 1), 204: (3, 1, 4, 2, 2, 2, 1),
    10: (3, 1, 4, 2, 4, 1, 1), 11: (3, 1, 4, 2, 2, 0, 1), 12: (3, 1, 4, 2, 1, 0, 1), 13: (3, 1, 4, 2, 2, 2, 1),
    14: (3, 1, 4, 2, 2, 2, 1),
    20: (3, 1, 4, 2, 3, 0, 1), 21: (2, 2, 2, 2, 2, 0, 0), 22: (2, 2, 2, 2, 4, 0, 0),
    23: (3, 1, 4, 2, 3, 0, 1), 24: (2, 2, 2, 2, 3, 0, 0), 25: (2, 2, 2, 2, 3, 1, 0), 26: (3, 1, 4, 2, 1, 0, 1),
    27: (3, 1, 4, 2, 1, 0, 1),
}
TS2_LOCAL = {0: 10, 1: 11, 2: 12, 43: 11, 42: 11, 53: 11, 40: 12, 41: 12, 51: 12, 44: 10, 45: 10, 66: 10, 90: 11, 203: 13,
             204: 14}
def _ts2_stream(w: torch.Tensor, nt: int, nwr: int, wsk: int, upw: int, perm: int):
    n, k = w.shape
    r8, ups = nwr * nt, wsk * upw
    rr = 8 * r8
    if n % rr or k % (64 * ups) or rr > 256 or k >= 1 << 23:
        return None
    nr, kc, nw, ncta = n // 8, k // 64, nwr * wsk, n // rr
    dev = w.device
    w16 = w.contiguous().view(torch.int16)
    e7 = (w16.to(torch.int32) >> 8) & 127
    cs = F.pad(torch.bincount(e7.flatten(), minlength=128).cumsum(0), (1, 0))
    base = int((cs[8:] - cs[:-8]).argmax())
    rows = gm = None
    if perm:
        d = e7 - base
        gcnt = ((d < 0) | (d >= 8)).sum(1).view(n // 4, 4).sum(1)
        ng = n // 4
        i = torch.arange(ng, device=dev)
        pos = i % ncta
        snake = torch.where((i // ncta) % 2 == 0, pos, ncta - 1 - pos)
        cta_of = torch.empty(ng, dtype=torch.long, device=dev)
        cta_of[torch.argsort(gcnt, descending=True, stable=True)] = snake
        gm = torch.argsort(cta_of * ng + i).view(ncta, rr // 4)
        rows = (gm.unsqueeze(-1) * 4 + torch.arange(4, device=dev)).reshape(n)
        w16 = w16[rows]
        del d, gcnt
    del e7
    u = (w16.to(torch.int32) & 0xFFFF).view(nr, 8, kc, 4, 2, 4, 2)
    u = u.permute(0, 2, 1, 5, 3, 4, 6).reshape(nr, kc, 32, 16)
    lo, sign, ex = u & 255, u >> 15, (u >> 8) & 127
    dd = ex - base
    ok = (dd >= 0) & (dd < 8)
    dd = torch.where(ok, dd, 0).view(nr, kc, 32, 2, 8).long()
    sh = torch.tensor(DR_IDX_POS4, device=dev)
    pos = torch.tensor(DR_SIGN_POS4, device=dev)
    code = ((dd << sh) | (sign.view(nr, kc, 32, 2, 8).long() << pos)).sum(-1)
    del dd
    code = (code - (code >= 1 << 31).long() * (1 << 32)).to(torch.int32).view(torch.uint8).view(nr, kc, 256)
    units = torch.cat([lo.to(torch.uint8).reshape(nr, kc, 512), code], dim=2)
    r = torch.arange(nr, device=dev).view(nr, 1)
    c = torch.arange(kc, device=dev).view(1, kc)
    cta, wr, ti = r // r8, (r % r8) // nt, r % nt
    st, wk, uu = c // ups, (c % ups) // upw, c % upw
    stream = torch.empty(kc // ups, ncta, nw, upw, nt, 768, dtype=torch.uint8, device=dev)
    sh_ = (nr, kc)
    stream[st.expand(sh_), cta.expand(sh_), (wr * wsk + wk).expand(sh_), uu.expand(sh_), ti.expand(sh_)] = units
    er, ec, el, ev = (~ok).nonzero().unbind(1)
    kk = ec * 64 + 16 * (ev // 4) + 8 * ((ev // 2) % 2) + 2 * (el % 4) + ev % 2
    row = er * 8 + el // 4
    dec = ((sign[er, ec, el, ev] << 15) | (base << 8) | lo[er, ec, el, ev]).to(torch.int16).view(torch.bfloat16)
    delta = ((w16.view(torch.bfloat16)[row, kk]).double() - dec.double()).float()
    o = torch.argsort((row // rr).long() * (1 << 24) + kk, stable=True)
    row, kk, delta = row[o], kk[o], delta[o]
    del u, lo, sign, ex, ok, code, units
    tb = base * 0x01010101
    st_ = stream.view(kc // ups, ncta, nw, upw, nt, 768)
    un = st_[st.expand(sh_), cta.expand(sh_), (wr * wsk + wk).expand(sh_), uu.expand(sh_), ti.expand(sh_)]
    lo = un[..., :512].reshape(nr, kc, 32, 16).long()
    cw = un[..., 512:].reshape(nr, kc, 32, 2, 4).long()
    word = cw[..., 0] | (cw[..., 1] << 8) | (cw[..., 2] << 16) | (cw[..., 3] << 24)
    m32 = 0xFFFFFFFF
    h0 = ((word & 0x87878787) + tb) & m32
    h1 = ((((word >> 4) | (word << 28)) & m32 & 0x87878787) + tb) & m32
    hi = torch.stack([(h >> (8 * j)) & 255 for h in (h0, h1) for j in range(4)], -1).view(nr, kc, 32, 16)
    pat = ((hi << 8) | lo).view(nr, kc, 8, 4, 4, 2, 2).permute(0, 2, 1, 4, 5, 3, 6).reshape(n, k)
    del un, lo, cw, word, h0, h1, hi
    exp = w16.long() & 0xFFFF
    dpos = (pat != exp).flatten().nonzero().flatten()
    if not torch.equal(dpos, torch.sort(row * k + kk)[0]):
        return None
    pf = pat.flatten()[dpos]
    wf = exp.flatten()[dpos]
    decv = (pf.to(torch.int32) << 16).view(torch.float32).double()
    wv = (wf.to(torch.int32) << 16).view(torch.float32).double()
    srt = torch.argsort(row * k + kk)
    if not bool((decv + delta[srt].double() == wv).all()):
        return None
    return dict(stream=stream.reshape(-1), gm=gm, rows=rows, tb=tb, row=row, kk=kk, delta=delta)
def _ts2_lists(sd, n: int, k: int, nt: int, nwr: int, wsk: int, upw: int, nesc: int, off: int, perm: int):
    ups = wsk * upw
    rr = 8 * nwr * nt
    ncta = n // rr
    dev = sd["row"].device
    row, kk, delta = sd["row"], sd["kk"], sd["delta"]
    ce = row // rr
    rank = torch.arange(len(row), device=dev) - torch.searchsorted(ce, ce)
    ow = ((kk // (ups * 64)) % nesc) if not off else (rank % nesc)
    o = torch.argsort(ce.long() * nesc + ow, stable=True)
    ce, kk, row, delta, ow = ce[o], kk[o], row[o], delta[o], ow[o]
    grp = ce.long() * nesc + ow
    rank = torch.arange(len(o), device=dev) - torch.searchsorted(grp, grp)
    cnt = torch.bincount(grp, minlength=ncta * nesc)
    ecap = (int(cnt.max()) + 8 + 7) // 8 * 8
    lst = torch.zeros((ncta, nesc, ecap, 2), dtype=torch.int32, device=dev)
    lst[..., 0] = 0x7FFFFFFF
    lst[ce, ow, rank, 0] = ((kk << 8) | (row % rr)).to(torch.int32)
    lst[ce, ow, rank, 1] = delta.view(torch.int32)
    hb = 4 * ((rr // 4 + 3) // 4) if perm else 0
    blob = torch.zeros((ncta, hb + nesc * ecap * 2), dtype=torch.int32, device=dev)
    if perm:
        blob[:, : rr // 4] = sd["gm"].to(torch.int32)
    blob[:, hb:] = lst.reshape(ncta, -1)
    bl = blob.view(ncta, -1)
    if perm:
        gm = bl[:, : rr // 4].long()
        if not torch.equal(gm, sd["gm"]) or not torch.equal(torch.sort(gm.flatten())[0], torch.arange(n // 4, device=dev)):
            return None
    rd = bl[:, hb:].view(ncta, nesc, ecap, 2)
    valid = rd[..., 0] != 0x7FFFFFFF
    kcol = (rd[..., 0] >> 8).long()
    prow = (torch.arange(ncta, device=dev).view(ncta, 1, 1) * rr + (rd[..., 0] & 255)).long()
    got = torch.sort(prow[valid] * k + kcol[valid])[0]
    if not torch.equal(got, torch.sort(sd["row"] * k + sd["kk"])[0]):
        return None
    o1, o2 = torch.argsort(prow[valid] * k + kcol[valid]), torch.argsort(sd["row"] * k + sd["kk"])
    if not torch.equal(rd[..., 1][valid][o1], sd["delta"].view(torch.int32)[o2]):
        return None
    kz = torch.where(valid, kcol, 1 << 30)
    if not bool((kz[..., 1:] >= kz[..., :-1]).all()):
        return None
    if not off and not bool((((kcol // (ups * 64)) % nesc == torch.arange(nesc, device=dev).view(1, nesc, 1)) | ~valid).all()):
        return None
    return blob.reshape(-1), ecap
def _ts2_pack(w: torch.Tensor, nt: int, nwr: int, wsk: int, upw: int, nesc: int, off: int, perm: int):
    sd = _ts2_stream(w, nt, nwr, wsk, upw, perm)
    r = _ts2_lists(sd, w.shape[0], w.shape[1], nt, nwr, wsk, upw, nesc, off, perm) if sd is not None else None
    return None if r is None else (sd["stream"], r[0], r[1], sd["tb"], sd["rows"])
def _fv_pack(w: torch.Tensor, rows: int):
    n, k = w.shape
    if n % rows or k % 16 or k >= 1 << 16:
        return None
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo, sign, e7 = u & 255, u >> 15, (u >> 8) & 127
    cs = F.pad(torch.bincount(e7.flatten(), minlength=128).cumsum(0), (1, 0))
    base = int((cs[8:] - cs[:-8]).argmax())
    d = e7 - base
    ok = (d >= 0) & (d < 8)
    nib = ((sign << 3) | torch.where(ok, d, 0)).view(n, k // 16, 2, 2, 4)
    code = (nib[:, :, :, 0] | (nib[:, :, :, 1] << 4)).to(torch.uint8).reshape(n, k // 2)
    er, ek = (~ok).nonzero().unbind(1)
    dec = ((sign[er, ek] << 15) | (base << 8) | lo[er, ek]).to(torch.int16).view(torch.bfloat16)
    dd = w[er, ek].double() - dec.double()
    delta = dd.float()
    if not torch.equal(delta.double(), dd):
        return None
    ncta = n // rows
    ce = er // rows
    cnt = torch.bincount(ce, minlength=ncta)
    if len(er) and int(cnt.max()) > 255:
        return None
    ecap = (int(cnt.max()) + 1 + 31) // 32 * 32 if len(er) else 32
    esc = torch.zeros((ncta, ecap, 2), dtype=torch.int32, device=w.device)
    esc[:, 0, 0] = cnt.to(torch.int32)
    if len(er):
        o = torch.argsort(ce * (1 << 17) + ek, stable=True)
        ce, er, ek, delta = ce[o], er[o], ek[o], delta[o]
        rank = torch.arange(len(o), device=w.device) - torch.searchsorted(ce, ce)
        esc[ce, 1 + rank, 0] = (((er % rows) << 16) | ek).to(torch.int32)
        esc[ce, 1 + rank, 1] = delta.view(torch.int32)
    return lo.to(torch.uint8).contiguous(), code.contiguous(), esc, ecap, base * 0x01010101
_LT_PLAN = {
    "o256": (0, 0, 66, 20, 35, -1, 1, 0, 0, 4, -1),
    "pooler256": (2, -1, 66, 18, 35, 2, 1, 0, 0, 0, 0),
    "qkv_gate256": (1, -1, 66, 124, 35, 2, 1, 0, 0, 0, 0),
    "unpooler256": (2, -1, 66, 20, 35, 2, 1, 0, 0, 4, 0),
}
_LT_RANGES = {
    "qkv_gate": [(193, 200, ("h0",), ()),
                 (240, 256, ("qkv_gate256",), ())],
    "o": [(239, 256, ("o256",), ())],
    "pooler": [(161, 192, ("pooler256",), ()),
               (208, 256, ("pooler256",), ())],
    "unpooler": [(65, 239, ("h0",), ()),
                 (240, 256, ("unpooler256",), ())],
}
def _lt_resolve(ext, choice, m, n, k):
    if choice == "lin":
        return None
    if choice == "h0":
        return (0, 0) if ext.cublaslt_num_algos(m, n, k, 0) > 0 else None
    c = _LT_PLAN[choice]
    idx = ext.cublaslt_add_cfg(m, n, k, *c)
    return (c[0], idx) if idx >= 0 else None
def _lt_autotune(ext, state, dev, reps=15, verbose=False):
    if torch.cuda.get_device_capability()[0] < 9:
        return {}
    flush = torch.ones(256 << 20, dtype=torch.uint8, device=dev)
    sink = torch.zeros(1, device=dev)
    g0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0):
        sink.add_(1)
    def replay_ms(g):
        flush.max()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        return e0, e1
    evs = [replay_ms(g0) for _ in range(31)]
    torch.cuda.synchronize()
    ovh = sorted(e0.elapsed_time(e1) for e0, e1 in evs)[15]
    out = {}
    for layer, rngs in _LT_RANGES.items():
        w, wt = state["raw"][layer], state["raw_t"][layer]
        n, k = w.shape
        for lo, hi, cands, samples in rngs:
            if len(cands) == 1:
                out[(layer, lo)] = cands[0]
                continue
            tot, ok = [0.0] * len(cands), [True] * len(cands)
            for m in samples:
                x = (torch.randn(m, k, device=dev) * 0.5).to(torch.bfloat16)
                o = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                gs = []
                for i, cand in enumerate(cands):
                    r = _lt_resolve(ext, cand, m, n, k)
                    if cand != "lin" and r is None:
                        ok[i] = False
                        gs.append(None)
                        continue
                    fn = (lambda: F.linear(x, w)) if r is None else \
                        (lambda r=r: ext.cublaslt_fwd(x, w if r[0] in (1, 3) else wt, o, state["part"], m, n, k, *r))
                    fn()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        fn()
                    gs.append(g)
                live = [i for i, g in enumerate(gs) if g is not None]
                ts = {i: [] for i in live}
                for rep in range(reps):
                    evs = [(i, *replay_ms(gs[i])) for i in (live[(j + rep) % len(live)] for j in range(len(live)))]
                    torch.cuda.synchronize()
                    for i, e0, e1 in evs:
                        ts[i].append(e0.elapsed_time(e1))
                for i in live:
                    tot[i] += max(sorted(ts[i])[reps // 2] - ovh, 0.0)
                del gs
            if verbose:
                print(f"{layer} {lo}..{hi}: " + ", ".join(f"{c} {t * 1e3:.2f} us" + ("" if ok_ else " (rejected)")
                                                         for c, t, ok_ in zip(cands, tot, ok)), flush=True)
            best = 0
            for i in range(1, len(cands)):
                if ok[i] and tot[i] < 0.97 * tot[0] and tot[i] < tot[best]:
                    best = i
            out[(layer, lo)] = cands[best]
    return out
def _lt_pick(state, layer, m, n, k):
    key = (layer, m, n, k)
    if key not in state["lt_m"]:
        choice = next((state["lt_choice"].get((layer, lo), "lin") for lo, hi, _, _ in _LT_RANGES.get(layer, ())
                       if lo <= m <= hi), "lin")
        state["lt_m"][key] = _lt_resolve(_get_ext(), choice, m, n, k)
    return state["lt_m"][key]
def _wga_pack(w: torch.Tensor, bn: int) -> torch.Tensor:
    n, k = w.shape
    t = w.view(n // bn, bn, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(bn, device=w.device).view(bn, 1)
    src_chunk = torch.arange(8, device=w.device).view(1, 8) ^ (r % 8)
    return torch.gather(t, 3, src_chunk.view(1, 1, bn, 8, 1).expand(t.shape)).contiguous()
def _rt_pack(w: torch.Tensor) -> torch.Tensor:
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    t = torch.stack([hi, lo], 0).view(2, 4, 64, 128, 8, 8).permute(1, 3, 0, 2, 4, 5)
    r = torch.arange(64, device=w.device)
    q = torch.arange(8, device=w.device)
    idx = (q[None, :] ^ (r[:, None] & 7)).view(1, 1, 1, 64, 8, 1).expand(4, 128, 2, 64, 8, 8)
    return torch.gather(t, 4, idx).contiguous()
def _rt_cfg(m: int, sms: int = 132):
    if m < 33 or m > 256:
        return None
    if m <= 64:
        return (32, 32, 8, 5, 3) if sms >= 128 else (64, 64, 4, 4, 0)
    if m <= 128 and sms >= 128:
        return (64, 64, 8, 6, 7)
    if m <= 192 and sms >= 132:
        return (64, 64, 12, 7, 7)
    if m > 192 and sms >= 128:
        return _RT_HI
    return (64, 64, 16, 8, 3)
_RT_HI = (64,64,16,8,7)
_RT_ZF = ((64, 64, 16, 8, 3), (64, 64, 8, 6, 7), (64, 64, 12, 7, 7), (64, 64, 16, 8, 7), (128, 128, 8, 5, 7),
          (32, 32, 8, 5, 3))
def prepare(weights: Weights):
    ext = _get_ext()
    state = {
        "raw": {name: w.contiguous() for name, w in weights.items()},
        "raw_t": {},
        "pack": {},
    }
    state["w12"] = {}
    state["gv"] = {}
    state["gvx"] = {}
    state["gwd"] = {}
    hopper = torch.cuda.get_device_capability()[0] >= 9
    state["sl"] = _SL_ON and hopper
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        state["pack"][name] = _pack_w(weights[name])
        state["raw_t"][name] = weights[name].t().contiguous()
        if _W12_ON:
            state["w12"][name] = _compress_w12(weights[name])
        tgts = sorted({c[0] for (lay, _), c in _GV_CFG.items() if lay == name}) if _GV_ON and hopper else []
        if _GV_ON and hopper and any(lay == name for lay, _ in _GVX_CFG):
            r = _gvx_pack(weights[name])
            if r is not None:
                state["gvx"][name] = r
        n, k = weights[name].shape
        gwd = _GWD_ON and hopper and name in _GWD_CFG and n % 64 == 0
        if tgts or gwd:
            r = state["w12"][name] if _W12_ON else _compress_w12(weights[name])
            if r is not None:
                for tgt in tgts:
                    state["gv"][(name, tgt)] = (_gv_pack(r[0], tgt), r[1], r[2], r[0].shape[0])
                if gwd:
                    nt, kc = r[0].shape[:2]
                    nil = torch.zeros(1, dtype=torch.int32, device=weights[name].device)
                    state["gwd"][name] = (r[0].view(nt // 4, 4, kc, 1536).permute(0, 2, 1, 3).contiguous(), r[1], r[2],
                                          nil.float(), nil, n, k)
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["pack"]["router"] = torch.stack([_pack_w(hi), _pack_w(lo)], dim=2).contiguous()
    if _GV_ON and hopper:
        nil = torch.zeros(1, dtype=torch.int32, device=router.device)
        for tgt in sorted({c[0] for (lay, _), c in _GV_CFG.items() if lay == "router"}):
            state["gv"][("router", tgt)] = (_gv_pack(state["pack"]["router"], tgt), nil, nil, router.shape[0] // 16)
    dev = router.device
    state["wga"] = {}
    if _WGA_ON and hopper:
        state["wga_ws"] = torch.empty(max(n // c[0] * c[5] * 128 * c[0] for n, c in
                                          ((weights[lay].shape[0], c) for lay, c in _WGA_CFG.items())),
                                      dtype=torch.float32, device=dev)
        cnt = torch.zeros(64 * len(_WGA_CFG), dtype=torch.int32, device=dev)
        for i, (lay, c) in enumerate(sorted(_WGA_CFG.items())):
            state["wga"][lay] = (_wga_pack(weights[lay], c[0]), cnt[64 * i: 64 * i + 64])
    if _RT_ON and hopper and tuple(router.shape) == (256, 8192):
        cnt = torch.zeros(256 * len(_RT_ZF), dtype=torch.int32, device=dev)
        state["rt"] = (_rt_pack(router), torch.empty(1 << 20, dtype=torch.float32, device=dev),
                       {c: cnt[256 * i: 256 * i + 256] for i, c in enumerate(_RT_ZF)}, cnt[:256],
                       torch.cuda.get_device_properties(dev).multi_processor_count)
    if _SL_ON and hopper and tuple(router.shape) == (256, 8192):
        state["slr"] = (torch.empty(16 * 8 * 32 * 16, dtype=torch.float32, device=dev),
                        torch.zeros(64, dtype=torch.int32, device=dev))
    state["gw"] = {}
    if _GW_ON and hopper:
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        for lay, rngs in _GW_CFG.items():
            n, k = weights[lay].shape
            if all(n % 64 == 0 and k % (64 * c[0]) == 0 and n // 64 * c[2] <= sms for _, _, c in rngs):
                split = max(c[2] for _, _, c in rngs)
                state["gw"][lay] = (_wga_pack(weights[lay], 64),
                                    torch.empty(n // 64 * max(split - 1, 1) * 64 * 128, dtype=torch.float32,
                                                device=dev),
                                    torch.zeros(n // 64, dtype=torch.int32, device=dev), n, k)
    state["dr"], state["dx"] = {}, {}
    if _DR_ON:
        packs = {}
        cfgs = [("dr", key, c + (0,)) for key, c in _DR_CFG.items()] + \
            ([("dx", key, c) for key, c in _DX_CFG.items()] if hopper else [])
        for kind, (lay, mt), (cid, fmt, wr, wk, sp, _xu) in cfgs:
            if sp > 1 and not hopper:
                continue
            n, k = weights[lay].shape
            ku = k // (sp * wk * 64)
            if (lay, fmt, wr, wk, sp) not in packs:
                packs[(lay, fmt, wr, wk, sp)] = _dr_pack(weights[lay], wr, wk, ku, fmt, sp)
            r = packs[(lay, fmt, wr, wk, sp)]
            if r is not None:
                state[kind][(lay, mt)] = (r[0], r[1], r[2], r[3], cid, n, k)
        del packs
    state["drn"] = {}
    for lay, rngs in _DRN_CFG.items():
        n, k = weights[lay].shape
        st = state["drn"][lay] = {}
        for _, _, (_cid, fmt, wr, wk) in rngs:
            if (fmt, wr, wk) not in st:
                ku = k // (wk * 64)
                r = _dr_pack(weights[lay], wr, wk, ku, fmt, 1)
                ok = r is not None and _dr_roundtrip(weights[lay], r, wr, wk, ku, fmt)
                st[(fmt, wr, wk)] = r + (n, k) if ok else None
    state["ts"] = {}
    if _TS_ON and hopper:
        for lay, rngs in _TS_CFG.items():
            packs = state["ts"][lay] = {}
            for _, _, (cid, nt, nwr, wsk, upw) in rngs:
                if (nt, nwr, wsk, upw) not in packs:
                    packs[(nt, nwr, wsk, upw)] = _ts_pack(weights[lay], nt, nwr, wsk, upw)
    state["fv"] = {}
    if _FV_ON:
        for lay, (cid, rows) in _FV_CFG.items():
            if lay == "router":
                state["fv"][lay] = (state["raw"][lay].float().contiguous(), cid)
                continue
            r = _fv_pack(weights[lay][:1024] if lay == "unpooler" else weights[lay], rows)
            if r is not None:
                state["fv"][lay] = r + (cid,)
    state["part"] = torch.empty(16 * 256 * 8192, dtype=torch.float32, device=dev)
    state["lt_choice"] = _lt_autotune(ext, state, dev)
    state["lt_m"] = {}
    state["ts2"] = {}
    for lay, rngs in _TS2_CFG.items():
        n, k = weights[lay].shape
        streams, packs, ent = {}, {}, []
        for lo, hi, cid in rngs:
            ecid = cid if hopper else TS2_LOCAL.get(cid, cid)
            geo = TS2_GEO[ecid]
            if geo not in packs:
                if geo[:4] + geo[6:] not in streams:
                    streams[geo[:4] + geo[6:]] = _ts2_stream(weights[lay], *geo[:4], geo[6])
                sd = streams[geo[:4] + geo[6:]]
                r = _ts2_lists(sd, n, k, *geo) if sd is not None else None
                fits = r is not None and ext.ts2_smem(ecid, r[1]) <= torch.cuda.get_device_properties(
                    weights[lay].device).shared_memory_per_block_optin
                packs[geo] = (sd["stream"], r[0], r[1], sd["tb"], n, k) if fits else None
            if packs[geo] is not None:
                ent.append((lo, hi, ecid, packs[geo]))
        state["ts2"][lay] = ent
    state["w12rs"] = {}
    if _W12RS_ON and hopper:
        for lay, (lo, hi, sk) in _W12RS_CFG.items():
            n, k = weights[lay].shape
            r = _w12rs_pack(weights[lay], sk) if n % 64 == 0 and k % (256 * sk) == 0 else None
            if r is not None and torch.equal(_w12rs_unpack(*r, n, k, sk), weights[lay].contiguous().view(torch.int16)):
                state["w12rs"][lay] = (lo, hi, sk) + r + (n, k)
    state["w12s"] = {}
    if hopper:
        for lay, (lo, hi, v) in _W12S_CFG.items():
            n, k = weights[lay].shape
            w = state["w12rs"].get(lay)
            r = w[3:6] if w is not None and w[2] == 1 else \
                (_w12rs_pack(weights[lay], 1) if n % 64 == 0 and k % 256 == 0 else None)
            q = _w12s_esc(r[1]) if r is not None else None
            if q is not None and _w12s_esc_ok(q) and torch.equal(_w12rs_unpack(r[0], q.view(-1, 128), r[2], n, k, 1),
                                                                 weights[lay].contiguous().view(torch.int16)):
                state["w12s"][lay] = (lo, hi, r[0], q, r[2], n, k, v)
    state["w12q"] = {}
    if hopper:
        for lay, ents in _W12Q_CFG.items():
            n, k = weights[lay].shape
            dev_ = weights[lay].device
            packs_, ent_ = {}, []
            for lo, hi, sk, sw, *g_ in ents:
                gw_ = g_[0] if g_ else 2
                if n % (64 * gw_) or k % 64 or k // 64 // sk < sw or n // (64 * gw_) * sk > torch.cuda.get_device_properties(dev_).multi_processor_count:
                    continue
                if (sk, gw_) not in packs_:
                    r = _w12q_pack(weights[lay], sk, gw_)
                    ok = r is not None and torch.equal(_w12q_unpack(*r, n, k, sk, gw_), weights[lay].contiguous().view(torch.int16))
                    packs_[sk, gw_] = r + (torch.zeros(n // 128, dtype=torch.int64, device=dev_),) if ok else None
                if packs_[sk, gw_] is not None:
                    ent_.append((lo, hi, sk, sw) + packs_[sk, gw_] + (n, k, gw_))
            if ent_:
                state["w12q"][lay] = ent_
    return state
_CFG_OVERRIDE = {}
_MAX_CUSTOM_M = 32
_W12_ON = False
_CL_ON = False
_SL_ON = True
_GV_ON = True
_GV_CFG = {
    ("qkv_gate", 1): (1, 4, 1), ("qkv_gate", 8): (2, 6, 1), ("qkv_gate", 16): (2, 6, 1),
    ("pooler", 1): (1, 4, 1), ("pooler", 8): (1, 4, 1), ("pooler", 16): (2, 6, 1), ("pooler", 32): (2, 4, 1),
    ("unpooler", 16): (4, 4, 1), ("unpooler", 32): (4, 6, 1),
}
_GVX_CFG = {
    ("qkv_gate", 1): 4, ("qkv_gate", 8): 4, ("qkv_gate", 16): 4,
}
_W12_MAX_M = 32
_WGA_ON = True
_WGA_CFG = {
    "pooler": (128, 1, 1, 4, 4, 4, 1),
    "qkv_gate": (96, 1, 1, 6, 4, 5, 1),
}
_WGA_MIN_M = 96
_RT_ON = True
_GWD_ON = True
_GWD_CFG = {
    "unpooler": [(17, 32, (2, 7, 4, 1, 0, 0, 12))],
}
_DR_ON = True
_DR_CFG = {
    ("pooler", 1): (0, 1, 1, 8, 1), ("pooler", 2): (1, 1, 1, 8, 1),
    ("o", 1): (2, 1, 1, 8, 1), ("o", 2): (3, 1, 1, 4, 1),
    ("unpooler", 2): (4, 1, 1, 4, 1),
    ("router", 1): (5, 2, 1, 8, 8),
    ("router", 2): (16, 2, 1, 8, 16),
}
_DR_MIN_M = {}
_DRN_CFG = {'pooler': [(2, 8, (9, 4, 2, 16)), (9, 16, (12, 4, 1, 8))], 'o': [(1, 1, (123, 4, 1, 8)), (9, 16, (124, 4, 1, 4))]}
_DX_CFG = {
}
_TS2_CFG = {'qkv_gate': [(2, 8, 203), (9, 16, 204), (17, 32, 40)], 'unpooler': [(9, 16, 97)], 'pooler': [(17, 32, 167)]}
_TS_ON = True
_TS_CFG = {
    "pooler": [(9, 16, (4, 2, 2, 2, 4)), (17, 32, (0, 4, 1, 4, 2))],
    "unpooler": [(9, 16, (5, 4, 2, 2, 2)), (17, 32, (1, 4, 2, 2, 2))],
    "qkv_gate": [(9, 16, (3, 3, 1, 4, 2)), (17, 32, (2, 3, 1, 8, 1))],
}
_FV_ON = True
_FV_CFG = {
    "qkv_gate": (0, 2), "pooler": (0, 2), "unpooler": (1, 2), "router": (0, 1),
}
_GW_ON = True
_GW_CFG = {
    "qkv_gate": [(17, 32, (2, 6, 3, 2, 0)), (33, 64, (1, 8, 3, 2, 0)), (65, 65, (2, 4, 3, 2, 0)),
                 (66, 128, (2, 4, 3, 0, 203))],
    "o": [(9, 32, (2, 6, 1, 0, 0)), (33, 64, (2, 6, 1, 0, 0)), (65, 128, (2, 4, 1, 0, 303))],
    "pooler": [(33, 64, (2, 6, 2, 2, 0)), (65, 104, (2, 4, 2, 4, 0)), (105, 128, (2, 4, 2, 0, 203))],
    "unpooler": [(33, 64, (2, 6, 1, 0, 0))],
}
_W12RS_ON = True
_W12RS_VAR = 2048
_W12RS_CFG = {
    "unpooler": (65, 128, 1),
    "pooler": (65, 128, 2),
}
_W12Q_CFG = {'qkv_gate': [(17, 32, 7, 6), (65, 128, 7, 5)], 'pooler': [(65, 128, 4, 6)]}
_W12S_CFG = {'o': (17, 32, 2048)}
def _pick_cfg(layer: str, m: int, n: int, k: int):
    if (layer, m) in _CFG_OVERRIDE:
        return _CFG_OVERRIDE[(layer, m)]
    bm = 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))
    if layer == "router":
        if bm <= 8:
            return (bm, 1, 1, 4, 4, 4)
        if bm == 16:
            return (16, 1, 1, 4, 8, 3)
        if m <= 32 or torch.cuda.get_device_capability()[0] < 9:
            return (32, 1, 1, 2, 16, 3)
        if m <= 128:
            return (64, 1, 1, 4, 4, 3)
        return (128, 2, 1, 2, 8, 3)
    if m == 1:
        if layer == "qkv_gate":
            return (1, 1, 1, 4, 1, 5)
        if layer == "o":
            return (1, 1, 2, 4, 1, 4)
        if layer == "pooler":
            return (1, 1, 1, 4, 1, 5)
        if layer == "unpooler":
            return (1, 1, 1, 4, 1, 6)
    if m <= 8:
        if layer == "qkv_gate":
            return (8, 1, 1, 4, 1, 6)
        if layer == "o":
            return (8, 1, 2, 4, 1, 3)
        if layer == "pooler":
            return (8, 1, 1, 4, 1, 4)
        if layer == "unpooler":
            return (8, 1, 1, 4, 1, 6)
    if m <= 16:
        if layer == "qkv_gate":
            return (16, 1, 1, 4, 1, 5)
        if layer == "o":
            return (16, 2, 1, 2, 1, 3)
        if layer == "pooler":
            return (16, 1, 1, 4, 1, 5)
        if layer == "unpooler":
            return (16, 1, 1, 4, 1, 4)
    if layer == "pooler":
        return (32, 1, 1, 4, 1, 3)
    if layer == "o":
        return (32, 2, 1, 2, 1, 3)
    if layer == "qkv_gate":
        return (32, 2, 2, 2, 6, 3)
    if layer == "unpooler":
        return (32, 2, 1, 2, 1, 3)
    return (32, 4, 2, 1, 1, 3)
def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    m, n, k, layer = cfg["m"], cfg["n"], cfg["k"], cfg["layer"]
    is_router = 1 if layer == "router" else 0
    out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=x.device)
    if m == 1 and layer in state["fv"] and x.is_contiguous() and x.data_ptr() % 16 == 0:
        f = state["fv"][layer]
        if is_router:
            if n <= f[0].shape[0] and k == f[0].shape[1]:
                _get_ext().fvf_fwd(x, f[0], out, f[1])
                return out
        elif n <= f[0].shape[0] and k == f[0].shape[1]:
            _get_ext().fv_fwd(x, f[0], f[1], f[2], out, f[5], f[3], f[4])
            return out
    if layer in state["w12q"] and x.is_contiguous() and x.data_ptr() % 16 == 0 and out.data_ptr() % 16 == 0:
        for lo, hi, sk, sw, st_, q_, tb_, cnt_, n_, k_, gw_ in state["w12q"][layer]:
            if lo <= m <= hi and n == n_ and k == k_:
                _get_ext().w12q_fwd(x, st_, q_, out, cnt_, tb_, sk, sw, ((32 << 16) if hi <= 32 else 0) | (0 if gw_ == 2 else gw_ << 24))
                return out
    if m <= 32 and layer in state["w12s"]:
        r = state["w12s"][layer]
        if r[0] <= m <= r[1] and n == r[5] and k == r[6] and x.is_contiguous() and x.data_ptr() % 16 == 0:
            _get_ext().w12s_fwd(x, r[2], r[3], out, r[4], r[7])
            return out
    if m <= 32 and state["ts2"].get(layer):
        e = next((e for e in state["ts2"][layer] if e[0] <= m <= e[1]), None)
        if e is not None and n == e[3][4] and k == e[3][5] and x.is_contiguous() and x.data_ptr() % 16 == 0:
            _get_ext().ts2_fwd(x, e[3][0], out, e[3][1], e[2], e[3][2], e[3][3])
            return out
    if m <= 16 and layer in state["drn"]:
        c = next((c for lo, hi, c in _DRN_CFG[layer] if lo <= m <= hi), None)
        p = state["drn"][layer].get(c[1:]) if c is not None else None
        if p is not None and n == p[4] and k == p[5] and x.is_contiguous() and x.data_ptr() % 16 == 0:
            _get_ext().dr_fwd(x, p[0], out, p[1], c[0], p[2], p[3])
            return out
    if 9 <= m <= 32 and state["dx"]:
        p = state["dx"].get((layer, 2 if m <= 16 else 4))
        if p is not None and n == p[5] and k == p[6] and x.is_contiguous() and x.data_ptr() % 16 == 0:
            _get_ext().dx_fwd(x, p[0], out, p[1], p[4], p[2], p[3])
            return out
    if m <= 32 and layer in state["ts"]:
        c = next((c for lo, hi, c in _TS_CFG[layer] if lo <= m <= hi), None)
        p = state["ts"][layer].get(c[1:]) if c is not None else None
        if p is not None and n * k * 3 // 2 == p[0].numel() and x.is_contiguous() and x.data_ptr() % 16 == 0:
            _get_ext().ts_fwd(x, p[0], out, p[1], c[0], p[2], p[3])
            return out
    if m <= 16 and state["dr"] and m >= _DR_MIN_M.get(layer, 1):
        p = state["dr"].get((layer, 1 if m <= 8 else 2))
        if p is not None and n == p[5] and k == p[6] and x.is_contiguous() and x.data_ptr() % 16 == 0:
            _get_ext().dr_fwd(x, p[0], out, p[1], p[4], p[2], p[3])
            return out
    if 65 <= m <= 128 and layer in state["w12rs"]:
        r = state["w12rs"][layer]
        if r[0] <= m <= r[1] and n == r[6] and k == r[7] and x.is_contiguous() and x.data_ptr() % 16 == 0:
            _get_ext().w12_fwd(x, r[3], r[4], out, r[5], r[2], _W12RS_VAR)
            return out
    if m <= 128 and layer in state["gw"]:
        g = state["gw"][layer]
        c = next((c for lo, hi, c in _GW_CFG[layer] if lo <= m <= hi), None)
        if c is not None and n == g[3] and k == g[4]:
            _get_ext().gw_fwd(x.contiguous(), g[0], out, g[1], g[2], *c)
            return out
    if m <= 32 and layer in state["gwd"]:
        g = state["gwd"][layer]
        c = next((c for lo, hi, c in _GWD_CFG[layer] if lo <= m <= hi), None)
        if c is not None and n == g[5] and k == g[6]:
            _get_ext().gwd_fwd(x.contiguous(), g[0], g[1], g[2], out, g[3], g[4], *c)
            return out
    if is_router and 2 <= m <= 32 and "slr" in state and k == 8192 and n == 256:
        _get_ext().sl_router_fwd(x.contiguous(), state["pack"]["router"], out, state["slr"][0], state["slr"][1], 8, 4)
        return out
    if m <= 16 and layer in state["gvx"]:
        g = state["gvx"][layer]
        st = _GVX_CFG.get((layer, 1 if m == 1 else 8 if m <= 8 else 16))
        if st is not None and n == 18 * g[3]:
            _get_ext().gv_fwd(x.contiguous(), g[0], out, 4, 1, st, 1, g[1], g[2])
            return out
    if m <= 32:
        c = _GV_CFG.get((layer, 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32))
        g = state["gv"].get((layer, c[0])) if c else None
        if g is not None and n // 16 == g[3]:
            _get_ext().gv_fwd(x.contiguous(), g[0], out, 2 if is_router else 1, c[0], c[1], c[2], g[1], g[2])
            return out
    if is_router and "rt" in state:
        r = state["rt"]
        c = _rt_cfg(m, r[4])
        if c is not None:
            _get_ext().rt_fwd(x.contiguous(), r[0], out, r[1], r[2].get(c, r[3]), *c)
            return out
    if _WGA_MIN_M < m <= 128:
        g = state["wga"].get(layer)
        if g is not None and n == state["raw"][layer].shape[0]:
            _get_ext().wga_fwd(x.contiguous(), g[0], out, state["wga_ws"], g[1], *_WGA_CFG[layer])
            return out
    if is_router and m == 1:
        if state["sl"] and k == 8192 and n == 256:
            _get_ext().sl_router1_fwd(x.contiguous(), state["raw"]["router"], out, 2)
        else:
            _get_ext().router_gemv_fwd(x, state["raw"]["router"], out, m, k)
        return out
    if layer == "o" and m == 1 and state["sl"] and k == 1024 and n % 32 == 0:
        _get_ext().sl_fwd(x.contiguous(), state["pack"]["o"][: n // 16], out, 2, 4)
        return out
    if layer == "unpooler" and m <= 8 and state["sl"] and k == 4096 and n % 16 == 0:
        _get_ext().sl_fwd(x.contiguous(), state["pack"]["unpooler"][: n // 16], out, 1, 8)
        return out
    w12 = state["w12"].get(layer) if (_W12_ON and not is_router and m <= _W12_MAX_M) else None
    if not is_router and m >= 32 and w12 is None and (layer, m) not in _CFG_OVERRIDE:
        lt_choice = _lt_pick(state, layer, m, n, k) if m > 32 and n == state["raw"][layer].shape[0] else None
        if lt_choice is not None:
            is_tn, algo_idx = lt_choice
            w_mat = state["raw"][layer] if is_tn in (1, 3) else state["raw_t"][layer]
            _get_ext().cublaslt_fwd(x, w_mat, out, state["part"], m, n, k, is_tn, algo_idx)
            return out
        if m > 32:
            return F.linear(x, state["raw"][layer][:n], None)
    bm, ntile, nr, ksplit, gks, stages = _pick_cfg(layer, m, n, k)
    part = state["part"] if gks > 1 else out[:0]
    if gks > 1 and part.numel() < gks * m * n:
        part = state["part"] = torch.empty(gks * m * n, dtype=torch.float32, device=x.device)
    cl = 2 if (_CL_ON and 1 < gks <= 16 and torch.cuda.get_device_capability()[0] >= 9) else 0
    if w12 is not None:
        _get_ext().proj_fwd(x, w12[0], out, part, m, n, k, 0, bm, ntile, nr, ksplit, gks, stages, w12[1], w12[2],
                            1 | cl)
    else:
        _get_ext().proj_fwd(x, state["pack"][layer], out, part, m, n, k, is_router, bm, ntile, nr, ksplit, gks,
                            stages, out[:0], out[:0], cl)
    return out
