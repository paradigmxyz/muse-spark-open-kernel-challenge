"""fp4m: small-batch NVFP4 expert GEMMs reading Marlin's OWN repacked buffers (no repack, no extra weight memory).

Layout facts (checked bit-exactly on CPU in serve/tests/test_fp4m_layout.py): in Marlin's NVFP4 MoE weight
[E, K/16, 2N] int32, the 128 words of each 64-row x k16 chunk are 32 lanes x 4 words and every word is exactly one
m16n8k16 A fragment (weights as A, 8 tokens as B); scales [E, K/16, N] are lossless re-encodings of the E4M3 group
scales (fp16 bits = byte << 7 = s * 2^7); Marlin's global scale is bf16(gs) * 2^119. So GEMM1 (+SiLU*up) and GEMM2
run as two launches of one kernel on the same tensors stock Marlin uses. Activations go through the MMA as FP16
(BF16 -> FP16 is exact in range; SiLU*up is written as FP16, finer than stock's BF16); FP32 accumulation.
Used for <= MAX_TOKENS tokens on the own-align path (8-token blocks). Each token count is self-checked once against
stock Marlin on the live layer before use (outside graph capture); any failure or exception -> stock.
"""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

MAX_TOKENS = 32
TOL = 1e-2
CFG1, CFG2 = (8, 2, 1, 4), (8, 2, 1, 4)  # (warps, k16 steps per load batch, 64-row chunks, K-split cluster)
_ext = None
# OFF by default: GPU DIAG (kernel-round checks m51/m52) shows it 1.2-1.6x SLOWER than Marlin tile16 so far.
_state = {"failed": os.environ.get("MUSE_FAST_FP4M", "0") != "1", "ok": {}, "zrow": {}}

_CUDA = r"""
// fp4m: small-batch NVFP4 MoE GEMMs that read Marlin's own repacked buffers (no repack, no extra memory).
// Weights act as the MMA A operand (16 rows x k16 per 32-bit word), tokens as B (8 per block). One warp owns a
// 64-row chunk (x2 for gate+up in mode 0) over a K slice; W warps split K and reduce through shared memory.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cooperative_groups.h>
__device__ __forceinline__ uint32_t m4_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ uint32_t m4_hmul2(uint32_t a, uint32_t s) {
  __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&s));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t m4_dec(uint32_t x) { return (x & 0x80008000u) | ((x >> 3) & 0x0E000E00u); }
__device__ __forceinline__ void m4_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 m4_ld_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// one k16 step of one 64-row chunk: w = this lane's 4 words, s = its 8 scale bytes, b0/b1 = token fragments
__device__ __forceinline__ void m4_step(float (*c)[4], uint4 w, uint2 s, uint32_t b0, uint32_t b1) {
  const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t sw = j < 2 ? s.x : s.y;
    const uint32_t k0 = j & 1, k1 = 2 + (j & 1);
    const uint32_t S0 = m4_prmt(sw, 0u, k0 | 0x40u | (k0 << 8) | 0x4000u) << 7;
    const uint32_t S1 = m4_prmt(sw, 0u, k1 | 0x40u | (k1 << 8) | 0x4000u) << 7;
    const uint32_t x = wd[j];
    m4_mma(c[j], m4_hmul2(m4_dec(x << 12), S0), m4_hmul2(m4_dec(x << 4), S1), m4_hmul2(m4_dec(x << 8), S0),
           m4_hmul2(m4_dec(x), S1), b0, b1);
  }
}
// Activation order ("xperm"): within each 32-k group, lane t's B fragments for the two k16 steps are 8 contiguous
// halves: pos(k) = (k & ~31) + t * 8 + s * 4 + j for k = 32*blk + 16*s + {2t, 2t+1, 2t+8, 2t+9}[j].
__host__ __device__ __forceinline__ int m4_pos(int k) {
  const int r = k & 31, s = r >> 4, q = r & 15;
  const int t = (q & 7) >> 1, j = (q & 1) | ((q >> 3) << 1);
  return (k & ~31) + t * 8 + s * 4 + j;
}
// x bf16 [T, K] -> fp16 [T, K] in xperm order (exact in FP16 range)
__global__ void m4_perm_cast(const __nv_bfloat16* __restrict__ x, __half* __restrict__ y, int K) {
  const int row = blockIdx.x;
  for (int k = threadIdx.x; k < K; k += blockDim.x)
    y[(size_t)row * K + m4_pos(k)] = __float2half_rn(__bfloat162float(x[(size_t)row * K + k]));
}
// MODE 0: A = xperm fp16 x [*, K] (row = rid / a_div), w = w13 (N = 2I rows: gate then up), out = xperm fp16
//         [numel, I] = silu(g)*u.  MODE 1: A = xperm fp16 inter [numel, K], w = w2 (N rows), out bf16 [numel, N].
// A CTA owns CH adjacent 64-row chunks (per half in mode 0) and 1/S of K; the S CTAs of a (1,1,S) cluster split K,
// their W warps split it further; partials meet through distributed shared memory, every rank finishes a share.
template <int W, int UN, int CH, int S, int MODE>
__global__ void __launch_bounds__(W * 32) fp4m_kernel(
    const uint4* __restrict__ wq, const uint8_t* __restrict__ sq, const float* __restrict__ gs,
    const __half* __restrict__ a, int a_div, int K, int N, const __half* __restrict__ zrow,
    const int* __restrict__ sorted, const int* __restrict__ eids, const int* __restrict__ npad, int numel,
    void* __restrict__ out) {
  static_assert(UN % 2 == 0, "UN even (one uint4 of x per two k16 steps)");
  constexpr int NG = MODE == 0 ? 2 : 1;
  constexpr int NC = NG * CH;
  __shared__ float red[W][NC * 16][33];
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = (int)cluster.block_rank();
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int rt = blockIdx.x;
  const int KS = K >> 4, per = KS / (W * S), s0 = (rank * W + w) * per;
  const int RW = N >> 1;
  const int HALF = MODE == 0 ? (N >> 1) : 0;
  const int nb = __ldg(npad) >> 3;
  for (int b = blockIdx.y; b < nb; b += gridDim.y) {
    const int e = __ldg(eids + b);
    if (e < 0) continue;  // uniform across the cluster (same b)
    const int rid = __ldg(sorted + b * 8 + g);
    const __half* xr = rid < numel ? a + (size_t)(rid / a_div) * K : zrow;
    const uint4* xp = reinterpret_cast<const uint4*>(xr + (size_t)s0 * 16 + t * 8);
    const uint4* wp = wq + ((size_t)e * KS + s0) * RW + rt * (32 * CH) + lane;
    const uint2* sp = reinterpret_cast<const uint2*>(sq + ((size_t)e * KS + s0) * N + rt * (64 * CH)) + g;
    float c[NC][4][4];
#pragma unroll
    for (int q = 0; q < NC; ++q)
#pragma unroll
      for (int j = 0; j < 4; ++j) { c[q][j][0] = 0.f; c[q][j][1] = 0.f; c[q][j][2] = 0.f; c[q][j][3] = 0.f; }
    for (int s = 0; s < per; s += UN) {
      uint4 wv[UN][NC]; uint2 sv[UN][NC]; uint4 xv[UN / 2];
#pragma unroll
      for (int u = 0; u < UN; ++u) {
#pragma unroll
        for (int q = 0; q < NC; ++q) {
          const int half = q / CH, cc = q % CH;
          wv[u][q] = m4_ld_stream(wp + (size_t)(s + u) * RW + half * (HALF >> 1) + cc * 32);
          sv[u][q] = __ldg(sp + ((size_t)(s + u) * N + half * HALF + cc * 64) / 8);
        }
        if ((u & 1) == 0) xv[u / 2] = __ldg(xp + (s + u) * 2);  // step pair (s+u, s+u+1) = k32 group (s+u)/2 = +(s+u)*16 halves
      }
#pragma unroll
      for (int u = 0; u < UN; ++u) {
        const uint32_t b0 = (u & 1) ? xv[u / 2].z : xv[u / 2].x;
        const uint32_t b1 = (u & 1) ? xv[u / 2].w : xv[u / 2].y;
#pragma unroll
        for (int q = 0; q < NC; ++q) m4_step(c[q], wv[u][q], sv[u][q], b0, b1);
      }
    }
#pragma unroll
    for (int q = 0; q < NC; ++q)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[w][q * 16 + j * 4 + i][lane] = c[q][j][i];
    cluster.sync();
    const float sc = __ldg(gs + e);
    const int r0 = __ldg(sorted + b * 8 + 2 * t), r1 = __ldg(sorted + b * 8 + 2 * t + 1);
#pragma unroll
    for (int cc = 0; cc < CH; ++cc)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int item = cc * 4 + j;
      if ((item % S) != rank || ((item / S) % W) != w) continue;
      float v[NG][4];
#pragma unroll
      for (int h = 0; h < NG; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int q = h * CH + cc;
          float acc = 0.f;
#pragma unroll
          for (int rr = 0; rr < S; ++rr) {
            float (*rd)[NC * 16][33] = cluster.map_shared_rank(red, rr);
#pragma unroll
            for (int ww = 0; ww < W; ++ww) acc += rd[ww][q * 16 + j * 4 + i][lane];
          }
          v[h][i] = acc * sc;
        }
      const int n0 = rt * (64 * CH) + cc * 64 + j * 16 + g, n1 = n0 + 8;
      if (MODE == 0) {
        __half* o = reinterpret_cast<__half*>(out);
        const int I = N >> 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = (i & 1) ? r1 : r0, n = (i & 2) ? n1 : n0;
          if (r < numel) {
            const float gt = v[0][i], up = v[NG - 1][i];
            o[(size_t)r * I + m4_pos(n)] = __float2half_rn(gt / (1.f + __expf(-gt)) * up);
          }
        }
      } else {
        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = (i & 1) ? r1 : r0, n = (i & 2) ? n1 : n0;
          if (r < numel) o[(size_t)r * N + n] = __float2bfloat16(v[0][i]);
        }
      }
    }
    cluster.sync();  // remote reads done before the next block overwrites red
  }
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
template <int W, int UN, int CH, int S, int MODE>
static int m4_launch(dim3 grid, torch::Tensor& wq, torch::Tensor& sq, torch::Tensor& gs, torch::Tensor& a, int a_div, int K,
                     int N, torch::Tensor& zrow, torch::Tensor& sorted, torch::Tensor& eids, torch::Tensor& npad, int numel,
                     torch::Tensor& out) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = dim3(W * 32); cfg.dynamicSmemBytes = 0; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = S;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaError_t err = cudaLaunchKernelEx(&cfg, fp4m_kernel<W, UN, CH, S, MODE>,
      reinterpret_cast<const uint4*>(wq.data_ptr()), reinterpret_cast<const uint8_t*>(sq.data_ptr()),
      (const float*)gs.data_ptr<float>(), reinterpret_cast<const __half*>(a.data_ptr()), a_div, K, N,
      reinterpret_cast<const __half*>(zrow.data_ptr()), (const int*)sorted.data_ptr<int>(), (const int*)eids.data_ptr<int>(),
      (const int*)npad.data_ptr<int>(), numel, out.data_ptr());
  return err == cudaSuccess && cudaGetLastError() == cudaSuccess ? 0 : 1;
}
// returns 0 ok, 1 launch error, 2 bad shapes/dtypes, 3 no instance
int64_t fp4m_moe(torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor a, int64_t a_div, torch::Tensor zrow,
                 torch::Tensor sorted, torch::Tensor eids, torch::Tensor npad, int64_t numel, torch::Tensor out,
                 int64_t N, int64_t mode, int64_t W, int64_t UN, int64_t CH, int64_t S, int64_t GY) {
  const int K = a.size(1);
  if (K % (16 * W * UN * S) != 0 || N % (128 * CH) != 0 || zrow.numel() < K) return 2;
  if (a.scalar_type() != torch::kHalf || !a.is_contiguous() || !wq.is_contiguous() || !sq.is_contiguous()) return 2;
  if (out.scalar_type() != (mode == 0 ? torch::kHalf : torch::kBFloat16)) return 2;
  dim3 grid((unsigned)(mode == 0 ? N / (128 * CH) : N / (64 * CH)), (unsigned)GY, (unsigned)S);
#define L(w_, u_, c_, s_, m_) if (W == w_ && UN == u_ && CH == c_ && S == s_ && mode == m_) return m4_launch<w_, u_, c_, s_, m_>(grid, wq, sq, gs, a, (int)a_div, K, (int)N, zrow, sorted, eids, npad, (int)numel, out);
#define LM(w_, u_, c_, s_) L(w_, u_, c_, s_, 0) L(w_, u_, c_, s_, 1)
  LM(4, 2, 1, 2) LM(4, 2, 1, 4) LM(8, 2, 1, 2) LM(8, 2, 1, 4) LM(4, 4, 1, 4) LM(8, 2, 1, 1) L(4, 2, 2, 4, 1)
#undef LM
#undef L
  return 3;
}
// x bf16 [T, K] -> fp16 [T, K] in xperm order
int64_t fp4m_perm_cast(torch::Tensor x, torch::Tensor y) {
  if (x.scalar_type() != torch::kBFloat16 || y.scalar_type() != torch::kHalf || !x.is_contiguous() || !y.is_contiguous()) return 2;
  const int T = x.size(0), K = x.size(1);
  if (K % 32 || T == 0) return T == 0 ? 0 : 2;
  m4_perm_cast<<<T, 256, 0, at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                                              reinterpret_cast<__half*>(y.data_ptr()), K);
  return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
"""
_CPP = r"""
int64_t fp4m_moe(torch::Tensor wq, torch::Tensor sq, torch::Tensor gs, torch::Tensor a, int64_t a_div, torch::Tensor zrow,
                 torch::Tensor sorted, torch::Tensor eids, torch::Tensor npad, int64_t numel, torch::Tensor out,
                 int64_t N, int64_t mode, int64_t W, int64_t UN, int64_t CH, int64_t S, int64_t GY);
int64_t fp4m_perm_cast(torch::Tensor x, torch::Tensor y);
"""


def _get_ext():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline

        _ext = load_inline(name="muse_fp4m_v3", cpp_sources=_CPP, cuda_sources=_CUDA, functions=["fp4m_moe", "fp4m_perm_cast"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _ext


def wanted(num_tokens: int, layer) -> bool:
    """Shape gate (python ints only). True -> caller aligns with 8-token blocks and calls expert_outputs."""
    if _state["failed"] or not (0 < num_tokens <= MAX_TOKENS):
        return False
    if _state["ok"].get(num_tokens) is False:
        return False
    if torch.cuda.is_current_stream_capturing() and num_tokens not in _state["ok"]:
        return False
    return getattr(layer, "_muse_fp4m_ok", None) is not False


def _layer_consts(layer):
    c = getattr(layer, "_muse_fp4m", None)
    if c is None:
        w13, w2 = layer.w13_weight, layer.w2_weight
        e, ks1, n1x2 = w13.shape
        _, ks2, n2x2 = w2.shape
        s13, s2 = layer.w13_weight_scale, layer.w2_weight_scale
        ok = (w13.dtype == torch.int32 and w2.dtype == torch.int32 and w13.is_contiguous() and w2.is_contiguous()
              and s13.is_contiguous() and s2.is_contiguous() and s13.element_size() == 1 and s2.element_size() == 1
              and tuple(s13.shape) == (e, ks1, n1x2 // 2) and tuple(s2.shape) == (e, ks2, n2x2 // 2)
              and layer.w13_weight_scale_2.numel() == e and layer.w2_weight_scale_2.numel() == e
              and n1x2 // 2 == 2 * ks2 * 16 and ks1 * 16 == n2x2 // 2)
        if not ok:
            layer._muse_fp4m_ok = False
            return None
        c = {"s13": s13.view(torch.uint8), "s2": s2.view(torch.uint8),
             "gs13": (layer.w13_weight_scale_2.float().reshape(-1) * 2.0 ** -112).contiguous(),
             "gs2": (layer.w2_weight_scale_2.float().reshape(-1) * 2.0 ** -112).contiguous(),
             "n1": n1x2 // 2, "n2": n2x2 // 2}
        layer._muse_fp4m = c
    return c


def _ours(layer, c, hidden_states, sorted_ids, eids, npad, topk):
    ext = _get_ext()
    dev = hidden_states.device
    tokens, h = hidden_states.shape
    numel = tokens * topk
    inter_n = c["n1"] // 2
    z = _state["zrow"].get(dev)
    if z is None or z.numel() < max(h, inter_n):
        z = torch.zeros(max(h, inter_n, 8192), dtype=torch.float16, device=dev)
        _state["zrow"][dev] = z
    gy = eids.numel()
    x16 = torch.empty(hidden_states.shape, dtype=torch.float16, device=dev)
    r0 = ext.fp4m_perm_cast(hidden_states.contiguous(), x16)
    if r0:
        raise RuntimeError(f"fp4m perm cast code {r0}")
    inter = torch.empty((numel, inter_n), dtype=torch.float16, device=dev)
    out = torch.empty((numel, c["n2"]), dtype=torch.bfloat16, device=dev)
    r1 = ext.fp4m_moe(layer.w13_weight, c["s13"], c["gs13"], x16, topk, z, sorted_ids, eids, npad, numel, inter,
                      c["n1"], 0, *CFG1, gy)
    r2 = ext.fp4m_moe(layer.w2_weight, c["s2"], c["gs2"], inter, 1, z, sorted_ids, eids, npad, numel, out,
                      c["n2"], 1, *CFG2, gy)
    if r1 or r2:
        raise RuntimeError(f"fp4m launch codes {r1} {r2}")
    return out.view(tokens, topk, c["n2"])


def expert_outputs(layer, hidden_states, sorted_ids, eids, npad, topk, local_topk_ids, stock):
    """-> [tokens, topk, H] bf16 like the Marlin path (non-local slots unwritten). stock() runs Marlin on the same
    alignment (8-token blocks)."""
    tokens = hidden_states.shape[0]
    try:
        c = _layer_consts(layer)
        if c is None:
            return stock()
        if tokens in _state["ok"]:
            return _ours(layer, c, hidden_states, sorted_ids, eids, npad, topk)
        if torch.cuda.is_current_stream_capturing():
            return stock()
        ref = stock()
        mine = _ours(layer, c, hidden_states, sorted_ids, eids, npad, topk)
        m = (local_topk_ids >= 0).reshape(tokens, topk, 1)
        r = torch.where(m, ref.float(), 0.0)
        o = torch.where(m, mine.float(), 0.0)
        err = float((o - r).norm() / r.norm().clamp(min=1e-30))
        good = bool(torch.isfinite(o).all()) and err < TOL
        _state["ok"][tokens] = good
        logger.info("muse fast moe fp4m: tokens=%d rel err vs Marlin %.2e -> %s", tokens, err,
                    "on" if good else "OFF (stock)")
        return ref
    except Exception as ex:  # noqa: BLE001
        _state["failed"] = True
        logger.warning("muse fast moe fp4m disabled: %s", ex)
        return stock()
