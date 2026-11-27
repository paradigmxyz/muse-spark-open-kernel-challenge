"""Muse Spark routed experts at verify sizes on Hopper: a W4A16 grouped GEMM that reads
Marlin's packed NVFP4 layout directly (no second copy of the weights), dequantizes into
registers (TMA bulk-copy pipeline, mma.sync BF16), fuses silu into the first GEMM and the
post-expert norm and weighted sum into one kernel. It replaces the Marlin path for up to
MAX_TOKENS tokens; Marlin stays for larger batches and as the fallback.

Rounding points match Marlin's: BF16 gate/up activations after silu, FP32 accumulation,
BF16 output. Unlike Marlin, gate and up use their own global scales.
"""

import logging
import tempfile
import time

import torch
from torch.utils.cpp_extension import load_inline

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Marlin's layout costs us 4x the shared-memory reads of our own, so the kernel only wins from
# about 128 tokens up (measured 1.34-1.39x at 128-256, 0.75-0.95x below).
MIN_TOKENS = 128
MAX_TOKENS = 256
LOCAL_EXPERTS = 32
TOPK = 8
NORM_EPS = 1e-8
# The dequant forms e2m1 * 2^-126 and s * 2^118 (Marlin's byte: bf16 bits = (byte << 4) + 223 << 7),
# so the product is e2m1 * s * 2^-8; the 2^8 is folded into the global scale.
ACC_SCALE = 2.0 ** 8

CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Marlin's scale byte is the high byte of fp16(s * 2^7); bf16 bits of s * 2^118 are (byte << 4) + SCALE_BIAS.
#define SCALE_BIAS (223 << 7)
#define TILE_BYTES 512     // one Marlin 16(k) x 64(n) tile: 128 int32
#define SROW_BYTES 64      // one k16 row of scales for a 64-row n tile
#define KT_PER_STAGE 16    // a stage is k256
#define XS 528             // token row stride in a stage: 256 bf16 + 16 B pad

// ---------------------------------------------------------------------------------------
// Routing: one block. Pairs p = token * topk + slot whose expert is local are sorted by
// expert; items[w] = (local expert, first sorted position, count), expert -1 past the end.
__global__ void route_kernel(const int* __restrict__ ids, int P, int lstart, int lcount, int tile,
                             int max_items, int* __restrict__ sorted_pair, int* __restrict__ pos_of_pair,
                             int* __restrict__ items, int* __restrict__ meta, int* __restrict__ rank_buf) {
  __shared__ int cnt[256];
  __shared__ int off[257];
  __shared__ int ioff[257];
  const int tid = threadIdx.x;
  for (int i = tid; i < 256; i += blockDim.x) cnt[i] = 0;
  __syncthreads();
  for (int p = tid; p < P; p += blockDim.x) {
    const int e = ids[p] - lstart;
    int r = -1;
    if (e >= 0 && e < lcount) r = atomicAdd(&cnt[e], 1);
    rank_buf[p] = r;
  }
  __syncthreads();
  if (tid == 0) {
    int o = 0, io = 0;
    for (int e = 0; e < lcount; ++e) {
      off[e] = o;
      ioff[e] = io;
      o += cnt[e];
      io += (cnt[e] + tile - 1) / tile;
    }
    off[lcount] = o;
    ioff[lcount] = io;
    meta[0] = o;
    meta[1] = io;
  }
  __syncthreads();
  const int n_items = ioff[lcount];
  for (int w = tid; w < max_items; w += blockDim.x) {
    int ex = -1, st = 0, c = 0;
    if (w < n_items) {
      int lo = 0, hi = lcount - 1;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (ioff[mid] <= w) lo = mid; else hi = mid - 1;
      }
      ex = lo;
      const int j = w - ioff[ex];
      st = off[ex] + j * tile;
      c = min(tile, cnt[ex] - j * tile);
    }
    items[3 * w] = ex;
    items[3 * w + 1] = st;
    items[3 * w + 2] = c;
  }
  for (int p = tid; p < P; p += blockDim.x) {
    const int r = rank_buf[p];
    int pos = -1;
    if (r >= 0) {
      pos = off[ids[p] - lstart] + r;
      sorted_pair[pos] = p;
    }
    pos_of_pair[p] = pos;
  }
}

// ---------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(smem_addr(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(smem_addr(dst)), "l"(src), "r"(bytes), "r"(smem_addr(bar)) : "memory");
}
__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// Marlin word q -> the A-fragment register r: nibbles (r', r' + 4) with r' = {0, 2, 1, 3}[r],
// each E2M1 code placed as bf16 sign at 15 and magnitude at 8..6 (value e2m1 * 2^-126).
__device__ __forceinline__ uint32_t frag_bits(uint32_t q, int rp) {
  const uint32_t v = q >> (4 * rp);
  return ((v & 0x00080008u) << 12) | ((v & 0x00070007u) << 6);
}

// A stage: for each of NTILES n tiles, 16 Marlin tiles (one per k16) and 16 rows of 64 scale
// bytes, then the item's token rows.
template <int MAXG, int STAGES, int NTILES>
struct GemmSmem {
  static constexpr int T = 8 * MAXG;
  static constexpr int W_OFF = 0;
  static constexpr int W_PER_TILE = KT_PER_STAGE * TILE_BYTES;   // 8 KB
  static constexpr int S_OFF = W_OFF + NTILES * W_PER_TILE;
  static constexpr int S_PER_TILE = KT_PER_STAGE * SROW_BYTES;   // 1 KB
  static constexpr int X_OFF = S_OFF + NTILES * S_PER_TILE;
  static constexpr int STAGE = X_OFF + T * XS;
  static constexpr int BAR_OFF = STAGES * STAGE;
  static constexpr int TOTAL = BAR_OFF + STAGES * 8;
};

// W4A16 grouped GEMM on Marlin's packed layout. A block: 4 warps, warp w owns n16 sub-tile w of
// the block's 64-row n tile(s), for one work item (<= 8 MAXG tokens of one expert), over K / splits.
// ACT (gemm1): the block owns gate tile nt and up tile nt + N/128 (same features) and writes
// silu(gate) * up as BF16 [rows, N/2]. Otherwise FP32 partials [splits, rows, N].
template <int MAXG, int STAGES, bool GATHER, bool ACT>
__global__ void __launch_bounds__(128) w4_marlin_kernel(
    const __nv_bfloat16* __restrict__ X, int ldx, const int* __restrict__ sorted_pair, int topk,
    const int* __restrict__ items, const uint8_t* __restrict__ Wm, const uint8_t* __restrict__ Sm,
    const float* __restrict__ gsc, int lstart, void* __restrict__ out, int N, int K, int splits,
    long long split_stride) {
  constexpr int NTILES = ACT ? 2 : 1;
  using L = GemmSmem<MAXG, STAGES, NTILES>;
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(smem + L::BAR_OFF);
  __shared__ int xrow_s[8 * MAXG];

  const int item = blockIdx.x;
  const int e = items[3 * item];
  if (e < 0) return;
  const int start = items[3 * item + 1];
  const int cnt = items[3 * item + 2];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tq = lane & 3;
  const int KT = K >> 4;                       // k16 tiles
  const int NT = N >> 6;                       // 64-row n tiles
  const int ge = e + lstart;
  const int sp = blockIdx.z;
  const int nstages = (KT / KT_PER_STAGE) / splits;
  const int kt0 = sp * nstages * KT_PER_STAGE;
  // Tile columns handled by this block: nt (and the up tile nt + N/128 under ACT).
  const int nt_base = blockIdx.y;
  const uint8_t* wexp = Wm + (size_t)ge * KT * N * 8;      // K/16 tiles-rows x 2N words x 4 B
  const uint8_t* sexp = Sm + (size_t)ge * KT * N;          // K/16 rows x N bytes
  const uint32_t stage_bytes = NTILES * (L::W_PER_TILE + L::S_PER_TILE) + cnt * 512;

  if (tid < cnt) {
    const int si = start + tid;
    xrow_s[tid] = GATHER ? sorted_pair[si] / topk : si;
  }
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < STAGES; ++i) mbar_init(&bar[i], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  // Copies for stage i into slot st: threads 0..NTILES*16-1 weights, next NTILES*16 scales, then rows.
  auto issue = [&](int i, int st) {
    uint8_t* base = smem + st * L::STAGE;
    if (tid == 0) mbar_expect_tx(&bar[st], stage_bytes);
    const int kt_first = kt0 + i * KT_PER_STAGE;
    if (tid < NTILES * KT_PER_STAGE) {
      const int tile = tid / KT_PER_STAGE, kt = tid % KT_PER_STAGE;
      const int nt = nt_base + tile * (N >> 7);
      bulk_g2s(base + L::W_OFF + tile * L::W_PER_TILE + kt * TILE_BYTES,
               wexp + ((size_t)(kt_first + kt) * N * 8) + (size_t)nt * TILE_BYTES, TILE_BYTES, &bar[st]);
    } else if (tid < 2 * NTILES * KT_PER_STAGE) {
      const int t2 = tid - NTILES * KT_PER_STAGE;
      const int tile = t2 / KT_PER_STAGE, kt = t2 % KT_PER_STAGE;
      const int nt = nt_base + tile * (N >> 7);
      bulk_g2s(base + L::S_OFF + tile * L::S_PER_TILE + kt * SROW_BYTES,
               sexp + (size_t)(kt_first + kt) * N + (size_t)nt * 64, SROW_BYTES, &bar[st]);
    } else {
      for (int t = tid - 2 * NTILES * KT_PER_STAGE; t < cnt; t += 128 - 2 * NTILES * KT_PER_STAGE)
        bulk_g2s(base + L::X_OFF + t * XS, X + (size_t)xrow_s[t] * ldx + (size_t)kt_first * 16, 512, &bar[st]);
    }
  };
#pragma unroll
  for (int i = 0; i < STAGES; ++i)
    if (i < nstages) issue(i, i);

  // Scale byte columns of this lane's rows (g, g + 8) within the 64-byte row: Marlin permutes
  // p = 8 (n % 8) + n / 8, then swaps positions 1 and 2 in every group of 4.
  int scol[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int p = 8 * g + 2 * warp + h;
    const int low = p & 3;
    scol[h] = (p & ~3) | (low == 1 ? 2 : low == 2 ? 1 : low);
  }

  const int ngroups = (cnt + 7) >> 3;
  float acc[NTILES][MAXG][4];
#pragma unroll
  for (int tl = 0; tl < NTILES; ++tl)
#pragma unroll
    for (int G = 0; G < MAXG; ++G) acc[tl][G][0] = acc[tl][G][1] = acc[tl][G][2] = acc[tl][G][3] = 0.f;

  for (int i = 0; i < nstages; ++i) {
    const int st = i % STAGES;
    mbar_wait(&bar[st], (i / STAGES) & 1);
    const uint8_t* base = smem + st * L::STAGE;
    const uint8_t* xs = base + L::X_OFF + g * XS + 4 * tq;
#pragma unroll 4
    for (int kt = 0; kt < KT_PER_STAGE; ++kt) {
      uint32_t a[NTILES][4];
#pragma unroll
      for (int tl = 0; tl < NTILES; ++tl) {
        // This lane's word for sub-tile `warp` (a 4-byte read with 4-way bank conflicts beat
        // the conflict-free 16-byte read of all four sub-tiles: 4x less shared-memory traffic).
        const uint32_t q = *reinterpret_cast<const uint32_t*>(base + L::W_OFF + tl * L::W_PER_TILE + kt * TILE_BYTES + (g * 4 + tq) * 16 + warp * 4);
        const uint8_t* srow = base + L::S_OFF + tl * L::S_PER_TILE + kt * SROW_BYTES;
        uint32_t s_lo = ((uint32_t)srow[scol[0]] << 4) + SCALE_BIAS;
        uint32_t s_hi = ((uint32_t)srow[scol[1]] << 4) + SCALE_BIAS;
        s_lo |= s_lo << 16;
        s_hi |= s_hi << 16;
        a[tl][0] = bf16x2_mul(frag_bits(q, 0), s_lo);
        a[tl][1] = bf16x2_mul(frag_bits(q, 2), s_hi);
        a[tl][2] = bf16x2_mul(frag_bits(q, 1), s_lo);
        a[tl][3] = bf16x2_mul(frag_bits(q, 3), s_hi);
      }
#pragma unroll
      for (int G = 0; G < MAXG; ++G) {
        if (G < ngroups) {
          const uint8_t* xp = xs + G * 8 * XS + kt * 32;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xp);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xp + 16);
#pragma unroll
          for (int tl = 0; tl < NTILES; ++tl) mma_bf16(acc[tl][G], a[tl], b0, b1);
        }
      }
    }
    __syncthreads();  // every warp is done with slot st
    if (i + STAGES < nstages) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      issue(i + STAGES, st);
    }
  }

  if (ACT) {
    const float gs_gate = gsc[2 * ge], gs_up = gsc[2 * ge + 1];
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
    const int I = N >> 1;
#pragma unroll
    for (int G = 0; G < MAXG; ++G) {
      if (G < ngroups) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int f = nt_base * 64 + warp * 16 + g + 8 * (i >> 1);
          const int tp = G * 8 + 2 * tq + (i & 1);
          if (tp < cnt) {
            const float gv = acc[0][G][i] * gs_gate, uv = acc[1][G][i] * gs_up;
            o[(size_t)(start + tp) * I + f] = __float2bfloat16_rn(gv / (1.f + __expf(-gv)) * uv);
          }
        }
      }
    }
  } else {
    const float gs = gsc[ge];
    float* o = reinterpret_cast<float*>(out) + (size_t)sp * split_stride;
#pragma unroll
    for (int G = 0; G < MAXG; ++G) {
      if (G < ngroups) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int n = nt_base * 64 + warp * 16 + g + 8 * (i >> 1);
          const int tp = G * 8 + 2 * tq + (i & 1);
          if (tp < cnt) o[(size_t)(start + tp) * N + n] = acc[0][G][i] * gs;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------
// out[t] = sum over t's local slots j of w[t, j] * rmsnorm(y_j * post_norm_w), post_norm_w the combined weight.
// One block of 256 threads per token, 16 features each (H = 4096). Two passes over the
// slots (sums of squares, then the weighted sum) with one block reduction between.
__global__ void __launch_bounds__(256) norm_kernel(const float* __restrict__ P2, int splits,
    long long split_stride, const int* __restrict__ pos_of_pair, const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* __restrict__ out) {
  constexpr int H = 4096, EPT = 16, TOPK = 8;
  __shared__ float red[8][TOPK];
  const int t = blockIdx.x;
  const int base = threadIdx.x * EPT;
  int pos[TOPK];
#pragma unroll
  for (int j = 0; j < TOPK; ++j) pos[j] = pos_of_pair[t * TOPK + j];
  float wv[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) wv[i] = __bfloat162float(pw[base + i]);

  auto load = [&](int p, float* z) {
#pragma unroll
    for (int i = 0; i < EPT; i += 4) {
      float4 v = *reinterpret_cast<const float4*>(P2 + (size_t)p * H + base + i);
      for (int s = 1; s < splits; ++s) {
        const float4 v2 = *reinterpret_cast<const float4*>(P2 + s * split_stride + (size_t)p * H + base + i);
        v.x += v2.x; v.y += v2.y; v.z += v2.z; v.w += v2.w;
      }
      z[i] = v.x * wv[i]; z[i + 1] = v.y * wv[i + 1]; z[i + 2] = v.z * wv[i + 2]; z[i + 3] = v.w * wv[i + 3];
    }
  };

  float ss[TOPK];
#pragma unroll
  for (int j = 0; j < TOPK; ++j) {
    ss[j] = 0.f;
    if (pos[j] >= 0) {
      float z[EPT];
      load(pos[j], z);
#pragma unroll
      for (int i = 0; i < EPT; ++i) ss[j] += z[i] * z[i];
    }
  }
#pragma unroll
  for (int j = 0; j < TOPK; ++j) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], o);
  }
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int j = 0; j < TOPK; ++j) red[threadIdx.x >> 5][j] = ss[j];
  }
  __syncthreads();

  float acc[EPT];
#pragma unroll
  for (int i = 0; i < EPT; ++i) acc[i] = 0.f;
#pragma unroll
  for (int j = 0; j < TOPK; ++j) {
    if (pos[j] >= 0) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += red[w][j];
      const float scale = tw[t * TOPK + j] * rsqrtf(tot / H + 1e-8f);
      float z[EPT];
      load(pos[j], z);
#pragma unroll
      for (int i = 0; i < EPT; ++i) acc[i] += scale * z[i];
    }
  }
  __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * H + base);
#pragma unroll
  for (int i = 0; i < EPT; i += 2) dst[i / 2] = __floats2bfloat162_rn(acc[i], acc[i + 1]);
}

// ---------------------------------------------------------------------------------------
std::vector<at::Tensor> route(at::Tensor ids, int64_t lstart, int64_t lcount, int64_t tile, int64_t max_items) {
  const int P = ids.numel();
  auto opt = ids.options().dtype(at::kInt);
  auto sorted_pair = at::empty({P}, opt);
  auto pos_of_pair = at::empty({P}, opt);
  auto items = at::empty({max_items * 3}, opt);
  auto meta = at::empty({4}, opt);
  auto rank_buf = at::empty({P}, opt);
  auto stream = at::cuda::getCurrentCUDAStream();
  route_kernel<<<1, 1024, 0, stream>>>(ids.data_ptr<int>(), P, lstart, lcount, tile, max_items,
      sorted_pair.data_ptr<int>(), pos_of_pair.data_ptr<int>(), items.data_ptr<int>(), meta.data_ptr<int>(),
      rank_buf.data_ptr<int>());
  return {sorted_pair, pos_of_pair, items, meta};
}

// mode 1: gemm1 (gathered rows, fused activation, BF16 [rows, N / 2]);
// mode 2: gemm2 (sorted rows, FP32 partials [splits, rows, N]).
at::Tensor gemm(at::Tensor X, at::Tensor sorted_pair, int64_t topk, at::Tensor items, int64_t max_items,
                at::Tensor Wm, at::Tensor Sm, at::Tensor gsc, int64_t lstart, int64_t N, int64_t K,
                int64_t rows, int64_t maxg, int64_t stages, int64_t splits, int64_t mode) {
  at::Tensor out = mode == 1 ? at::empty({rows, N / 2}, X.options())
                             : at::empty({splits, rows, N}, X.options().dtype(at::kFloat));
  // ACT: a block covers a gate tile and its up tile, so N / 128 column blocks.
  dim3 grid(max_items, mode == 1 ? N / 128 : N / 64, splits);
  const long long stride = rows * N;
  auto stream = at::cuda::getCurrentCUDAStream();
  const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr<at::BFloat16>());
  const uint8_t* w = reinterpret_cast<const uint8_t*>(Wm.data_ptr());
  const uint8_t* sc = reinterpret_cast<const uint8_t*>(Sm.data_ptr());
#define LAUNCH(MG, ST, GA, AC) do { \
    auto kern = w4_marlin_kernel<MG, ST, GA, AC>; \
    const int bytes = GemmSmem<MG, ST, (AC) ? 2 : 1>::TOTAL; \
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); \
    kern<<<grid, 128, bytes, stream>>>(x, X.size(1), sorted_pair.data_ptr<int>(), topk, \
        items.data_ptr<int>(), w, sc, gsc.data_ptr<float>(), lstart, out.data_ptr(), N, K, splits, stride); \
  } while (0)
#define DS(MG, GA, AC) if (stages == 2) LAUNCH(MG, 2, GA, AC); else if (stages == 3) LAUNCH(MG, 3, GA, AC); else LAUNCH(MG, 4, GA, AC);
#define DISPATCH(GA, AC) if (maxg == 1) { DS(1, GA, AC) } else if (maxg == 2) { DS(2, GA, AC) } else { DS(4, GA, AC) }
  if (mode == 1) { DISPATCH(true, true) } else { DISPATCH(false, false) }
  return out;
}

at::Tensor norm(at::Tensor P2, at::Tensor pos_of_pair, at::Tensor tw, at::Tensor pw, int64_t M) {
  const int splits = P2.size(0), rows = P2.size(1);
  auto out = at::empty({M, 4096}, pw.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  norm_kernel<<<M, 256, 0, stream>>>(P2.data_ptr<float>(), splits, (long long)rows * 4096,
      pos_of_pair.data_ptr<int>(), tw.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  return out;
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
std::vector<at::Tensor> route(at::Tensor ids, int64_t lstart, int64_t lcount, int64_t tile, int64_t max_items);
at::Tensor gemm(at::Tensor X, at::Tensor sorted_pair, int64_t topk, at::Tensor items, int64_t max_items,
                at::Tensor Wp, at::Tensor Sp, at::Tensor gsc, int64_t lstart, int64_t N, int64_t K,
                int64_t rows, int64_t maxg, int64_t stages, int64_t splits, int64_t mode);
at::Tensor norm(at::Tensor P2, at::Tensor pos_of_pair, at::Tensor tw, at::Tensor pw, int64_t M);
"""

_ext = None
_ext_failed = False
# Every layer has the same shapes, so one autotune serves them all.
_SHARED_PLAN = None
AUTOTUNE_BUDGET_S = 30


def _module():
    global _ext, _ext_failed
    if _ext is None and not _ext_failed:
        try:
            t0 = time.time()
            # A fresh build directory: torch's build lock has no timeout, so a stale lock
            # from a killed process would hang every rank.
            build_dir = tempfile.mkdtemp(prefix="muse_w4a16_jit_")
            _ext = load_inline(
                name="muse_spark_w4a16_jit",
                build_directory=build_dir,
                cpp_sources=CPP_SRC,
                cuda_sources=CUDA_SRC,
                functions=["route", "gemm", "norm"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                verbose=False,
            )
            logger.info("muse_spark_w4a16_jit built in %.0f s", time.time() - t0)
        except Exception as ex:
            _ext_failed = True
            logger.warning("muse_spark_w4a16_jit unavailable, keeping Marlin: %s", ex)
    return _ext


def available() -> bool:
    # Built for sm_90a (TMA bulk copies, mma.sync bf16); other GPUs keep Marlin.
    if not (envs.SGLANG_MUSE_SPARK_W4A16_JIT.get() and torch.cuda.is_available()):
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    return _module() is not None


SHAPES = (1, 8, 16, 32, 128, 256)
CANDIDATES = [(mg, st, sp) for mg in (1, 2, 4) for st in (2, 3, 4) for sp in (1, 2, 4)]
DEFAULT_PLAN = {1: (2, 4, 2), 8: (1, 2, 4), 16: (1, 2, 4), 32: (2, 2, 4), 128: (2, 2, 1), 256: (4, 2, 1)}


def _run(x, ids, tw, state, lstart, lcount, plan):
    ext = _module()
    m, topk = ids.shape
    p = m * topk
    maxg, stages, s2 = plan
    tile = 8 * maxg
    max_items = min(p, p // tile + min(lcount, p))
    sorted_pair, pos_of_pair, items, meta = ext.route(ids, lstart, lcount, tile, max_items)
    inter = ext.gemm(x, sorted_pair, topk, items, max_items, state["w13"], state["s13"], state["gs13"],
                     lstart, state["n13"], state["h"], p, maxg, stages, 1, 1)
    p2 = ext.gemm(inter, sorted_pair, topk, items, max_items, state["w2"], state["s2"], state["gs2"],
                  lstart, state["n2"], state["i"], p, maxg, stages, s2, 2)
    return ext.norm(p2, pos_of_pair, tw, state["pw"], m)


def _synthetic(bs, device, gen):
    """Synthetic routing for timing: top-8 of uniform scores plus heavy-tailed expert popularity,
    rotated so this rank holds the busiest experts."""
    x = torch.randn((bs, 4096), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    z = torch.randn((256,), generator=gen, device=device)
    u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = ((ids - 32 * pairs.argmax()) % 256).to(torch.int32)
    tw = (routed.values / routed.values.sum(-1, keepdim=True)).float()
    return x, ids, tw


def _autotune(state, device):
    import time
    t0 = time.time()
    gen = torch.Generator(device=device).manual_seed(1234)
    flush = torch.empty(128 << 20, dtype=torch.uint8, device=device)
    plan = dict(DEFAULT_PLAN)
    logger.info("autotune: bs  (maxg, stages, s2)  median us")
    for bs in SHAPES:
        inputs = [_synthetic(bs, device, gen) for _ in range(3)]
        best = None
        rows = []
        for cand in CANDIDATES:
            mg, st, sp = cand
            if sp > 1 and bs > 32:
                continue
            try:
                for x, ids, tw in inputs:
                    _run(x, ids, tw, state, 0, 32, cand)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                x, ids, tw = inputs[0]
                with torch.cuda.graph(g):
                    out = _run(x, ids, tw, state, 0, 32, cand)
                times = []
                for _ in range(15):
                    flush.fill_(1)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    g.replay()
                    e1.record()
                    torch.cuda.synchronize()
                    times.append(e0.elapsed_time(e1) * 1000)
                times.sort()
                med = times[len(times) // 2]
            except Exception as ex:  # a config that can't launch
                logger.info(f"  bs {bs} {cand} failed: {type(ex).__name__}: {str(ex)[:80]}")
                continue
            rows.append((med, cand))
            if best is None or med < best[0]:
                best = (med, cand)
        rows.sort()
        if best is None:  # every candidate failed for this shape: keep the default
            continue
        logger.info("  bs %4d: best %s %.1f us", bs, best[1], best[0])
        plan[bs] = best[1]
        if time.time() - t0 > AUTOTUNE_BUDGET_S:
            logger.info("autotune: out of time, keeping defaults for the rest")
            break
    logger.info(f"autotune: {time.time() - t0:.0f} s; plan {plan}")
    return plan


def _plan_for(plan, m):
    for bs in SHAPES:
        if m <= bs:
            return plan[bs]
    return plan[256]



class MuseW4A16Experts:
    """One layer's experts in Marlin's layout (shared with the Marlin path) and the plan."""

    def __init__(self, *, w13_marlin, w13_scale_marlin, w13_gs2, w2_marlin, w2_scale_marlin, w2_gs, autotune):
        """w13_marlin int32 [E, H/16, 2*2I], w13_scale_marlin [E, H/16, 2I] (any 1-byte dtype),
        w13_gs2 float32 [E, 2] (gate, up; the raw HF global scales), w2 likewise, w2_gs [E]."""
        assert w13_marlin.shape[0] == LOCAL_EXPERTS and tuple(w13_gs2.shape) == (LOCAL_EXPERTS, 2)
        # The norm kernel is built for H = 4096 and split-K up to 4 needs K/256 divisible by 4.
        assert w2_marlin.shape[2] // 2 == 4096 and (w13_marlin.shape[1] * 16) % 1024 == 0 and (w2_marlin.shape[1] * 16) % 1024 == 0
        _module()
        n13 = w13_marlin.shape[2] // 2
        h = w13_marlin.shape[1] * 16
        n2 = w2_marlin.shape[2] // 2
        i_dim = w2_marlin.shape[1] * 16
        self.state = {
            "w13": w13_marlin.view(torch.int32), "s13": w13_scale_marlin.view(torch.uint8),
            "gs13": (w13_gs2.float() * ACC_SCALE).contiguous(),
            "w2": w2_marlin.view(torch.int32), "s2": w2_scale_marlin.view(torch.uint8),
            "gs2": (w2_gs.float() * ACC_SCALE).contiguous(),
            "pw": torch.ones((n2,), dtype=torch.bfloat16, device=w13_marlin.device),
            "n13": n13, "h": h, "n2": n2, "i": i_dim,
            "plan": dict(DEFAULT_PLAN),
        }
        self.post_norm_set = False
        global _SHARED_PLAN
        if autotune and _SHARED_PLAN is None:
            try:
                _SHARED_PLAN = _autotune(self.state, w13_marlin.device)
            except Exception as ex:
                logger.warning("muse_spark_w4a16_jit autotune failed, using defaults: %s", ex)
                _SHARED_PLAN = dict(DEFAULT_PLAN)
        if _SHARED_PLAN is not None:
            self.state["plan"] = dict(_SHARED_PLAN)
        torch.cuda.synchronize()

    def set_post_norm_weight(self, weight, eps, weight_first) -> bool:
        """The combined (1 + w) weight of the weight-first post-expert RMSNorm, eps NORM_EPS."""
        if not weight_first or abs(float(eps) - NORM_EPS) > 1e-12:
            return False
        self.state["pw"] = weight.detach().to(torch.bfloat16).contiguous()
        self.post_norm_set = True
        return True

    def forward(self, hidden_states, topk_scores, local_topk_ids):
        """hidden_states BF16 [T, H] after the pre-expert norm; local_topk_ids int32 [T, 8] with
        this GPU's experts as 0..31 and others -1; returns BF16 [T, H]."""
        assert self.post_norm_set
        assert local_topk_ids.shape[1] == TOPK and hidden_states.shape[1] == self.state["n2"]
        if hidden_states.shape[0] == 0:
            return torch.zeros_like(hidden_states)
        x = hidden_states.contiguous()
        ids = local_topk_ids.to(torch.int32).contiguous()
        tw = topk_scores.to(torch.float32).contiguous()
        return _run(x, ids, tw, self.state, 0, LOCAL_EXPERTS, _plan_for(self.state["plan"], x.shape[0]))
