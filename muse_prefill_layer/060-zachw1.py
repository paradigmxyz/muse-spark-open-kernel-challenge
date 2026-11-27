# okc: problem=muse_prefill_layer
"""Muse Spark Open decoder layer at prefill: SGLang's modules, with the routed experts on a Hopper
W4A16 grouped GEMM of our own (see _experts). Based on SGLang's decoder layer for Muse Spark Open, as one H200 runs it under TP8/EP8, at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f (MuseSpark1xDecoderLayer.forward), with the same modules:

  qkv_gate projection              bf16_gemm_dispatch (cuBLAS on H200)
  FusedQKNorm (Triton)             per-head RMSNorm of q and k, read from the fused projection,
                                   with the interleaved RoPE fused in on sliding layers
  cache store, q to FP8            as FlashAttentionBackend and set_kv_buffer do for an FP8 cache
                                   (cast, then the store_cache JIT kernel at the step's rows)
  flash_attn_with_kvcache (FA3)    paged, causal, window (2047, 0) on sliding layers
  FusedRMSNormGate (JIT)           per-head output norm x sigmoid(gate)
  o projection                     bf16_gemm_dispatch; then the all-reduce (identity here)
  FusedPostNormResidualPreNorm     post-attention norm + residual gate + pre-FFN norm (JIT);
                                   it also writes the FP32 router input up to 8 tokens
  router                           FP32 F.linear up to 8 tokens, above that two BF16 GEMMs
                                   on a hi/lo split of the weight (MuseSpark1xRouter); on a
                                   side stream, overlapping the pooler
  FusedMuseSparkRouting (JIT)      sigmoid, biased top-8, renormalize (on the side stream)
  pooler                           bf16_gemm_dispatch, replicated on every GPU
  pre-expert norm                  MuseSpark1xRMSNorm (F.rms_norm)
  experts                          moe_align_block_size, two moe_wna16_marlin_gemm (W4A16),
                                   silu_and_mul, Triton post-expert norm weighted sum
                                   (MuseSpark1xFp4Experts._forward_marlin); then the
                                   all-reduce (identity here)
  unpooler                         up to 8 tokens, this GPU's 1/8 slice of the weight, then
                                   the all-gather (identity here: zeros in the other columns);
                                   above that, the whole weight (bf16_gemm_dispatch)
  FusedPostNormResidualPreNorm     post-FFN norm + residual gate + the next layer's pre-attention
                                   norm (JIT)

Differs from SGLang:
  * The step's positions, cache rows, FA3 lengths and FA3 scheduler metadata come in with the
    inputs; SGLang builds them once per step for all layers.
  * All-reduces are the identity; the all-gather is a zero pad of the unpooler's output."""

import hashlib
from typing import TypedDict


import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch import nn
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


def _wgmma_fn(n):
    regs = n // 2
    outs = ", ".join(f"%{i}" for i in range(regs))
    a0 = regs
    asm = (f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, "
           f"{{%{a0}, %{a0+1}, %{a0+2}, %{a0+3}}}, %{a0+4}, p, 1, 1, 0;")
    cons = ", ".join(f'"+f"(d[{i}])' for i in range(regs))
    return f"""
__device__ __forceinline__ void wgmma_n{n}(float* d, const uint32_t* a, uint64_t desc, int scale_d) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{a0+5}, 0;\\n{asm}\\n}}\\n"
    : {cons}
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}}
"""


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
DEV void mbar_wait(uint64_t* bar, uint32_t phase) {
  uint32_t a = smem_u32(bar), ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(phase) : "memory");
  } while (!ok);
}
DEV void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEV void bulk_s2g(void* dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
}
DEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DEV void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DEV void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int R> DEV void reg_alloc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R)); }
template <int R> DEV void reg_dealloc() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R)); }

// K-major, no swizzle: core matrices of 8 rows x 16 B; LBO (K step) 128 B, SBO (8-row step) 1024 B.
DEV uint64_t make_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
}

WGMMA_FNS
template <int N> DEV void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEV void fence_regs(uint32_t (&a)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(a[i][j]) :: "memory");
}

// Two E4M3 block scales (row g, row g+8) -> bf16 x 2^119, each broadcast to a bf16x2.
DEV void scales2(uint32_t two, uint32_t& lo2, uint32_t& hi2) {
  uint32_t h2;
  asm("{\n.reg .b16 t;\nmov.b32 {t, _}, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(two));
  __half2 hh = *reinterpret_cast<__half2*>(&h2);
  float2 f = __half22float2(hh);
  const float k = 6.646139978924579e+35f;  // 2^119
  __nv_bfloat16 bl = __float2bfloat16_rn(f.x * k), bh = __float2bfloat16_rn(f.y * k);
  uint16_t ul = *reinterpret_cast<uint16_t*>(&bl), uh = *reinterpret_cast<uint16_t*>(&bh);
  lo2 = (uint32_t)ul | ((uint32_t)ul << 16);
  hi2 = (uint32_t)uh | ((uint32_t)uh << 16);
}

DEV uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

// Positive normal E4M3 scales: the same bf16 (scale x 2^119) by integer ops. Byte i of `four` -> both halves.
template <int I> DEV uint32_t scale_fast(uint32_t four) {
  return __byte_perm(four, 0, 0x4040 + I * 0x0101) * 16u + 0x77807780u;  // exponent + (127 - 7 + 119)
}

// 8 E2M1 codes -> the 4 bf16x2 A-fragment registers, scaled. The packing (_CODE_BITS) puts each code's bits at
// its bf16 position (sign 15, exponent 8-7, mantissa 6; value = code x 2^-126) up to a per-register shift.
DEV void dequant8(uint32_t q, uint32_t s_lo, uint32_t s_hi, uint32_t* a) {
  const uint32_t m = 0x81C081C0u;
  const uint32_t r0 = q & m;
  const uint32_t r1 = (q << 3) & m;
  const uint32_t r2 = (q << 6) & m;
  const uint32_t r3 = ((q >> 4) & 0x00C000C0u) | ((q >> 5) & 0x01000100u) | ((q << 1) & 0x80008000u);
  a[0] = bmul2(r0, s_lo);
  a[1] = bmul2(r1, s_hi);
  a[2] = bmul2(r2, s_lo);
  a[3] = bmul2(r3, s_hi);
}

constexpr int KDIM = 4096;
constexpr int KB = KDIM / 64;
constexpr int WCHUNK = 4096 + 512;   // one (expert, 128-row tile, 64-k block): codes then scales

struct Tile { int e, row, n, bn; };  // expert, first sorted row, rows, tile width

struct GemmArgs {
  const uint8_t* wpk;        // [E][MT][KB][WCHUNK]
  const float* gs;           // [E], global scale x 2^7
  const __nv_bfloat16* xb;   // B operand, blocked [KB][R8][8 kc][8 rows][8 k]
  const Tile* tiles;
  const int* n_tiles;
  const int* sorted_route;   // GEMM2: destination row (token * 8 + slot) of each sorted row
  __nv_bfloat16* out;        // GEMM1: act, blocked like xb (K = 4096 intermediate); GEMM2: y [T*8, 4096]
  int r8;                    // row groups of 8 in xb / act
  int* ctr;                  // this launch's work counter (zeroed by meta)
};

struct Pipe { int stage; uint32_t phase; };

// One work item on a consumer warpgroup: the 64-row x BN-token tile over all of K, then its epilogue.
template <int BN, int MODE, int STAGES, int STAGE, bool FAST>
DEV void consume(const GemmArgs& args, const Tile& tl, int mt, uint8_t* stage_base, uint8_t* stagebuf,
                 uint64_t* full, uint64_t* empty, Pipe& pp, int h, int tid, float* acc) {
  const int warp = tid / 32, lane = tid % 32;
  const int g = lane / 4, t4 = lane % 4;
  constexpr int WOFF = STAGE - WCHUNK;   // the weight chunk sits after the largest B tile
  int stage = pp.stage; uint32_t phase = pp.phase;
  int prev = -1;
  uint32_t a0[4][4], a1[4][4];
#define MOE_STEP(A, B, KBI)                                                                                     \
  {                                                                                                             \
    mbar_wait(&full[stage], phase);                                                                             \
    const uint8_t* st = stage_base + stage * STAGE;                                                             \
    const uint4 q = *reinterpret_cast<const uint4*>(st + WOFF + ((h * 4 + warp) * 32 + lane) * 16);             \
    const uint2 sc = *reinterpret_cast<const uint2*>(st + WOFF + 4096 + ((h * 4 + warp) * 8 + g) * 8);          \
    uint32_t lo2, hi2;                                                                                          \
    if constexpr (FAST) {                                                                                       \
      dequant8(q.x, scale_fast<0>(sc.x), scale_fast<1>(sc.x), A[0]);                                            \
      dequant8(q.y, scale_fast<2>(sc.x), scale_fast<3>(sc.x), A[1]);                                            \
      dequant8(q.z, scale_fast<0>(sc.y), scale_fast<1>(sc.y), A[2]);                                            \
      dequant8(q.w, scale_fast<2>(sc.y), scale_fast<3>(sc.y), A[3]);                                            \
    } else {                                                                                                    \
      scales2(sc.x & 0xFFFF, lo2, hi2); dequant8(q.x, lo2, hi2, A[0]);                                          \
      scales2(sc.x >> 16, lo2, hi2);    dequant8(q.y, lo2, hi2, A[1]);                                          \
      scales2(sc.y & 0xFFFF, lo2, hi2); dequant8(q.z, lo2, hi2, A[2]);                                          \
      scales2(sc.y >> 16, lo2, hi2);    dequant8(q.w, lo2, hi2, A[3]);                                          \
    }                                                                                                           \
    const uint32_t bbase = smem_u32(st);                                                                        \
    fence_acc<BN / 2>(acc);                                                                                     \
    wg_fence();                                                                                                 \
    _Pragma("unroll") for (int s = 0; s < 4; ++s) wgmma_bn<BN>(acc, A[s], make_desc(bbase + s * 256), ((KBI) > 0 || s > 0) ? 1 : 0); \
    wg_commit();                                                                                                \
    wg_wait<1>();                                                                                               \
    fence_regs(B);                                                                                              \
    if (prev >= 0 && lane == 0) mbar_arrive(&empty[prev]);                                                      \
    prev = stage;                                                                                               \
    if (++stage == STAGES) { stage = 0; phase ^= 1; }                                                           \
  }
#pragma unroll 1
  for (int kb = 0; kb < KB; kb += 2) {
    MOE_STEP(a0, a1, kb)
    MOE_STEP(a1, a0, kb + 1)
  }
#undef MOE_STEP
  wg_wait<0>();
  fence_regs(a1);
  fence_acc<BN / 2>(acc);
  if (lane == 0) mbar_arrive(&empty[prev]);
  pp.stage = stage; pp.phase = phase;

  const float gsc = args.gs[tl.e];
  const int nrows = tl.n;
  if (MODE == 0) {
    // Rows g / g+8 of this warp are gate / up of intermediate 32h + 8warp + g (in this 64-wide tile).
    if (h == 0 && tid == 0) bulk_wait_read0();
    named_bar(1, 256);
    __nv_bfloat16* sb = reinterpret_cast<__nv_bfloat16*>(stagebuf);
    const int kc = 4 * h + warp;
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const float gt = acc[4 * j + c] * gsc, up = acc[4 * j + 2 + c] * gsc;
        const float v = gt / (1.f + __expf(-gt)) * up;
        sb[j * 512 + kc * 64 + (2 * t4 + c) * 8 + g] = __float2bfloat16_rn(v);
      }
    }
    fence_async_smem();
    named_bar(1, 256);
    if (h == 0 && tid == 0) {
      const int nv8 = (nrows + 7) / 8;
      __nv_bfloat16* dst = args.out + ((size_t)mt * args.r8 + tl.row / 8) * 512;
      bulk_s2g(dst, sb, nv8 * 1024);
      bulk_commit();
    }
  } else {
    named_bar(1, 256);
    __nv_bfloat16* sb = reinterpret_cast<__nv_bfloat16*>(stagebuf);
    const int o0 = 64 * h + 16 * warp + g;
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int n = 8 * j + 2 * t4 + c;
        sb[n * 136 + o0] = __float2bfloat16_rn(acc[4 * j + c] * gsc);
        sb[n * 136 + o0 + 8] = __float2bfloat16_rn(acc[4 * j + 2 + c] * gsc);
      }
    }
    named_bar(1, 256);
    const int ct = tid + 128 * h;
    for (int n = ct / 16; n < nrows; n += 16) {
      const int dst_row = args.sorted_route[tl.row + n];
      const uint4 v = *reinterpret_cast<const uint4*>(sb + n * 136 + (ct % 16) * 8);
      *reinterpret_cast<uint4*>(args.out + (size_t)dst_row * 4096 + mt * 128 + (ct % 16) * 8) = v;
    }
  }
}

// A persistent kernel for one tile class: fixed 256 or 128 wide (VAR false), or the 64/32-wide tails (VAR, two
// CTAs an SM so more warps hide the dequant latency). The three run concurrently and take work items from an atomic
// counter (args.ctr), so whichever finishes first picks up the rest of the others' SMs.
template <int MAXBN, int MODE, int STAGES, bool VAR, bool FAST, int MINB>
__global__ void __launch_bounds__(384, MINB) moe_gemm(const GemmArgs args) {
  constexpr int MT = MODE == 0 ? 64 : 32;
  constexpr int STAGE = MAXBN * 128 + WCHUNK;
  constexpr int WOFF = MAXBN * 128;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* stage_base = smem;
  uint8_t* stagebuf = smem + STAGES * STAGE;   // epilogue staging
  constexpr int STAGING = MODE == 0 ? MAXBN * 128 : MAXBN * 136 * 2;
  uint64_t* full = reinterpret_cast<uint64_t*>(stagebuf + STAGING);
  uint64_t* empty = full + STAGES;
  uint64_t* wq_full = empty + STAGES;     // the work queue: two slots, producer -> consumers
  uint64_t* wq_empty = wq_full + 2;
  int* wq = reinterpret_cast<int*>(wq_empty + 2);

  // Warpgroups 0-1: consumers; warpgroup 2: the producer (one thread fetches work and issues the copies).
  const int wg = threadIdx.x / 128;
  const int tid = threadIdx.x % 128;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 8); }
    for (int s = 0; s < 2; ++s) { mbar_init(&wq_full[s], 1); mbar_init(&wq_empty[s], 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int n_work = *args.n_tiles * MT;

  if (wg == 2) {
    reg_dealloc<MINB == 1 ? 40 : 24>();
    if (tid == 0) {
      int stage = 0; uint32_t phase = 0;
      int w = atomicAdd(args.ctr, 1);
      for (int it = 0;; ++it) {
        const int slot = it & 1;
        mbar_wait(&wq_empty[slot], ((it >> 1) & 1) ^ 1);
        wq[slot] = w < n_work ? w : -1;
        mbar_arrive(&wq_full[slot]);
        if (w >= n_work) break;
        const int next = atomicAdd(args.ctr, 1);
        const Tile tl = args.tiles[w / MT];
        const int mt = w % MT;
        const uint8_t* wsrc = args.wpk + ((size_t)(tl.e * MT + mt) * KB) * WCHUNK;
        const uint8_t* bsrc = reinterpret_cast<const uint8_t*>(args.xb) + (size_t)(tl.row / 8) * 1024;
        const uint32_t bbytes = tl.bn * 128;
        for (int kb = 0; kb < KB; ++kb) {
          mbar_wait(&empty[stage], phase ^ 1);
          uint8_t* dst = stage_base + stage * STAGE;
          mbar_expect_tx(&full[stage], bbytes + WCHUNK);
          bulk_g2s(dst, bsrc + (size_t)kb * args.r8 * 1024, bbytes, &full[stage]);
          bulk_g2s(dst + WOFF, wsrc + (size_t)kb * WCHUNK, WCHUNK, &full[stage]);
          if (++stage == STAGES) { stage = 0; phase ^= 1; }
        }
        w = next;
      }
    }
  } else {
    // setmaxnreg.inc only draws on what this CTA's producer released: 128 x (80 - 24) >= 256 x (104 - 80).
    reg_alloc<MINB == 1 ? 232 : 104>();
    const int h = wg;
    const int lane = tid % 32;
    Pipe pp{0, 0};
    // One accumulator array for every tile width (a prefix of it): separate ones per width make ptxas spill.
    float acc[MAXBN / 2];
    for (int it = 0;; ++it) {
      const int slot = it & 1;
      mbar_wait(&wq_full[slot], (it >> 1) & 1);
      const int w = wq[slot];
      __syncwarp();
      if (lane == 0) mbar_arrive(&wq_empty[slot]);
      if (w < 0) break;
      const Tile tl = args.tiles[w / MT];
      const int mt = w % MT;
      if (!VAR || tl.bn == MAXBN) consume<MAXBN, MODE, STAGES, STAGE, FAST>(args, tl, mt, stage_base, stagebuf, full, empty, pp, h, tid, acc);
      else consume<32, MODE, STAGES, STAGE, FAST>(args, tl, mt, stage_base, stagebuf, full, empty, pp, h, tid, acc);
    }
    if (MODE == 0 && h == 0 && tid == 0) bulk_wait0();
  }
}

// Routing metadata. ws: [0, 32) per-expert counts, [32, 64) scatter cursors (zeroed by the caller).
__global__ void __launch_bounds__(256) moe_count(const int* __restrict__ ids, const int* __restrict__ local_start,
                                                 int n_routes, int* ws) {
  __shared__ int cnt[32];
  if (threadIdx.x < 32) cnt[threadIdx.x] = 0;
  __syncthreads();
  const int ls = local_start[0];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_routes; i += gridDim.x * blockDim.x) {
    const int e = (ids[i] - ls) & 255;
    if (e < 32) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (threadIdx.x < 32 && cnt[threadIdx.x]) atomicAdd(&ws[threadIdx.x], cnt[threadIdx.x]);
}

// Tile widths for an expert's rows: 256 while more than 192 remain, then 128, then a 64- or 32-wide tail.
DEV int tile_width(int rem) { return rem > 192 ? 256 : rem > 64 ? 128 : rem > 32 ? 64 : 32; }
DEV int tile_class(int width) { return width == 256 ? 0 : width == 128 ? 1 : 2; }

// One warp: 8-row-padded expert offsets (ws[64..96]), the three per-class tile lists (tiles[class][cap]), and -1
// in the padding rows. n_tiles: [class 0, 1, 2 tile counts, padded rows].
__global__ void moe_plan(int* ws, int cap, Tile* tiles, int* n_tiles, int* sorted_route) {
  const int e = threadIdx.x;
  const int c = ws[e];
  const int padded = (c + 7) & ~7;
  int n[3] = {0, 0, 0};
  for (int r = 0; r < c;) { const int w = tile_width(c - r); ++n[tile_class(w)]; r += w; }
  int o = padded, t0 = n[0], t1 = n[1], t2 = n[2];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, o, d), b0 = __shfl_up_sync(0xffffffffu, t0, d);
    const int b1 = __shfl_up_sync(0xffffffffu, t1, d), b2 = __shfl_up_sync(0xffffffffu, t2, d);
    if (e >= d) { o += a; t0 += b0; t1 += b1; t2 += b2; }
  }
  const int off = o - padded;
  int k[3] = {t0 - n[0], t1 - n[1], t2 - n[2]};
  ws[64 + e] = off;
  if (e == 31) { n_tiles[0] = min(t0, cap); n_tiles[1] = min(t1, cap); n_tiles[2] = min(t2, cap); n_tiles[3] = o; }
  for (int r = 0; r < c;) {
    const int w = tile_width(c - r), cl = tile_class(w);
    if (k[cl] < cap) tiles[cl * cap + k[cl]] = Tile{e, off + r, min(w, c - r), w};
    ++k[cl];
    r += w;
  }
  for (int r = c; r < padded; ++r) sorted_route[off + r] = -1;
}

__global__ void __launch_bounds__(256) moe_scatter(const int* __restrict__ ids, const int* __restrict__ local_start,
                                                   int n_routes, int* ws, int* sorted_route, int* route_pos) {
  __shared__ int cnt[32], base[32];
  if (threadIdx.x < 32) cnt[threadIdx.x] = 0;
  __syncthreads();
  const int ls = local_start[0];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int e = i < n_routes ? ((ids[i] - ls) & 255) : 255;
  int rank = 0;
  if (e < 32) rank = atomicAdd(&cnt[e], 1);
  __syncthreads();
  if (threadIdx.x < 32 && cnt[threadIdx.x]) base[threadIdx.x] = ws[64 + threadIdx.x] + atomicAdd(&ws[32 + threadIdx.x], cnt[threadIdx.x]);
  __syncthreads();
  if (i < n_routes) {
    int p = -1;
    if (e < 32) { p = base[e] + rank; sorted_route[p] = i; }
    route_pos[i] = p;
  }
}

// RMSNorm(x[token]) * w for every sorted row, written in the blocked B layout. A CTA per group of 8 rows.
__global__ void __launch_bounds__(256) gather_norm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                   const int* __restrict__ sorted_route, const int* __restrict__ counts,
                                                   int r8, __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float rs[8];
  __shared__ int tok[8];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n_groups = counts[3] / 8;
  for (int grp = blockIdx.x; grp < n_groups; grp += gridDim.x) {
    const int route = sorted_route[grp * 8 + warp];
    float ss = 0.f;
    if (route >= 0) {
      const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)(route >> 3) * 4096);
#pragma unroll 4
      for (int m = 0; m < 16; ++m) {
        const uint4 v = src[lane + 32 * m];
        const __nv_bfloat162* e = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(e[i]); ss += f.x * f.x + f.y * f.y; }
      }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    if (lane == 0) { rs[warp] = rsqrtf(ss / 4096.f + eps); tok[warp] = route >= 0 ? (route >> 3) : -1; }
    __syncthreads();
    // Output units in address order: U = kb * 64 + kc * 8 + row.
#pragma unroll 4
    for (int m = 0; m < 16; ++m) {
      const int U = threadIdx.x + 256 * m;
      const int row = U % 8, kc = (U / 8) % 8, kb = U / 64;
      const int t = tok[row];
      uint4 o4 = make_uint4(0, 0, 0, 0);
      if (t >= 0) {
        const int k = kb * 64 + kc * 8;
        const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)t * 4096 + k);
        const uint4 wv = *reinterpret_cast<const uint4*>(w + k);
        const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&v);
        const __nv_bfloat16* we = reinterpret_cast<const __nv_bfloat16*>(&wv);
        __nv_bfloat16* oe = reinterpret_cast<__nv_bfloat16*>(&o4);
        const float r = rs[row];
#pragma unroll
        for (int i = 0; i < 8; ++i) oe[i] = __float2bfloat16_rn(__bfloat162float(e[i]) * r * __bfloat162float(we[i]));
      }
      reinterpret_cast<uint4*>(out)[((size_t)kb * r8 + grp) * 64 + kc * 8 + row] = o4;
    }
    __syncthreads();
  }
}

template <int BN, int MODE, int STAGES, bool VAR, bool FAST, int MINB>
void launch_gemm(const GemmArgs& a, int grid) {
  constexpr int STAGE = BN * 128 + WCHUNK;
  constexpr int STAGING = MODE == 0 ? BN * 128 : BN * 136 * 2;
  constexpr int SMEM = STAGES * STAGE + STAGING + 2 * STAGES * 8 + 4 * 8 + 16;
  auto k = moe_gemm<BN, MODE, STAGES, VAR, FAST, MINB>;
  static bool init = false;
  if (!init) {
    const cudaError_t err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    TORCH_CHECK(err == cudaSuccess, "moe_gemm smem ", SMEM, ": ", cudaGetErrorString(err));
    init = true;
  }
  k<<<grid, 384, SMEM, at::cuda::getCurrentCUDAStream()>>>(a);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, k);
    TORCH_CHECK(false, "moe_gemm launch: ", cudaGetErrorString(err), " regs ", fa.numRegs, " maxthreads ",
                fa.maxThreadsPerBlock, " smem ", SMEM, " local ", fa.localSizeBytes);
  }
}

void meta(torch::Tensor ids, torch::Tensor local_start, torch::Tensor tiles, torch::Tensor n_tiles,
          torch::Tensor sorted_route, torch::Tensor route_pos, torch::Tensor ws) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int n = ids.numel();
  cudaMemsetAsync(ws.data_ptr<int>(), 0, 64 * sizeof(int), stream);
  cudaMemsetAsync(ws.data_ptr<int>() + 96, 0, 6 * sizeof(int), stream);   // the GEMMs' work counters
  moe_count<<<min((n + 2047) / 2048, 132), 256, 0, stream>>>(ids.data_ptr<int>(), local_start.data_ptr<int>(), n, ws.data_ptr<int>());
  moe_plan<<<1, 32, 0, stream>>>(ws.data_ptr<int>(), tiles.size(1), reinterpret_cast<Tile*>(tiles.data_ptr<int>()),
                                 n_tiles.data_ptr<int>(), sorted_route.data_ptr<int>());
  moe_scatter<<<(n + 255) / 256, 256, 0, stream>>>(ids.data_ptr<int>(), local_start.data_ptr<int>(), n, ws.data_ptr<int>(),
                                                  sorted_route.data_ptr<int>(), route_pos.data_ptr<int>());
}

void gnorm(torch::Tensor x, torch::Tensor w, torch::Tensor sorted_route, torch::Tensor n_tiles, int64_t r8, torch::Tensor out, double eps) {
  gather_norm<<<1056, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
      sorted_route.data_ptr<int>(), n_tiles.data_ptr<int>(), r8, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
}

void gemm(int64_t mode, int64_t cls, torch::Tensor wpk, torch::Tensor gs, torch::Tensor xb, int64_t r8, torch::Tensor tiles,
          torch::Tensor n_tiles, torch::Tensor sorted_route, torch::Tensor out, torch::Tensor ws, int64_t grid, bool fast) {
  GemmArgs a;
  a.wpk = wpk.data_ptr<uint8_t>(); a.gs = gs.data_ptr<float>();
  a.xb = reinterpret_cast<const __nv_bfloat16*>(xb.data_ptr());
  a.tiles = reinterpret_cast<const Tile*>(tiles.data_ptr<int>()) + cls * tiles.size(1);
  a.n_tiles = n_tiles.data_ptr<int>() + cls;
  a.sorted_route = sorted_route.data_ptr<int>(); a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.r8 = (int)r8;
  a.ctr = ws.data_ptr<int>() + 96 + mode * 3 + cls;
#define MOE_LAUNCH(F)                                                                       \
  if (mode == 0) {                                                                          \
    if (cls == 0) launch_gemm<256, 0, 5, false, F, 1>(a, grid);                             \
    else if (cls == 1) launch_gemm<128, 0, 10, false, F, 1>(a, grid);                       \
    else launch_gemm<64, 0, 8, true, F, 2>(a, 2 * grid);                                    \
  } else {                                                                                  \
    if (cls == 0) launch_gemm<256, 1, 4, false, F, 1>(a, grid);                             \
    else if (cls == 1) launch_gemm<128, 1, 9, false, F, 1>(a, grid);                        \
    else launch_gemm<64, 1, 7, true, F, 2>(a, 2 * grid);                                    \
  }
  if (fast) { MOE_LAUNCH(true) } else { MOE_LAUNCH(false) }
#undef MOE_LAUNCH
}
"""

CPP_SRC = """
void meta(torch::Tensor ids, torch::Tensor local_start, torch::Tensor tiles, torch::Tensor n_tiles,
          torch::Tensor sorted_route, torch::Tensor route_pos, torch::Tensor ws);
void gnorm(torch::Tensor x, torch::Tensor w, torch::Tensor sorted_route, torch::Tensor n_tiles, int64_t r8, torch::Tensor out, double eps);
void gemm(int64_t mode, int64_t cls, torch::Tensor wpk, torch::Tensor gs, torch::Tensor xb, int64_t r8, torch::Tensor tiles,
          torch::Tensor n_tiles, torch::Tensor sorted_route, torch::Tensor out, torch::Tensor ws, int64_t grid, bool fast);
"""


def source():
    fns = "".join(_wgmma_fn(n) for n in (32, 64, 128, 256))
    fns += """
template <int BN> __device__ __forceinline__ void wgmma_bn(float* d, const uint32_t* a, uint64_t desc, int sd) {
  if constexpr (BN == 256) wgmma_n256(d, a, desc, sd);
  else if constexpr (BN == 128) wgmma_n128(d, a, desc, sd);
  else if constexpr (BN == 64) wgmma_n64(d, a, desc, sd);
  else wgmma_n32(d, a, desc, sd);
}
"""
    return CUDA_SRC.replace("WGMMA_FNS", fns)


def build():
    src = source()
    # Named by the source's hash, so two versions can be loaded side by side (the judge's --against runs).
    name = "muse_prefill_moe_" + hashlib.sha1((src + CPP_SRC).encode()).hexdigest()[:10]
    return load_inline(name, cpp_sources=CPP_SRC, cuda_sources=src,
                       functions=["meta", "gnorm", "gemm"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
                       verbose=False)


# ---------------------------------------------------------------- weight repacking (lossless permutation)
# Where each fragment register's E2M1 code bits (m, e0, e1, s) are stored in a thread's 32-bit word (low half;
# the second element of the register sits 16 bits up). Registers 0-2 decode with one shift and one mask; see dequant8.
_CODE_BITS = ((6, 7, 8, 15), (3, 4, 5, 12), (0, 1, 2, 9), (10, 11, 13, 14))


def scales_fast(*sfs):
    """True when every block scale is a positive normal E4M3 (sign 0, exponent field nonzero): the kernels then
    build the BF16 scale with integer ops (scale_fast) instead of conversions."""
    for sf in sfs:
        b = sf.view(torch.uint8)
        if bool(((b & 0x80) != 0).any()) or bool(((b & 0x78) == 0).any()):
            return False
    return True


def pack_weights(w, sf, gate_up: bool):
    """w uint8 [E, N, K/2] (E2M1 pairs, low nibble first), sf e4m3 [E, N, K/16] -> uint8 [E, N/128, K/64, 4608]."""
    E, N, K2 = w.shape
    K = K2 * 2
    MT, KBn = N // 128, K // 64
    out = torch.empty((E, MT, KBn, 4608), dtype=torch.uint8, device=w.device)
    if gate_up:
        v = torch.arange(N, device=w.device)
        c, h, wp, r = v // 128, (v // 64) % 2, (v // 16) % 4, v % 16
        src = 64 * c + 32 * h + 8 * wp + (r % 8) + (r >= 8).long() * (N // 2)
    else:
        src = torch.arange(N, device=w.device)
    for e in range(E):
        we = w[e][src]
        codes = torch.stack((we & 0xF, we >> 4), dim=-1).reshape(N, K)  # [N, K] codes
        # [MT, h, warp, rhalf, g, KB, k16, khalf, t, kp]
        C = codes.view(MT, 2, 4, 2, 8, KBn, 4, 2, 4, 2).long()
        # -> [MT, KB, h, warp, g, t, k16, kp, khalf, rhalf]; register j = rhalf + 2 * khalf, half kp
        C = C.permute(0, 5, 1, 2, 4, 8, 6, 9, 7, 3).reshape(MT, KBn, 2, 4, 8, 4, 4, 2, 4)
        word = torch.zeros(C.shape[:-2], dtype=torch.long, device=w.device)
        for kp in range(2):
            for j, pos in enumerate(_CODE_BITS):
                c = C[..., kp, j]
                for bit, at in enumerate(pos):  # code bits m, e0, e1, s
                    word |= ((c >> bit) & 1) << (at + 16 * kp)
        packed = torch.stack([(word >> (8 * b)) & 0xFF for b in range(4)], dim=-1).to(torch.uint8)
        packed = packed.reshape(MT, KBn, 4096)
        out[e, :, :, :4096] = packed
        s = sf[e][src].view(torch.uint8).view(MT, 2, 4, 2, 8, KBn, 4)  # [MT, h, warp, rhalf, g, KB, k16]
        s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(MT, KBn, 512)
        out[e, :, :, 4096:] = s
    return out


_MOE = build()


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    pre_expert = _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        # The BF16 hi/lo split as one [8192, 512] GEMM operand; the two halves are summed in FP32.
        "router_hilo_t": torch.cat((hi, lo), dim=0).t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "w13_pk": pack_weights(weights["w13"], weights["w13_sf"], True),
        "w2_pk": pack_weights(weights["w2"], weights["w2_sf"], False),
        # The global scales, times 2^7 (the dequantized codes carry 2^-7, see dequant8).
        "w13_gs": (weights["w13_gs"].float() * 128).contiguous(),
        "w2_gs": (weights["w2_gs"].float() * 128).contiguous(),
        # The pre-expert norm's effective (1 + w) weight, applied in the gather kernel.
        "pre_expert_w": pre_expert._get_effective_weight().detach().to(torch.bfloat16).contiguous(),
        "num_sms": torch.cuda.get_device_properties(device).multi_processor_count,
        "scales_fast": scales_fast(weights["w13_sf"], weights["w2_sf"]),
        "side_stream": torch.cuda.Stream(device),
        "moe_streams": (torch.cuda.Stream(device), torch.cuda.Stream(device)),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, pre_expert, post_expert),
    }
    del freqs
    torch.cuda.synchronize()
    return state


def _experts(x, topk_weights, topk_ids, local_start, state):
    """The routed experts: route sort, pre-expert norm + gather, GEMM1 + SiLU*up, GEMM2, then SGLang's post-expert
    norm weighted sum. x is the pooler output (before the pre-expert norm)."""
    tokens = x.shape[0]
    r_cap = TOP_K * tokens + 8 * LOCAL_EXPERTS + 256
    r8 = r_cap // 8
    dev = x.device
    cap = TOP_K * tokens // 32 + 2 * LOCAL_EXPERTS + 1
    tiles = torch.empty((3, cap, 4), dtype=torch.int32, device=dev)
    counts = torch.empty(4, dtype=torch.int32, device=dev)
    ws = torch.empty(128, dtype=torch.int32, device=dev)
    sorted_route = torch.empty(r_cap, dtype=torch.int32, device=dev)
    route_pos = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    xs = torch.empty(r_cap * D_EXPERT, dtype=torch.bfloat16, device=dev)
    act = torch.empty(r_cap * D_EXPERT, dtype=torch.bfloat16, device=dev)
    y = torch.empty((tokens, TOP_K, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _MOE.meta(topk_ids, local_start, tiles, counts, sorted_route, route_pos, ws)
    _MOE.gnorm(x, state["pre_expert_w"], sorted_route, counts, r8, xs, RMS_EPS)
    main = torch.cuda.current_stream()
    for mode, pk, gs, src, dst in ((0, state["w13_pk"], state["w13_gs"], xs, act), (1, state["w2_pk"], state["w2_gs"], act, y)):
        # The three tile classes run concurrently (widest first), sharing the SMs through their work counters.
        for side in state["moe_streams"]:
            side.wait_stream(main)
        for cls, stream in enumerate((main, *state["moe_streams"])):
            with torch.cuda.stream(stream):
                _MOE.gemm(mode, cls, pk, gs, src, r8, tiles, counts, sorted_route, dst, ws, state["num_sms"],
                          state["scales_fast"])
        for side in state["moe_streams"]:
            main.wait_stream(side)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights.to(torch.float32).contiguous(), norm_weight=state["post_expert_w"], eps=POST_NORM_EPS,
        weight_first=True, slot_expert_ids=route_pos)


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    # Attention: MuseSpark1xAttention.forward.
    qkv = _gemm(data["attn_input"], dense["qkv_gate"])
    if cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8),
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
    if isinstance(out, tuple):
        out = out[0]
    o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _gemm(o, dense["o"])  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    ffn_input, stream, router_input = state["attn_boundary"](
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    # The router and routing run on a side stream, overlapping the pooler on the main one.
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    expert_input = _gemm(ffn_input, dense["pooler"])
    with torch.cuda.stream(side_stream):
        if split_router:
            hilo = torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32)
            logits = hilo[:, :N_EXPERTS] + hilo[:, N_EXPERTS:]
        else:
            logits = F.linear(router_input, state["router"])
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    # all-reduce: identity. This GPU's experts start at local_start (as SGLang's expert_map on that EP rank).
    expert_output = _experts(expert_input, topk_weights, topk_ids.to(torch.int32).contiguous(),
                             data["local_start"], state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"])

    # Post-FFN boundary, with the next layer's pre-attention norm.
    next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids
