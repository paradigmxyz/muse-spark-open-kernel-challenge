"""Fused NVFP4 routed experts for Muse Spark on Hopper (sm90): the fast path of MuseSpark1xFp4Experts._forward_marlin.

Muse's MoE layer under EP8: top 8 of 256 experts, 32 local, width 4096, I 4096, NVFP4 weights (E2M1 codes, E4M3
block scales of 16, one FP32 global scale per expert), BF16 activations, SwiGLU, and an RMSNorm on each expert's
output before the top-k weighted sum. Stock runs moe_align_block_size, two Marlin W4A16 GEMMs, silu_and_mul and the
Triton post-expert-norm weighted sum; here one persistent kernel does the experts and a second the norm and the sum.

Dispatch (forward) by token count:
  1..SMALL_T_MAX         small-T kernel: all tokens fit one m16n8k16 N-tile, so each CTA streams one 16-row weight
                         tile with its full K and every token rides along; the cost is reading each touched expert once.
  ..BIG_MAX_TOKENS       fused kernel: routes, gathers, then GEMM1 + SwiGLU and GEMM2 per (expert, <=64-route chunk)
                         tile with wgmma; a finalize kernel applies the post-expert norm and the weighted sum.
  ..mid bound            SGLANG_MUSE_SPARK_MOE_MID_MAX_TOKENS (896 by default, 0 = none): the 64-route kernel built
                         with the prefill build's sliced routing and L2 keep policy (MID_BUILD).
  ..PREFILL_MAX_TOKENS   the same kernel built with <=128-route units (chunked prefill).
  more                   PREFILL_MAX_TOKENS slices (the experts are per token, so slicing is exact; there is no Marlin
                         copy to fall back on, see Weights).
build_bank() returns None, and the layer keeps stock Marlin, off sm90 or on any other layer shape, norm form or
scale format (unsupported_reason; logged on sm90).

Weights: ONE bank per layer (build_bank), a lossless repack of the checkpoint's codes and scales (the E2M1 codes
permuted into the MMA fragment order, the E4M3 scales as bytes), read by all three kernels. It replaces the Marlin
copy, so the layer holds what stock holds (28.3 MB per expert).

Credits (at dequant8): the FP4 -> BF16 mask placement is TensorRT-LLM's (Apache-2.0), the scale-folded exponent offset
follows SGLang's Marlin dequant; wgmma/TMA/mbarrier per the PTX ISA. Tests: test_muse_spark_fp4_moe_sm90.py.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

LOCAL_EXPERTS = 32
TOP_K = 8
HIDDEN = 4096
INTER = 4096
# The small-T kernel's tokens are the N = 8 of one m16n8k16 MMA.
SMALL_T_MAX = 8
ZERO_FILL_STEPS = 16  # _zero_blocks_canonical: runs of zero-scale blocks longer than 2x this get scale 1.0


# CUDA shared by both builds: headers, the dequant and the GEMM-output rounding, host helpers.
_CUDA_COMMON = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <stdint.h>

// The GEMM outputs round where SGLang's Marlin path materializes BF16 (marlin_template.h write(): bf16(acc), then x the
// BF16 global scale, then bf16), for gate, up and y, so the outputs track stock's.
// Anonymous: internal linkage, so the builds of these sources that load into one process (the 64- and 128-route
// fused builds) can't bind each other's kernels by their mangled names.
namespace {
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// 8 E2M1 codes (one prepacked word) -> 8 BF16 in MMA fragment order. Each code's sign lands on a BF16 sign bit and
// its 3 magnitude bits on the low exponent bit + top mantissa bits, giving e2m1 * 2^-126 (the scale undoes it).
// Register 3's bits are pre-XORed at prepare (_dq_xor3), so one XOR replaces a rotate.
// Credits: the 0x81C081C0 mask placement is TensorRT-LLM's FP4 -> BF16 conversion (cutlass_extensions
// mixed_input_utils.hpp, Apache-2.0); folding the exponent offset into the scale instead of a per-value multiply
// follows SGLang's Marlin dequant (kernels/jit/csrc/gemm/marlin/dequant.h).
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* r) {
  const uint32_t M = 0x81C081C0u;
  r[0] = q & M;
  r[1] = (q << 4) & M;
  r[2] = __funnelshift_r(q, q, 6) & M;
  r[3] = ((q << 6) ^ (q >> 2)) & M;
}
// E4M3 scale byte -> BF16x2 splat: exponent rebased by +232 (2^105 x), mantissa shifted in. Valid for positive normal
// E4M3 only (checked at prepare); together with dequant8's 2^-126 the product is off by 2^-14, undone in the epilogue.
__device__ __forceinline__ uint32_t scale_splat(uint32_t w, uint32_t sel) {
  const uint32_t x = __byte_perm(w, 0, sel);
  return x * 16u + ((232u << 7) | (232u << 23));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
// The epilogue's per-expert scale: the global scale, times 2^14 (the dequant's exponent offset).
__device__ __forceinline__ float epilogue_scale(float gs) {
  return bf16_round(gs) * 16384.0f;  // Marlin holds the global scale in BF16
}
// A GEMM output element from its FP32 sum: the sum to BF16, then a BF16 multiply by the global scale (the FP32 product
// of the two BF16 values is exact, so one rounding of it is that multiply).
__device__ __forceinline__ float gemm_out(float sum, float sc) { return bf16_round(bf16_round(sum) * sc); }

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiledFn tensor_map_encoder() {
  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) ==
                    cudaSuccess &&
                fn && q == cudaDriverEntryPointSuccess);
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
  return encode;
}
// cudaLaunchKernelEx with programmatic stream serialization (pdl: the kernel may start before the previous one ends,
// and waits for it with griddepcontrol.wait) and/or a cooperative launch (coop: every CTA co-resident, as the fused
// kernels' cross-CTA waits need).
template <typename... KArgs, typename... Args>
void launch(void (*k)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, bool pdl, bool coop,
            Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  int n = 0;
  if (pdl) {
    attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[n++].val.programmaticStreamSerializationAllowed = 1;
  }
  if (coop) {
    attr[n].id = cudaLaunchAttributeCooperative;
    attr[n++].val.cooperative = 1;
  }
  cfg.attrs = attr;
  cfg.numAttrs = n;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...));
}
}  // namespace
"""


# ---------------------------------------------------------------------------------------------------------------------
# Small-T path (1..8 tokens).
#
# The unit of work is an "item": one 16-row tile of a weight matrix with its full K = 4096 (36 KB: 32 KB of E2M1
# codes, then 4 KB of E4M3 block scales in smem). A GEMM1 item is 8 gate rows and the 8 matching up rows, so
# SiLU(gate) * up is local to one item; a GEMM2 item is 16 consecutive rows. Items come out of the fused path's bank
# (build_bank): item it is warp it % 8's share of row block it / 8, two 2D TMA loads (codes, scales) over its 64 k
# steps.
#
# fused: one persistent CTA per SM, 10 warps.
#   warp 8 (producer) streams items into a STAGES-deep smem ring with cp.async.bulk, and loads each expert's
#     GEMM1 output (the [T, 4096] intermediate) into smem once every CTA has finished that expert's GEMM1 tiles.
#   warps 0-7 (MMA) each own a 512-wide K slice: dequantize the item's codes in registers, MMA against the
#     activations (held in registers), and leave their partial 16x8 tile in smem.
#   warp 9 (epilogue) sums the 8 partials, applies the global scale, and writes SiLU(gate) * up (GEMM1) or the
#     expert output y (GEMM2) as BF16 (rounded where Marlin rounds: gemm_out).
#   GEMM1 tiles are dealt round-robin over CTAs (every expert's tiles finish at about the same time); GEMM2 tiles are
#   dealt in contiguous ranges, except the last two experts', whose GEMM1 finishes last: those are split over all
#   CTAs so no CTA waits for both.
#   Cross-CTA ordering: the epilogue release-adds each finished GEMM1 tile to done1[slot]; the producer acquires
#   done1 == T1 before the intermediate's bulk load. All CTAs must be co-resident (grid = SM count, 1 CTA/SM),
#   which the cooperative launch guarantees.
# finalize: one CTA per token: post-expert norm of each local route's y, weighted sum, BF16 out. It also clears
#   done1 for the next call, after fused has finished (griddepcontrol.wait). Everything that doesn't need y (routing,
#   weights, the instructions themselves, by a dry pass) is done before that wait, while fused still runs.
# ---------------------------------------------------------------------------------------------------------------------
SMALL_T_SRC = _CUDA_COMMON + r"""
namespace {
constexpr int H = 4096;                     // hidden width = GEMM1's K = GEMM2's N
constexpr int ITEM = 36864, CODES = 32768;  // one item in smem: codes [k step][512 B], then scales [k step][64 B]
// The bank is the fused path's merged layout: per (row block of 8 items, k step) a 4608 B stage, 8 x 512 B of codes
// (one per item) then 8 x 64 B of scales; viewed as uint32 [stages, 1152] for the two TMA maps (codes box 128, scales
// box 16).
constexpr int KSTEPS = 64, STAGE_WORDS = 1152, CODE_WORDS = 128, SCALE_WORDS = 16, SCALE_COL = 1024;
constexpr int KW = 8;              // MMA warps, one 512-wide K slice each
constexpr int CH = 8;              // 64-wide K chunks per MMA warp
constexpr int NT = (KW + 2) * 32;  // + producer warp + epilogue warp
constexpr int T1 = 512, T2 = 256;  // items per expert: GEMM1 (8192 rows / 16), GEMM2 (4096 rows / 16)
constexpr int RR = 4;              // depth of the partial-sum ring between MMA warps and epilogue
constexpr int MAXT = 8, LOCAL = 32, TOPK = 8;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(b)), "r"(parity)
               : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* b, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok)
               : "r"(smem_u32(b)), "r"(parity)
               : "memory");
  return ok != 0;
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3}], [%4], %5;"
               ::"r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(smem_u32(bar)), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1], %2, [%3], %4;"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int nth_bit(uint32_t m, int k) {
  for (int i = 0; i < k; i++) m &= m - 1;
  return __ffs(m) - 1;
}
// Bit e set when some route of the T tokens goes to local expert e. Experts are numbered by their rank in this mask
// ("slots"), so the work is over the touched experts only.
__device__ __forceinline__ uint32_t touched_mask(const int* __restrict__ ids, int T, int ls, int lane) {
  uint32_t bits = 0;
  for (int r = lane; r < T * TOPK; r += 32) {
    const int e = ids[r] - ls;
    if (e >= 0 && e < LOCAL) bits |= 1u << e;
  }
  return __reduce_or_sync(0xffffffffu, bits);
}
// The same from this lane's (up to) two routes, ids[lane] and ids[lane + 32] (T * TOPK <= 64), -1 for none.
__device__ __forceinline__ uint32_t touched_mask2(int id0, int id1, int ls) {
  const int e0 = id0 - ls, e1 = id1 - ls;
  static_assert(MAXT * TOPK <= 64, "two routes per lane");
  const uint32_t bits = ((e0 >= 0 && e0 < LOCAL) ? 1u << e0 : 0u) | ((e1 >= 0 && e1 < LOCAL) ? 1u << e1 : 0u);
  return __reduce_or_sync(0xffffffffu, bits);
}
// The B fragments (activations, [T <= 8, 4096] BF16, rows past T zero) of this warp's K slice.
__device__ __forceinline__ void load_b(uint32_t (*b)[8], const __nv_bfloat16* src, int T, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int i = 0; i < CH; i++) {
    uint4 u0 = make_uint4(0, 0, 0, 0), u1 = u0;
    if (g < T) {
      const uint4* p = reinterpret_cast<const uint4*>(src + (size_t)g * H + (warp * CH + i) * 64 + 16 * t);
      u0 = p[0];
      u1 = p[1];
    }
    b[i][0] = u0.x;
    b[i][1] = u0.y;
    b[i][2] = u0.z;
    b[i][3] = u0.w;
    b[i][4] = u1.x;
    b[i][5] = u1.y;
    b[i][6] = u1.z;
    b[i][7] = u1.w;
  }
}
__host__ __device__ constexpr size_t inter_off(int S) {
  return (S * ITEM + 16 * S + 16 * RR + RR * KW * 32 * 16 + 127) / 128 * 128;
}
constexpr int STAGES = 3;  // weight ring depth, in items
constexpr size_t SMEM_BYTES = inter_off(STAGES) + MAXT * H * 2 + 16;

template <int STAGES>
__global__ void __launch_bounds__(NT, 1)
    fused(const __grid_constant__ CUtensorMap w1c, const __grid_constant__ CUtensorMap w1s,
          const __grid_constant__ CUtensorMap w2c, const __grid_constant__ CUtensorMap w2s,
          const float* __restrict__ gs1, const float* __restrict__ gs2, const __nv_bfloat16* x,
          const int* ids, int ls, int T, __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y,
          int* __restrict__ done1) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * ITEM);
  uint64_t* empty = full + STAGES;
  uint64_t* rfull = empty + STAGES;
  uint64_t* rempty = rfull + RR;
  float4* red = reinterpret_cast<float4*>(rempty + RR);
  __nv_bfloat16* binter = reinterpret_cast<__nv_bfloat16*>(smem + inter_off(STAGES));
  uint64_t* bfull = reinterpret_cast<uint64_t*>(binter + MAXT * H);
  uint64_t* bempty = bfull + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (warp == KW && lane == 0) {  // the producer inits the barriers: it issues its first items before the CTA syncs
    for (int s = 0; s < STAGES; s++) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], KW);
    }
    for (int r = 0; r < RR; r++) {
      mbar_init(&rfull[r], KW);
      mbar_init(&rempty[r], 1);
    }
    mbar_init(bfull, 1);
    mbar_init(bempty, KW);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  pdl_wait();     // ids and x may come from the previous kernel
  pdl_trigger();  // after the wait: the finalize may read ids/tw
  // ids first (the mask gates the first weight issue), then the MMA warps' K slice of x, both before the stream starts
  const int id0 = lane < T * TOPK ? ids[lane] : -1, id1 = lane + 32 < T * TOPK ? ids[lane + 32] : -1;
  uint32_t b[CH][8];
  if (warp < KW) load_b(b, x, T, warp, lane);
  const uint32_t mask = touched_mask2(id0, id1, ls);
  const int n_act = __popc(mask);
  // This CTA's items: cnt1 GEMM1 items (round-robin), then GEMM2 items: ca2 from a contiguous range over the first
  // n_act - 2 experts, then cm2 and cb2 from its even share of the second-to-last and the last expert.
  const int G = gridDim.x, c = blockIdx.x;
  const int N1 = n_act * T1, N2 = n_act * T2;
  const int cnt1 = c < N1 ? (N1 - 1 - c) / G + 1 : 0;
  const int NA2 = n_act > 1 ? N2 - 2 * T2 : 0, NM2 = n_act > 1 ? N2 - T2 : 0;
  const int bA2 = c * NA2 / G, ca2 = (c + 1) * NA2 / G - bA2;  // NA2 <= 32 * T2: no overflow
  const int bB2 = c * T2 / G, cb2 = (c + 1) * T2 / G - bB2;
  const int cm2 = n_act > 1 ? cb2 : 0, cnt2 = n_act > 0 ? ca2 + cm2 + cb2 : 0;
  const int cnt = cnt1 + cnt2;
  auto tile_of = [&](int n) {  // GEMM1: slot * T1 + tile; GEMM2 (n >= cnt1): slot * T2 + tile
    const int k = n - cnt1;
    return n < cnt1        ? c + n * G
           : k < ca2       ? bA2 + k
           : k < ca2 + cm2 ? NA2 + bB2 + (k - ca2)
                           : NM2 + bB2 + (k - ca2 - cm2);
  };
  // The producer issues one item: GEMM1 (n < cnt1) or GEMM2, codes then scales, into stage s.
  auto issue = [&](int n, int s, uint64_t pol) {
    const int j = tile_of(n);
    const bool g1 = n < cnt1;
    const int tiles = g1 ? T1 : T2, it = j % tiles, w = it % 8;  // item it: share w of row block it / 8
    const int row = (nth_bit(mask, j / tiles) * (tiles / 8) + it / 8) * KSTEPS;
    mbar_expect_tx(&full[s], ITEM);
    tma_2d(smem + s * ITEM, g1 ? &w1c : &w2c, w * CODE_WORDS, row, &full[s], pol);
    tma_2d(smem + s * ITEM + CODES, g1 ? &w1s : &w2s, SCALE_COL + w * SCALE_WORDS, row, &full[s], pol);
  };
  // The first STAGES items (GEMM1, the ring is empty) are issued as soon as the mask is known, before the CTA-wide
  // sync: DRAM is idle until the first issue.
  uint64_t pol = 0;
  int n0 = 0;
  if (warp == KW && lane == 0) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    n0 = min(STAGES, cnt1);
    for (int n = 0; n < n0; n++) issue(n, n, pol);
  }
  __syncthreads();

  if (warp == KW) {  // producer
    if (lane == 0) {
      int pend = -1, plast = -1, nb = 0;  // pend: the slot whose intermediate is due next in binter
      auto try_inter = [&]() -> bool {
        if (ld_acquire(done1 + pend) < T1) return false;
        if (nb > 0) mbar_wait(bempty, (nb - 1) & 1);
        // other CTAs' generic-proxy stores of inter, and our MMA warps' generic reads of binter, before the async copy
        asm volatile("fence.proxy.async.global;\n\tfence.proxy.async.shared::cta;" ::: "memory");
        mbar_expect_tx(bfull, T * H * 2);
        bulk_g2s(binter, inter + (size_t)pend * MAXT * H, T * H * 2, bfull, pol);
        nb++;
        pend = -1;
        return true;
      };
      for (int n = n0; n < cnt; n++) {
        const int s = n % STAGES;
        if (n >= STAGES) {
          const uint32_t par = ((n / STAGES) & 1) ^ 1;
          while (pend >= 0 && !mbar_test(&empty[s], par)) try_inter();
          mbar_wait(&empty[s], par);
        }
        issue(n, s, pol);
        const int j = tile_of(n);
        if (n >= cnt1 && j / T2 != plast) {
          if (pend >= 0)
            while (!try_inter()) __nanosleep(32);
          pend = plast = j / T2;
          try_inter();
        }
      }
      while (pend >= 0 && !try_inter()) __nanosleep(32);
    }
    return;
  }

  const int g = lane >> 2, t = lane & 3;
  if (warp == KW + 1) {  // epilogue
    const int e_lane = lane < n_act ? nth_bit(mask, lane) : 0;
    const float gs1_lane = lane < n_act ? epilogue_scale(gs1[e_lane]) : 0.f;
    const float gs2_lane = lane < n_act ? epilogue_scale(gs2[e_lane]) : 0.f;
    int pcount = 0;
    for (int n = 0; n < cnt; n++) {
      const bool p2 = n >= cnt1;
      const int j = tile_of(n);
      const int slot = p2 ? j / T2 : j / T1, tile = p2 ? j % T2 : j % T1;
      const int r = n % RR;
      mbar_wait(&rfull[r], (n / RR) & 1);
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < KW; w++) {
        const float4 v = red[(r * KW + w) * 32 + lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&rempty[r]);
      // accumulator: (x, y) = tile row g for tokens 2t, 2t+1; (z, w) = tile row g + 8
      if (!p2) {  // rows g: gate, g + 8: up
        const float sc = __shfl_sync(0xffffffffu, gs1_lane, slot);
        const float gt[2] = {gemm_out(sum.x, sc), gemm_out(sum.y, sc)};
        const float up[2] = {gemm_out(sum.z, sc), gemm_out(sum.w, sc)};
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int tok = 2 * t + q;
          if (tok < T)
            inter[((size_t)slot * MAXT + tok) * H + tile * 8 + g] =
                __float2bfloat16(__fdividef(gt[q], 1.f + __expf(-gt[q])) * up[q]);
        }
        pcount++;
        if (n + 1 == cnt1 || tile_of(n + 1) / T1 != slot) {
          __syncwarp();
          if (lane == 0) red_release_add(done1 + slot, pcount);
          pcount = 0;
        }
      } else {
        const float sc = __shfl_sync(0xffffffffu, gs2_lane, slot);
        const float v[4] = {gemm_out(sum.x, sc), gemm_out(sum.y, sc), gemm_out(sum.z, sc), gemm_out(sum.w, sc)};
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int tok = 2 * t + (q & 1);
          if (tok < T) y[((size_t)slot * MAXT + tok) * H + tile * 16 + g + (q >> 1) * 8] = __float2bfloat16(v[q]);
        }
      }
    }
    return;
  }

  // MMA warps (b holds x, loaded right after the wait)
  auto item = [&](const int n) {
    const int s = n % STAGES;
    mbar_wait(&full[s], (n / STAGES) & 1);
    const uint8_t* st = smem + s * ITEM;
    uint4 wv[CH];
#pragma unroll
    for (int i = 0; i < CH; i++) wv[i] = *reinterpret_cast<const uint4*>(st + ((warp * CH + i) * 32 + lane) * 16);
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(st + CODES) + warp * CH * 32 + lane;
    uint32_t sw[CH / 2];  // two k steps per word, as scale_splat's selectors expect
#pragma unroll
    for (int i = 0; i < CH / 2; i++) sw[i] = sc[2 * i * 32] | ((uint32_t)sc[(2 * i + 1) * 32] << 16);
    // WAR: order these generic reads of the stage before the producer's next async-proxy write into it
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
    float acc[4][4] = {};
#pragma unroll
    for (int i = 0; i < CH; i++) {
      const uint32_t sg = scale_splat(sw[i >> 1], (i & 1) ? 0x4242 : 0x4040);  // row g's block scale
      const uint32_t sh = scale_splat(sw[i >> 1], (i & 1) ? 0x4343 : 0x4141);  // row g + 8's
      const uint32_t wa[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
#pragma unroll
      for (int kt = 0; kt < 4; kt++) {
        uint32_t a[4];
        dequant8(wa[kt], a);
        a[0] = hmul2(a[0], sg);
        a[2] = hmul2(a[2], sg);
        a[1] = hmul2(a[1], sh);
        a[3] = hmul2(a[3], sh);
        mma16816(acc[kt], a, b[i][2 * kt], b[i][2 * kt + 1]);
      }
    }
    const int r = n % RR;
    if (n >= RR) mbar_wait(&rempty[r], ((n / RR) & 1) ^ 1);
    red[(r * KW + warp) * 32 + lane] = make_float4(
        (acc[0][0] + acc[2][0]) + (acc[1][0] + acc[3][0]), (acc[0][1] + acc[2][1]) + (acc[1][1] + acc[3][1]),
        (acc[0][2] + acc[2][2]) + (acc[1][2] + acc[3][2]), (acc[0][3] + acc[2][3]) + (acc[1][3] + acc[3][3]));
    __syncwarp();
    if (lane == 0) mbar_arrive(&rfull[r]);
  };
  for (int n = 0; n < cnt1; n++) item(n);
  int n = cnt1, nbr = 0;
  while (n < cnt) {  // GEMM2, one expert (slot) at a time: its intermediate becomes the B operand
    const int slot = tile_of(n) / T2;
    mbar_wait(bfull, nbr & 1);
    load_b(b, binter, T, warp, lane);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // WAR on binter, as on the ring
    __syncwarp();
    if (lane == 0) mbar_arrive(bempty);
    nbr++;
    const int k = n - cnt1;
    const int end = cnt1 + (k < ca2 ? min(ca2, (slot + 1) * T2 - bA2) : k < ca2 + cm2 ? ca2 + cm2 : cnt2);
    for (; n < end; n++) item(n);
  }
}

// One CTA per token, 8 hidden values per thread: out = sum over local routes k of tw_k * rmsnorm(y_k * nw).
__global__ void __launch_bounds__(512)
    finalize(const __nv_bfloat16* __restrict__ y, const float* __restrict__ tw, const int* __restrict__ ids, int ls,
             const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, int T, float eps,
             int* __restrict__ done1) {
  __shared__ __align__(16) float red[TOPK][16];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float w[8];
  {
    const uint4 u = *reinterpret_cast<const uint4*>(nw + tid * 8);
    const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; j++) w[j] = __bfloat162float(bb[j]);
  }
  // ids and tw are complete before the wait: fused triggers this launch only after its own griddepcontrol.wait.
  const uint32_t mask = touched_mask(ids, T, ls, lane);
  int slot[TOPK];
  float twv[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    const int e = ids[t * TOPK + k] - ls;
    slot[k] = (e >= 0 && e < LOCAL) ? __popc(mask & ((1u << e) - 1u)) : -1;
    twv[k] = tw[t * TOPK + k];
  }
  // Pass 0 runs the whole body before griddepcontrol.wait, on whatever y holds, and drops its result: it only brings
  // the body's instructions in while fused is still running (they would otherwise be fetched cold, ~1.3 us of the
  // tail). Pass 1, after the wait, is the real one. Keep the loop rolled.
#pragma unroll 1
  for (int pass = 0; pass < 2; pass++) {
    if (pass == 1) {
      pdl_wait();  // fused has finished: y is complete and done1 can be cleared
      pdl_trigger();
      if (t == 0 && tid < LOCAL) done1[tid] = 0;
    }
    uint4 u[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      u[k] = make_uint4(0, 0, 0, 0);
      if (slot[k] >= 0) u[k] = __ldcg(reinterpret_cast<const uint4*>(y + ((size_t)slot[k] * MAXT + t) * H + tid * 8));
    }
    // slot[] is the same in every thread of the CTA, so the branches and the shuffles are uniform
    float xv[TOPK][8];
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      if (slot[k] < 0) continue;
      const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&u[k]);
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        xv[k][j] = __bfloat162float(bb[j]) * w[j];
        ss += xv[k][j] * xv[k][j];
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) red[k][warp] = ss;
    }
    __syncthreads();
    float acc[8] = {};
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      if (slot[k] < 0) continue;
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) tot += red[k][i];
      const float f = rsqrtf(tot / H + eps) * twv[k];
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] += xv[k][j] * f;
    }
    uint4 o;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
    for (int j = 0; j < 8; j++) ob[j] = __float2bfloat16_rn(acc[j]);
    if (pass == 1) *reinterpret_cast<uint4*>(out + (size_t)t * H + tid * 8) = o;
    __syncthreads();  // red[] is rewritten by the next pass
  }
}

// A [stages, 1152] uint32 view of a merged bank with a (box_x, KSTEPS) box: one item's codes or scales.
CUtensorMap bank_map(const torch::Tensor& bank, int box_x) {
  TORCH_CHECK(bank.is_contiguous() && bank.size(-1) == STAGE_WORDS * 4 && bank.numel() % (STAGE_WORDS * 4) == 0);
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)STAGE_WORDS, (cuuint64_t)(bank.numel() / (STAGE_WORDS * 4))};
  const cuuint64_t strides[1] = {(cuuint64_t)STAGE_WORDS * 4};
  const cuuint32_t box[2] = {(cuuint32_t)box_x, (cuuint32_t)KSTEPS}, es[2] = {1, 1};
  TORCH_CHECK(
      tensor_map_encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, bank.data_ptr(), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                           // no L2 promotion of the 64 B scale rows: promoted to 256 B they cost the small-T loads 2-9%
                           box_x == SCALE_WORDS ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
      "cuTensorMapEncodeTiled failed");
  return m;
}

}  // namespace

void small_t_moe(torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor x,
                 torch::Tensor ids, torch::Tensor tw, int64_t local_start, torch::Tensor nw, torch::Tensor inter,
                 torch::Tensor y, torch::Tensor out, torch::Tensor done1, int64_t grid, double eps) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int T = x.size(0);
  TORCH_CHECK(T >= 1 && T <= MAXT && x.size(1) == H && x.is_contiguous() && ids.is_contiguous() && tw.is_contiguous());
  TORCH_CHECK(grid <= T2 && done1.numel() >= LOCAL);  // every CTA gets a share of each of the last two experts
  TORCH_CHECK(w1.numel() == (int64_t)LOCAL * T1 / 8 * KSTEPS * STAGE_WORDS * 4 &&
                  w2.numel() == (int64_t)LOCAL * T2 / 8 * KSTEPS * STAGE_WORDS * 4,
              "small_t: not a merged plain-scale bank");
  static bool init = false;  // SGLang runs one device per process
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(fused<STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES));
    init = true;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  launch(fused<STAGES>, dim3(grid), dim3(NT), SMEM_BYTES, stream, true, true, bank_map(w1, CODE_WORDS),
         bank_map(w1, SCALE_WORDS), bank_map(w2, CODE_WORDS), bank_map(w2, SCALE_WORDS), gs1.data_ptr<float>(),
         gs2.data_ptr<float>(), (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), (int)local_start, T,
         (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), done1.data_ptr<int>());
  launch(finalize, dim3(T), dim3(512), 0, stream, true, false, (const __nv_bfloat16*)y.data_ptr(), tw.data_ptr<float>(),
         ids.data_ptr<int>(), (int)local_start, (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), T,
         (float)eps, done1.data_ptr<int>());
}
"""
SMALL_T_CPP = """
void small_t_moe(torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor x,
                 torch::Tensor ids, torch::Tensor tw, int64_t local_start, torch::Tensor nw, torch::Tensor inter,
                 torch::Tensor y, torch::Tensor out, torch::Tensor done1, int64_t grid, double eps);
"""
# Prepacking (lossless: the same E2M1 codes and E4M3 bytes, reordered). For one 16-row tile and one 64-wide k step, lane
# (g, t) holds 4 words (k sub-steps kt), each the 8 codes of its m16n8k16 A fragment: rows g / g + 8, k pairs 2t, 2t+1
# and 2t + 8, 2t + 9 of that 16-wide k step (_FRAG). The bits of each word are placed so that dequant8's four masks
# pull the 8 codes out as 4 BF16 pairs (_DQ_SRC).
# (row offset, k offset / 4 within kt) per code
_FRAG = [(0, 0), (0, 1), (8, 0), (8, 1), (0, 2), (0, 3), (8, 2), (8, 3)]
# code bit -> BF16 bits (low, high half) it must land on
_DQ_TARGET = {0: (6, 22), 1: (7, 23), 2: (8, 24), 3: (15, 31)}
_DQ_SRC_OF_TARGET = [  # dequant8 register i // 2: word bit that ends up on each target bit
    {b: b for b in (6, 7, 8, 15, 22, 23, 24, 31)},
    {b: b - 4 for b in (6, 7, 8, 15, 22, 23, 24, 31)},
    {b: (b + 6) % 32 for b in (6, 7, 8, 15, 22, 23, 24, 31)},
    {6: 0, 7: 1, 15: 9, 22: 16, 23: 17, 31: 25, 8: 10, 24: 26},
]
_DQ_SRC = [
    [_DQ_SRC_OF_TARGET[i // 2][_DQ_TARGET[cb][i % 2]] for cb in range(4)]
    for i in range(8)
]
assert sorted(b for e in _DQ_SRC for b in e) == list(range(32))


def _dq_xor3(w):
    """dequant8's register 3 is ((q << 6) ^ (q >> 2)) & M: re-solve its 8 source bits {0, 1, 9, 10, 16, 17, 25, 26}
    so each XOR yields the bit _DQ_SRC put there."""
    b = lambda i: (w >> i) & 1  # noqa: E731
    q = {
        0: b(0) ^ b(8),
        10: b(10) ^ b(2),
        16: b(16) ^ b(24),
        26: b(26) ^ b(18),
        25: b(25),
    }
    q[17] = b(17) ^ q[25]
    q[9] = b(9) ^ q[17]
    q[1] = b(1) ^ q[9]
    return (w & ~sum(1 << i for i in q)) | sum(v << i for i, v in q.items())


def _zero_blocks_canonical(wq, sf):
    """A block whose scale is +-0 dequantizes to zeros whatever its codes. Rewrite it losslessly as zero codes under the
    nearest nonzero scale in its row (1.0 if there is none; any positive normal scale is lossless here), so that a
    quantizer's all-zero blocks don't push the whole layer onto the stock path: the fused dequant needs normal scales.
    """
    b = sf.view(torch.uint8)
    z = (b & 0x7F) == 0
    if not bool(z.any()):
        return wq, sf
    fill = b.masked_fill(z, 0)
    # spread the neighbours' scales into runs of zero blocks
    for _ in range(ZERO_FILL_STEPS):
        if bool((fill != 0).all()):
            break
        fill = torch.where(
            fill == 0, torch.maximum(fill.roll(1, -1), fill.roll(-1, -1)), fill
        )
    fill = fill.masked_fill(fill == 0, 0x38)  # E4M3 1.0
    q = wq.view(*b.shape, 8).masked_fill(z.unsqueeze(-1), 0).view(wq.shape)
    return q, fill.view(torch.float8_e4m3fn)


# ---------------------------------------------------------------------------------------------------------------------
# Fused path (9..PREFILL_MAX_TOKENS tokens): one persistent cooperative kernel (moe_fused) routes, gathers the routed
# rows, then runs GEMM1 + SwiGLU and GEMM2 tiles per (expert, unit of <= NT_MAX routes) off a work queue; a finalize
# kernel applies the post-expert norm and the weighted sum. Per CTA, two consumer warpgroups dequantize E2M1 x E4M3 to
# BF16 in registers and run wgmma (mma.sync for 8-route units); warp 8 streams weights (bulk copies) and activations
# (TMA) through an 8-stage ring; warp 9 publishes finished GEMM1 tiles to the other CTAs, whose GEMM2 tiles wait on
# them. Measured 1.8-2.1x stock Marlin at 16 and 32 tokens, where stock runs 4 kernels plus the align pass.
# ---------------------------------------------------------------------------------------------------------------------
BIG_MAX_TOKENS = 512  # validated range of the 64-route build (its gather slices hold 32 routes per CTA, 2 CTAs/SM)
FUSED_THREADS = 256
# Prefill sizes (chunked prefill): the same kernel built with 128-route units (wgmma N=128, 1 CTA/SM) halves the weight
# and dequant work per FLOP; one launch per step (4096-token slices measured 10% slower at 16384 tokens: each re-reads
# the weights and drains its own tail). Validated up to 16384 (--chunked-prefill-size); above it forward() slices
# the step (a layer with a bank has no Marlin copy to fall back on: keeping one would double the experts' memory).
PREFILL_MAX_TOKENS = 16384
# Build knobs of the fused builds. MAX_UNITS: worst-case units (routes / NT_MAX + one partial unit per expert);
# MAX_GP: gather slice per CTA (routes / CTAs, 132 CTAs in the prefill build); SLICED_ROUTE: see FUSED_BIG_SRC.
BIG_BUILD = {"NT_MAX": 64, "MAX_UNITS": 128, "MAX_GP": 32, "MIN_BLOCKS": 2}
PREFILL_BUILD = {
    "NT_MAX": 128,
    "MAX_UNITS": PREFILL_MAX_TOKENS * TOP_K // 128 + LOCAL_EXPERTS,
    "MAX_GP": 1024,
    "MIN_BLOCKS": 1,
    "SLICED_ROUTE": 1,
    "FIN_WARP_MIN_TOKENS": 4096,
    "WEIGHT_L2_KEEP": 1,
}
# SGLANG_MUSE_SPARK_MOE_DEFER_EPI adds these to the prefill build (see DEFER_EPI in FUSED_BIG_SRC).
DEFER_EPI_BUILD = {"DEFER_EPI": 1, "EPI_WARPS": 3}
# Mid band (BIG_MAX_TOKENS < T <= the env bound): 64-route units at 2 CTAs/SM with the prefill build's sliced routing
# and L2 keep policy; tables fit any routing up to MID_CAP tokens. Bit-identical to the other fused builds. Measured
# 1.02-1.07x sustained (700 W cap) at 513..896 under the model's routing, 0.9x under skewed, loses above ~1024.
MID_CAP = 2048
MID_BUILD = {
    "NT_MAX": 64,
    "MAX_UNITS": MID_CAP * TOP_K // 64 + LOCAL_EXPERTS,
    "MAX_GP": 64,
    "MIN_BLOCKS": 2,
    "SLICED_ROUTE": 1,
    "WEIGHT_L2_KEEP": 1,
}


def _mid_max_tokens() -> int:
    """The mid band's upper bound (0: no mid band), from SGLANG_MUSE_SPARK_MOE_MID_MAX_TOKENS."""
    n = min(envs.SGLANG_MUSE_SPARK_MOE_MID_MAX_TOKENS.get(), MID_CAP)
    return n if n > BIG_MAX_TOKENS else 0


def _wgmma_fns():
    out = []
    # the wgmma_n<N> the fused builds use (N = 8 runs mma.sync: mma_step)
    for n in [*range(16, 65, 8), 80, 96, 112, 128]:
        nr = n // 2
        dregs = ",".join(f"%{i}" for i in range(nr))
        a0 = nr
        args_d = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        out.append(f"""
template <>
__device__ __forceinline__ void wgmma_n<{n}>(float* d, const uint32_t* a, uint64_t desc) {{
  asm volatile(
      "{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dregs}}}, "
      "{{%{a0},%{a0 + 1},%{a0 + 2},%{a0 + 3}}}, %{a0 + 4}, p, 1, 1, 0;\\n}}\\n"
      : {args_d}
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}}""")
    return "\n".join(out)


def _big_tile_rows(mode, n_rows, device):
    """[n_rb, warp (8), 16] global weight row of each tile row."""
    r16 = torch.arange(16, device=device)
    w = torch.arange(8, device=device).view(1, -1, 1)
    if mode == 1:
        half = n_rows // 2
        nrb = half // 64
        rb = torch.arange(nrb, device=device).view(-1, 1, 1)
        return (
            rb * 64
            + w * 8
            + (r16 % 8).view(1, 1, -1)
            + (r16 // 8).view(1, 1, -1) * half
        )
    nrb = n_rows // 128
    rb = torch.arange(nrb, device=device).view(-1, 1, 1)
    return rb * 128 + w * 16 + r16.view(1, 1, -1)


def _big_index_maps(mode, n_rows, K, device):
    """Where each bank byte comes from, in factored form (no full-size map is built; the w13 one would be 256 MB of
    int64). Bank row rb * n_ks + ks (tile row block rb, k step ks) holds, in order, the words of its codes, word w of
    lane (g, t) and sub-step kt packing codes nib 0..7: code [rb, ks, w, lane, kt, nib] is nibble shift[...] of
    checkpoint byte [row[rb, 0, w, lane, 0, nib], kbyte[0, ks, 0, lane, kt, nib]]; then its scale bytes
    [rb, ks, w, lane, half] = scale [srow[rb, 0, w, lane, half], kb[0, ks, 0, lane, 0]].
    """
    rows = _big_tile_rows(mode, n_rows, device)
    nrb = rows.shape[0]
    nks = K // 64
    lane = torch.arange(32, device=device)
    g, t = lane // 4, lane % 4
    nib_r = torch.tensor([_FRAG[j][0] for j in range(8)], device=device)
    nib_k = torch.tensor([_FRAG[j][1] for j in range(8)], device=device)
    i_rb = torch.arange(nrb, device=device).view(-1, 1, 1, 1, 1, 1)
    i_w = torch.arange(8, device=device).view(1, 1, -1, 1, 1, 1)
    i_r = g.view(1, 1, 1, -1, 1, 1) + nib_r.view(1, 1, 1, 1, 1, -1)
    row = rows[i_rb, i_w, i_r]
    k = (
        torch.arange(nks, device=device).view(1, -1, 1, 1, 1, 1) * 64
        + 16 * t.view(1, 1, 1, -1, 1, 1)
        + 4 * torch.arange(4, device=device).view(1, 1, 1, 1, -1, 1)
        + nib_k.view(1, 1, 1, 1, 1, -1)
    )
    j_rb = torch.arange(nrb, device=device).view(-1, 1, 1, 1, 1)
    j_w = torch.arange(8, device=device).view(1, 1, -1, 1, 1)
    j_r = g.view(1, 1, 1, -1, 1) + 8 * torch.arange(2, device=device).view(
        1, 1, 1, 1, -1
    )
    srow = rows[j_rb, j_w, j_r]
    kb = torch.arange(nks, device=device).view(1, -1, 1, 1, 1) * 4 + t.view(
        1, 1, 1, -1, 1
    )
    return row, k >> 1, ((k & 1) * 4).to(torch.uint8), srow, kb


def _word_table(device):
    """int32 [8 * 16]: entry j * 16 + v is the bank word bits of code value v at position j of the word's 8 codes
    (_DQ_SRC placement, then _dq_xor3). _dq_xor3 is linear over GF(2), so a word is the XOR of its 8 entries.
    """
    tab = [
        _dq_xor3(sum(((v >> b) & 1) << _DQ_SRC[j][b] for b in range(4)))
        for j in range(8)
        for v in range(16)
    ]
    return torch.tensor(
        [w - 2**32 if w >= 2**31 else w for w in tab], dtype=torch.int32, device=device
    )


# Bank rows (4.5 KB each) packed per step of _big_pack: bounds its temporaries to ~40 MB.
PACK_ROWS = 256


def _scales_supported(sf):
    """True when every block scale is +-0 (_zero_blocks_canonical rewrites those as positive normals) or a positive
    normal E4M3, as the fused dequant needs; checked one expert at a time, before the bank is allocated.
    """
    for e in range(sf.shape[0]):
        b = sf[e].view(torch.uint8)
        z = (b & 0x7F) == 0
        normal = ((b & 0x80) == 0) & ((b & 0x78) != 0) & (b != 0x7F)  # 0x7F is NaN
        if not bool((z | normal).all()):
            return False
    return True


def _big_pack(wq, wsf, maps, out):
    """wq uint8 [E, R, K/2] + wsf e4m3 [E, R, K/16] -> out, the merged bank, uint8 [E, n, 256*16 + 256*2]: per (row
    block, k step) the 4 KB of codes (int32 words) then the 512 B of scales (uint8 pairs), which the producer warp loads
    with one bulk copy. One expert and PACK_ROWS bank rows at a time (zero-scale blocks canonicalised per expert), so a
    load holds the checkpoint tensors, the bank and ~40 MB of temporaries."""
    row, kbyte, shift, srow, kb = maps
    nrb, nks = row.shape[0], kbyte.shape[1]
    code_bytes, scale_bytes = FUSED_THREADS * 16, FUSED_THREADS * 2
    tab = _word_table(wq.device)
    joff = torch.arange(8, device=wq.device) * 16
    step = max(1, PACK_ROWS // nks)
    for e in range(wq.shape[0]):
        q, sf = _zero_blocks_canonical(wq[e], wsf[e])
        sb = sf.view(torch.uint8)
        dst = out[e].view(nrb, nks, code_bytes + scale_bytes)
        for r0 in range(0, nrb, step):
            c = (q[row[r0 : r0 + step], kbyte] >> shift) & 0xF
            w = tab[c.view(-1, 8).long() + joff]
            w = w[:, :4] ^ w[:, 4:]
            w = w[:, :2] ^ w[:, 2:]
            w = w[:, 0] ^ w[:, 1]
            dst[r0 : r0 + step, :, :code_bytes] = w.view(torch.uint8).view(
                -1, nks, code_bytes
            )
            dst[r0 : r0 + step, :, code_bytes:] = sb[srow[r0 : r0 + step], kb].view(
                -1, nks, scale_bytes
            )
            del c, w
        del q, sf, sb
    return out


FUSED_BIG_SRC = _CUDA_COMMON + r"""
namespace {
#define THREADS 256
#define KSTEP 64
#define LOCAL 32
// Build knobs, always passed by _module (BIG_BUILD, PREFILL_BUILD): NT_MAX routes per unit (the wgmma N), MAX_UNITS
// and MAX_GP unit-table and gather-slice capacity, MIN_BLOCKS CTAs/SM.
// SLICED_ROUTE 1 (the prefill build): each CTA scans only its slice of the routes, the per-expert counts meet in one
// grid-wide barrier, and each CTA gathers its own routes' rows (a warp per row); 0: every CTA scans all routes.
#ifndef SLICED_ROUTE
#define SLICED_ROUTE 0
#endif
// DEFER_EPI 1 (the prefill build under SGLANG_MUSE_SPARK_MOE_DEFER_EPI=1): a consumer warpgroup ends a tile by packing
// its FP32 accumulators to BF16 (the epilogue's first rounding, cvt.rn.bf16x2, so exact) into a 32 KB smem stash and
// goes straight to the next tile, while EPI_WARPS epilogue warps (warp 9 on, warp 9 was the GEMM1-done releaser) replay
// each consumer warp's epilogue from the stash (same epilogue<MODE, NT>, same lanes) and, for GEMM1 tiles, release
// Q_DONE after a named barrier of their own. The tensor pipe no longer idles through the epilogue (~11% of a tile):
// bit-identical, 1.05-1.07x on single calls at 1024..16384 tokens, ~1.01x sustained under the 700 W cap (the time saved
// is not energy saved).
#ifndef DEFER_EPI
#define DEFER_EPI 0
#endif
// A unit's routes round up to TILE_STEP rows: 8 tile sizes (TILE_STEP .. NT_MAX) in either build.
#define TILE_STEP (NT_MAX / 8)
#define STAGES 8
#define GRP 2
#define MMAN 8
#if DEFER_EPI
#define CTA_THREADS (THREADS + 32 + 32 * EPI_WARPS)
#else
#define CTA_THREADS (THREADS + 64)
#endif
#define RPW_REG 8
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_n(float* d, const uint32_t* a, uint64_t desc);
WGMMA_FNS
struct Units {
  int n;
  int total;
  int e[MAX_UNITS];
  int start[MAX_UNITS];
  int len[MAX_UNITS];
};
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\nmov.b32 %0, {l, l};\nmul.rn.bf16x2 %0, %1, %0;\n}\n"
      : "=&r"(d)
      : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\nmov.b32 %0, {h, h};\nmul.rn.bf16x2 %0, %1, %0;\n}\n"
      : "=&r"(d)
      : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ void dequant_step(uint4 wv, uint32_t sv, uint32_t (*a)[4]) {
  const uint32_t s2 = scale_splat(sv, 0x4140);
  const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int kt = 0; kt < 4; kt++) {
    dequant8(wa[kt], a[kt]);
    a[kt][0] = hmul2_lo(a[kt][0], s2);
    a[kt][2] = hmul2_lo(a[kt][2], s2);
    a[kt][1] = hmul2_hi(a[kt][1], s2);
    a[kt][3] = hmul2_hi(a[kt][3], s2);
  }
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}
template <int N>
__device__ __forceinline__ void mma_step(float* acc, uint32_t (*a)[4], uint32_t xbase) {
  const int lane = threadIdx.x & 31, row = lane & 7, mi = lane >> 3;
#pragma unroll
  for (int nb = 0; nb < N / 8; nb++) {
    const uint32_t ra = xbase + (nb * 8 + row) * 128;
#pragma unroll
    for (int p = 0; p < 2; p++) {
      uint32_t b[4];
      ldsm4(ra + (((4 * p + mi) ^ row) << 4), b);
      mma16816(acc + nb * 4, a[2 * p], b[0], b[1]);
      mma16816(acc + nb * 4, a[2 * p + 1], b[2], b[3]);
    }
  }
}
__device__ __forceinline__ void keep(uint32_t (*a)[4]) {
#pragma unroll
  for (int kt = 0; kt < 4; kt++) asm volatile("" : "+r"(a[kt][0]), "+r"(a[kt][1]), "+r"(a[kt][2]), "+r"(a[kt][3]));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n"
               ::"r"(bar), "r"(parity)
               : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
// WEIGHT_L2_KEEP 1 (the prefill build): a unit whose expert has a later unit (the next ones off the work queue, e.g.
// ~7 per expert at 16384 tokens) loads the expert's weight tiles evict_normal, so that unit re-reads them from L2;
// an expert's last (or only) unit keeps evict_first. Under the 700 W power cap the DRAM re-reads it saves are 2-7% of
// the call's energy, and so of its time, from ~2048 tokens up (and on skewed routing from 1024).
#ifndef WEIGHT_L2_KEEP
#define WEIGHT_L2_KEEP 0
#endif
__device__ __forceinline__ uint64_t evict_normal_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1], %2, [%3], %4;\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* map, int x, int y, int z, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3, %4}], [%5];\n"
               ::"r"(dst), "l"(map), "r"(x), "r"(y), "r"(z), "r"(bar)
               : "memory");
}
#define NKS 64
#define H_U4 (NKS * KSTEP / 8)  // uint4 per activation row
#define XB (NT_MAX * KSTEP * 2)
#define WS_BYTES (THREADS * 18)
#define OFF_W (STAGES * XB)
#define OFF_BAR (OFF_W + STAGES * WS_BYTES)
#define BAR_FULL 0
#define BAR_EMPTY (STAGES * 8)
#define BAR_TFULL (2 * STAGES * 8)
#define BAR_TEMPTY (2 * STAGES * 8 + 16)
#define BAR_EMPTYW (2 * STAGES * 8 + 32)
#define OFF_TINFO (OFF_BAR + 3 * STAGES * 8 + 32)
#if DEFER_EPI
#define OFF_SBAR (OFF_TINFO + 32)
#define OFF_SMETA (OFF_SBAR + 16)
#define OFF_STASH (OFF_SMETA + 32)
#define SMEM_BYTES (OFF_STASH + THREADS * 128 + 1024)
#else
#define SMEM_BYTES (OFF_TINFO + 32 + 1024)
#endif
struct ActMaps {
  CUtensorMap m[8];
};
struct TileDesc {
  int mode, u, rb, nks;
};
__device__ __forceinline__ TileDesc decode_tile(int tile, int n1, int ntiles, int nrb1, int nrb2) {
  TileDesc d;
  d.nks = NKS;
  if (tile >= ntiles) {
    d.mode = 0;
    d.u = d.rb = 0;
  } else if (tile < n1) {
    d.mode = 1;
    d.u = tile / nrb1;
    d.rb = tile - d.u * nrb1;
  } else {
    const int t2 = tile - n1;
    d.mode = 2;
    d.u = t2 / nrb2;
    d.rb = t2 - d.u * nrb2;
  }
  return d;
}
template <int N>
__device__ __forceinline__ void mainloop(uint32_t sb, const unsigned char* smem, float* acc, uint32_t ph0) {
  const int tid = threadIdx.x;
  const uint4* wsm = reinterpret_cast<const uint4*>(smem + OFF_W) + tid;
  const uint16_t* ssm = reinterpret_cast<const uint16_t*>(smem + OFF_W + THREADS * 16) + tid;
  const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
  const uint32_t emptyw0 = sb + OFF_BAR + BAR_EMPTYW;
  uint32_t aA[4][4], aB[4][4];
  mbar_wait(full0, ph0);
  dequant_step(wsm[0], ssm[0], aA);
  const uint64_t desc0 = ((uint64_t)(1024 >> 4) << 32) | (1ull << 62) | (uint64_t)((sb & 0x3FFFF) >> 4);
  uint32_t ph = ph0;
#pragma unroll 1
  for (int ks0 = 0; ks0 < NKS; ks0 += STAGES, ph ^= 1) {
#pragma unroll
    for (int u = 0; u < STAGES; u++) {
      uint32_t(*cur)[4] = (u & 1) ? aB : aA;
      uint32_t(*nxt)[4] = (u & 1) ? aA : aB;
      if constexpr (N <= MMAN) {
        mma_step<N>(acc, cur, sb + ((u - u % GRP) * XB + (u % GRP) * N * 128));
      } else {
        wg_fence();
#pragma unroll
        for (int kt = 0; kt < 4; kt++)
          wgmma_n<N>(acc, cur[kt], desc0 + (uint64_t)((((u - u % GRP) * XB + (u % GRP) * N * 128) + kt * 32) >> 4));
        wg_commit();
      }
      if (u + 1 < STAGES || ks0 + STAGES < NKS) {
        const int un = (u + 1) & (STAGES - 1);
        if (un % GRP == 0) mbar_wait(full0 + un * 8, (u + 1 < STAGES) ? ph : ph ^ 1);
        dequant_step(wsm[un * (WS_BYTES / 16)], ssm[un * (WS_BYTES / 2)], nxt);
        if (un % GRP == GRP - 1) mbar_arrive(emptyw0 + un * 8);
      }
      if constexpr (N > MMAN) {
        wg_wait<0>();
        keep(cur);
      }
      if (u % GRP == GRP - 1) mbar_arrive(empty0 + u * 8);
    }
  }
}
template <int MODE, int NT>
__device__ __forceinline__ void epilogue(const float* acc, float scale, int start, int T, int rb, int lane, int wi,
                                         __nv_bfloat16* __restrict__ out, int out_ld) {
  const int g = lane >> 2, t2 = (lane & 3) * 2;
  const bool odd = g & 1;
  if (MODE == 1) {
    const int col = rb * 64 + wi * 8 + g;
    const int o = col & 63;
    const int lcol = (col & ~63) + ((o >> 2) & 3) * 16 + ((o >> 1) & 1) * 8 + (o >> 4) * 2 + (o & 1);
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float h[2];
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const float gt = gemm_out(acc[j * 4 + q], scale), up = gemm_out(acc[j * 4 + 2 + q], scale);
        h[q] = gt / (1.f + __expf(-gt)) * up;
      }
      const __nv_bfloat16 mine = __float2bfloat16(odd ? h[1] : h[0]), give = __float2bfloat16(odd ? h[0] : h[1]);
      const __nv_bfloat16 rcv =
          __ushort_as_bfloat16((unsigned short)__shfl_xor_sync(0xffffffffu, (int)__bfloat16_as_ushort(give), 4));
      __nv_bfloat162 pr;
      pr.x = odd ? rcv : mine;
      pr.y = odd ? mine : rcv;
      const int tok = j * 8 + t2 + (odd ? 1 : 0);
      if (tok < T) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(start + tok) * out_ld + (lcol & ~1)) = pr;
    }
  } else {
    const int col = rb * 128 + wi * 16 + g;
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const __nv_bfloat162 t0 = __floats2bfloat162_rn(gemm_out(acc[j * 4 + 0], scale), gemm_out(acc[j * 4 + 2], scale));
      const __nv_bfloat162 t1 = __floats2bfloat162_rn(gemm_out(acc[j * 4 + 1], scale), gemm_out(acc[j * 4 + 3], scale));
      const __nv_bfloat162 give = odd ? t0 : t1, mine = odd ? t1 : t0;
      const uint32_t rv = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&give), 4);
      const __nv_bfloat162 rcv = *reinterpret_cast<const __nv_bfloat162*>(&rv);
      __nv_bfloat162 r0, r1;
      r0.x = odd ? rcv.x : mine.x;
      r0.y = odd ? mine.x : rcv.x;
      r1.x = odd ? rcv.y : mine.y;
      r1.y = odd ? mine.y : rcv.y;
      const int tok = j * 8 + t2 + (odd ? 1 : 0);
      if (tok < T) {
        __nv_bfloat16* row = out + (size_t)(start + tok) * out_ld + (col & ~1);
        *reinterpret_cast<__nv_bfloat162*>(row) = r0;
        *reinterpret_cast<__nv_bfloat162*>(row + 8) = r1;
      }
    }
  }
}
#if DEFER_EPI
__device__ __forceinline__ void stash_put(uint32_t sb, unsigned char* smem, const float* acc, int mode, int u, int rb,
                                          int nt, uint32_t& sph) {
  const int tid = threadIdx.x;
  mbar_wait(sb + OFF_SBAR + 8, sph ^ 1);
  sph ^= 1;
  if (tid == 0) {
    int* meta = reinterpret_cast<int*>(smem + OFF_SMETA);
    meta[0] = mode; meta[1] = u; meta[2] = rb; meta[3] = nt;
  }
  if (mode) {
    uint4* st = reinterpret_cast<uint4*>(smem + OFF_STASH) + tid;
#pragma unroll
    for (int q = 0; q < NT_MAX / 16; q++) {
      uint32_t w4[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(w4[i]) : "f"(acc[q * 8 + 2 * i + 1]), "f"(acc[q * 8 + 2 * i]));
      st[q * THREADS] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
    }
  }
  mbar_arrive(sb + OFF_SBAR);
}
__device__ __forceinline__ void gemm_tile(uint32_t sb, const unsigned char* smem, const float* __restrict__ gs,
                                          const Units* __restrict__ U, int u, int rb, int mode, uint32_t ph0,
                                          __nv_bfloat16* __restrict__ out, int out_ld, uint32_t& sph) {
#else
__device__ __forceinline__ void gemm_tile(uint32_t sb, const unsigned char* smem, const float* __restrict__ gs,
                                          const Units* __restrict__ U, int u, int rb, int mode, uint32_t ph0,
                                          __nv_bfloat16* __restrict__ out, int out_ld) {
#endif
  int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
  float acc[NT_MAX / 2];
#pragma unroll
  for (int i = 0; i < NT_MAX / 2; i++) acc[i] = 0.f;
  int nt = min((U->len[u] + TILE_STEP - 1) / TILE_STEP, 8);
  switch (nt) {
    case 1:
      mainloop<1 * TILE_STEP>(sb, smem, acc, ph0);
      break;
    case 2:
      mainloop<2 * TILE_STEP>(sb, smem, acc, ph0);
      break;
    case 3:
      mainloop<3 * TILE_STEP>(sb, smem, acc, ph0);
      break;
    case 4:
      mainloop<4 * TILE_STEP>(sb, smem, acc, ph0);
      break;
    case 5:
      mainloop<5 * TILE_STEP>(sb, smem, acc, ph0);
      break;
    case 6:
      mainloop<6 * TILE_STEP>(sb, smem, acc, ph0);
      break;
    case 7:
      mainloop<7 * TILE_STEP>(sb, smem, acc, ph0);
      break;
    default:
      mainloop<8 * TILE_STEP>(sb, smem, acc, ph0);
      break;
  }
#if DEFER_EPI
  asm volatile("" : "+r"(nt));
  stash_put(sb, const_cast<unsigned char*>(smem), acc, mode, u, rb, nt, sph);
}
__device__ __forceinline__ void epi_tile(const float* acc, const float* __restrict__ gs, const Units* __restrict__ U,
                                         int u, int rb, int mode, int nt, int lane, int wi,
                                         __nv_bfloat16* __restrict__ out, int out_ld) {
  asm volatile("" : "+r"(nt));
  const int e = U->e[u], start = U->start[u], T = U->len[u];
  const float scale = epilogue_scale(__ldg(gs + e));
#else
  asm volatile("" : "+r"(nt));
  const int e = U->e[u], start = U->start[u], T = U->len[u];
  const float scale = epilogue_scale(__ldg(gs + e));
#endif
  const int key = mode == 1 ? nt : nt + 8;
#define EPI_CASE(K)                                                                  \
  case K:                                                                            \
    epilogue<1, K * TILE_STEP / 8>(acc, scale, start, T, rb, lane, wi, out, out_ld); \
    break;                                                                           \
  case K + 8:                                                                        \
    epilogue<2, K * TILE_STEP / 8>(acc, scale, start, T, rb, lane, wi, out, out_ld); \
    break;
  switch (key) { EPI_CASE(1) EPI_CASE(2) EPI_CASE(3) EPI_CASE(4) EPI_CASE(5) EPI_CASE(6) EPI_CASE(7) EPI_CASE(8) }
#undef EPI_CASE
}
// Named barrier 2 between the consumer warps and warp 9 (the GEMM1-done releaser). barrier.sync, not bar.sync: bar.sync
// is barrier.sync.aligned, which requires every participating thread to execute the same barrier instruction, and the
// two sides reach it from different code (compute-sanitizer synccheck reports a barrier error on bar.sync here).
__device__ __forceinline__ void rel_sync() { asm volatile("barrier.sync 2, %0;\n" ::"n"(THREADS + 32) : "memory"); }
#define Q_HEAD 0
#define Q_GATHER 1
#define Q_COUNTED 2
#define Q_DONE 3
#define GATHER_ROWS 4  // rows whose loads the gather keeps in flight at once
#define SCHED_INTS (Q_DONE + MAX_UNITS)
#define ROUTE_ID(e)                                                               \
  int e = -1;                                                                     \
  _Pragma("unroll") for (int q = 0; q < RPW_REG; q++) if (j == j0 + q) e = ev[q]; \
  if (j >= j0 + RPW_REG) e = r < R ? __ldg(ids + r) - local_start : -1
struct RouteSmem {
  int wc[8][LOCAL];
  int off[LOCAL + 1];
  Units u;
  int my_tok[MAX_GP];
#if SLICED_ROUTE
  int my_pos[MAX_GP];
  int wc2[8][LOCAL];
  int ng;
#endif
  int rel[2];
  int last;
};
// Watchdog on the cross-CTA waits: trap only on a true deadlock. 2^31 polls (each an L2 load plus a ~64 ns sleep) take
// minutes, while a legitimate wait is at most one 16384-token step (milliseconds), so a slowed or time-shared GPU
// (another context, a profiler, compute-sanitizer) never trips it.
#define SPIN_LIMIT (1u << 31)
__device__ __forceinline__ void spin_until_geq(const int* p, int v) {
  unsigned n = 0;
  while (ld_acquire(p) < v) {
    __nanosleep(64);
    if (++n >= SPIN_LIMIT) __trap();
  }
}
__device__ __forceinline__ void producer_loop(uint32_t sb, int* __restrict__ sched, const Units* __restrict__ U, int n1,
                                              int ntiles, int nrb1, int nrb2, int total,
                                              const unsigned char* __restrict__ w13,
                                              const unsigned char* __restrict__ w2, const ActMaps* maps1,
                                              const ActMaps* maps2, volatile int* tinfo) {
  const uint32_t full0 = sb + OFF_BAR + BAR_FULL, empty0 = sb + OFF_BAR + BAR_EMPTY;
  const uint32_t emptyw0 = sb + OFF_BAR + BAR_EMPTYW;
  const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
  const uint64_t pol_first = evict_first_policy(), pol_keep = evict_normal_policy();
  int slot = 0;
  uint32_t tpar = 1;
  uint32_t par0 = 1;
  bool gathered = false;
  for (;;) {
    const TileDesc d = decode_tile(atomicAdd(&sched[Q_HEAD], 1), n1, ntiles, nrb1, nrb2);
    mbar_wait(tempty0 + slot * 8, tpar);
    tinfo[slot * 4 + 0] = d.mode;
    tinfo[slot * 4 + 1] = d.u;
    tinfo[slot * 4 + 2] = d.rb;
    tinfo[slot * 4 + 3] = d.nks;
    mbar_arrive(tfull0 + slot * 8);
    if (++slot == 2) {
      slot = 0;
      tpar ^= 1;
    }
    if (d.mode == 0) {
      pdl_trigger();
      break;
    }
    const bool g1 = d.mode == 1;
    const int u = d.u, rb = d.rb;
    const int e = U->e[u], start = U->start[u], T = U->len[u];
    const uint64_t pol = WEIGHT_L2_KEEP && u + 1 < U->n && U->e[u + 1] == e ? pol_keep : pol_first;
    const int nt = min((T + TILE_STEP - 1) / TILE_STEP, 8);
    const unsigned char* wsrc =
        (g1 ? w13 + (size_t)(e * nrb1 + rb) * NKS * WS_BYTES : w2 + (size_t)(e * nrb2 + rb) * NKS * WS_BYTES);
    const CUtensorMap* map = g1 ? &maps1->m[nt - 1] : &maps2->m[nt - 1];
    const uint32_t act_bytes = nt * TILE_STEP * KSTEP * 2;
    const uint32_t bytes = WS_BYTES + act_bytes;
#pragma unroll 1
    for (int s = 0; s < STAGES; s += GRP) {
      mbar_wait(emptyw0 + (s + GRP - 1) * 8, par0);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      mbar_expect_tx(full0 + s * 8, GRP * bytes);
      bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)s * WS_BYTES, GRP * WS_BYTES, full0 + s * 8, pol);
    }
    if (g1) {
      if (!gathered) {
        spin_until_geq(&sched[Q_GATHER], total);
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        gathered = true;
      }
    } else {
      spin_until_geq(&sched[Q_DONE + u], nrb1);
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
#pragma unroll 1
    for (int s = 0; s < STAGES; s += GRP) {
      mbar_wait(empty0 + (s + GRP - 1) * 8, par0);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      tma_3d(sb + s * XB, map, 0, start, s, full0 + s * 8);
    }
    uint32_t par = par0 ^ 1;
#pragma unroll 1
    for (int ks = STAGES; ks < NKS; ks += GRP) {
      const int s = ks & (STAGES - 1);
      mbar_wait(emptyw0 + (s + GRP - 1) * 8, par);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      mbar_expect_tx(full0 + s * 8, GRP * bytes);
      bulk_g2s(sb + OFF_W + s * WS_BYTES, wsrc + (size_t)ks * WS_BYTES, GRP * WS_BYTES, full0 + s * 8, pol);
      mbar_wait(empty0 + (s + GRP - 1) * 8, par);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      tma_3d(sb + s * XB, map, 0, start, ks, full0 + s * 8);
      if (s + GRP == STAGES) par ^= 1;
    }
  }
}
// Every tile has NKS k-steps and NKS / STAGES is even, so every tile starts on stage parity 0 (no per-tile flip).
static_assert((NKS / STAGES) % 2 == 0, "a tile's stage parity returns to its start");
__global__ void __launch_bounds__(CTA_THREADS, MIN_BLOCKS)
    moe_fused(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, int R, int local_start,
              const unsigned char* __restrict__ w13q, const float* __restrict__ gs13,
              const unsigned char* __restrict__ w2q, const float* __restrict__ gs2,
              const __grid_constant__ ActMaps maps1, const __grid_constant__ ActMaps maps2,
              __nv_bfloat16* __restrict__ xs, __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y,
              int* __restrict__ pos_of_route, int* __restrict__ sched) {
  // Compile-time widths (moe_forward checks them): runtime H and I cost a register and a spill around the mainloop.
  constexpr int H = NKS * KSTEP, I = NKS * KSTEP;
  extern __shared__ unsigned char smem_dyn[];
  __shared__ RouteSmem rs;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const uint32_t sb0 = (uint32_t)__cvta_generic_to_shared(smem_dyn);
  const uint32_t pad = (1024 - (sb0 & 1023)) & 1023;
  unsigned char* smem = smem_dyn + pad;
  const uint32_t sb = sb0 + pad;
  if (tid == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(sb + OFF_BAR + BAR_FULL + s * 8, 1);
      mbar_init(sb + OFF_BAR + BAR_EMPTY + s * 8, THREADS);
      mbar_init(sb + OFF_BAR + BAR_EMPTYW + s * 8, THREADS);
    }
    for (int s = 0; s < 2; s++) {
      mbar_init(sb + OFF_BAR + BAR_TFULL + s * 8, 1);
#if DEFER_EPI
      mbar_init(sb + OFF_BAR + BAR_TEMPTY + s * 8, THREADS);
    }
    mbar_init(sb + OFF_SBAR, THREADS);
    mbar_init(sb + OFF_SBAR + 8, 32 * EPI_WARPS);
#else
      mbar_init(sb + OFF_BAR + BAR_TEMPTY + s * 8, THREADS);
    }
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
#if SLICED_ROUTE
  // This CTA's routes: rounds [c0, c1) of 32 routes, split over its 8 warps.
  const int nrounds = (R + 31) >> 5, rpc = (nrounds + gridDim.x - 1) / gridDim.x;
  const int c0 = blockIdx.x * rpc, c1 = min(nrounds, c0 + rpc), rpw = (rpc + 7) >> 3;
  const int j0 = c0 + w * rpw, j1 = w < 8 ? min(c1, j0 + rpw) : 0;
  if (tid == 0) rs.ng = 0;
#else
  const int nrounds = (R + 31) >> 5, rpw = (nrounds + 7) >> 3;
  const int j0 = w * rpw, j1 = w < 8 ? min(nrounds, j0 + rpw) : 0;
#endif
  const unsigned lt = (1u << lane) - 1;
  if (w < 8) rs.wc[w][lane] = 0;
  __syncwarp();
  int ev[RPW_REG];
#pragma unroll
  for (int q = 0; q < RPW_REG; q++) {
    const int r = (j0 + q) * 32 + lane;
    ev[q] = (j0 + q < j1 && r < R) ? __ldg(ids + r) - local_start : -1;
  }
  for (int j = j0; j < j1; j++) {
    int r = j * 32 + lane;
    ROUTE_ID(e);
    if ((unsigned)e >= LOCAL) e = -1;
    unsigned m = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
    __syncwarp();
  }
  __syncthreads();
  int pre = 0, c = 0;
  if (w < 8) {
#pragma unroll
    for (int w2 = 0; w2 < 8; w2++) {
      int v = rs.wc[w2][lane];
      pre += w2 < w ? v : 0;
      c += v;
    }
  }
#if SLICED_ROUTE
  {
    // Grid-wide: publish this CTA's per-expert counts, wait for every CTA's, then sum the totals and earlier CTAs'
    // counts. [gridDim.x][LOCAL], in y's first bytes: y is written only by GEMM2 epilogues, after every CTA has read
    // the counts (GEMM1 starts once every CTA has gathered, and each CTA reads the counts before its gather).
    int* cnt = reinterpret_cast<int*>(y);
    if (w == 0) {
      cnt[blockIdx.x * LOCAL + lane] = c;
      __syncwarp();
      if (lane == 0) {
        __threadfence();
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_COUNTED]) : "memory");
      }
    }
    if (tid == 0) spin_until_geq(&sched[Q_COUNTED], gridDim.x);
    __syncthreads();
    int ca = 0, cp = 0;
    if (w < 8) {
      for (int b = w; b < gridDim.x; b += 8) {
        const int v = __ldcg(cnt + b * LOCAL + lane);
        ca += v;
        cp += b < blockIdx.x ? v : 0;
      }
      rs.wc[w][lane] = ca;
      rs.wc2[w][lane] = cp;
    }
    __syncthreads();
    if (w < 8) {
      c = 0;
#pragma unroll
      for (int w2 = 0; w2 < 8; w2++) {
        c += rs.wc[w2][lane];
        pre += rs.wc2[w2][lane];
      }
    }
  }
#endif
  if (w == 0) {
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    rs.off[lane] = incl - c;
    int total = __shfl_sync(0xffffffffu, incl, 31);
    if (lane == 31) rs.off[32] = incl;
    int rank = 0;
    for (int j = 0; j < 32; j++) {
      int cj = __shfl_sync(0xffffffffu, c, j);
      rank += (cj > c) || (cj == c && j < lane);
    }
    int nch = (c + NT_MAX - 1) / NT_MAX;
    int ubase = 0, nu = 0;
    for (int j = 0; j < 32; j++) {
      int rj = __shfl_sync(0xffffffffu, rank, j), nj = __shfl_sync(0xffffffffu, nch, j);
      ubase += rj < rank ? nj : 0;
      nu += nj;
    }
    int per = nch ? (((c + nch - 1) / nch + TILE_STEP - 1) & ~(TILE_STEP - 1)) : 0;
    for (int q = 0; q < nch; q++) {
      rs.u.e[ubase + q] = lane;
      rs.u.start[ubase + q] = incl - c + q * per;
      rs.u.len[ubase + q] = min(per, c - q * per);
    }
    if (lane == 0) {
      rs.u.n = nu;
      rs.u.total = total;
    }
  }
  __syncthreads();
  const int total = rs.u.total;
#if !SLICED_ROUTE
  const int gp = (total + gridDim.x - 1) / gridDim.x;
  const int g0 = blockIdx.x * gp, g1 = min(total, g0 + gp);
#endif
  if (w < 8) rs.wc[w][lane] = rs.off[lane] + pre;
  __syncwarp();
  for (int j = j0; j < j1; j++) {
    int r = j * 32 + lane;
    ROUTE_ID(e);
    if ((unsigned)e >= LOCAL) e = -1;
    unsigned m = __match_any_sync(0xffffffffu, e);
    int p = -1;
    if (e >= 0) p = rs.wc[w][e] + __popc(m & lt);
    __syncwarp();
    if (e >= 0 && (m & lt) == 0) rs.wc[w][e] += __popc(m);
    __syncwarp();
#if SLICED_ROUTE
    if (r < R) pos_of_route[r] = p;
    const unsigned lm = __ballot_sync(0xffffffffu, e >= 0);
    int k0 = 0;
    if (lane == 0 && lm) k0 = atomicAdd(&rs.ng, __popc(lm));
    k0 = __shfl_sync(0xffffffffu, k0, 0);
    if (e >= 0) {
      const int k = k0 + __popc(lm & lt);
      rs.my_pos[k] = p;
      rs.my_tok[k] = r >> 3;
    }
#else
    if (blockIdx.x == 0 && r < R) pos_of_route[r] = p;
    if (p >= g0 && p < g1) rs.my_tok[p - g0] = r >> 3;
#endif
  }
  __syncthreads();
#if SLICED_ROUTE
  const int g0 = 0, g1 = rs.ng;
  if (w < 8) {
    // A warp per row, the row's 64 words per lane in flight; same permuted layout as below.
    for (int k = w; k < g1; k += 8) {
      const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)rs.my_tok[k] * H);
      uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)rs.my_pos[k] * H);
      uint4 v[H_U4 / 32];
#pragma unroll
      for (int q = 0; q < H_U4 / 32; q++) {
        const int i = q * 32 + lane;
        const int c8 = i >> 3, kt = (i >> 1) & 3, h = i & 1;
        const int base = (c8 * 64 + 4 * kt + 2 * h) >> 1;
        v[q] = make_uint4(__ldg(src + base), __ldg(src + base + 8), __ldg(src + base + 16), __ldg(src + base + 24));
      }
#pragma unroll
      for (int q = 0; q < H_U4 / 32; q++) dst[q * 32 + lane] = v[q];
    }
  }
#else
  // The x rows are cold in DRAM: each pass issues the loads of GATHER_ROWS rows before storing any, so a CTA's slice
  // costs one DRAM round trip per pass instead of one per row.
  if (tid < THREADS) {
    constexpr int CPT = H_U4 / THREADS;  // 16 B chunks of a row per thread
    for (int p0 = g0; p0 < g1; p0 += GATHER_ROWS) {
      uint4 v[GATHER_ROWS][CPT];
#pragma unroll
      for (int b = 0; b < GATHER_ROWS; b++) {
        if (p0 + b < g1) {
          const uint32_t* src = reinterpret_cast<const uint32_t*>(x + (size_t)rs.my_tok[p0 + b - g0] * H);
#pragma unroll
          for (int k = 0; k < CPT; k++) {
            const int i = tid + k * THREADS;
            const int c8 = i >> 3, kt = (i >> 1) & 3, h = i & 1;
            const int base = (c8 * 64 + 4 * kt + 2 * h) >> 1;
            v[b][k] = make_uint4(__ldg(src + base), __ldg(src + base + 8), __ldg(src + base + 16),
                                 __ldg(src + base + 24));
          }
        }
      }
#pragma unroll
      for (int b = 0; b < GATHER_ROWS; b++) {
        if (p0 + b < g1) {
          uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)(p0 + b) * H);
#pragma unroll
          for (int k = 0; k < CPT; k++) dst[tid + k * THREADS] = v[b][k];
        }
      }
    }
  }
#endif
  __syncthreads();
  if (tid == 0 && g1 > g0)
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(&sched[Q_GATHER]), "r"(g1 - g0) : "memory");
  const Units* U = &rs.u;
  const int nrb1 = 2 * I / 128, nrb2 = H / 128;
  const int nu = U->n, n1 = nu * nrb1, ntiles = n1 + nu * nrb2;
  volatile int* tinfo = reinterpret_cast<volatile int*>(smem + OFF_TINFO);
  if (w == 8) {
    if (lane == 0) producer_loop(sb, sched, U, n1, ntiles, nrb1, nrb2, total, w13q, w2q, &maps1, &maps2, tinfo);
#if DEFER_EPI
  } else if (w >= 9) {
    const int ew = w - 9;
    uint32_t fph = 0;
    const int* meta = reinterpret_cast<const int*>(smem + OFF_SMETA);
    for (;;) {
      mbar_wait(sb + OFF_SBAR, fph);
      fph ^= 1;
      const int mode = meta[0], u = meta[1], rb = meta[2], nt = meta[3];
      if (mode == 0) break;
      const uint4* stv = reinterpret_cast<const uint4*>(smem + OFF_STASH);
      for (int vw = ew; vw < 8; vw += EPI_WARPS) {
        float acc[NT_MAX / 2];
#pragma unroll
        for (int q = 0; q < NT_MAX / 16; q++) {
          const uint4 v = stv[q * THREADS + vw * 32 + lane];
          const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int i = 0; i < 4; i++) {
            acc[q * 8 + 2 * i] = __uint_as_float(w4[i] << 16);
            acc[q * 8 + 2 * i + 1] = __uint_as_float(w4[i] & 0xffff0000u);
          }
        }
        epi_tile(acc, mode == 1 ? gs13 : gs2, U, u, rb, mode, nt, lane, vw, mode == 1 ? inter : y, mode == 1 ? I : H);
      }
      mbar_arrive(sb + OFF_SBAR + 8);
      if (mode == 1) {
        asm volatile("barrier.sync 3, %0;\n" ::"n"(32 * EPI_WARPS) : "memory");
        if (w == 9 && lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_DONE + u]) : "memory");
      }
    }
  } else {
    uint32_t sph = 0;
#else
  } else if (w == 9) {
    for (int k = 0;; k++) {
      rel_sync();
      const int uu = ((volatile int*)rs.rel)[k & 1];
      if (uu < 0) break;
      if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(&sched[Q_DONE + uu]) : "memory");
    }
  } else {
#endif
    const uint32_t tfull0 = sb + OFF_BAR + BAR_TFULL, tempty0 = sb + OFF_BAR + BAR_TEMPTY;
    int slot = 0;
    uint32_t tpar = 0, ph0 = 0;
    int nrel = 0;
    for (;;) {
      mbar_wait(tfull0 + slot * 8, tpar);
      const int mode = tinfo[slot * 4 + 0], u = tinfo[slot * 4 + 1], rb = tinfo[slot * 4 + 2];
      mbar_arrive(tempty0 + slot * 8);
      if (++slot == 2) {
        slot = 0;
        tpar ^= 1;
      }
#if DEFER_EPI
      if (mode == 0) {
        float z[1] = {0.f};
        stash_put(sb, smem, z, 0, 0, 0, 0, sph);
        break;
      }
#else
      if (mode == 0) {
        if (tid == 0) ((volatile int*)rs.rel)[nrel & 1] = -1;
        rel_sync();
        break;
      }
#endif
#if DEFER_EPI
      gemm_tile(sb, smem, mode == 1 ? gs13 : gs2, U, u, rb, mode, ph0, mode == 1 ? inter : y, mode == 1 ? I : H, sph);
#else
      gemm_tile(sb, smem, mode == 1 ? gs13 : gs2, U, u, rb, mode, ph0, mode == 1 ? inter : y, mode == 1 ? I : H);
      if (mode == 1) {
        if (tid == 0) ((volatile int*)rs.rel)[nrel & 1] = u;
        nrel++;
        rel_sync();
      }
#endif
    }
  }
}
#ifdef FIN_WARP_MIN_TOKENS
// Prefill finalize from FIN_WARP_MIN_TOKENS tokens up: one warp per token, 4 tokens per CTA, no shared memory, so many
// more tokens' y rows are in flight per SM than with finalize_kernel's 512-thread CTA per token (3 CTAs/SM), which is
// latency-bound there. Lane l plays finalize_kernel's threads j * 32 + l (j = 0..15), so every sum keeps its order (8
// columns, the warp's xor butterfly, the 16 warps in turn, then the routes per column): the output is bit-identical.
// Below the threshold the per-token chain (row, then the weighted sum re-read in 4 steps) is slower than the CTA's.
#define FIN_WARPS 4
__global__ void __launch_bounds__(FIN_WARPS * 32)
    finalize_warp(const __nv_bfloat16* y, const int* pos_of_route, const float* topk_w, const float* __restrict__ nw,
                  __nv_bfloat16* __restrict__ out, int H, float eps, int* __restrict__ sched, int M) {
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.x * FIN_WARPS + (threadIdx.x >> 5);
  pdl_wait();
  if (blockIdx.x == 0)
    for (int i = threadIdx.x; i < SCHED_INTS; i += FIN_WARPS * 32) sched[i] = 0;
  if (t >= M) return;
  const int pp = lane < 8 ? pos_of_route[t * 8 + lane] : -1;
  const float tw = lane < 8 ? topk_w[t * 8 + lane] : 0.f;
  const unsigned local = __ballot_sync(0xffffffffu, pp >= 0);
  const uint4* yr = reinterpret_cast<const uint4*>(y);
  const float4* nw4 = reinterpret_cast<const float4*>(nw);
  const int H8 = H >> 3;
  float my_inv = 0.f;  // lane s: route s's weight / rms
  for (unsigned m = local; m; m &= m - 1) {
    const int s = __ffs(m) - 1;
    const int p = __shfl_sync(0xffffffffu, pp, s);
    const float tws = __shfl_sync(0xffffffffu, tw, s);
    uint4 raw[16];
#pragma unroll
    for (int j = 0; j < 16; j++) raw[j] = yr[(size_t)p * H8 + j * 32 + lane];
    float x = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const float4 a = __ldg(nw4 + (j * 32 + lane) * 2), b = __ldg(nw4 + (j * 32 + lane) * 2 + 1);
      const float wn[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw[j]);
      float sj = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float v = __bfloat162float(h[i]) * wn[i];
        sj += v * v;
      }
      for (int o2 = 16; o2 > 0; o2 >>= 1) sj += __shfl_xor_sync(0xffffffffu, sj, o2);
      x += sj;
    }
    const float iv = tws * rsqrtf(x / H + eps);
    if (lane == s) my_inv = iv;
  }
#pragma unroll 1
  for (int j0 = 0; j0 < 16; j0 += 4) {
    float o[4][8];
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
      for (int i = 0; i < 8; i++) o[q][i] = 0.f;
    for (unsigned m = local; m; m &= m - 1) {
      const int s = __ffs(m) - 1;
      const int p = __shfl_sync(0xffffffffu, pp, s);
      const float iv = __shfl_sync(0xffffffffu, my_inv, s);
      uint4 raw[4];
#pragma unroll
      for (int q = 0; q < 4; q++) raw[q] = yr[(size_t)p * H8 + (j0 + q) * 32 + lane];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float4 a = __ldg(nw4 + ((j0 + q) * 32 + lane) * 2), b = __ldg(nw4 + ((j0 + q) * 32 + lane) * 2 + 1);
        const float wn[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw[q]);
#pragma unroll
        for (int i = 0; i < 8; i++) o[q][i] += (__bfloat162float(h[i]) * wn[i]) * iv;
      }
    }
#pragma unroll
    for (int q = 0; q < 4; q++) {
      uint4 res;
      __nv_bfloat16* rh = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
      for (int i = 0; i < 8; i++) rh[i] = __float2bfloat16(o[q][i]);
      reinterpret_cast<uint4*>(out + (size_t)t * H)[(j0 + q) * 32 + lane] = res;
    }
  }
}
#endif
#define FIN_NT 512
#define FIN_SMEM (8 * 4096 * 2)
__global__ void __launch_bounds__(FIN_NT)
    finalize_kernel(__nv_bfloat16* y, int* pos_of_route, float* topk_w, const float* __restrict__ nw,
                    __nv_bfloat16* __restrict__ out, float eps, int* __restrict__ sched) {
  constexpr int H = FIN_NT * 8;
  extern __shared__ uint4 rows_s[];
  __shared__ float red[FIN_NT / 32][8];
  __shared__ float inv_s[8];
  int t = blockIdx.x, tid = threadIdx.x;
  float wn[8];
  {
    float4 a = reinterpret_cast<const float4*>(nw)[tid * 2], b = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
    wn[0] = a.x;
    wn[1] = a.y;
    wn[2] = a.z;
    wn[3] = a.w;
    wn[4] = b.x;
    wn[5] = b.y;
    wn[6] = b.z;
    wn[7] = b.w;
  }
  pdl_wait();
  if (t == 0)
    for (int i = tid; i < SCHED_INTS; i += FIN_NT) sched[i] = 0;
  int pp[8];
#pragma unroll
  for (int s = 0; s < 8; s++) pp[s] = pos_of_route[t * 8 + s];
  const float tw = tid < 8 ? topk_w[t * 8 + tid] : 0.f;
  float ss[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    ss[s] = 0.f;
    if (pp[s] >= 0) {
      uint4 raw = reinterpret_cast<const uint4*>(y + (size_t)pp[s] * H)[tid];
      rows_s[s * FIN_NT + tid] = raw;
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float v = __bfloat162float(h[i]) * wn[i];
        ss[s] += v * v;
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
    float x = ss[s];
    for (int o2 = 16; o2 > 0; o2 >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o2);
    if ((tid & 31) == 0) red[tid >> 5][s] = x;
  }
  __syncthreads();
  if (tid < 8) {
    float x = 0.f;
    for (int i = 0; i < FIN_NT / 32; i++) x += red[i][tid];
    inv_s[tid] = pp[tid] >= 0 ? tw * rsqrtf(x / H + eps) : 0.f;
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (pp[s] >= 0) {
      const float iv = inv_s[s];
      uint4 raw = rows_s[s * FIN_NT + tid];
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] += (__bfloat162float(h[i]) * wn[i]) * iv;
    }
  }
  uint4 res;
  __nv_bfloat16* rh = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
  for (int i = 0; i < 8; i++) rh[i] = __float2bfloat16(o[i]);
  reinterpret_cast<uint4*>(out + (size_t)t * H)[tid] = res;
}
ActMaps act_maps(void* base, int rows, int K) {
  const EncodeTiledFn encode = tensor_map_encoder();
  ActMaps maps;
  for (int j = 0; j < 8; j++) {
    cuuint64_t dims[3] = {(cuuint64_t)KSTEP, (cuuint64_t)rows, (cuuint64_t)(K / KSTEP)};
    cuuint64_t strides[2] = {(cuuint64_t)K * 2, (cuuint64_t)KSTEP * 2};
    cuuint32_t box[3] = {KSTEP, (cuuint32_t)(TILE_STEP * (j + 1)), (cuuint32_t)GRP};
    cuuint32_t es[3] = {1, 1, 1};
    CUresult r = encode(&maps.m[j], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, base, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  }
  return maps;
}
}  // namespace
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
                 torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, int64_t local_start,
                 double eps) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  int M = x.size(0), H = x.size(1);
  int I = inter.size(1);
  int R = M * 8;
  TORCH_CHECK(H == NKS * KSTEP && I == NKS * KSTEP);
  size_t smem = SMEM_BYTES;
  static int grid = 0;  // SGLang runs one device per process
  if (!grid) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(moe_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(finalize_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, FIN_SMEM));
    int per_sm = 0, sms = 0, dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_fused, CTA_THREADS, smem));
    grid = sms * (per_sm > 0 ? per_sm : 1);
  }
  TORCH_CHECK(R <= MAX_GP * grid, "too many routes for the gather slices");
  TORCH_CHECK(!SLICED_ROUTE || ((size_t)y.numel() * 2 >= (size_t)grid * LOCAL * 4 &&
                                ((R + 31) / 32 + grid - 1) / grid * 32 <= MAX_GP),
              "sliced routing: y or MAX_GP too small");
  ActMaps maps1 = act_maps(xs.data_ptr(), R, H), maps2 = act_maps(inter.data_ptr(), R, I);
  // No PDL: moe_fused reads x and ids from its first instruction.
  launch(moe_fused, dim3(grid), dim3(CTA_THREADS), smem, stream, false, true, (const __nv_bfloat16*)x.data_ptr(),
         (const int*)ids.data_ptr<int>(), R, (int)local_start, (const unsigned char*)w13q.data_ptr(),
         (const float*)gs13.data_ptr<float>(), (const unsigned char*)w2q.data_ptr(),
         (const float*)gs2.data_ptr<float>(), maps1, maps2, (__nv_bfloat16*)xs.data_ptr(),
         (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), pos_of_route.data_ptr<int>(),
         sched.data_ptr<int>());
#ifdef FIN_WARP_MIN_TOKENS
  if (M >= FIN_WARP_MIN_TOKENS) {
    TORCH_CHECK(H == 16 * 32 * 8, "finalize_warp: 16 x 8 columns per lane");
    launch(finalize_warp, dim3((M + FIN_WARPS - 1) / FIN_WARPS), dim3(FIN_WARPS * 32), 0, stream, true, false,
           (const __nv_bfloat16*)y.data_ptr(), (const int*)pos_of_route.data_ptr<int>(),
           (const float*)topk_w.data_ptr<float>(), (const float*)nw.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(),
           H, (float)eps, sched.data_ptr<int>(), M);
    return;
  }
#endif
  TORCH_CHECK(H == FIN_NT * 8, "finalize_kernel: one thread per 8 columns");
  launch(finalize_kernel, dim3(M), dim3(FIN_NT), FIN_SMEM, stream, true, false, (__nv_bfloat16*)y.data_ptr(),
         pos_of_route.data_ptr<int>(), topk_w.data_ptr<float>(), (const float*)nw.data_ptr<float>(),
         (__nv_bfloat16*)out.data_ptr(), (float)eps, sched.data_ptr<int>());
}
""".replace("WGMMA_FNS", _wgmma_fns())

FUSED_BIG_CPP = r"""
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, torch::Tensor w13q, torch::Tensor gs13,
                 torch::Tensor w2q, torch::Tensor gs2, torch::Tensor nw, torch::Tensor pos_of_route, torch::Tensor xs,
                 torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor sched, int64_t local_start,
                 double eps);
"""


def _sched_ints(build):
    # Q_HEAD, Q_GATHER, Q_COUNTED, then one GEMM1-done counter per unit
    return 3 + build["MAX_UNITS"]


# ---------------------------------------------------------------------------------------------------------------------
# The JIT builds (cached on disk): "small_t", "big" (the 64-route fused build), "pf" (the 128-route one) and, with a
# mid band, "mid" (MID_BUILD).
# ---------------------------------------------------------------------------------------------------------------------
_ext = {}
_build_locks = {kind: threading.Lock() for kind in ("small_t", "big", "pf", "mid")}
_BUILDS = {"big": BIG_BUILD, "pf": PREFILL_BUILD, "mid": MID_BUILD}
_jit_error: Optional[str] = None
_build_pool: Optional[ThreadPoolExecutor] = None


def _module(kind):
    """The JIT-compiled build `kind` (sm90 only), built on first use."""
    if kind in _ext:
        return _ext[kind]
    with _build_locks[kind]:  # start_builds() may be building it on another thread
        if kind not in _ext:
            from torch.utils.cpp_extension import load_inline

            if kind == "small_t":
                cpp, cuda, fn, flags = SMALL_T_CPP, SMALL_T_SRC, "small_t_moe", ["-ftz=true"]
            else:
                build = _BUILDS[kind]
                if kind == "pf" and envs.SGLANG_MUSE_SPARK_MOE_DEFER_EPI.get():
                    build = {**build, **DEFER_EPI_BUILD}
                cpp, cuda, fn = FUSED_BIG_CPP, FUSED_BIG_SRC, "moe_forward"
                flags = ["--use_fast_math", "-lineinfo"] + [f"-D{k}={v}" for k, v in build.items()]
            flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + flags
            # the name hashes sources and flags (SGLang versions share torch's extension cache)
            digest = hashlib.sha1("\0".join([cpp, cuda, fn, *flags]).encode()).hexdigest()[:12]
            _ext[kind] = load_inline(
                f"sglang_muse_spark_moe_{kind}_{digest}",
                cpp_sources=cpp,
                cuda_sources=cuda,
                functions=[fn],
                extra_cuda_cflags=flags,
            )
    return _ext[kind]


def _build_kernels() -> Optional[str]:
    """JIT-build the kernels at load time, not inside the first forward or a CUDA-graph capture: independent
    nvcc runs (~45 s each without a compiler cache), in parallel. Returns None, or why they could not be built (no
    nvcc, no CUDA headers, an unwritable extension cache, ...); a failure is remembered, so the other layers fall back
    to stock without retrying."""
    global _jit_error
    if _jit_error is None:
        try:
            kinds = ["small_t", "big", "pf"] + (["mid"] if _mid_max_tokens() else [])
            with ThreadPoolExecutor(len(kinds)) as pool:
                for f in [pool.submit(_module, kind) for kind in kinds]:
                    f.result()
        except Exception as e:  # any build failure: the layers run stock
            _jit_error = f"the fused kernels failed to build ({type(e).__name__}: {str(e).strip()[:500]})"
    return _jit_error


def start_builds(device) -> None:
    """Start the builds (three, four with a mid band) in the background (at model construction), so nvcc runs while the weights load;
    the first build_bank() waits for them."""
    global _build_pool
    if (
        _build_pool is None
        and envs.SGLANG_MUSE_SPARK_FUSED_MOE.get()
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) == (9, 0)
    ):
        _build_pool = ThreadPoolExecutor(1, thread_name_prefix="muse_moe_sm90_build")
        _build_pool.submit(_build_kernels)


# ---------------------------------------------------------------------------------------------------------------------
# SGLang entry points: MuseSparkNvFp4FusedMoEMethod builds the bank when the weights are loaded (instead of the
# Marlin repack), MuseSpark1xFp4Experts._forward_marlin runs it.
# ---------------------------------------------------------------------------------------------------------------------
def unsupported_reason(layer) -> Optional[str]:
    """None for the layer these kernels were built and validated for: sm90, 32 local experts of width 4096 and I 4096,
    top 8, NVFP4 group 16, no expert TP, BF16 activations and the weight-first post-expert norm (rms_norm(x * w), any
    eps); otherwise the first condition that fails."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    if not all(
        hasattr(layer, a)
        for a in ("gate_up_proj", "num_local_experts", "top_k")
    ):
        return "not a MuseSpark1xFp4Experts layer"
    if not (torch.cuda.is_available() and layer.gate_up_proj.is_cuda):
        return "not on CUDA"
    capability = torch.cuda.get_device_capability(layer.gate_up_proj.device)
    norm = getattr(layer, "post_expert_norm", None)
    dtype = getattr(layer, "params_dtype", None)
    shapes = (tuple(layer.gate_up_proj.shape), tuple(layer.down_proj.shape))
    checks = (
        (capability == (9, 0), f"sm{capability[0]}{capability[1]}, not sm90"),
        (
            layer.num_local_experts == LOCAL_EXPERTS,
            f"{layer.num_local_experts} local experts, not {LOCAL_EXPERTS}",
        ),
        (layer.hidden_size == HIDDEN, f"hidden {layer.hidden_size}, not {HIDDEN}"),
        (
            layer.intermediate_size_per_partition == INTER,
            f"intermediate {layer.intermediate_size_per_partition}, not {INTER}",
        ),
        (layer.top_k == TOP_K, f"top {layer.top_k}, not {TOP_K}"),
        # release/v0.5.23 dropped Muse's expert TP (and the attribute); older trees set it per layer
        (not getattr(layer, "expert_tp", False), "expert TP"),
        (
            layer.quant_config.group_size == 16,
            f"NVFP4 group {layer.quant_config.group_size}, not 16",
        ),
        (layer.moe_runner_config.is_gated, "not gated"),
        # the kernels read and write BF16 activations (Marlin also runs FP16)
        (dtype == torch.bfloat16, f"activations {dtype}, not bfloat16"),
        (
            isinstance(norm, MuseSpark1xRMSNormWithInputScale),
            f"post-expert norm {type(norm).__name__}, not weight-first",
        ),
        (
            shapes
            == (
                (LOCAL_EXPERTS, 2 * INTER, HIDDEN // 2),
                (LOCAL_EXPERTS, HIDDEN, INTER // 2),
            ),
            f"packed expert weights {shapes}",
        ),
    )
    return next((why for ok, why in checks if not ok), None)


@torch.no_grad()
def build_bank(layer) -> Optional[dict]:
    """The prepacked experts every path reads (lossless: E2M1 codes permuted into the MMA fragment order, E4M3 scales
    as bytes), from the layer's loaded NVFP4 parameters, plus the kernels' small state; or None where they don't apply
    (the layer keeps stock Marlin; on sm90 the reason is logged, so a silent fallback shows up in the server log).
    Gate and up share the gate's global scale, as in SGLang's Marlin path (the post-expert norm cancels the gain).
    SGLANG_MUSE_SPARK_FUSED_MOE=0 turns the fused path off: every layer keeps stock Marlin.
    """
    if not envs.SGLANG_MUSE_SPARK_FUSED_MOE.get():
        return None
    why = unsupported_reason(layer) or _build_kernels()
    if why is None:
        w13, w13_sf = layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data
        w2, w2_sf = layer.down_proj.data, layer.down_proj_weight_scale.data
        if not (_scales_supported(w13_sf) and _scales_supported(w2_sf)):
            why = "a block scale that is not a positive normal E4M3 or zero"
    if why is not None:
        if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
            logger.warning(
                "Muse NVFP4 experts on sm90: %s, so this layer runs the stock Marlin path.",
                why,
            )
        return None
    dev, E = w13.device, LOCAL_EXPERTS
    maps13 = _big_index_maps(1, 2 * INTER, HIDDEN, dev)
    maps2 = _big_index_maps(2, HIDDEN, INTER, dev)
    stage = FUSED_THREADS * 16 + FUSED_THREADS * 2
    n13, n2 = (m[0].shape[0] * m[1].shape[1] for m in (maps13, maps2))
    # Both banks in one allocation: a layer's bank never lands in (and splits) the segments of an earlier layer's
    # freed checkpoint tensors, which would stay reserved after empty_cache and shrink SGLang's KV pool.
    packed = torch.empty(E * (n13 + n2) * stage, dtype=torch.uint8, device=dev)
    gs13 = layer.gate_up_proj_weight_scale_2.data
    return {
        # one bank for every path: the small-T kernel reads this layout too
        "w13": _big_pack(
            w13, w13_sf, maps13, packed[: E * n13 * stage].view(E, n13, stage)
        ),
        "w2": _big_pack(w2, w2_sf, maps2, packed[E * n13 * stage :].view(E, n2, stage)),
        "gs13": (gs13[:, 0] if gs13.dim() == 2 else gs13).float().contiguous(),
        "gs2": layer.down_proj_weight_scale_2.data.float().contiguous(),
        "sched": torch.zeros(_sched_ints(BIG_BUILD), dtype=torch.int32, device=dev),
        "sched_pf": torch.zeros(
            _sched_ints(PREFILL_BUILD), dtype=torch.int32, device=dev
        ),
        "mid_max": _mid_max_tokens(),
        "sched_mid": (
            torch.zeros(_sched_ints(MID_BUILD), dtype=torch.int32, device=dev)
            if _mid_max_tokens()
            else None
        ),
        # small-T GEMM1-done counters
        "done1": torch.zeros(E, dtype=torch.int32, device=dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        "eps": float(layer.post_expert_norm.eps),
        "device": dev,
        "norm_src": None,
    }


def _small_t_experts(x, ids, tw, local_start, bank):
    inter = torch.empty(
        (LOCAL_EXPERTS, SMALL_T_MAX, INTER), dtype=torch.bfloat16, device=x.device
    )
    y = torch.empty(
        (LOCAL_EXPERTS, SMALL_T_MAX, HIDDEN), dtype=torch.bfloat16, device=x.device
    )
    out = torch.empty((x.shape[0], HIDDEN), dtype=torch.bfloat16, device=x.device)
    _module("small_t").small_t_moe(
        bank["w13"],
        bank["w2"],
        bank["gs13"],
        bank["gs2"],
        x,
        ids,
        tw,
        local_start,
        bank["norm_bf16"],
        inter,
        y,
        out,
        bank["done1"],
        bank["grid"],
        bank["eps"],
    )
    return out


def _big_experts(x, ids, tw, local_start, bank, kind):
    """The fused kernel over x's tokens, build `kind`: "big" (64-route), "mid" (MID_BUILD) or "pf" (128-route)."""
    R, dev = x.shape[0] * TOP_K, x.device
    pos_of_route = torch.empty(R, dtype=torch.int32, device=dev)
    xs = torch.empty((R, HIDDEN), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((R, INTER), dtype=torch.bfloat16, device=dev)
    y = torch.empty((R, HIDDEN), dtype=torch.bfloat16, device=dev)
    out = torch.empty((x.shape[0], HIDDEN), dtype=torch.bfloat16, device=dev)
    _module(kind).moe_forward(
        x,
        ids,
        tw,
        bank["w13"],
        bank["gs13"],
        bank["w2"],
        bank["gs2"],
        bank["norm_f32"],
        pos_of_route,
        xs,
        inter,
        y,
        out,
        bank[{"big": "sched", "pf": "sched_pf", "mid": "sched_mid"}[kind]],
        local_start,
        bank["eps"],
    )
    return out


def forward(
    bank: dict,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    local_start: int,
    norm_weight: torch.Tensor,
) -> torch.Tensor:
    """The experts and the post-expert-norm weighted sum. x: the pre-expert-normed BF16 [T, 4096]; topk_ids: global
    expert ids [T, 8] (non-local routes contribute nothing); topk_weights [T, 8]; norm_weight: the post-expert norm's
    effective (1 + w) weight, BF16 [4096]. Dispatch by token count: see the module docstring.
    """
    T = x.shape[0]
    if T == 0:
        return x.new_empty((0, HIDDEN))
    if T > PREFILL_MAX_TOKENS:  # exact: the experts are per token
        n = PREFILL_MAX_TOKENS
        return torch.cat(
            [
                forward(
                    bank,
                    x[i : i + n],
                    topk_ids[i : i + n],
                    topk_weights[i : i + n],
                    local_start,
                    norm_weight,
                )
                for i in range(0, T, n)
            ]
        )
    if x.dtype != torch.bfloat16:
        raise TypeError(
            f"Muse sm90 fused experts take bfloat16 activations, got {x.dtype}"
        )
    # norm_weight is bound once by set_post_expert_norm, so this runs in the eager warm-up, outside graphs
    if bank["norm_src"] is not norm_weight:
        bank["norm_src"] = norm_weight
        bank["norm_bf16"] = norm_weight.to(torch.bfloat16).contiguous()
        bank["norm_f32"] = norm_weight.float().contiguous()
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    if T <= SMALL_T_MAX:
        return _small_t_experts(x, ids, tw, local_start, bank)
    if T <= BIG_MAX_TOKENS:
        kind = "big"
    elif T <= bank["mid_max"]:
        kind = "mid"
    else:
        kind = "pf"
    return _big_experts(x, ids, tw, local_start, bank, kind)


def pre_expert_norm(
    x: torch.Tensor, norm, weight: Optional[torch.Tensor]
) -> torch.Tensor:
    """The pre-expert RMSNorm (F.rms_norm in MuseSpark1xRMSNorm.forward) as one sgl_kernel.rmsnorm launch with PDL:
    ~1.5 us instead of ~6 us under CUDA graphs. Same math; it differs from F.rms_norm by at most 1 BF16 ulp, on ~3e-6
    of the elements (rounding order)."""
    if weight is None or x.dtype != torch.bfloat16 or x.shape[0] == 0:
        return norm(x)
    from sgl_kernel import rmsnorm

    return rmsnorm(x.contiguous(), weight, norm.eps, enable_pdl=True)
