# okc: problem=muse_prefill_layer
"""SGLang's layer composition with the routed experts replaced by a warp-specialized TMA + register-A wgmma
NVFP4 (W4A16) grouped GEMM (gate/up with fused SiLU, then down), expert-sorted layout, fused pre-expert norm scatter
and post-expert-norm combine."""

from typing import TypedDict

import types

import torch
import torch.nn.functional as F
import math
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl



# ---------------- MoE kernels ----------------
MOE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>

#define DEVI __device__ __forceinline__
#ifndef PIPE1
#define PIPE1 0
#endif
#ifndef CLU
#define CLU 0
#endif
#ifndef EPI
#define EPI 0
#endif
#ifndef ST1
#define ST1 8
#endif
#ifndef ST2
#define ST2 8
#endif
#ifndef EVF_MAX_T
#define EVF_MAX_T 1024
#endif
#ifndef PAIR_MAX_T
#define PAIR_MAX_T 4096
#endif
#ifndef BIG0
#define BIG0 180
#endif
#ifndef BIGS
#define BIGS 5
#endif
#ifndef ALPHA
#define ALPHA 116
#endif
#ifndef BETA
#define BETA 183
#endif

namespace moe {

constexpr int BN = 256;        // tokens per tile
constexpr int KB = 64;         // k per stage
constexpr int NKB = 4096 / KB; // 64 k-blocks
constexpr int XBYTES = BN * KB * 2;      // 32768
constexpr int WBYTES = 4608;             // 2 mblocks x (128 thr x 16B) + 2 x 64 rows x 4B

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count)); }
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI uint64_t pol_ef() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEVI void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
DEVI uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEVI void mbar_arrive_remote(uint32_t a) { asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(a) : "memory"); }
DEVI void mbar_wait_cl(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
DEVI void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
struct Maps { CUtensorMap m[8]; };
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

DEVI uint64_t make_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;            // LBO (unused for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;  // SBO = 8 rows * 128B
  d |= (uint64_t)1 << 62;            // 128B swizzle
  return d;
}

#define WG_ARGS16(o) "+f"(d[o+0]),"+f"(d[o+1]),"+f"(d[o+2]),"+f"(d[o+3]),"+f"(d[o+4]),"+f"(d[o+5]),"+f"(d[o+6]),"+f"(d[o+7]),\
  "+f"(d[o+8]),"+f"(d[o+9]),"+f"(d[o+10]),"+f"(d[o+11]),"+f"(d[o+12]),"+f"(d[o+13]),"+f"(d[o+14]),"+f"(d[o+15])

DEVI void wgmma128(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %68, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
    " {%64,%65,%66,%67}, %69, p, 1, 1, 0;\n}\n"
    : WG_ARGS16(0), WG_ARGS16(16), WG_ARGS16(32), WG_ARGS16(48)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(sc), "l"(desc));
}
DEVI void wgmma96(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %52, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47},"
    " {%48,%49,%50,%51}, %53, p, 1, 1, 0;\n}\n"
    : WG_ARGS16(0), WG_ARGS16(16), WG_ARGS16(32)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(sc), "l"(desc));
}
DEVI void wgmma64(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %36, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %37, p, 1, 1, 0;\n}\n"
    : WG_ARGS16(0), WG_ARGS16(16)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(sc), "l"(desc));
}
DEVI void wgmma32(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %20, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
    " {%16,%17,%18,%19}, %21, p, 1, 1, 0;\n}\n"
    : WG_ARGS16(0)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(sc), "l"(desc));
}

DEVI void wgmma32s(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %20, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
    " {%16,%17,%18,%19}, %21, p, 1, 1, 0;\n}\n"
    : WG_ARGS16(0)
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(sc), "l"(desc));
}

#ifndef WIDE
#define WIDE 1
#endif
#ifndef WV
#define WV 64
#endif
DEVI float tanh_approx(float x) { float y; asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t bmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }

// one k-block of A fragments for one m64 block: a[i][4] for k16 steps i
template <bool SH = false>
DEVI void dequant(const uint4& wq, uint32_t sg, uint32_t sg8, uint32_t (&a)[4][4]) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t ws[4] = {wq.x, wq.y, wq.z, wq.w};
  // scale word = s0<<4 | s3<<12 | s1<<20 | s2<<28 (rotated): pairs (s0,s1) and (s2,s3) as bf16x2 scale halves
  const uint32_t SM = 0x0FF00FF0u, SB = 0x70007000u;
  const uint32_t sa0 = (sg & SM) | SB, sa1 = (__funnelshift_l(sg, sg, 8) & SM) | SB;
  const uint32_t sb0 = (sg8 & SM) | SB, sb1 = (__funnelshift_l(sg8, sg8, 8) & SM) | SB;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = ws[i];
    const uint32_t s0 = i < 2 ? sa0 : sa1;
    const uint32_t s1 = i < 2 ? sb0 : sb1;
    const uint32_t r0 = w & M;
    const uint32_t t10 = __funnelshift_l(w, w, 10);
    const uint32_t r1 = t10 & M;
    // SH: rot13 & M == (rot10 << 3) & M (the bits rotated in are masked off); faster on the unpaired path only
    const uint32_t r2 = SH ? (t10 << 3) & M : __funnelshift_l(w, w, 13) & M;
    uint32_t r3;
    asm("mul.lo.u32 %0, %1, 0x4108;\n" : "=r"(r3) : "r"(w & 0x001B001Bu));
    r3 &= M;
    a[i][0] = bmul2(r0, s0);
    a[i][1] = bmul2(r1, s1);
    a[i][2] = bmul2(r2, s0);
    a[i][3] = bmul2(r3, s1);
  }
}

struct Tiles {
  const int* nblk;     // [1] number of token blocks
  const int* blk_e;    // expert of block
  const int* blk_row;  // first sorted row
  const int* blk_v;    // valid tokens
};

// MODE 1: gate/up (NWB=64 weight blocks of 128 rows -> 64 outputs, silu(g)*u); MODE 2: down (NWB=32, 128 outputs).
// CTA tile: 128 weight rows (consumer WG c = m64 block c) x 256 tokens (two n128 halves sharing one dequantized A).
template <int MODE, int PAIR> struct Cfg {
  static constexpr int NWB = MODE == 1 ? 64 : 32;
  static constexpr int ST = PAIR ? 5 : 6;
  static constexpr int X2B = PAIR ? 4096 : 0, W2B = PAIR ? WBYTES : 0;
  static constexpr int SMEM = ST * (XBYTES + X2B + WBYTES + W2B) + 1024 + 256;
};

template <int MODE, int PAIR>
__global__ void __launch_bounds__(384, 1) moe_gemm(const __grid_constant__ Maps maps, const uint8_t* __restrict__ wpk,
                                                   const float* __restrict__ gs, Tiles tl, __nv_bfloat16* __restrict__ out) {
  using C = Cfg<MODE, PAIR>;
  constexpr int NWB = C::NWB, ST = C::ST, X2B = C::X2B, W2B = C::W2B;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = PAIR ? (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023)
                       : smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  uint8_t* sx = smem;
  uint8_t* sx2 = sx + ST * XBYTES;
  uint8_t* sw = sx2 + ST * X2B;
  uint8_t* sw2 = sw + ST * WBYTES;
  uint64_t* bars = (uint64_t*)(sw2 + ST * W2B);
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + ST);
  const int tid = threadIdx.x;
  const int wg = tid / 128;
  // PAIR: blocks [0, nb1) are big (v > 32), [nb1, nb0) tiny. Tile k < P: big block k/NWB, plus tiny block nb1+k/NWB
  // if k < Q. Tile k >= P: tiny block nb1+k/NWB alone.
  const int nb0 = tl.nblk[0], nb1 = PAIR ? tl.nblk[1] : nb0;
  const int P = nb1 * NWB, Q = (nb0 - nb1) * NWB;
  const int m = PAIR ? tl.nblk[MODE == 1 ? 2 : 3] * NWB : 0;
  // wide tiles (v <= 128, unpaired): big blocks [nw0, nb1), then (PAIR) the unpaired tiny blocks [nb1 + mb, nb0)
  constexpr int HW = NWB / 2;
  const int mb = m / NWB;
  constexpr bool WON = WIDE && PAIR == 0;
  const int nw0 = WON ? max(tl.nblk[4], mb) : nb1;
  const int NWA = nb1 - nw0, P0 = nw0 * NWB;
  const int tcount = WON ? P0 + (NWA + (PAIR ? nb0 - nb1 - mb : 0)) * HW : P + Q - m;
  (void)P;
  auto decode = [&](int k, int& b, int& b2, int& wb, int& wide) {
    if (k < P0) { b = k / NWB; b2 = (PAIR && k < m) ? nb1 + k / NWB : -1; wb = k % NWB; wide = 0; }
    else if (WON) {
      const int kk = k - P0, w = kk / HW;
      wb = kk - w * HW; b = w < NWA ? nw0 + w : nb1 + mb + (w - NWA); b2 = -1; wide = 1;
    } else { b = nb1 + (m + k - P) / NWB; b2 = -1; wb = k % NWB; wide = 0; }
  };
  int* sk = (int*)(bars + 2 * ST);   // tile index of each stage's first k-block (-1: done)
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(full0 + 8 * s, 1); mbar_init(empty0 + 8 * s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (tid == 0) {
      const uint64_t pol = pol_ef();
      int it = 0;
      int k = blockIdx.x;
      for (;;) {
        if (k >= tcount) {
          const int s = it % ST;
          mbar_wait(empty0 + 8 * s, ((it / ST) & 1) ^ 1);
          sk[s] = -1;
          mbar_arrive(full0 + 8 * s);
          break;
        }
        int b, b2, wb, wide;
        decode(k, b, b2, wb, wide);
        const int e = tl.blk_e[b], row = tl.blk_row[b], v = tl.blk_v[b];
        const int nb32 = (v + 31) / 32;  // 1..8 -> box rows 32 * nb32
        const uint8_t* wsrc = wpk + ((size_t)(e * NWB + (wide ? 2 * wb : wb)) * NKB) * WBYTES;
        const uint8_t* wsrcb = wsrc + (size_t)NKB * WBYTES;   // wide: the second 128-row block
        const uint8_t* wsrc2 = wsrc;
        int row2 = 0;
        if (PAIR && b2 >= 0) {
          row2 = tl.blk_row[b2];
          wsrc2 = wpk + ((size_t)(tl.blk_e[b2] * NWB + wb) * NKB) * WBYTES;
        }
        const uint32_t tx = nb32 * 32 * 128 + WBYTES + ((PAIR && b2 >= 0) ? 4096 + WBYTES : 0) + (wide ? WBYTES : 0);
        for (int kb = 0; kb < NKB; ++kb, ++it) {
          const int s = it % ST;
          const uint32_t ph = (it / ST) & 1;
          mbar_wait(empty0 + 8 * s, ph ^ 1);
          if (kb == 0) sk[s] = k;
          mbar_expect_tx(full0 + 8 * s, tx);
          tma_2d(smem_u32(sx + s * XBYTES), &maps.m[nb32 - 1], kb * KB, row, full0 + 8 * s);
          if (PAIR == 2) bulk_g2s_h(smem_u32(sw + s * WBYTES), wsrc + (size_t)kb * WBYTES, WBYTES, full0 + 8 * s, pol);
          else bulk_g2s(smem_u32(sw + s * WBYTES), wsrc + (size_t)kb * WBYTES, WBYTES, full0 + 8 * s);
          if (WON && wide) {
            if (PAIR == 2) bulk_g2s_h(smem_u32(sx + s * XBYTES + 16384), wsrcb + (size_t)kb * WBYTES, WBYTES, full0 + 8 * s, pol);
            else bulk_g2s(smem_u32(sx + s * XBYTES + 16384), wsrcb + (size_t)kb * WBYTES, WBYTES, full0 + 8 * s);
          }
          if constexpr (PAIR) {
            if (b2 >= 0) {
              tma_2d(smem_u32(sx2 + s * X2B), &maps.m[0], kb * KB, row2, full0 + 8 * s);
              if (PAIR == 2) bulk_g2s_h(smem_u32(sw2 + s * W2B), wsrc2 + (size_t)kb * WBYTES, WBYTES, full0 + 8 * s, pol);
              else bulk_g2s(smem_u32(sw2 + s * W2B), wsrc2 + (size_t)kb * WBYTES, WBYTES, full0 + 8 * s);
            }
          }
        }
        // snake order over the tiles (blocks of the larger experts first)
        const int G = (int)gridDim.x, r1 = k / G + 1, i = (int)blockIdx.x;
        k = (r1 & 1) ? r1 * G + G - 1 - i : r1 * G + i;
      }
    }
  } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int c = wg - 1;
  const int t128 = tid - 128 * wg;
  const int warp = t128 / 32, lane = t128 % 32;
  const int g = lane / 4, t = lane % 4;
  float acc[2][64];
  float acc2[16];
  uint32_t A0[4][4], A1[4][4], T[4][4];
  const uint64_t dbase = make_desc(smem_u32(sx));
  const uint64_t dbase2 = make_desc(smem_u32(sx2));
  int it = 0;
  auto next_k = [&]() {
    mbar_wait(full0 + 8 * (it % ST), (it / ST) & 1);
    return ((volatile int*)sk)[it % ST];
  };
  for (int k = next_k(); k >= 0; k = next_k()) {
    int b, b2, wb, wide;
    decode(k, b, b2, wb, wide);
    const int e = tl.blk_e[b], row = tl.blk_row[b], v = tl.blk_v[b];
    auto wait_full = [&](int i) { mbar_wait(full0 + 8 * (i % ST), (i / ST) & 1); };
    auto load_a = [&](int i, uint32_t (&A)[4][4]) {
      const uint8_t* base = sw + (i % ST) * WBYTES;
      const uint4 wq = *(const uint4*)(base + (c * 128 + t128) * 16);
      const uint32_t sg = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g) * 4);
      const uint32_t sg8 = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g + 8) * 4);
      dequant<PAIR == 0>(wq, sg, sg8, A);
    };
    auto load_b = [&](int i, uint32_t (&A)[4][4]) {
      const uint8_t* base = sx + (i % ST) * XBYTES + 16384;
      const uint4 wq = *(const uint4*)(base + (c * 128 + t128) * 16);
      const uint32_t sg = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g) * 4);
      const uint32_t sg8 = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g + 8) * 4);
      dequant<PAIR == 0>(wq, sg, sg8, A);
    };
    auto load_t = [&](int i) {
      const uint8_t* base = sw2 + (i % ST) * W2B;
      const uint4 wq = *(const uint4*)(base + (c * 128 + t128) * 16);
      const uint32_t sg = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g) * 4);
      const uint32_t sg8 = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g + 8) * 4);
      dequant(wq, sg, sg8, T);
    };
    uint4 twq; uint32_t tsg, tsg8;   // raw tiny-W words, loaded while the MMA is in flight (TPF)
    auto raw_t = [&](int i) {
      const uint8_t* base = sw2 + (i % ST) * W2B;
      twq = *(const uint4*)(base + (c * 128 + t128) * 16);
      tsg = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g) * 4);
      tsg8 = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g + 8) * 4);
    };
    auto release = [&](int i) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * (i % ST));
    };
    // NS0: n of the first 128-token half (0..3 -> 32..128); NS1: n of the second half, -1 if empty
    auto run = [&](auto N0, auto N1, auto PR) {
      constexpr int ns0 = decltype(N0)::value, ns1 = decltype(N1)::value;
      constexpr bool pr = decltype(PR)::value;
      auto mma = [&](int i, uint32_t (&A)[4][4], int first) {
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int sc = (first && kk == 0) ? 0 : 1;
          const uint64_t d0 = dbase + (uint64_t)((((i % ST) * XBYTES) + kk * 32) >> 4);
          if constexpr (ns0 == 3) wgmma128(acc[0], A[kk], d0, sc);
          else if constexpr (ns0 == 2) wgmma96(acc[0], A[kk], d0, sc);
          else if constexpr (ns0 == 1) wgmma64(acc[0], A[kk], d0, sc);
          else wgmma32(acc[0], A[kk], d0, sc);
          if constexpr (ns1 >= 0) {
            const uint64_t d1 = d0 + (uint64_t)(16384 >> 4);
            if constexpr (ns1 == 3) wgmma128(acc[1], A[kk], d1, sc);
            else if constexpr (ns1 == 2) wgmma96(acc[1], A[kk], d1, sc);
            else if constexpr (ns1 == 1) wgmma64(acc[1], A[kk], d1, sc);
            else wgmma32(acc[1], A[kk], d1, sc);
          }
          if constexpr (pr) wgmma32s(acc2, T[kk], dbase2 + (uint64_t)((((i % ST) * X2B) + kk * 32) >> 4), sc);
        }
        wg_commit();
      };
      wait_full(it); load_a(it, A0);
      if constexpr (pr) load_t(it);
      for (int kb = 0; kb < NKB; kb += 2) {
        mma(it + kb, A0, kb == 0);
        wait_full(it + kb + 1); load_a(it + kb + 1, A1);
        if constexpr (pr) raw_t(it + kb + 1);
        wg_wait<0>(); release(it + kb);
        if constexpr (pr) dequant(twq, tsg, tsg8, T);
        mma(it + kb + 1, A1, 0);
        if (kb + 2 < NKB) { wait_full(it + kb + 2); load_a(it + kb + 2, A0); }
        if constexpr (pr) { if (kb + 2 < NKB) raw_t(it + kb + 2); }
        wg_wait<0>(); release(it + kb + 1);
        if constexpr (pr) { if (kb + 2 < NKB) dequant(twq, tsg, tsg8, T); }
      }
    };
    auto runw = [&](auto N0) {
      constexpr int ns0 = decltype(N0)::value;
      uint32_t B0[4][4];
      uint4 bwq; uint32_t bsg, bsg8;
      auto raw_b = [&](int i) {
        const uint8_t* base = sx + (i % ST) * XBYTES + 16384;
        bwq = *(const uint4*)(base + (c * 128 + t128) * 16);
        bsg = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g) * 4);
        bsg8 = *(const uint32_t*)(base + 4096 + (c * 64 + 16 * warp + g + 8) * 4);
      };
      auto mma = [&](int i, uint32_t (&A)[4][4], uint32_t (&B)[4][4], int first) {
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int sc = (first && kk == 0) ? 0 : 1;
          const uint64_t d0 = dbase + (uint64_t)((((i % ST) * XBYTES) + kk * 32) >> 4);
          if constexpr (ns0 == 3) { wgmma128(acc[0], A[kk], d0, sc); wgmma128(acc[1], B[kk], d0, sc); }
          else if constexpr (ns0 == 2) { wgmma96(acc[0], A[kk], d0, sc); wgmma96(acc[1], B[kk], d0, sc); }
          else if constexpr (ns0 == 1) { wgmma64(acc[0], A[kk], d0, sc); wgmma64(acc[1], B[kk], d0, sc); }
          else { wgmma32(acc[0], A[kk], d0, sc); wgmma32(acc[1], B[kk], d0, sc); }
        }
        wg_commit();
      };
      wait_full(it); load_a(it, A0); load_b(it, B0);
      for (int kb = 0; kb < NKB; kb += 2) {
        mma(it + kb, A0, B0, kb == 0);
        wait_full(it + kb + 1); load_a(it + kb + 1, A1); raw_b(it + kb + 1);
        wg_wait<0>(); release(it + kb);
        dequant<PAIR == 0>(bwq, bsg, bsg8, B0);
        mma(it + kb + 1, A1, B0, 0);
        if (kb + 2 < NKB) { wait_full(it + kb + 2); load_a(it + kb + 2, A0); raw_b(it + kb + 2); }
        wg_wait<0>(); release(it + kb + 1);
        if (kb + 2 < NKB) dequant<PAIR == 0>(bwq, bsg, bsg8, B0);
      }
    };
    auto runp = [&](auto N0, auto N1) {
      if constexpr (PAIR) {
        if (b2 >= 0) { run(N0, N1, std::true_type{}); return; }
      }
      run(N0, N1, std::false_type{});
    };
    using I = std::integral_constant<int, 3>;
    if (v > 128) {
      const int n1 = (v - 128 + 31) / 32 - 1;
      if (n1 == 3) runp(I{}, std::integral_constant<int, 3>{});
      else if (n1 == 2) runp(I{}, std::integral_constant<int, 2>{});
      else if (n1 == 1) runp(I{}, std::integral_constant<int, 1>{});
      else runp(I{}, std::integral_constant<int, 0>{});
    } else if (WON && wide) {
      if constexpr (WON) {
      const int n0 = (v + 31) / 32 - 1;
      if constexpr (WV > 96) { if (n0 == 3) { runw(I{}); goto wdone; } }
      if constexpr (WV > 64) { if (n0 == 2) { runw(std::integral_constant<int, 2>{}); goto wdone; } }
      if constexpr (WV > 32) { if (n0 == 1) { runw(std::integral_constant<int, 1>{}); goto wdone; } }
      runw(std::integral_constant<int, 0>{});
      wdone:;
      }
    } else {
      const int n0 = (v + 31) / 32 - 1;
      if (n0 == 3) runp(I{}, std::integral_constant<int, -1>{});
      else if (n0 == 2) runp(std::integral_constant<int, 2>{}, std::integral_constant<int, -1>{});
      else if (n0 == 1) runp(std::integral_constant<int, 1>{}, std::integral_constant<int, -1>{});
      else run(std::integral_constant<int, 0>{}, std::integral_constant<int, -1>{}, std::false_type{});
    }
    it += NKB;
    const bool odd = g & 1;
    auto epi = [&](auto& ah, auto JN, const int h, const int v, const int row, const float sc, const int wbo) {
          constexpr int JM = decltype(JN)::value;
#pragma unroll
          for (int j = 0; j < JM; ++j) {
            if (h * 128 + j * 8 < v) {
              const int tok = h * 128 + 8 * j + 2 * t + (odd ? 1 : 0);
              __nv_bfloat16* orow = out + (size_t)(row + tok) * 4096;
              if (MODE == 1) {
                float y[2];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                  const float gt = ah[4 * j + q] * sc, up = ah[4 * j + 2 + q] * sc;
                  // silu(g) = g * (0.5 + 0.5 * tanh(g / 2)): one MUFU op
                  y[q] = gt * up * fmaf(0.5f, tanh_approx(0.5f * gt), 0.5f);
                }
                const float r = __shfl_xor_sync(0xffffffffu, odd ? y[0] : y[1], 4);
                const __nv_bfloat162 pv = odd ? __floats2bfloat162_rn(r, y[1]) : __floats2bfloat162_rn(y[0], r);
                if (tok < v) *(__nv_bfloat162*)(orow + wbo * 64 + c * 32 + warp * 8 + (g & ~1)) = pv;
              } else {
                const int n = wbo * 128 + c * 64 + warp * 16 + (g & ~1);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                  const float y0 = ah[4 * j + 2 * q] * sc, y1 = ah[4 * j + 2 * q + 1] * sc;
                  const float r = __shfl_xor_sync(0xffffffffu, odd ? y0 : y1, 4);
                  const __nv_bfloat162 pv = odd ? __floats2bfloat162_rn(r, y1) : __floats2bfloat162_rn(y0, r);
                  if (tok < v) *(__nv_bfloat162*)(orow + n + 8 * q) = pv;
                }
              }
            }
          }
    };
    {
      const float sc = gs[e] * 4194304.0f;  // 2^22
      if (WON && wide) {
        epi(acc[0], std::integral_constant<int, 16>{}, 0, v, row, sc, 2 * wb);
        epi(acc[1], std::integral_constant<int, 16>{}, 0, v, row, sc, 2 * wb + 1);
      } else {
        if (0 < v) epi(acc[0], std::integral_constant<int, 16>{}, 0, v, row, sc, wb);
        if (128 < v) epi(acc[1], std::integral_constant<int, 16>{}, 1, v, row, sc, wb);
      }
      if constexpr (PAIR) {
        if (b2 >= 0) epi(acc2, std::integral_constant<int, 4>{}, 0, tl.blk_v[b2], tl.blk_row[b2], gs[tl.blk_e[b2]] * 4194304.0f, wb);
      }
    }
  }
  }
}

// ---- routing prep: one CTA of 1024 threads
__global__ void __launch_bounds__(1024) route_prep(const int* __restrict__ ids, const int* __restrict__ local_start, int n,
                                                   int* __restrict__ pos, int* __restrict__ nblk, int* __restrict__ blk_e,
                                                   int* __restrict__ blk_row, int* __restrict__ blk_v, int* __restrict__ aux) {
  __shared__ int cnt[32], cur[32], off[33], boff[33], pidx[32];
  
  const int tid = threadIdx.x;
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  const int ls = local_start[0];
  for (int i = tid; i < n; i += 1024) {
    const int e = (ids[i] - ls) & 255;
    if (e < 32) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    // warp 0 ranks the experts in parallel: larger experts first (stable), full blocks of all experts first,
    // then the partial blocks, largest first
    const int e = tid, c = cnt[e], p = c % BN;
    int o = 0, bo = 0, pr = 0, fb = 0, np = 0, nbg = 0, nbh = 0;
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j);
      const int pj = cj % BN;
      if (cj > c || (cj == c && j < e)) { o += (cj + BN - 1) / BN * BN; bo += cj / BN; }
      if (pj > p || (pj == p && j < e)) pr += pj > 0;
      fb += cj / BN; np += pj > 0; nbg += pj > 32; nbh += pj > WV;
    }
    off[e] = o; boff[e] = bo; cur[e] = o;
    pidx[e] = p ? fb + pr : -1;
    if (p) aux[1 + pr] = p;
    if (e == 0) { nblk[0] = fb + np; nblk[1] = fb + nbg; nblk[4] = fb + nbh; aux[0] = fb; }
  }
  __syncthreads();
  if (tid < 2) nblk[2 + tid] = 0;
  // block lists: warp e handles expert e
  {
    const int w = tid / 32, l = tid % 32;
    if (w < 32) {
      const int nb = (cnt[w] + BN - 1) / BN;
      for (int j = l; j < nb; j += 32) {
        const int bi = j * BN + BN <= cnt[w] ? boff[w] + j : pidx[w];
        blk_e[bi] = w;
        blk_row[bi] = off[w] + j * BN;
        blk_v[bi] = min(BN, cnt[w] - j * BN);
      }
    }
  }
  for (int i = tid; i < n; i += 1024) {
    const int e = (ids[i] - ls) & 255;
    pos[i] = e < 32 ? atomicAdd(&cur[e], 1) : -1;
  }
}

// pairing model (run by norm_scatter block 0, after route_prep): how many tiny blocks each GEMM pairs with big tiles.
// Per CTA i of the snake schedule: cost = sum of its big tiles + ALPHA * (its paired tiles) + BETA * (its tiny tiles).
__device__ __noinline__ void pair_model(int* __restrict__ nblk, const int* __restrict__ aux, int G) {
  __shared__ int best[2][17];
  const int tid = threadIdx.x;
  const int nb0 = nblk[0], nb1 = nblk[1], fb = aux[0];
  const int mbmax = min(16, min(nb1, nb0 - nb1));
  if (tid < 34) best[tid / 17][tid % 17] = 0;
  __syncthreads();
  if (tid < ((2 * G + 31) & ~31)) {
    const bool act = tid < 2 * G;
    const int md = tid >= G, i = act ? tid - md * G : 0;
    const int sh = md ? 5 : 6;   // log2(NWB)
    const int P = nb1 << sh, Q = (nb0 - nb1) << sh;
    auto R = [&](int x) {   // number of this CTA's snake tiles with index < x
      if (x <= 0) return 0;
      const int q = x / G, rem = x - q * G;
      return q + (((q & 1) ? G - 1 - i : i) < rem ? 1 : 0);
    };
    int base = 0;
    for (int r = 0; act; ++r) {
      const int k = r * G + ((r & 1) ? G - 1 - i : i);
      if (k >= P) break;
      const int bb = k >> sh, v = bb < fb ? BN : aux[1 + bb - fb];
      const int nn = v > 128 ? 128 + 32 * ((v - 128 + 31) / 32) : 32 * ((v + 31) / 32);
      base += BIG0 + (nn - 32) * BIGS / 4;
    }
    const int rp = R(P);
    for (int mb = 0; mb <= mbmax; ++mb) {
      const int m = mb << sh;
      const int cst = act ? base + ALPHA * R(m) + BETA * (R(P + Q - m) - rp) : 0;
      const int c0 = __reduce_max_sync(0xffffffffu, md ? 0 : cst);
      const int c1 = __reduce_max_sync(0xffffffffu, md ? cst : 0);
      if ((tid & 31) == 0) { atomicMax(&best[0][mb], c0); atomicMax(&best[1][mb], c1); }
    }
  }
  __syncthreads();
  if (tid < 2) {
    int bm = 0, bc = best[tid][0];
    for (int mb = 1; mb <= mbmax; ++mb)
      if (best[tid][mb] <= bc) { bc = best[tid][mb]; bm = mb; }
    nblk[2 + tid] = bm;
  }
}

// ---- pre-expert norm + scatter into the sorted layout: grid T, 512 threads, 8 elements each
template <typename TIn>
__global__ void __launch_bounds__(512) norm_scatter(const TIn* __restrict__ x, int64_t ld, const __nv_bfloat16* __restrict__ w,
                                                    const int* __restrict__ pos, __nv_bfloat16* __restrict__ xs,
                                                    int* __restrict__ nblk, const int* __restrict__ aux, int G) {
  const int t = blockIdx.x, tid = threadIdx.x;
  if (G > 0 && t == 0) pair_model(nblk, aux, G);
  __shared__ float red[16];
  __shared__ int sp[8];
  if (tid < 8) sp[tid] = pos[t * 8 + tid];
  float f[8], ss = 0.f;
  if constexpr (sizeof(TIn) == 2) {
    const uint4 raw = *(const uint4*)(x + (size_t)t * ld + tid * 8);
    const __nv_bfloat16* xv = (const __nv_bfloat16*)&raw;
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = __bfloat162float(xv[i]);
  } else {
    const float4 a = *(const float4*)(x + (size_t)t * ld + tid * 8);
    const float4 b = *(const float4*)(x + (size_t)t * ld + tid * 8 + 4);
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += f[i] * f[i];
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[tid / 32] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) tot += red[i];
  const float r = rsqrtf(tot / 4096.f + 1e-5f);
  const uint4 wraw = *(const uint4*)(w + tid * 8);
  const __nv_bfloat16* wv = (const __nv_bfloat16*)&wraw;
  __shared__ __align__(16) __nv_bfloat16 sxn[4096];
  {
    uint4 lo;
    __nv_bfloat16* lv = (__nv_bfloat16*)&lo;
#pragma unroll
    for (int i = 0; i < 8; ++i) lv[i] = __float2bfloat16(f[i] * r * (1.0f + __bfloat162float(wv[i])));
    *(uint4*)(sxn + tid * 8) = lo;
  }
  __syncthreads();
  // storage column p = tid*8 + j holds logical (p & ~31) + (j & 1) * 16 + ((p >> 4) & 1) * 8 + ((p >> 3) & 1) * 4 + (j >> 1)
  uint4 o;
  {
    const int p0 = tid * 8;
    const int base = (p0 & ~31) + ((p0 >> 4) & 1) * 8 + ((p0 >> 3) & 1) * 4;
    const uint2 x0 = *(const uint2*)(sxn + base), x1 = *(const uint2*)(sxn + base + 16);
    o.x = prmt(x0.x, x1.x, 0x5410); o.y = prmt(x0.x, x1.x, 0x7632);
    o.z = prmt(x0.y, x1.y, 0x5410); o.w = prmt(x0.y, x1.y, 0x7632);
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int p = sp[s];
    if (p >= 0) *(uint4*)(xs + (size_t)p * 4096 + tid * 8) = o;
  }
}

// ---- combine: out[t] = sum_s tw * postnorm(y[pos]) ; grid T, 128 threads x 32 elements
__global__ void __launch_bounds__(128) combine(const __nv_bfloat16* __restrict__ y, const int* __restrict__ pos,
                                               const float* __restrict__ tw, const __nv_bfloat16* __restrict__ w,
                                               __nv_bfloat16* __restrict__ out) {
  const int t = blockIdx.x, tid = threadIdx.x;
  __shared__ float red[8][4];
  __shared__ int sp[8];
  __shared__ float stw[8];
  if (tid < 8) { sp[tid] = pos[t * 8 + tid]; stw[tid] = tw[t * 8 + tid]; }
  __syncthreads();
  float gw[32];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint4 wraw = *(const uint4*)(w + q * 1024 + tid * 8);
    const __nv_bfloat16* wv = (const __nv_bfloat16*)&wraw;
#pragma unroll
    for (int i = 0; i < 8; ++i) gw[q * 8 + i] = 1.0f + __bfloat162float(wv[i]);
  }
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  int ns = 0;
  for (int s = 0; s < 8; ++s) {
    const int p = sp[s];
    if (p < 0) continue;
    uint4 raw[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) raw[q] = *(const uint4*)(y + (size_t)p * 4096 + q * 1024 + tid * 8);
    float z[32], ss = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const __nv_bfloat16* yv = (const __nv_bfloat16*)&raw[q];
#pragma unroll
      for (int i = 0; i < 8; ++i) { z[q * 8 + i] = __bfloat162float(yv[i]) * gw[q * 8 + i]; ss += z[q * 8 + i] * z[q * 8 + i]; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[ns][tid / 32] = ss;
    __syncthreads();
    const float tot = red[ns][0] + red[ns][1] + red[ns][2] + red[ns][3];
    const float r = rsqrtf(tot / 4096.f + 1e-8f) * stw[s];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] += z[i] * r;
    ++ns;
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint4 o;
    __nv_bfloat16* ov = (__nv_bfloat16*)&o;
#pragma unroll
    for (int i = 0; i < 8; ++i) ov[i] = __float2bfloat16(acc[q * 8 + i]);
    *(uint4*)(out + (size_t)t * 4096 + q * 1024 + tid * 8) = o;
  }
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeFn get_encode() {
  static EncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
  }
  return fn;
}
static CUtensorMap make_map(void* base, int64_t rows, int box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {4096, (cuuint64_t)rows};
  cuuint64_t strides[1] = {4096 * 2};
  cuuint32_t box[2] = {KB, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
  return m;
}

}  // namespace moe


// ---- fused per-head QK RMSNorm (+ interleaved RoPE) -> FP8 q, FP8 k / v into the paged cache rows; grid T, 160 threads
__global__ void __launch_bounds__(160) qk_prep_kernel(const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
                                                      const float* __restrict__ cos_sin, const int64_t* __restrict__ cache_loc,
                                                      uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                                                      const float* __restrict__ k_scale, const float* __restrict__ v_scale,
                                                      uint8_t* __restrict__ q_out, int rope) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const __nv_bfloat16* row = qkv + (size_t)t * 2304;
  float f[8];
  const uint4 raw = *(const uint4*)(row + tid * 8);  // q: 0..1023, k: 1024..1151, v: 1152..1279
  const __nv_bfloat16* xv = (const __nv_bfloat16*)&raw;
#pragma unroll
  for (int i = 0; i < 8; ++i) f[i] = __bfloat162float(xv[i]);
  const int64_t loc = cache_loc[t];
  if (tid < 144) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += f[i] * f[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float r = rsqrtf(ss * (1.0f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] *= r;
    if (rope) {
      const int j = tid & 7;
      const float* cs = cos_sin + positions[t] * 64;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float c = cs[4 * j + p], sn = cs[32 + 4 * j + p];
        const float x0 = f[2 * p], x1 = f[2 * p + 1];
        f[2 * p] = x0 * c - x1 * sn;
        f[2 * p + 1] = x0 * sn + x1 * c;
      }
    }
  }
  float inv = 1.0f;
  if (tid >= 128 && tid < 144) inv = 1.0f / k_scale[0];
  if (tid >= 144) inv = 1.0f / v_scale[0];
  uint2 o;
  uint16_t* ov = (uint16_t*)&o;
#pragma unroll
  for (int p = 0; p < 4; ++p)
    ov[p] = __nv_cvt_float2_to_fp8x2(make_float2(f[2 * p] * inv, f[2 * p + 1] * inv), __NV_SATFINITE, __NV_E4M3);
  if (tid < 128) *(uint2*)(q_out + (size_t)t * 1024 + tid * 8) = o;
  else if (tid < 144) *(uint2*)(k_cache + loc * 128 + (tid - 128) * 8) = o;
  else *(uint2*)(v_cache + loc * 128 + (tid - 144) * 8) = o;
}

torch::Tensor qk_prep(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc,
                      torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, int64_t rope) {
  const int T = qkv.size(0);
  auto q = torch::empty({T, 1024}, qkv.options().dtype(torch::kUInt8));
  qk_prep_kernel<<<T, 160, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)qkv.data_ptr(), positions.data_ptr<int64_t>(), rope ? cos_sin.data_ptr<float>() : nullptr,
      cache_loc.data_ptr<int64_t>(), (uint8_t*)k_cache.data_ptr(), (uint8_t*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), q.data_ptr<uint8_t>(), (int)rope);
  return q;
}

// pooled [T,4096] bf16 (pooler output, before the pre-expert norm), ids [T,8] i32 (global), tw [T,8] f32
torch::Tensor moe_forward(torch::Tensor pooled, torch::Tensor ids, torch::Tensor tw, torch::Tensor local_start,
                          torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2,
                          torch::Tensor pre_w, torch::Tensor post_w, int64_t nsm) {
  using namespace moe;
  const int T = pooled.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto opts_i = ids.options().dtype(torch::kInt32);
  const int64_t rows = (int64_t)T * 8 + 32 * BN;
  const int maxblk = (int)(rows / BN) + 32;
  auto pos = torch::empty({T * 8}, opts_i);
  auto meta = torch::empty({8 + 3 * maxblk + 40}, opts_i);
  int* nblk = meta.data_ptr<int>();
  int* be = nblk + 8; int* br = be + maxblk; int* bv = br + maxblk; int* aux = bv + maxblk;
  const int pg = T <= PAIR_MAX_T ? (int)nsm : 0;
  auto bopts = pooled.options().dtype(torch::kBFloat16);
  auto xs = torch::empty({rows, 4096}, bopts);
  auto hs = torch::empty({rows, 4096}, bopts);
  route_prep<<<1, 1024, 0, stream>>>(ids.data_ptr<int>(), local_start.data_ptr<int>(), T * 8, pos.data_ptr<int>(),
                                     nblk, be, br, bv, aux);
  if (pooled.scalar_type() == torch::kFloat32)
    norm_scatter<float><<<T, 512, 0, stream>>>(pooled.data_ptr<float>(), pooled.stride(0), (const __nv_bfloat16*)pre_w.data_ptr(),
                                               pos.data_ptr<int>(), (__nv_bfloat16*)xs.data_ptr(), nblk, aux, pg);
  else
    norm_scatter<__nv_bfloat16><<<T, 512, 0, stream>>>((const __nv_bfloat16*)pooled.data_ptr(), pooled.stride(0),
                                                       (const __nv_bfloat16*)pre_w.data_ptr(), pos.data_ptr<int>(),
                                                       (__nv_bfloat16*)xs.data_ptr(), nblk, aux, pg);
  Tiles tl{nblk, be, br, bv};
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(moe_gemm<1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<1, 0>::SMEM);
    cudaFuncSetAttribute(moe_gemm<2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<2, 0>::SMEM);
    cudaFuncSetAttribute(moe_gemm<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<1, 1>::SMEM);
    cudaFuncSetAttribute(moe_gemm<2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<2, 1>::SMEM);
    cudaFuncSetAttribute(moe_gemm<1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<1, 2>::SMEM);
    cudaFuncSetAttribute(moe_gemm<2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<2, 2>::SMEM);
    attr = true;
  }
  Maps mx, mh;
  for (int i = 0; i < 8; ++i) {
    const int br = 32 * (i + 1);
    mx.m[i] = make_map(xs.data_ptr(), rows, br);
    mh.m[i] = make_map(hs.data_ptr(), rows, br);
  }
  if (T <= EVF_MAX_T) {
    // small T: the weights stream with an L2 evict-first hint
    moe_gemm<1, 2><<<nsm, 384, Cfg<1, 2>::SMEM, stream>>>(mx, w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(), tl, (__nv_bfloat16*)hs.data_ptr());
    moe_gemm<2, 2><<<nsm, 384, Cfg<2, 2>::SMEM, stream>>>(mh, w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(), tl, (__nv_bfloat16*)xs.data_ptr());
  } else if (T <= PAIR_MAX_T) {
    moe_gemm<1, 1><<<nsm, 384, Cfg<1, 1>::SMEM, stream>>>(mx, w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(), tl, (__nv_bfloat16*)hs.data_ptr());
    moe_gemm<2, 1><<<nsm, 384, Cfg<2, 1>::SMEM, stream>>>(mh, w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(), tl, (__nv_bfloat16*)xs.data_ptr());
  } else {
    moe_gemm<1, 0><<<nsm, 384, Cfg<1, 0>::SMEM, stream>>>(mx, w1.data_ptr<uint8_t>(), gs1.data_ptr<float>(), tl, (__nv_bfloat16*)hs.data_ptr());
    moe_gemm<2, 0><<<nsm, 384, Cfg<2, 0>::SMEM, stream>>>(mh, w2.data_ptr<uint8_t>(), gs2.data_ptr<float>(), tl, (__nv_bfloat16*)xs.data_ptr());
  }
  auto out = torch::empty({T, 4096}, bopts);
  combine<<<T, 128, 0, stream>>>((const __nv_bfloat16*)xs.data_ptr(), pos.data_ptr<int>(), tw.data_ptr<float>(),
                                 (const __nv_bfloat16*)post_w.data_ptr(), (__nv_bfloat16*)out.data_ptr());
  return out;
}
"""

MOE_CPP = "torch::Tensor qk_prep(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, int64_t rope);\ntorch::Tensor moe_forward(torch::Tensor pooled, torch::Tensor ids, torch::Tensor tw, torch::Tensor local_start, torch::Tensor w1, torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor pre_w, torch::Tensor post_w, int64_t nsm);"

import os
import torch


def build(name="muse_prefill_moe_v20w", defs=()):
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    from torch.utils.cpp_extension import load_inline
    if defs:
        name = name + "_" + "_".join(d.replace("=", "") for d in defs)
    return load_inline(name=name, cpp_sources=MOE_CPP, cuda_sources=MOE_CUDA, functions=["moe_forward", "qk_prep"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"] + ["-D" + d for d in defs],
                       extra_ldflags=["-lcuda"], verbose=False)


def _place_bits(c):
    """c: int64 [..., 8] codes in order 2*reg + half -> int32 words (8-op rotation layout)."""
    src = ((6, 7, 8, 15, 22, 23, 24, 31),
           (28, 29, 30, 5, 12, 13, 14, 21),
           (25, 26, 27, 2, 9, 10, 11, 18),
           (3, 4, 0, 1, 19, 20, 16, 17))
    w = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
    for r in range(4):
        for h in range(2):
            code = c[..., 2 * r + h]
            for b in range(4):
                w |= ((code >> b) & 1) << src[r][4 * h + b]
    w = torch.where(w >= 2 ** 31, w - 2 ** 32, w)
    return w.to(torch.int32)


def _kpi():
    q = torch.arange(64)
    u, r = q // 32, q % 32
    il, kh, t, h = r // 16, (r % 16) // 8, (r % 8) // 2, r % 2
    return u * 32 + h * 16 + il * 8 + kh * 4 + t


_KPI = _kpi()


def pack_expert(codes, sf, gate_up):
    """codes uint8 [N, 2048], sf e4m3 [N, 256] -> uint8 [NWB, 64, 4608] (128-row weight blocks)."""
    N = codes.shape[0]
    dev = codes.device
    if gate_up:
        p = torch.arange(N, device=dev)
        wb, rem = p // 128, p % 128
        mb, rem = rem // 64, rem % 64
        w, r16 = rem // 16, rem % 16
        j = wb * 64 + mb * 32 + w * 8 + (r16 % 8)
        j = (j // 64) * 64 + _KPI.to(dev)[j % 64]   # output feature stored at column j (H is K-permuted for g2)
        src = j + (r16 >= 8).long() * (N // 2)
    else:
        src = torch.arange(N, device=dev)
    cb = codes[src]
    c = torch.stack(((cb & 0xF), (cb >> 4)), dim=-1).reshape(N, 4096).to(torch.int64)
    c = c.view(N, 64, 64)[:, :, _KPI.to(dev)].reshape(N, 4096)   # MMA position p <- logical k _KPI[p]
    NWB = N // 128
    # p = (wb, mb, w, rh, g) ; k = (kb, i, kh, t, h)
    c = c.view(NWB, 2, 4, 2, 8, 64, 4, 2, 4, 2)
    c = c.permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9)  # wb, kb, mb, w, g, t, i, kh, rh, h
    c = c.reshape(NWB, 64, 2 * 128 * 4, 8)
    words = _place_bits(c).contiguous().view(torch.uint8).view(NWB, 64, 4096)
    s = sf[src].view(torch.uint8).view(NWB, 2, 64, 64, 4).to(torch.int64)  # wb, mb, row64, kb, i
    s = s.permute(0, 3, 1, 2, 4)
    s0, s1, s2, s3 = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    wd = (s0 << 4) | (s3 << 12) | (s1 << 20) | ((s2 & 15) << 28) | (s2 >> 4)
    wd = torch.where(wd >= 2 ** 31, wd - 2 ** 32, wd).to(torch.int32)
    s = wd.contiguous().view(torch.uint8).reshape(NWB, 64, 512)
    return torch.cat((words, s), dim=-1).contiguous()


def pack_all(w, sf):
    out = []
    for e in range(w.shape[0]):
        out.append(pack_expert(w[e], sf[e], w.shape[1] == 8192))
    return torch.stack(out).contiguous()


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
# Up to this many tokens the pooler and the router's hi / lo halves run as one FP32-output GEMM; above it the
# router runs on a side stream next to the pooler (the merged GEMM's FP32 output costs more than it saves there).
# Own boundary kernels from this many tokens (a tie with SGLang's below).
BND_MIN_TOKENS = 2048
MERGED_ROUTER_MAX_TOKENS = 4096
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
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


def _marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


# ---------------- FP8 prefill attention ----------------
# FP8 prefill attention (paged KV, GQA 8:1 packed, causal, optional sliding window) without MUFU exp:
# P is produced directly as e4m3 codes with a linear mantissa, code = clamp(round(8*x + 56), 0, 57), x = log2 score - row max.
# Row sums come from a ones column appended to V^T (wgmma n72). V^T is built in smem by the producer warpgroup
# (cp.async gather -> LDS + PRMT transpose -> STS), with keys permuted so the S accumulator maps onto the fp8 A fragment.
ATTN_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

namespace fa8 {
#define DEVI __device__ __forceinline__
#ifndef ST_
#define ST_ 6
#endif
#ifndef SKIPR
#define SKIPR 1
#endif
#ifndef LAGP
#define LAGP 2
#endif
#ifndef DL_
#define DL_ 2
#endif
constexpr int ST = ST_;         // pipeline stages
constexpr int DLAG = DL_;       // producer tiles in flight before the transpose
constexpr int KT = 128;         // keys per tile
constexpr int VT_BYTES = 72 * 128;
constexpr int K_BYTES = 128 * 64;
constexpr int VR_STRIDE = 80;
constexpr int VR_BYTES = 128 * VR_STRIDE;
constexpr int STAGE = VT_BYTES + K_BYTES;   // 17408
#ifndef NCW
#define NCW 3
#endif
#ifndef NOMMA
#define NOMMA 0
#endif
#ifndef NOMASK
#define NOMASK 0
#endif
#ifndef MLOOP
#define MLOOP 0
#endif
#ifndef NOSM
#define NOSM 0
#endif
#ifndef FLN
#define FLN 64
#endif
constexpr int QPB = 8 * NCW;          // queries per CTA (x 8 heads = rows)
constexpr int NTH = 128 * NCW + 128;
constexpr int Q_BYTES = 64 * NCW * 64;
constexpr int OF_BYTES = 128 * NCW * 144;
constexpr int SMEM = 1024 + Q_BYTES + ST * STAGE + 64 + OF_BYTES;

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count)); }
DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
DEVI void bar_prod() { asm volatile("bar.sync 1, 128;\n" ::: "memory"); }
DEVI void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEVI __half2 u2h(uint32_t x) { return *reinterpret_cast<__half2*>(&x); }
DEVI uint32_t h2u(__half2 x) { return *reinterpret_cast<uint32_t*>(&x); }
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }

// K-major smem descriptors: SW64 (rows of 64 B, SBO 512) and SW128 (rows of 128 B, SBO 1024).
DEVI uint64_t desc64(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI uint64_t desc128(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

#define A16(o) "+f"(d[o+0]),"+f"(d[o+1]),"+f"(d[o+2]),"+f"(d[o+3]),"+f"(d[o+4]),"+f"(d[o+5]),"+f"(d[o+6]),"+f"(d[o+7]),\
  "+f"(d[o+8]),"+f"(d[o+9]),"+f"(d[o+10]),"+f"(d[o+11]),"+f"(d[o+12]),"+f"(d[o+13]),"+f"(d[o+14]),"+f"(d[o+15])

#define R16(o) "+r"(d[o+0]),"+r"(d[o+1]),"+r"(d[o+2]),"+r"(d[o+3]),"+r"(d[o+4]),"+r"(d[o+5]),"+r"(d[o+6]),"+r"(d[o+7]),\
  "+r"(d[o+8]),"+r"(d[o+9]),"+r"(d[o+10]),"+r"(d[o+11]),"+r"(d[o+12]),"+r"(d[o+13]),"+r"(d[o+14]),"+r"(d[o+15])
// S[64x128] (f16 pairs) = Q[64x32] K^T
DEVI void mma_qk16(uint32_t (&d)[32], uint64_t da, uint64_t db, int sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " %32, %33, p, 1, 1;\n}\n"
    : R16(0), R16(16) : "l"(da), "l"(db), "r"(sc));
}
// S[64x128] = Q[64x32] K^T, both from smem, scale-d = sc.
DEVI void mma_qk(float (&d)[64], uint64_t da, uint64_t db, int sc) {
#if NOMMA
  return;
#endif
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
    " %64, %65, p, 1, 1;\n}\n"
    : A16(0), A16(16), A16(32), A16(48) : "l"(da), "l"(db), "r"(sc));
}
// O[64x72] += P[64x32] (registers) V^T.
DEVI void mma_pv(float (&d)[36], const uint32_t (&a)[4], uint64_t db) {
#if NOMMA
  return;
#endif
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : A16(0), A16(16), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

// O[64x72] (+)= P[64x32] (registers) V^T.
DEVI void mma_pvp(float (&d)[36], const uint32_t (&a)[4], uint64_t db, int sc) {
#if NOMMA
  asm volatile("" : "+f"(d[0]) : "r"(a[0]));
  return;
#endif
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : A16(0), A16(16), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sc));
}

// O[64x72] = P[64x32] (registers) V^T.
DEVI void mma_pv0(float (&d)[36], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : A16(0), A16(16), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}

struct Params {
  const uint8_t* q; const uint8_t* kc; const uint8_t* vc; const int* pt; const int* seqlens; const int* cuq;
  const float* kscale; const float* vscale; __nv_bfloat16* out; float* opart; float2* ml; const uint8_t* pack;
  float sl; int L, P, pt_stride, window, nsplit, nqblk, hkv, hq, T, ntp;
};

// code = round(126 * sat(S * a + b)) lands in the low byte of the float bits of 12582912 + code (FMA pipe only).
DEVI float pk_code(float s, float a, float b) { return fmaf(__saturatef(fmaf(s, a, b)), 126.f, 12582912.f); }
DEVI void scl(float& x, float a) { asm volatile("mul.f32 %0, %0, %1;\n" : "+f"(x) : "f"(a)); }
DEVI uint32_t mad256(uint32_t hi, uint32_t lo) { uint32_t d; asm("mad.lo.u32 %0, %1, 256, %2;\n" : "=r"(d) : "r"(hi), "r"(lo)); return d; }
DEVI uint32_t pk4(float a, float b, float c, float d) {
  uint32_t t = mad256(__float_as_uint(b), __float_as_uint(a));
  uint32_t u = mad256(__float_as_uint(d), __float_as_uint(c));
  return prmt(t, u, 0x5410);
}

template <bool SLIDE>
__global__ void __launch_bounds__(NTH, 1) attn_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  uint8_t* sQ = smem;                       // 8 KB, SW64
  uint8_t* sStage = smem + Q_BYTES;         // ST x {VT (SW128), K (SW64), Vraw}
  uint64_t* bars = (uint64_t*)(sStage + ST * STAGE);
  const int tid = threadIdx.x;
  const int split = blockIdx.x;
  const int qblk = p.nqblk - 1 - blockIdx.y;
  const int b = blockIdx.z / p.hkv, h = blockIdx.z % p.hkv;
  const int n = p.seqlens[b];
  const int q0 = p.cuq[b];
  const int L = p.L;
  // key range of this CTA
  const int i_first = qblk * QPB, i_last = min(qblk * QPB + QPB - 1, L - 1);
  const int pmin = n - L + i_first, pmax = n - L + i_last;
  const int klo = p.window ? max(0, pmin - p.window + 1) : 0;
  const int khi = pmax + 1;
  const int t0 = klo / KT, t1 = (khi + KT - 1) / KT;
  const int per = (t1 - t0 + p.nsplit - 1) / p.nsplit;
  const int ta = t0 + split * per, tb = min(t1, ta + per);
  const int cnt = max(0, tb - ta);

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(smem_u32(&bars[s]), 1); mbar_init(smem_u32(&bars[ST + s]), 4 * NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Q tile: row R = 8 * (query - i_first) + head-in-group, SW64.
  for (int c = tid; c < 256 * NCW; c += NTH) {
    int R = c >> 2, ch = c & 3;
    int i = i_first + (R >> 3);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (i < L) v = *(const uint4*)(p.q + ((size_t)(q0 + i) * p.hq + h * 8 + (R & 7)) * 64 + ch * 16);
    *(uint4*)(sQ + R * 64 + ((ch ^ ((R >> 1) & 3)) << 4)) = v;
  }
  // ones rows (d = 64..71) of every V^T stage
  for (int c = tid; c < ST * 64; c += NTH) {
    int s = c >> 6, w = c & 63;
    ((uint4*)(sStage + s * STAGE + 64 * 128))[w] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  }
  fence_async();
  __syncthreads();

  if (tid >= 128 * NCW) {
    // ---------------- producer warpgroup: one thread, two bulk copies per tile from the packed K / V^T ----------------
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
    if (tid == 128 * NCW && cnt > 0) {
      const int tg0 = p.window ? max(0, n - L - p.window + 1) / KT : 0;
      const uint8_t* src = p.pack + ((size_t)(b * p.hkv + h) * p.ntp + (ta - tg0)) * 16384;
      for (int jj = 0; jj < cnt; ++jj) {
        const int s = jj % ST;
        if (jj >= ST) mbar_wait(smem_u32(&bars[ST + s]), ((jj / ST) - 1) & 1);
        uint8_t* st = sStage + s * STAGE;
        const uint32_t fb = smem_u32(&bars[s]);
        mbar_expect_tx(fb, 16384);
        bulk_g2s(smem_u32(st), src + (size_t)jj * 16384, 8192, fb);
        bulk_g2s(smem_u32(st + VT_BYTES), src + (size_t)jj * 16384 + 8192, 8192, fb);
      }
    }
    return;
  }
  #if NCW == 4
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
#elif NCW == 3
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
#else
  asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n");
#endif

  // ---------------- consumers ----------------
  const int cw = tid >> 7;
  const int ct = tid & 127;
  const int wq = ct >> 5, lane = ct & 31, l4 = lane >> 2, t = lane & 3;
  const int i0 = i_first + 8 * cw + 2 * wq;           // query of the thread's low row; high row is i0 + 1
  const int g = l4;
  const int p0 = min(n - L + i0, n - 1), p1 = min(n - L + i0 + 1, n - 1);
  const float sl = p.sl * __ldg(p.kscale);
  const float c8 = 8.f * sl;
  const uint64_t dq = desc64(smem_u32(sQ + cw * 64 * 64));
  float o[36];
#pragma unroll
  for (int k = 0; k < 36; ++k) o[k] = 0.f;
  float* sof = (float*)(sStage + ST * STAGE + 64) + (size_t)(cw * 128 + ct) * 36;
#pragma unroll
  for (int k = 0; k < 9; ++k) ((float4*)sof)[k] = make_float4(0.f, 0.f, 0.f, 0.f);
  float f0 = 1.f, f1 = 1.f;   // rescale of the smem accumulator since its last flush
  float M0 = -INFINITY, M1 = -INFINITY;   // running max in code units (integers): floor(c8 * max S)
  const int W = p.window;
  uint32_t d[32];   // S as f16 pairs: d[2j] row lo cols 8j+2t..+1, d[2j+1] row hi
  uint32_t pn[4][4];
  auto softmax = [&](auto maskc, int jj, float& al0, float& al1) {
    constexpr int MASK = decltype(maskc)::value;   // 0 none, 1 always, 2 decided per tile
#if NOSM
    al0 = 1.f; al1 = 1.f; return;
#endif
    const int kb = (ta + jj) * KT;
    const bool need = MASK == 1 || (MASK == 2 && ((kb + KT - 1 > pmin) || (W && kb < pmax - W + 1)));
    if (need) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          int key = kb + 8 * j + 2 * t + e;
          bool v0 = key <= p0 && (!W || key > p0 - W);
          bool v1 = key <= p1 && (!W || key > p1 - W);
          const uint32_t keep = e ? 0x0000FFFFu : 0xFFFF0000u, ninf = e ? 0xFC000000u : 0x0000FC00u;
          if (!v0) d[2 * j] = (d[2 * j] & keep) | ninf;
          if (!v1) d[2 * j + 1] = (d[2 * j + 1] & keep) | ninf;
        }
      }
    }
    __half2 ma[4], mb[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { ma[k] = u2h(d[2 * k]); mb[k] = u2h(d[2 * k + 1]); }
#pragma unroll
    for (int j = 4; j < 16; ++j) { ma[j & 3] = __hmax2(ma[j & 3], u2h(d[2 * j])); mb[j & 3] = __hmax2(mb[j & 3], u2h(d[2 * j + 1])); }
    const __half2 m2a = __hmax2(__hmax2(ma[0], ma[1]), __hmax2(ma[2], ma[3]));
    const __half2 m2b = __hmax2(__hmax2(mb[0], mb[1]), __hmax2(mb[2], mb[3]));
    float mx0 = fmaxf(__low2float(m2a), __high2float(m2a)), mx1 = fmaxf(__low2float(m2b), __high2float(m2b));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float N0 = fmaxf(M0, floorf(mx0 * c8)), N1 = fmaxf(M1, floorf(mx1 * c8));
    const float U0 = N0 == -INFINITY ? 0.f : N0, U1 = N1 == -INFINITY ? 0.f : N1;
    al0 = exp2f((M0 - U0) * 0.125f); al1 = exp2f((M1 - U1) * 0.125f);
    M0 = N0; M1 = N1;
    const __half2 ca = __float2half2_rn(c8 * (1.f / 126.f));
    const __half2 B0 = __float2half2_rn((120.f - U0) * (1.f / 126.f)), B1 = __float2half2_rn((120.f - U1) * (1.f / 126.f));
    const __half2 h126 = __float2half2_rn(126.f), h1024 = __float2half2_rn(1024.f);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      d[2 * j] = h2u(__hfma2(__hfma2_sat(u2h(d[2 * j]), ca, B0), h126, h1024));
      d[2 * j + 1] = h2u(__hfma2(__hfma2_sat(u2h(d[2 * j + 1]), ca, B1), h126, h1024));
    }
  };
  auto packp = [&]() {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      pn[c][0] = prmt(d[8 * c + 0], d[8 * c + 2], 0x6420);
      pn[c][1] = prmt(d[8 * c + 1], d[8 * c + 3], 0x6420);
      pn[c][2] = prmt(d[8 * c + 4], d[8 * c + 6], 0x6420);
      pn[c][3] = prmt(d[8 * c + 5], d[8 * c + 7], 0x6420);
    }
  };
  auto flush = [&]() {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      float4 v = ((float4*)sof)[k];
      const int j = k * 4;   // o index of v.x; rows: o[4q], o[4q+1] low, o[4q+2], o[4q+3] high
      v.x = fmaf(v.x, f0, o[j]); v.y = fmaf(v.y, f0, o[j + 1]); v.z = fmaf(v.z, f1, o[j + 2]); v.w = fmaf(v.w, f1, o[j + 3]);
      ((float4*)sof)[k] = v;
    }
    f0 = 1.f; f1 = 1.f;
  };
  int fresh = 1;
  auto step = [&](auto maskc, int jj) {
    const int s = jj % ST;
    const int s1 = (jj + 1) % ST;
    mbar_wait(smem_u32(&bars[s1]), ((jj + 1) / ST) & 1);
    const uint64_t dk = desc64(smem_u32(sStage + s1 * STAGE + VT_BYTES));
    const uint64_t dv = desc128(smem_u32(sStage + s * STAGE));
    wg_fence();
    mma_qk16(d, dq, dk, 0);
    mma_qk16(d, dq + 2, dk + 2, 1);
    wg_commit();
    mma_pvp(o, pn[0], dv, !fresh);
#pragma unroll
    for (int c = 1; c < 4; ++c) mma_pv(o, pn[c], dv + 2 * c);
    wg_commit();
    float al0, al1;
    wg_wait<1>();
    softmax(maskc, jj + 1, al0, al1);
    wg_wait<0>();
    if (lane == 0) mbar_arrive(smem_u32(&bars[ST + s]));
    packp();
    if ((jj % FLN) == FLN - 1) {
      flush();
      fresh = 1;
    } else {
      fresh = 0;
    }
#if SKIPR
    if (__any_sync(0xffffffffu, (al0 != 1.f) | (al1 != 1.f)))
#endif
    {
#pragma unroll
    for (int j = 0; j < 9; ++j) { scl(o[4 * j], al0); scl(o[4 * j + 1], al0); scl(o[4 * j + 2], al1); scl(o[4 * j + 3], al1); }
    }
    f0 *= al0; f1 *= al1;
  };
  if (cnt > 0) {
    mbar_wait(smem_u32(&bars[0]), 0);
    const uint64_t dk = desc64(smem_u32(sStage + VT_BYTES));
    wg_fence();
    mma_qk16(d, dq, dk, 0);
    mma_qk16(d, dq + 2, dk + 2, 1);
    wg_commit();
    wg_wait<0>();
    float al0, al1;
    softmax(std::integral_constant<int, 1>{}, 0, al0, al1);
    packp();
    // tiles that need a mask: j < nlo (sliding window start) or j >= nhi (causal end)
    const int nhi = min(cnt, max(0, (pmin - KT + 1 >= 0 ? (pmin - KT + 1) / KT + 1 : 0) - ta));
    const int nlo = W ? min(nhi, max(0, (pmax - W + 1 + KT - 1) / KT - ta)) : 0;
    const std::integral_constant<int, 1> MK{};
    const std::integral_constant<int, 0> UM{};
    const std::integral_constant<int, 2> RT{};
    int jj = 0;
    if constexpr (SLIDE) {
      for (; jj + 1 < cnt; ++jj) step(RT, jj);
    } else {
      for (; jj + 1 < cnt && jj + 1 < nhi; ++jj) step(UM, jj);
      for (; jj + 1 < cnt; ++jj) step(MK, jj);
    }
    const int jl = cnt - 1;
    const uint64_t dv = desc128(smem_u32(sStage + (jl % ST) * STAGE));
    wg_fence();
    mma_pvp(o, pn[0], dv, !fresh);
#pragma unroll
    for (int c = 1; c < 4; ++c) mma_pv(o, pn[c], dv + 2 * c);
    wg_commit();
    wg_wait<0>();
  }
  flush();
  float of[36];
#pragma unroll
  for (int k = 0; k < 9; ++k) { float4 v = ((float4*)sof)[k]; of[4 * k] = v.x; of[4 * k + 1] = v.y; of[4 * k + 2] = v.z; of[4 * k + 3] = v.w; }
  // epilogue
  const float vs = __ldg(p.vscale);
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int i = i0 + r;
    if (i >= L) continue;
    const size_t row = (size_t)(q0 + i) * p.hq + h * 8 + g;
    const float l = of[32 + 2 * r];
    if (p.nsplit == 1) {
      const float inv = vs / l;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        __nv_bfloat162 v = __floats2bfloat162_rn(of[4 * j + 2 * r] * inv, of[4 * j + 2 * r + 1] * inv);
        *(__nv_bfloat162*)(p.out + row * 64 + 8 * j + 2 * t) = v;
      }
    } else {
      float* op = p.opart + ((size_t)split * p.T * p.hq + row) * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        *(float2*)(op + 8 * j + 2 * t) = make_float2(of[4 * j + 2 * r], of[4 * j + 2 * r + 1]);
      if (t == 0) p.ml[(size_t)split * p.T * p.hq + row] = make_float2((r ? M1 : M0) * 0.125f, cnt > 0 ? l : 0.f);
    }
  }
}

// Pack the keys a layer reads into per-(batch, kv head) 128-key tiles: [V^T (64 d rows x 128 permuted keys, SW128) | K (128 x 64, SW64)].
__global__ void __launch_bounds__(128) pack_kernel(const Params p, uint8_t* pack) {
  __shared__ __align__(16) uint8_t vr[128 * VR_STRIDE];
  const int b = blockIdx.z, h = blockIdx.y, tid = threadIdx.x;
  const int n = p.seqlens[b];
  const int L = p.L;
  const int tg0 = p.window ? max(0, n - L - p.window + 1) / KT : 0;
  const int t = tg0 + blockIdx.x;
  if (t * KT >= n) return;
  const int key = min(t * KT + tid, n - 1);
  const int P = p.P;
  const int slot = p.pt[(size_t)b * p.pt_stride + key / P] * P + key % P;
  uint8_t* dst = pack + ((size_t)(b * p.hkv + h) * p.ntp + blockIdx.x) * 16384;
  const uint4* ks = (const uint4*)(p.kc + ((size_t)slot * p.hkv + h) * 64);
  const uint4* vs = (const uint4*)(p.vc + ((size_t)slot * p.hkv + h) * 64);
  uint4 kv[4], vv[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) { kv[c] = ks[c]; vv[c] = vs[c]; }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    *(uint4*)(dst + 8192 + tid * 64 + ((c ^ ((tid >> 1) & 3)) << 4)) = kv[c];
    *(uint4*)(vr + tid * VR_STRIDE + c * 16) = vv[c];
  }
  __syncthreads();
  const int lane = tid & 31, w = tid >> 5;
  const int c32 = lane >> 3, hf = (lane >> 2) & 1, tt = lane & 3;
  const int pos0 = 32 * c32 + 16 * hf + 4 * tt;
  const int kb0 = 32 * c32 + 16 * hf + 2 * tt;
  uint4 r0 = *(const uint4*)(vr + (kb0 + 0) * VR_STRIDE + w * 16);
  uint4 r1 = *(const uint4*)(vr + (kb0 + 1) * VR_STRIDE + w * 16);
  uint4 r2 = *(const uint4*)(vr + (kb0 + 8) * VR_STRIDE + w * 16);
  uint4 r3 = *(const uint4*)(vr + (kb0 + 9) * VR_STRIDE + w * 16);
  const uint32_t* a0 = (const uint32_t*)&r0; const uint32_t* a1 = (const uint32_t*)&r1;
  const uint32_t* a2 = (const uint32_t*)&r2; const uint32_t* a3 = (const uint32_t*)&r3;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t x0 = prmt(a0[j], a1[j], 0x5140), x1 = prmt(a0[j], a1[j], 0x7362);
    uint32_t y0 = prmt(a2[j], a3[j], 0x5140), y1 = prmt(a2[j], a3[j], 0x7362);
    uint32_t o[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      int dd = w * 16 + 4 * j + e;
      *(uint32_t*)(dst + dd * 128 + ((((pos0 >> 4) ^ (dd & 7))) << 4) + (pos0 & 15)) = o[e];
    }
  }
}

// split merge fused with the output norm and gate: o = rmsnorm(bf16(attn)) * sigmoid(gate), one warp per (token, head)
__global__ void combine_gate_kernel(const float* __restrict__ opart, const float2* __restrict__ ml, const __nv_bfloat16* __restrict__ gate,
                                    int gld, __nv_bfloat16* __restrict__ o, const float* vscale, int rows, int nsplit, int hq) {
  int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float mm = -INFINITY;
  for (int s = 0; s < nsplit; ++s) { float2 v = ml[(size_t)s * rows + row]; if (v.y > 0.f) mm = fmaxf(mm, v.x); }
  float a0 = 0.f, a1 = 0.f, l = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    float2 v = ml[(size_t)s * rows + row];
    if (!(v.y > 0.f)) continue;
    float w = exp2f(v.x - mm);
    float2 x = *(const float2*)(opart + ((size_t)s * rows + row) * 64 + 2 * lane);
    a0 += w * x.x; a1 += w * x.y; l += w * v.y;
  }
  const float inv = __ldg(vscale) / l;
  a0 = __bfloat162float(__float2bfloat16(a0 * inv));
  a1 = __bfloat162float(__float2bfloat16(a1 * inv));
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int k = 16; k; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const int t = row / hq, h = row % hq;
  const float2 g = __bfloat1622float2(*(const __nv_bfloat162*)(gate + (size_t)t * gld + h * 64 + 2 * lane));
  const float y0 = a0 * r / (1.f + __expf(-g.x)), y1 = a1 * r / (1.f + __expf(-g.y));
  *(__nv_bfloat162*)(o + (size_t)row * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}

// combine_gate with a compile-time split count: every load is issued up front (latency-bound otherwise)
template <int NS>
__global__ void combine_gate_ns(const float* __restrict__ opart, const float2* __restrict__ ml, const __nv_bfloat16* __restrict__ gate,
                                int gld, __nv_bfloat16* __restrict__ o, const float* vscale, int rows, int hq) {
  // 16 lanes per row, 4 dims per lane, 8 rows per 128-thread block
  const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
  const int ln = threadIdx.x & 15;
  if (row >= rows) return;
  const int t = row / hq, h = row % hq;
  const uint2 graw = *(const uint2*)(gate + (size_t)t * gld + h * 64 + 4 * ln);
  float2 v[NS];
  float4 x[NS];
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    v[s] = ml[(size_t)s * rows + row];
    x[s] = *(const float4*)(opart + ((size_t)s * rows + row) * 64 + 4 * ln);
  }
  const float vsc = __ldg(vscale);
  float mm = -INFINITY;
#pragma unroll
  for (int s = 0; s < NS; ++s) if (v[s].y > 0.f) mm = fmaxf(mm, v[s].x);
  float a[4] = {0.f, 0.f, 0.f, 0.f}, l = 0.f;
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    if (!(v[s].y > 0.f)) continue;
    const float w = exp2f(v[s].x - mm);
    a[0] += w * x[s].x; a[1] += w * x[s].y; a[2] += w * x[s].z; a[3] += w * x[s].w; l += w * v[s].y;
  }
  const float inv = vsc / l;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) { a[i] = __bfloat162float(__float2bfloat16(a[i] * inv)); ss += a[i] * a[i]; }
#pragma unroll
  for (int k = 8; k; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float2 g0 = __bfloat1622float2(*(const __nv_bfloat162*)&graw.x), g1 = __bfloat1622float2(*(const __nv_bfloat162*)&graw.y);
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(a[0] * r / (1.f + __expf(-g0.x)), a[1] * r / (1.f + __expf(-g0.y)));
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(a[2] * r / (1.f + __expf(-g1.x)), a[3] * r / (1.f + __expf(-g1.y)));
  uint2 pk; pk.x = *(const uint32_t*)&p0; pk.y = *(const uint32_t*)&p1;
  *(uint2*)(o + (size_t)row * 64 + 4 * ln) = pk;
}

// one warp per row: merge the splits.
__global__ void combine_kernel(const float* __restrict__ opart, const float2* __restrict__ ml, __nv_bfloat16* out,
                               const float* vscale, int rows, int nsplit) {
  int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float mm = -INFINITY;
  for (int s = 0; s < nsplit; ++s) { float2 v = ml[(size_t)s * rows + row]; if (v.y > 0.f) mm = fmaxf(mm, v.x); }
  float a0 = 0.f, a1 = 0.f, l = 0.f;
  for (int s = 0; s < nsplit; ++s) {
    float2 v = ml[(size_t)s * rows + row];
    if (!(v.y > 0.f)) continue;
    float w = exp2f(v.x - mm);
    float2 x = *(const float2*)(opart + ((size_t)s * rows + row) * 64 + 2 * lane);
    a0 += w * x.x; a1 += w * x.y; l += w * v.y;
  }
  float inv = __ldg(vscale) / l;
  *(__nv_bfloat162*)(out + (size_t)row * 64 + 2 * lane) = __floats2bfloat162_rn(a0 * inv, a1 * inv);
}
}  // namespace fa8

torch::Tensor fa8_forward(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,
                          torch::Tensor cuq, torch::Tensor kscale, torch::Tensor vscale, double sl, int64_t L, int64_t window,
                          int64_t batch, int64_t nsplit, int64_t nmax, torch::Tensor gate) {
  using namespace fa8;
  const int T = q.size(0), hq = q.size(1);
  const int hkv = kc.size(2), P = kc.size(1);
  auto out = torch::empty({T, hq, 64}, q.options().dtype(torch::kBFloat16));
  torch::Tensor opart, ml;
  Params p;
  p.q = (const uint8_t*)q.data_ptr(); p.kc = (const uint8_t*)kc.data_ptr(); p.vc = (const uint8_t*)vc.data_ptr();
  p.pt = pt.data_ptr<int>(); p.seqlens = seqlens.data_ptr<int>(); p.cuq = cuq.data_ptr<int>();
  p.kscale = kscale.data_ptr<float>(); p.vscale = vscale.data_ptr<float>();
  p.out = (__nv_bfloat16*)out.data_ptr();
  if (nsplit > 1) {
    opart = torch::empty({nsplit, T * hq, 64}, q.options().dtype(torch::kFloat32));
    ml = torch::empty({nsplit, T * hq, 2}, q.options().dtype(torch::kFloat32));
    p.opart = opart.data_ptr<float>(); p.ml = (float2*)ml.data_ptr<float>();
  } else { p.opart = nullptr; p.ml = nullptr; }
  p.sl = (float)sl; p.L = L; p.P = P; p.pt_stride = pt.stride(0); p.window = window; p.nsplit = nsplit;
  p.nqblk = (L + QPB - 1) / QPB; p.hkv = hkv; p.hq = hq; p.T = T;
  const int64_t klo = window ? std::max<int64_t>(0, nmax - L - window + 1) : 0;
  p.ntp = (int)((nmax - klo + KT - 1) / KT + 1);
  auto packbuf = torch::empty({batch * hkv * p.ntp * 16384}, q.options().dtype(torch::kUInt8));
  p.pack = packbuf.data_ptr<uint8_t>();
  auto stream = at::cuda::getCurrentCUDAStream();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(attn_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(attn_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    init = true;
  }
  pack_kernel<<<dim3(p.ntp, hkv, batch), 128, 0, stream>>>(p, packbuf.data_ptr<uint8_t>());
  dim3 grid(nsplit, p.nqblk, batch * hkv);
  if (window) attn_kernel<true><<<grid, NTH, SMEM, stream>>>(p);
  else attn_kernel<false><<<grid, NTH, SMEM, stream>>>(p);
  if (nsplit > 1) {
    int rows = T * hq;
    if (gate.numel() > 0) {
      auto o = torch::empty({T, hq * 64}, q.options().dtype(torch::kBFloat16));
      const __nv_bfloat16* gp = (const __nv_bfloat16*)gate.data_ptr();
      __nv_bfloat16* op = (__nv_bfloat16*)o.data_ptr();
      const int gl = (int)gate.stride(0), nb = (rows + 3) / 4, nb8 = (rows + 7) / 8;
      if (nsplit == 2) combine_gate_ns<2><<<nb8, 128, 0, stream>>>(p.opart, p.ml, gp, gl, op, p.vscale, rows, hq);
      else if (nsplit == 3) combine_gate_ns<3><<<nb8, 128, 0, stream>>>(p.opart, p.ml, gp, gl, op, p.vscale, rows, hq);
      else if (nsplit == 4) combine_gate_ns<4><<<nb8, 128, 0, stream>>>(p.opart, p.ml, gp, gl, op, p.vscale, rows, hq);
      else combine_gate_kernel<<<nb, 128, 0, stream>>>(p.opart, p.ml, gp, gl, op, p.vscale, rows, nsplit, hq);
      return o;
    }
    combine_kernel<<<(rows + 3) / 4, 128, 0, stream>>>(p.opart, p.ml, p.out, p.vscale, rows, nsplit);
  }
  return out;
}
"""

ATTN_CPP = ("torch::Tensor fa8_forward(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens, "
            "torch::Tensor cuq, torch::Tensor kscale, torch::Tensor vscale, double sl, int64_t L, int64_t window, int64_t batch, int64_t nsplit, int64_t nmax, torch::Tensor gate);")


BND_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace bnd {
#define DEVI __device__ __forceinline__
typedef __nv_bfloat16 bf16;
constexpr int H = 8192, NT = 512;

DEVI float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }
DEVI void unpack8(const uint4& u, float (&o)[8]) {
  const __nv_bfloat162* p = (const __nv_bfloat162*)&u;
#pragma unroll
  for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(p[i]); o[2 * i] = f.x; o[2 * i + 1] = f.y; }
}
DEVI uint4 pack8(const float (&x)[8]) {
  uint4 u; __nv_bfloat162* p = (__nv_bfloat162*)&u;
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
  return u;
}
DEVI float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) t += red[i];
  return t;
}

// element offset of pack p (0, 1) of this thread: 8 consecutive channels
DEVI int eoff(int p) { return (p * NT + (int)threadIdx.x) * 8; }

struct Row1 { float4 s[4]; uint4 a[2]; };
struct Row2 { float4 s[4]; uint4 a[2]; uint4 f[2]; float r1; };

// attention boundary without the stream write: h = prenorm(al1 * s0 + be1 * rb(postnorm(a))), r1 = post rstd of a
__global__ void __launch_bounds__(NT, 1) bnd1_kernel(const bf16* __restrict__ a, const float* __restrict__ s0,
    const float* __restrict__ al1, const float* __restrict__ be1, const bf16* __restrict__ wpre,
    bf16* __restrict__ h, float* __restrict__ r1o, int T, float post_eps, float pre_eps) {
  extern __shared__ __align__(16) uint8_t sm[];
  float* sA = (float*)sm; float* sB = sA + H; bf16* sW = (bf16*)(sB + H);
  __shared__ float red[2][2][NT / 32];
  for (int i = threadIdx.x; i < H / 4; i += NT) {
    ((float4*)sA)[i] = ((const float4*)al1)[i];
    ((float4*)sB)[i] = ((const float4*)be1)[i];
  }
  for (int i = threadIdx.x; i < H / 8; i += NT) ((uint4*)sW)[i] = ((const uint4*)wpre)[i];
  __syncthreads();
  const int G = gridDim.x;
  auto load = [&](int row, Row1& R) {
    if (row >= T) return;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const float4* sp = (const float4*)(s0 + (size_t)row * H + eoff(p));
      R.s[2 * p] = sp[0]; R.s[2 * p + 1] = sp[1];
      R.a[p] = *(const uint4*)(a + (size_t)row * H + eoff(p));
    }
  };
  Row1 cur, nx;
  int row = blockIdx.x, par = 0;
  load(row, cur);
  for (; row < T; row += G, par ^= 1) {
    load(row + G, nx);
    float av[2][8], ss = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      unpack8(cur.a[p], av[p]);
#pragma unroll
      for (int j = 0; j < 8; ++j) ss = fmaf(av[p][j], av[p][j], ss);
    }
    ss = block_sum(ss, red[par][0]);
    const float r1 = rsqrtf(ss / H + post_eps);
    if (threadIdx.x == 0) r1o[row] = r1;
    float sv[2][8], ss2 = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const float* s = (const float*)&cur.s[2 * p];
      const float4 A0 = ((const float4*)(sA + eoff(p)))[0], A1 = ((const float4*)(sA + eoff(p)))[1];
      const float4 B0 = ((const float4*)(sB + eoff(p)))[0], B1 = ((const float4*)(sB + eoff(p)))[1];
      const float al[8] = {A0.x, A0.y, A0.z, A0.w, A1.x, A1.y, A1.z, A1.w};
      const float be[8] = {B0.x, B0.y, B0.z, B0.w, B1.x, B1.y, B1.z, B1.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float nb = rb(av[p][j] * r1);
        const float v = al[j] * s[j] + be[j] * nb;
        sv[p][j] = v;
        ss2 = fmaf(v, v, ss2);
      }
    }
    ss2 = block_sum(ss2, red[par][1]);
    const float r2 = rsqrtf(ss2 / H + pre_eps);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      float w[8], o[8];
      unpack8(*(const uint4*)(sW + eoff(p)), w);
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = (sv[p][j] * r2) * w[j];
      *(uint4*)(h + (size_t)row * H + eoff(p)) = pack8(o);
    }
    cur = nx;
  }
}

// FFN boundary, recomputing the attention boundary's stream s1 from s0, a and r1
__global__ void __launch_bounds__(NT, 1) bnd2_kernel(const bf16* __restrict__ f, const bf16* __restrict__ a,
    const float* __restrict__ s0, const float* __restrict__ r1i,
    const float* __restrict__ al1, const float* __restrict__ be1, const bf16* __restrict__ wpost,
    const float* __restrict__ al2, const float* __restrict__ be2, const bf16* __restrict__ wnext,
    bf16* __restrict__ nxt, float* __restrict__ s2o, int T, float post1_eps, float post2_eps, float pre_eps) {
  extern __shared__ __align__(16) uint8_t sm[];
  float* sA1 = (float*)sm; float* sB1 = sA1 + H; float* sA2 = sB1 + H; float* sB2 = sA2 + H;
  bf16* sWp = (bf16*)(sB2 + H); bf16* sWn = sWp + H;
  __shared__ float red[2][2][NT / 32];
  for (int i = threadIdx.x; i < H / 4; i += NT) {
    ((float4*)sA1)[i] = ((const float4*)al1)[i];
    ((float4*)sB1)[i] = ((const float4*)be1)[i];
    ((float4*)sA2)[i] = ((const float4*)al2)[i];
    ((float4*)sB2)[i] = ((const float4*)be2)[i];
  }
  for (int i = threadIdx.x; i < H / 8; i += NT) {
    ((uint4*)sWp)[i] = ((const uint4*)wpost)[i];
    ((uint4*)sWn)[i] = ((const uint4*)wnext)[i];
  }
  __syncthreads();
  const int G = gridDim.x;
  auto load = [&](int row, Row2& R) {
    if (row >= T) return;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const float4* sp = (const float4*)(s0 + (size_t)row * H + eoff(p));
      R.s[2 * p] = sp[0]; R.s[2 * p + 1] = sp[1];
      R.a[p] = *(const uint4*)(a + (size_t)row * H + eoff(p));
      R.f[p] = *(const uint4*)(f + (size_t)row * H + eoff(p));
    }
    R.r1 = r1i[row];
  };
  Row2 cur, nx;
  int row = blockIdx.x, par = 0;
  load(row, cur);
  for (; row < T; row += G, par ^= 1) {
    load(row + G, nx);
    float v[2][8], ss = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      float fv[8], w[8];
      unpack8(cur.f[p], fv);
      unpack8(*(const uint4*)(sWp + eoff(p)), w);
#pragma unroll
      for (int j = 0; j < 8; ++j) { v[p][j] = rb(fv[j] * w[j]); ss = fmaf(v[p][j], v[p][j], ss); }
    }
    ss = block_sum(ss, red[par][0]);
    const float r2 = rsqrtf(ss / H + post2_eps);
    float ss2 = 0.f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const float* s = (const float*)&cur.s[2 * p];
      float av[8];
      unpack8(cur.a[p], av);
      float s2[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c = eoff(p) + j;
        const float s1 = sA1[c] * s[j] + sB1[c] * rb(av[j] * cur.r1);
        const float x = sA2[c] * s1 + sB2[c] * rb(v[p][j] * r2);
        s2[j] = x; v[p][j] = x;
        ss2 = fmaf(x, x, ss2);
      }
      float4* op = (float4*)(s2o + (size_t)row * H + eoff(p));
      op[0] = make_float4(s2[0], s2[1], s2[2], s2[3]);
      op[1] = make_float4(s2[4], s2[5], s2[6], s2[7]);
    }
    ss2 = block_sum(ss2, red[par][1]);
    const float r3 = rsqrtf(ss2 / H + pre_eps);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      float w[8], o[8];
      unpack8(*(const uint4*)(sWn + eoff(p)), w);
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = (v[p][j] * r3) * w[j];
      *(uint4*)(nxt + (size_t)row * H + eoff(p)) = pack8(o);
    }
    cur = nx;
  }
  (void)post1_eps;
}
}  // namespace bnd

constexpr int BND1_SMEM = 8192 * 10, BND2_SMEM = 8192 * 20;

std::vector<torch::Tensor> bnd1(torch::Tensor a, torch::Tensor s0, torch::Tensor al1, torch::Tensor be1, torch::Tensor wpre,
                                double post_eps, double pre_eps, int64_t nsm) {
  const int T = a.size(0);
  auto h = torch::empty_like(a);
  auto r1 = torch::empty({T}, s0.options());
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(bnd::bnd1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BND1_SMEM);
    cudaFuncSetAttribute(bnd::bnd2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BND2_SMEM);
    attr = true;
  }
  bnd::bnd1_kernel<<<std::min<int64_t>(nsm, T), bnd::NT, BND1_SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)a.data_ptr(), s0.data_ptr<float>(), al1.data_ptr<float>(), be1.data_ptr<float>(),
      (const __nv_bfloat16*)wpre.data_ptr(), (__nv_bfloat16*)h.data_ptr(), r1.data_ptr<float>(), T, (float)post_eps, (float)pre_eps);
  return {h, r1};
}

std::vector<torch::Tensor> bnd2(torch::Tensor f, torch::Tensor a, torch::Tensor s0, torch::Tensor r1, torch::Tensor al1,
                                torch::Tensor be1, torch::Tensor wpost, torch::Tensor al2, torch::Tensor be2, torch::Tensor wnext,
                                double post_eps, double pre_eps, int64_t nsm) {
  const int T = f.size(0);
  auto nxt = torch::empty_like(f);
  auto s2 = torch::empty_like(s0);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(bnd::bnd1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BND1_SMEM);
    cudaFuncSetAttribute(bnd::bnd2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BND2_SMEM);
    attr = true;
  }
  bnd::bnd2_kernel<<<std::min<int64_t>(nsm, T), bnd::NT, BND2_SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)f.data_ptr(), (const __nv_bfloat16*)a.data_ptr(), s0.data_ptr<float>(), r1.data_ptr<float>(),
      al1.data_ptr<float>(), be1.data_ptr<float>(), (const __nv_bfloat16*)wpost.data_ptr(), al2.data_ptr<float>(),
      be2.data_ptr<float>(), (const __nv_bfloat16*)wnext.data_ptr(), (__nv_bfloat16*)nxt.data_ptr(), s2.data_ptr<float>(), T,
      0.f, (float)post_eps, (float)pre_eps);
  return {nxt, s2};
}
"""

BND_CPP = ("std::vector<torch::Tensor> bnd1(torch::Tensor a, torch::Tensor s0, torch::Tensor al1, torch::Tensor be1, "
           "torch::Tensor wpre, double post_eps, double pre_eps, int64_t nsm);\n"
           "std::vector<torch::Tensor> bnd2(torch::Tensor f, torch::Tensor a, torch::Tensor s0, torch::Tensor r1, "
           "torch::Tensor al1, torch::Tensor be1, torch::Tensor wpost, torch::Tensor al2, torch::Tensor be2, "
           "torch::Tensor wnext, double post_eps, double pre_eps, int64_t nsm);")


LT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
static cublasLtHandle_t lt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) TORCH_CHECK(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  return h;
}
// y[M, N] = x[M, K] @ w[N, K]^T (bf16 in, bf16 or fp32 out, fp32 accumulate). The heuristic result whose tile id is
// `tile` is used if offered, else the first one.
// acc: y += x @ w^T into the given fp32/bf16 y (beta = 1); else a new y.
torch::Tensor lt_mm(torch::Tensor x, torch::Tensor w, int64_t tile, bool f32, torch::Tensor ws, torch::Tensor yin) {
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && x.scalar_type() == torch::kBFloat16);
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  const bool acc = yin.numel() > 0;
  auto y = acc ? yin : torch::empty({M, N}, x.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
  if (acc) TORCH_CHECK(y.is_contiguous() && y.size(0) == M && y.size(1) == N && (y.scalar_type() == torch::kFloat32) == f32);
  cublasLtHandle_t h = lt_handle();
  cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulPreference_t pref;
  cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&c, f32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
  size_t wsz = ws.numel();
  cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz));
  cublasLtMatmulHeuristicResult_t res[8]; int got = 0;
  cublasLtMatmulAlgoGetHeuristic(h, op, a, b, c, c, pref, 8, res, &got);
  TORCH_CHECK(got > 0, "no cublasLt algorithm");
  int pick = 0;
  for (int i = 0; i < got && tile >= 0; ++i) {
    int t = -1; size_t s;
    cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t), &s);
    if (t == tile) { pick = i; break; }
  }
  const float al = 1.f, be = acc ? 1.f : 0.f;
  auto st = cublasLtMatmul(h, op, &al, w.data_ptr(), a, x.data_ptr(), b, &be, y.data_ptr(), c, y.data_ptr(), c,
                           &res[pick].algo, ws.data_ptr(), wsz, at::cuda::getCurrentCUDAStream());
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c);
  cublasLtMatmulDescDestroy(op);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed");
  return y;
}
"""


def build_lt(name="muse_prefill_lt_v3"):
    from torch.utils.cpp_extension import load_inline
    return load_inline(name=name, cpp_sources=LT_CPP, functions=["lt_mm"], with_cuda=True,
                       extra_ldflags=["-lcublasLt"], verbose=False)


# Preferred cuBLASLt tile ids per dense GEMM: [(min tokens, tile id, workspace), ...] (-1: the heuristic's first; measured on the H200).
LT_TILES = {"qkv": [(8192, 24, 0)], "o": [(2048, -1, 0), (8192, 201, 0)], "pool": [(2048, -1, 0), (8192, 29, 0)], "unpool": [(2048, -1, 0), (8192, 201, 0)], "pool_router": [(2048, -1, 0)]}


def _lt_tile(key, tokens):
    tile = None
    for e in LT_TILES.get(key, ()):
        if tokens >= e[0]:
            tile = e[1:]
    return tile


def _lgemm(x, w, key, state, f32=False, acc=None):
    tile = _lt_tile(key, x.shape[0]) if "lt" in state else None
    if tile is None:
        if acc is not None:
            acc += torch.mm(x, w.t(), out_dtype=torch.float32)
            return acc
        return torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else _gemm(x, w)
    ws = state["lt"]["ws"]
    # tile = (tile id, workspace?): without a workspace cuBLASLt picks the same kernels with no memset node
    return state["lt"]["ext"].lt_mm(x.contiguous(), w, tile[0], f32, ws if tile[1] else ws[:0], ws[:0] if acc is None else acc)


def build_bnd(name="muse_prefill_bnd_v1"):
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    from torch.utils.cpp_extension import load_inline
    return load_inline(name=name, cpp_sources=BND_CPP, cuda_sources=BND_CUDA, functions=["bnd1", "bnd2"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def build_fa8(name="muse_prefill_fa8_v8w", defs=(), verbose=False):
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    from torch.utils.cpp_extension import load_inline
    if defs:
        name = name + "_" + "_".join(d.replace("=", "") for d in defs)
    return load_inline(name=name, cpp_sources=ATTN_CPP, cuda_sources=ATTN_CUDA, functions=["fa8_forward"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"]
                       + ["-D" + d for d in defs], verbose=verbose)


def pick_split(units, tiles, nsm=132):
    """Key splits with the best last-wave fill (smallest on ties), at least 8 key tiles per split."""
    if units >= 2 * nsm:
        return 1
    best, bs = -1.0, 1
    for sp in range(1, max(1, min(16, tiles // 8)) + 1):
        tot = units * sp
        fill = tot / (nsm * -(-tot // nsm))
        if fill > best + 1e-3:
            best, bs = fill, sp
    return bs


def prepare(weights):
    # The four extensions compile concurrently (each is one nvcc translation unit).
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=5)
    jobs = {"fa8": pool.submit(build_fa8), "fa8w": pool.submit(build_fa8, defs=("NCW=4",)),
            "moe": pool.submit(build), "bnd": pool.submit(build_bnd), "lt": pool.submit(build_lt)}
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
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(), "router_hi": hi.contiguous(), "router_lo": lo.contiguous(),
        "router_lo_t": lo.t().contiguous(),
        # The pooler and the router's BF16 hi / lo rows as one GEMM with FP32 output (columns 0-4095 the pooler,
        # 4096-4351 hi, 4352-4607 lo).
        "pool_router": torch.cat((weights["pooler"], hi, lo), dim=0).contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "side_stream": torch.cuda.Stream(device),
        "fa8": jobs["fa8"].result(),
        "fa8w": jobs["fa8w"].result(),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    del freqs
    # The wgmma path builds its scale registers from positive normal E4M3 block scales; anything else
    # (zero, subnormal or negative scales) takes SGLang's Marlin path.
    sf_bits = torch.cat((weights["w13_sf"].view(torch.uint8).flatten(), weights["w2_sf"].view(torch.uint8).flatten()))
    exp_field = (sf_bits >> 3) & 0xF
    if bool(((sf_bits & 0x80) == 0).all()) and bool((exp_field >= 1).all()) and bool((exp_field <= 15).all()):
        state["moe"] = {
            "ext": jobs["moe"].result(),
            "w1": pack_all(weights["w13"], weights["w13_sf"]),
            "w2": pack_all(weights["w2"], weights["w2_sf"]),
            "gs1": weights["w13_gs"].float().contiguous(),
            "gs2": weights["w2_gs"].float().contiguous(),
            "pre_w": weights["pre_expert_norm"].contiguous(),
            "post_w": weights["post_expert_norm"].contiguous(),
            "nsm": torch.cuda.get_device_properties(device).multi_processor_count,
        }
    else:
        state["bank"] = _marlin_bank(weights)
    del sf_bits, exp_field
    # Own boundary pair for long blocks: the post-attention boundary skips the stream write and the
    # post-FFN boundary recomputes that stream from the input stream, the attention output and its rstd.
    ab, fb = state["attn_boundary"], state["ffn_boundary"]
    for m in (ab, fb):
        m._ensure_cached_weights(torch.bfloat16)
    state["bnd"] = {
        "ext": jobs["bnd"].result(),
        "al1": ab._cc_alpha, "be1": ab._cc_beta, "wpre": ab._cc_pre_weight,
        "wpost": fb._cc_post_weight, "al2": fb._cc_alpha, "be2": fb._cc_beta, "wnext": fb._cc_pre_weight,
        "eps1": (ab._post_norm.eps, ab._pre_norm.eps), "eps2": (fb._post_norm.eps, fb._pre_norm.eps),
        "nsm": torch.cuda.get_device_properties(device).multi_processor_count,
    }
    state["lt"] = {"ext": jobs["lt"].result(), "ws": torch.empty(32 << 20, dtype=torch.uint8, device=device)}
    torch.cuda.synchronize()
    return state


def _experts(x, topk_weights, topk_ids, state):
    """MuseSpark1xFp4Experts._marlin_expert_outputs and its post-expert-norm finalize."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


LOG2E = math.log2(math.e)


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    # Attention: MuseSpark1xAttention.forward.
    qkv = _lgemm(data["attn_input"], dense["qkv_gate"], "qkv", state)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    if "moe" in state:
        # One kernel: per-head QK norm, RoPE on sliding layers, FP8 q, and the FP8 k / v rows into the cache.
        q8 = state["moe"]["ext"].qk_prep(qkv, data["positions"], state["cos_sin"], data["cache_loc"],
                                         k_cache.view(torch.uint8), v_cache.view(torch.uint8), data["k_scale"],
                                         data["v_scale"], 1 if cfg["rope_theta"] else 0).view(FP8)
    else:
        if cfg["rope_theta"]:
            q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
        else:
            q, k = state["qk_norm"](qkv)
        k = k.reshape(tokens, hkv * d)
        if scaled:
            k, v = k / data["k_scale"], v / data["v_scale"]
        # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
        store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                    k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                    data["cache_loc"], reserved_skip_index=-1)
        q8 = q.view(tokens, hq, d).to(FP8)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    if "fa8" in state:
        page = k_cache.shape[1]
        nmax = data["page_table"].shape[1] * page
        tiles = ((min(nmax, length + window + 15) if window else nmax) + 127) // 128
        # Four consumer warpgroups win on long blocks, three on short ones.
        wide = tokens >= 8192
        qpb = 32 if wide else 24
        nsplit = pick_split((length + qpb - 1) // qpb * batch * hkv, tiles)
        out = state["fa8w" if wide else "fa8"].fa8_forward(q8.view(tokens, hq, d), k_cache.view(torch.uint8), v_cache.view(torch.uint8),
                                       data["page_table"], data["cache_seqlens"], data["cu_seqlens_q"], data["k_scale"],
                                       data["v_scale"], cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, length, window,
                                       batch, nsplit, nmax, gate if nsplit > 1 else gate[:0])
    else:
        out = flash_attn_with_kvcache(
            q=q8.view(tokens, hq, d),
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
    if out.dim() == 2:   # split attention: merged together with the output norm and gate
        o = out
    else:
        o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _lgemm(o, dense["o"], "o", state)  # all-reduce: identity

    # Post-attention boundary, router and MoE block: MuseSpark1xMoE._forward_experts.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    own_bnd = "bnd" in state and tokens >= BND_MIN_TOKENS
    if own_bnd:
        bd = state["bnd"]
        ffn_input, rstd1 = bd["ext"].bnd1(attn_output, data["stream"], bd["al1"], bd["be1"], bd["wpre"], *bd["eps1"], bd["nsm"])
        router_input = None
    else:
        ffn_input, stream, router_input = state["attn_boundary"](
            data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    if split_router and "moe" in state and tokens <= MERGED_ROUTER_MAX_TOKENS:
        # One GEMM for the pooler and both router halves; logits = hi + lo columns in FP32.
        pr = _lgemm(ffn_input, state["pool_router"], "pool_router", state, f32=True)
        expert_input = pr[:, :D_EXPERT]
        logits = torch.add(pr[:, D_EXPERT:D_EXPERT + N_EXPERTS], pr[:, D_EXPERT + N_EXPERTS:])
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
    else:
        # The router and routing run on a side stream, overlapping the pooler on the main one.
        main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
        side_stream.wait_stream(main_stream)
        expert_input = _lgemm(ffn_input, dense["pooler"], "pool", state)
        with torch.cuda.stream(side_stream):
            if split_router:
                logits = _lgemm(ffn_input, state["router_hi"], "router", state, f32=True)
                logits = _lgemm(ffn_input, state["router_lo"], "router", state, f32=True, acc=logits)
            else:
                logits = F.linear(router_input, state["router"])
            topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            for tensor in (topk_weights, topk_ids):
                tensor.record_stream(main_stream)
    # all-reduce: identity
    if "moe" in state:
        m = state["moe"]
        expert_output = m["ext"].moe_forward(expert_input, topk_ids.int().contiguous(), topk_weights.float().contiguous(),
                                             data["local_start"], m["w1"], m["w2"], m["gs1"], m["gs2"], m["pre_w"],
                                             m["post_w"], m["nsm"])
    else:
        # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
        local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
        expert_output = _experts(state["pre_expert_norm"](expert_input), topk_weights, local_ids, state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))  # all-gather: identity
    else:
        ffn_output = _lgemm(expert_output, dense["unpooler"], "unpool", state)

    # Post-FFN boundary, with the next layer's pre-attention norm.
    if own_bnd:
        next_attn_input, stream = bd["ext"].bnd2(ffn_output, attn_output, data["stream"], rstd1, bd["al1"], bd["be1"],
                                                 bd["wpost"], bd["al2"], bd["be2"], bd["wnext"], *bd["eps2"], bd["nsm"])
    else:
        next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids

# scored copy 2 of v90 (141d5de753a5), 2026-11-05 final
