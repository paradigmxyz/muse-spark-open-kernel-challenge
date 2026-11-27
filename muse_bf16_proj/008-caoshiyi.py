# okc: problem=muse_bf16_proj
# CREDITS
# - 12-bit lossless BF16 packing (low byte + 4-bit sign/exponent code over an 8-value window of exponent bits 7..1)
#   and its register decode (decode8): vjeux/okc-2026, https://github.com/vjeux/okc-2026 (muse_bf16_proj.py),
#   Apache-2.0. Used in both engines (skn::decode8, wgn::decode8, pack_c12).
# - Ideas from Nathen Fernandes, https://github.com/NathenFernandes/muse-bf16-proj (MIT): the code-word bit layout of the
#   12-bit format (one AND per 4 weights in decode8); permuting k inside a 64-k unit
#   so a lane's x fragment is 16 contiguous values loaded straight from global memory; exact escape fixes as an XOR of
#   the exponent bits applied to the decoded A fragment (per-warp 32-entry lists); many warps with a shallow pipeline
#   for the weight stream. Re-implemented here (skn::sk_kernel, esc_table).
# - Router engine rkn::rk_kernel (m > 8): vjeux/okc-2026 muse_bf16_proj.py "rk" (Apache-2.0), adapted: any token
#   count whose grid fits the SMs, split count from a formula of (m, SM count). FP32 red.add of split-K partials,
#   in-kernel clear of the output behind a monotonic grid counter.
# - The wgmma / TMA descriptor conventions (128B-swizzle K-major descriptor, DSMEM K-split reduction) follow this
#   group's decode-layer kernel (dg5, eat_decode) and Nathen's wide2 (MIT); the wg engine here is new code. Deep
#   rings of small BF16 stages (5 x 64x256, 8-9 x 64x128 tiles) for large m come from comparing against wide2.
# - Router engine rt (m <= 32): Nathen Fernandes's "routertail" kernel, https://github.com/NathenFernandes/muse-bf16-proj
#   (MIT), ported (skn::rt_kernel, pack_rt): BF16 hi | lo units in mma A-fragment order, every weight byte requested
#   by one LDG burst at t = 0, 16 row groups x a cluster K split, st.async push of the partials to 4 owner ranks.
# - Engine s2 (m 9..32, qkv_gate / o / pooler / unpooler): vjeux's "sk2" kernel, https://github.com/vjeux/okc-2026
#   (muse_bf16_proj.py, Apache-2.0): CUDA strings S2_CUDA_SRC / S2_MBAR_HELPERS / S2_MAP_SRC / S2_SK2_SRC and the packing
#   helpers sk2_tileunits / sk2_compress / sk2_stream / sk2_table (+ its exponent-window / escape helpers, renamed _s2_*)
#   taken verbatim; the geometry menu S2_GEOMS, the dispatch and cost_s2 (fitted on this GPU) are new here.
# - Engine cg (m = 1): vjeux's "cgemv" kernel (same file, Apache-2.0), CUDA S2_CG_SRC and packing cg_compress verbatim:
#   row-major 12-bit planes, 2 rows per CTA, every weight / x load issued before the first FMA, an escape warp adds the
#   exact corrections; the K = 16 NTH instantiation rule, the dispatch and cost_cg are new here.
# - Engine dd (m <= 16, BF16 layers): Nathen Fernandes's "decodediet" register-stream GEMV
#   (https://github.com/NathenFernandes/muse-bf16-proj, MIT): CUDA template dd_decodediet_CPSSM_CUDA_TEMPLATE and its
#   packing helpers (dd_decodediet_*) taken verbatim; instantiated here with compile-time N, K and geometry derived from
#   each weight matrix's shape in prepare (DD_GEOMS: 8 warps, 2 units in registers + 2 cp.async stages, 16 rows x
#   (WR x 16) rows per CTA, no cluster). The dispatch (cost_dd) is new here.
# - cuBLAS (SGLang's own path, torch.mm) is one more candidate of the cost model (cost_cb), not a fallback table.
# - lt engine (cuBLASLt with an explicitly configured algorithm, LT_CPP / cost_lt): the idea that cuBLASLt's algo 66
#   holds much faster kernels than its default heuristic picks for these shapes, on a transposed weight copy, and the
#   cublasLtMatmulAlgoInit / AlgoConfigSetAttribute / AlgoCheck sequence and descriptor conventions come from
#   Nathen Fernandes, https://github.com/NathenFernandes/muse-bf16-proj (MIT), submission v18 `tt_lt__LT_CPP`.
#   Re-implemented here (per-call descriptors, cached per shape); Nathen pins configs per (m, layer); here the tile
#   height is chosen by the cost model (cost_lt, fitted on our own sweeps over m = 64..1024).
# - mc engine (m 33..256): the st.async push of FP32 partial fragments into the owner CTA's shared memory for the
#   cluster K split, and pre-swizzled contiguous weight tiles fetched by 1-D bulk copies, follow Nathen Fernandes's
#   qkvbig (RED=5) and olayer (PACK=1) kernels, https://github.com/NathenFernandes/muse-bf16-proj (MIT); the engine
#   (mbn::mc_kernel, pack_mc, cost_mc) is new code.
# - rq engine (m <= 128, BF16 layers): chenwainuo's "rq" kernel, https://github.com/chenwainuo/okc (commit 3d418e1,
#   muse_bf16_proj/submission.py, Apache-2.0): the CUDA string RQCU (rq / rq_go / rqrun), the wgmma emitters
#   _rqwg / _rqss / _rqsrc, the 12-bit fragment codec _c12 / _unc12, the packers _pack_nat / _rqpack / _rqunpack, the
#   escape-list builders _rqesc / _rqesc2 and five RQV variant tuples, taken verbatim (section "rq engine"). The split
#   count rule (rq_split), the cost function cost_rq (fitted on this GPU) and the dispatch are new here; chenwainuo's
#   prepare-time timing bake is not used.
# - Engine rf (router, m <= 2): the idea of a plain FP32 CUDA-core GEMV on the raw router weights (every load issued at
#   t = 0, no hi | lo split) comes from zhebrak/muse-spark-kernels (Apache-2.0, judged 3.79 us at m = 1); RF_SRC is new code.
# - sx engine (qkv_gate m 193..255; skinny_gemm_engineer, iteration 3, section "sx engine"): new code (swapped-operand
#   wgmma ring, sxn::sx_kernel / launch_sx, pack_sx, cost_sx); its K-split reduction (each CTA zeroes a slice of the
#   output tile, a release counter + smem flag, then a BF16 cp.reduce.async.bulk.tensor add of the partial tile) follows
#   the scheme of chenwainuo's rq kernel above (Apache-2.0); the work_mid "mw" engine (iteration 2) is its ancestor.
# Everything else (engines, packing, cost model) is original to this file.
"""Dense projections of Muse Spark Open (qkv_gate, o, pooler, unpooler, router) on H200.

out = x @ W^T. Two engines, both one kernel launch per call:
  sk: m <= 8 tokens. 12-bit lossless weights (or BF16 / the router's BF16 hi + lo) streamed straight into registers in
      mma.m16n8k16 A-fragment order, x fragments from global memory, K split over warps and cluster CTAs.
  wg: m > 8 tokens. 12-bit weights decoded in registers as the A operand of wgmma (or BF16 weights by TMA), x tiles by
      TMA, K split over warpgroups and cluster CTAs (DSMEM reduction).
  cb: cuBLAS on the BF16 weights (SGLang's own GEMM) where the model says it is cheaper (large m).
  lt: cuBLASLt's nvjet kernel (algo 66) with a 64-token x tm-row tile chosen by the model, one full wave (m >= 64).
  rq: chenwainuo's 12-bit RS-wgmma split-K kernel (128 W rows per CTA, BF16 TMA reduce-add of the splits), m <= 128.
Launch geometry is chosen per (layer shape, token count) by an analytic cost model (cost_sk / cost_wg / cost_rk /
cost_cb / cost_lt) over a fixed set of compiled configurations, using the SM count and the occupancy queried from the driver.
"""
from typing import TypedDict

import zlib

import torch
import torch.nn.functional as F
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
    x: torch.Tensor
    config: Config


CUDA_HEAD = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#include <ATen/cuda/CUDAContext.h>
#include <torch/types.h>
"""

SK_CORE = r"""__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint4 ldg_stream(const void* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {   // c ? b : a, bitwise
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
// 12-bit lossless decode (format of vjeux/okc-2026, Apache-2.0): 8 weights from their low bytes (lw0: w0..3, lw1:
// w4..7) and 4-bit codes nw (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = sign<<3 | offset of
// exponent bits 7..1 above the matrix's window base). Out: bf16x2 (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  // code word of 8 weights (layout of Nathen Fernandes's v18d, MIT): offset o_v at bit (0,8,16,24,4,12,20,28)[v], sign at
  // bit (7,15,23,31,11,19,27,3)[v]: one AND (and a 4-bit rotation for weights 4..7) gives sign << 7 | o per byte.
  uint32_t rot;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(nw));
  const uint32_t ha = (nw & 0x87878787u) + base4;
  const uint32_t hb = (rot & 0x87878787u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(addr), "r"(rank)); return d;
}
__device__ __forceinline__ float4 ld_dsmem_f4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}

struct SkParams {
  const uint8_t* w;        // packed stream, [cta][rank][iter][warp][rw][part][32 lanes][16 B]
  const __nv_bfloat16* x;  // [M][Kx]
  void* out;               // [M][N] (bf16, or fp32 for the router)
  const uint32_t* esc;     // [grid][NW][32] escape fixes per warp
  int M, N, Kx;            // Kx: x row length (the router's W is [hi | lo] along K: k indexes x at k % Kx)
  int Kc;                  // k per CTA
  int nch;                 // x chunks (progressive x arrival)
  uint32_t base4_0, base4_1;   // window base for k < Kx / k >= Kx
  unsigned long long* dbg;     // optional per-CTA timestamps
};
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void st_async_f32(uint32_t addr, float v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(addr), "r"(__float_as_uint(v)), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

template <int MT, int NWR, int WK, int RW, int S, int QB = 0, int UB = 0>
struct SkSmem {
  static constexpr int NW = NWR * WK, R16 = NWR * RW * 16, TOK = MT * 8, TS = TOK + 4;
  static constexpr int RS = R16 / S;
  static constexpr size_t red_bytes = (size_t)WK * R16 * TS * 4;
  static constexpr size_t recv_bytes = S > 1 ? (size_t)S * RS * TOK * 4 : 0;
  static constexpr size_t bulk_bytes = (size_t)NW * (QB < 1000 ? QB : 0) * UB;
  __host__ __device__ static size_t total(int) { return red_bytes + recv_bytes + 16 + 8 * NW + bulk_bytes; }
};
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ldg_u32(const void* p) {
  uint32_t v; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}

// MT: n8 token tiles (m <= 8 MT); NWR x WK warps; RW 16-row groups per warp; P units in flight per warp;
// FMT 0 = BF16 fragments (2048 B per unit), 1 = 12-bit (1536 B per unit). S = cluster size (K split).
// Inside a 64-k unit the k order is permuted (logical k-step j, pair h, quad c, p <-> physical 16 c + 4 j + 2 h + p) so
// that lane (g, c)'s x fragments are 16 contiguous k: two 16-B loads straight from global (L1/L2).
template <int MT, int NWR, int WK, int RW, int P, int FMT, int S, bool F32OUT, int QB>
__global__ void __launch_bounds__(NWR * WK * 32, 1) sk_kernel(const SkParams p) {
  using SM = SkSmem<MT, NWR, WK, RW, S>;
  constexpr int NW = NWR * WK;
  constexpr int NT = NW * 32;
  constexpr int R16 = NWR * RW * 16;           // rows per CTA
  constexpr int NPART = FMT == 1 ? 3 : 4;      // 16-B loads per lane per unit
  constexpr int UB = NPART * 512;              // bytes per unit
  constexpr int TOK = MT * 8;
  constexpr int TS = SM::TS;
  constexpr int RS = SM::RS;
  static_assert(P % RW == 0, "P % RW");
  static_assert(R16 % S == 0, "R16 % S");
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = S > 1 ? (int)cluster_rank() : 0;
  const int cta = blockIdx.x / S;
  const int Kc = p.Kc;
  const int UK = Kc >> 6;                      // 64-k units per CTA
  const int ITER = UK / WK;                    // units per warp per row group
  const int k0 = rank * Kc;
  const int kx0 = k0 % p.Kx;
  const uint32_t base4 = (k0 >= p.Kx) ? p.base4_1 : p.base4_0;
  const int M = p.M;
  float* red = reinterpret_cast<float*>(smem);                                     // [WK][R16][TS]
  float* recv = reinterpret_cast<float*>(smem + SM::red_bytes);                    // [S][RS][TOK]
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + SM::red_bytes + SM::recv_bytes);
  const uint32_t rbar = smem_u32(bars);
  if (S > 1) {
    if (tid == 0) {
      mbar_init(rbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(rbar, (uint32_t)(S - 1) * RS * M * 4);
    }
  }
  const int wr = warp / WK, wk = warp % WK;
  const int g = lane >> 2, c = lane & 3;
  float acc[RW][MT][4];
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[r][t][0] = acc[r][t][1] = acc[r][t][2] = acc[r][t][3] = 0.f;
  if constexpr (QB > 0 && QB < 1000) {
    // ---- bulk mode: this warp's Q <= QB units (contiguous in the stream) land in smem with one bulk copy
    using SMB = SkSmem<MT, NWR, WK, RW, S, QB, UB>;
    const uint32_t wbar = smem_u32(bars + 1 + warp);
    const uint32_t wsm = smem_u32(smem + SMB::red_bytes + SMB::recv_bytes + 16 + 8 * NW) + warp * QB * UB;
    const int Q = ITER;
    if (lane == 0) {
      mbar_init(wbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_tx(wbar, Q * UB);
      bulk_g2s(wsm, p.w + ((size_t)blockIdx.x * NW + warp) * Q * UB, Q * UB, wbar);
    }
    __syncwarp();
    const __nv_bfloat16* xsrc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) xsrc[t] = p.x + (size_t)min(t * 8 + g, M - 1) * p.Kx + kx0 + wk * 64 + c * 16;
    uint4 xv[QB][MT][2];
#pragma unroll
    for (int q = 0; q < QB; ++q)
      if (q < Q) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          xv[q][t][0] = ldg_x(xsrc[t] + (size_t)q * WK * 64);
          xv[q][t][1] = ldg_x(xsrc[t] + (size_t)q * WK * 64 + 8);
        }
      }
    uint32_t my_e = 0xFFFFFFFFu;
    if (FMT == 1) my_e = ldg_u32(p.esc + ((size_t)blockIdx.x * NW + warp) * 32 + lane);
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    int ep = 0;
    uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
    mbar_wait(wbar, 0);
#pragma unroll
    for (int q = 0; q < QB; ++q) {
      if (q < Q) {
        uint4 bq[NPART];
#pragma unroll
        for (int pt = 0; pt < NPART; ++pt)
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bq[pt].x), "=r"(bq[pt].y), "=r"(bq[pt].z), "=r"(bq[pt].w) : "r"(wsm + q * UB + pt * 512 + lane * 16));
        uint32_t a[4][4];
        if (FMT == 1) {
          decode8(bq[0].x, bq[0].y, bq[2].x, base4, a[0]);
          decode8(bq[0].z, bq[0].w, bq[2].y, base4, a[1]);
          decode8(bq[1].x, bq[1].y, bq[2].z, base4, a[2]);
          decode8(bq[1].z, bq[1].w, bq[2].w, base4, a[3]);
          while ((nxt >> 18) == (uint32_t)q) {
            if (lane == (int)((nxt >> 13) & 31u)) {
              const uint32_t reg = (nxt >> 8) & 15u;
              const uint32_t xr = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
              for (int i = 0; i < 16; ++i) if (reg == (uint32_t)i) a[i >> 2][i & 3] ^= xr;
            }
            ++ep;
            nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) { a[j][0] = bq[j].x; a[j][1] = bq[j].y; a[j][2] = bq[j].z; a[j][3] = bq[j].w; }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            const uint32_t b0 = (j & 1) ? (j & 2 ? xv[q][t][1].z : xv[q][t][0].z) : (j & 2 ? xv[q][t][1].x : xv[q][t][0].x);
            const uint32_t b1 = (j & 1) ? (j & 2 ? xv[q][t][1].w : xv[q][t][0].w) : (j & 2 ? xv[q][t][1].y : xv[q][t][0].y);
            mma16816(acc[0][t], a[j], b0, b1);
          }
      }
    }
  } else {
  // ---- streams: this warp's weight units and x fragments, P in flight (RW = 1)
  // stream is iteration-major over the whole grid: [iter][block][warp] (one sequential sweep of DRAM)
  static_assert(RW == 1, "register stream: one 16-row group per warp");
  const size_t istride = (size_t)gridDim.x * NW * UB;   // between iterations
  const uint8_t* wnext = p.w + ((size_t)blockIdx.x * NW + warp) * UB + lane * 16;
  const __nv_bfloat16* xnext[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) xnext[t] = p.x + (size_t)min(t * 8 + g, M - 1) * p.Kx + kx0 + wk * 64 + c * 16;
  const uint64_t pol = pol_evict_first();
  constexpr int QC = QB >= 1000 ? QB - 1000 : 0;   // QB = 1000 + q: register stream of exactly q units per warp (unrolled)
  constexpr int QU = QC > 0 ? (QC + P - 1) / P : 1;
  const int Q = QC > 0 ? QC : ITER;
  uint4 buf[P][NPART];
  uint4 xv[P][MT][2];
#pragma unroll
  for (int q = 0; q < P; ++q) {
    if (q < Q) {
#pragma unroll
      for (int pt = 0; pt < NPART; ++pt) buf[q][pt] = ldg_stream(wnext + pt * 512, pol);
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        xv[q][t][0] = ldg_x(xnext[t]);
        xv[q][t][1] = ldg_x(xnext[t] + 8);
        xnext[t] += WK * 64;
      }
      wnext += istride;
    }
  }
  // escapes of this warp (<= 32): seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7 (sorted by seq; ~0 = none)
  uint32_t my_e = 0xFFFFFFFFu;
  if (FMT == 1) my_e = ldg_u32(p.esc + ((size_t)blockIdx.x * NW + warp) * 32 + lane);
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  int ep = 0;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll QU
  for (int q0 = 0; q0 < Q; q0 += P) {
#pragma unroll
    for (int pq = 0; pq < P; ++pq) {
      const int q = q0 + pq;
      if (q < Q) {
        uint32_t a[4][4];
        if (FMT == 1) {
          decode8(buf[pq][0].x, buf[pq][0].y, buf[pq][2].x, base4, a[0]);
          decode8(buf[pq][0].z, buf[pq][0].w, buf[pq][2].y, base4, a[1]);
          decode8(buf[pq][1].x, buf[pq][1].y, buf[pq][2].z, base4, a[2]);
          decode8(buf[pq][1].z, buf[pq][1].w, buf[pq][2].w, base4, a[3]);
          while ((nxt >> 18) == (uint32_t)q) {   // exact fix of escaped exponents
            if (lane == (int)((nxt >> 13) & 31u)) {
              const uint32_t reg = (nxt >> 8) & 15u;
              const uint32_t xr = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
              for (int i = 0; i < 16; ++i) if (reg == (uint32_t)i) a[i >> 2][i & 3] ^= xr;
            }
            ++ep;
            nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) { a[j][0] = buf[pq][j].x; a[j][1] = buf[pq][j].y; a[j][2] = buf[pq][j].z; a[j][3] = buf[pq][j].w; }
        }
        uint4 xc[MT][2];
#pragma unroll
        for (int t = 0; t < MT; ++t) { xc[t][0] = xv[pq][t][0]; xc[t][1] = xv[pq][t][1]; }
        // refill this slot with unit q + P
        if (q + P < Q) {
#pragma unroll
          for (int pt = 0; pt < NPART; ++pt) buf[pq][pt] = ldg_stream(wnext + pt * 512, pol);
#pragma unroll
          for (int t = 0; t < MT; ++t) {
            xv[pq][t][0] = ldg_x(xnext[t]);
            xv[pq][t][1] = ldg_x(xnext[t] + 8);
            xnext[t] += WK * 64;
          }
          wnext += istride;
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          mma16816(acc[0][t], a[0], xc[t][0].x, xc[t][0].y);
          mma16816(acc[0][t], a[1], xc[t][0].z, xc[t][0].w);
          mma16816(acc[0][t], a[2], xc[t][1].x, xc[t][1].y);
          mma16816(acc[0][t], a[3], xc[t][1].z, xc[t][1].w);
        }
      }
    }
  }
  }
  // ---- per-warp partials -> red[wk][row][tok]
  if (WK == 1 && S == 1) {
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int row = (wr * RW + r) * 16 + g + 8 * (e >> 1), tok = t * 8 + 2 * c + (e & 1);
          const int n = cta * R16 + row;
          if (tok < M && n < p.N) {
            if (F32OUT) reinterpret_cast<float*>(p.out)[(size_t)tok * p.N + n] = acc[r][t][e];
            else reinterpret_cast<__nv_bfloat16*>(p.out)[(size_t)tok * p.N + n] = __float2bfloat16_rn(acc[r][t][e]);
          }
        }
    return;
  }
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const int row = (wr * RW + r) * 16 + g, tok = t * 8 + 2 * c;
      float* d = red + ((size_t)wk * R16 + row) * TS + tok;
      *reinterpret_cast<float2*>(d) = make_float2(acc[r][t][0], acc[r][t][1]);
      *reinterpret_cast<float2*>(d + 8 * TS) = make_float2(acc[r][t][2], acc[r][t][3]);
    }
  __syncthreads();
  if (S == 1) {
    for (int i = tid; i < R16 * M; i += NT) {
      const int tok = i / R16, row = i % R16;
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < WK; ++w) s += red[((size_t)w * R16 + row) * TS + tok];
      const int n = cta * R16 + row;
      if (n < p.N) {
        if (F32OUT) reinterpret_cast<float*>(p.out)[(size_t)tok * p.N + n] = s;
        else reinterpret_cast<__nv_bfloat16*>(p.out)[(size_t)tok * p.N + n] = __float2bfloat16_rn(s);
      }
    }
    return;
  }
  // ---- K split over the cluster: every CTA sums its k warps and sends row slice j to rank j (st.async)
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // peers' receive barriers initialized
  for (int i = tid; i < R16 * M; i += NT) {
    const int row = i / M, tok = i % M;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < WK; ++w) s += red[((size_t)w * R16 + row) * TS + tok];
    const int dst = row / RS, rr = row % RS;
    float* slot = recv + ((size_t)rank * RS + rr) * TOK + tok;
    if (dst == rank) *slot = s;
    else st_async_f32(mapa(smem_u32(slot), dst), s, mapa(rbar, dst));
  }
  __syncthreads();                    // own slice in place
  mbar_wait_cluster(rbar, 0);          // peers' slices landed
  const int n0 = cta * R16 + rank * RS;
  for (int i = tid; i < RS * M; i += NT) {
    const int tok = i / RS, rr = i % RS;
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < S; ++q) s += recv[((size_t)q * RS + rr) * TOK + tok];
    const int n = n0 + rr;
    if (n < p.N) {
      if (F32OUT) reinterpret_cast<float*>(p.out)[(size_t)tok * p.N + n] = s;
      else reinterpret_cast<__nv_bfloat16*>(p.out)[(size_t)tok * p.N + n] = __float2bfloat16_rn(s);
    }
  }
}

template <int MT, int NWR, int WK, int RW, int P, int FMT, int S, bool F32OUT, int QB>
static void launch_sk(const SkParams& p, int grid, cudaStream_t st, int query, int64_t* res) {
  using SM = SkSmem<MT, NWR, WK, RW, S, QB, (FMT == 1 ? 1536 : 2048)>;
  const size_t smem = SM::total(p.Kc);
  auto kern = sk_kernel<MT, NWR, WK, RW, P, FMT, S, F32OUT, QB>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (S > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(grid);
  lc.blockDim = dim3(SM::NW * 32);
  lc.dynamicSmemBytes = smem;
  lc.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  if (query) {   // occupancy with the cluster attribute (also for S = 1: the counts the cost model expects)
    int ncl = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&ncl, kern, &lc);
    res[0] = e == cudaSuccess ? ncl : -1;
    res[1] = (int64_t)smem;
    cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kern);
    res[2] = fa.numRegs; res[3] = fa.localSizeBytes;
    return;
  }
  if (S == 1) lc.numAttrs = 0;   // plain launch
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, p));
}

"""
WG_HEAD = r"""__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  // code word of 8 weights (layout of Nathen Fernandes's v18d, MIT): offset o_v at bit (0,8,16,24,4,12,20,28)[v], sign at
  // bit (7,15,23,31,11,19,27,3)[v]: one AND (and a 4-bit rotation for weights 4..7) gives sign << 7 | o per byte.
  uint32_t rot;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(nw));
  const uint32_t ha = (nw & 0x87878787u) + base4;
  const uint32_t hb = (rot & 0x87878787u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}
__device__ __forceinline__ uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(addr), "r"(rank)); return d;
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024 B
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
@@WGMMA_DEFS@@

"""
WG_CORE = r"""
#ifndef WG_DIAG
#define WG_DIAG 0
#endif
struct WgParams {
  const uint8_t* w;       // WF 0: [i][cta][wg][warp][1536] fragment units; WF 2: [i][cta][wg][warp][1536] row-chunk units
  const uint32_t* esc;    // per (cta, list) [32]: escape fixes (i << 18 | lane << 13 | reg << 8 | half << 7 | xor7)
  void* out;              // [M][N]
  int M, N, Kx;
  int Kc;                 // k per CTA (rank), even split
  int Ut;                 // total 64-k units of W' (uneven split over the ranks when Ut > 0)
  uint32_t base4_0, base4_1;
  float* ws;              // GR: split-K partial tiles [tile][rank][BN][R]
  int* cnt;               // GR: monotonic arrival counters [tile]
};

__device__ __forceinline__ void fix_escapes(uint32_t* af, int i, int lane, uint32_t my_e, int& ep, uint32_t& nxt) {
  while ((nxt >> 18) == (uint32_t)i) {
    if (lane == (int)((nxt >> 13) & 31u)) {
      const uint32_t reg = (nxt >> 8) & 15u;
      const uint32_t xr = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
      for (int r = 0; r < 16; ++r) if (reg == (uint32_t)r) af[r] ^= xr;
    }
    ++ep;
    nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
  }
}

template <int WF, int NR, int KW, int BN, int NDW_ = 4, int KS = 1> struct WgCfg {
  static constexpr int KT = WF == 1 ? NDW_ : 1;             // WF 1: warpgroups splitting the token tile
  static constexpr int NWG = NR * KW * KT;
  static constexpr int NDW = WF == 2 ? NDW_ : 0;          // decoder warps
  static constexpr int NTH = NWG * 128 + NDW * 32 + 32;
  static constexpr int XS = KS * KW * BN * 128;            // x bytes per stage (KS 64-k units per stage, WF 1)
  static constexpr int CB = (WF == 1 || WF == 3) ? 0 : NWG * 4 * 1536 * KS;   // compressed weight bytes per stage (smem)
  static constexpr int DB = (WF == 0 || WF == 3) ? 0 : KS * NR * KW * 8192;  // BF16 weight tiles per stage (TMA'd or decoded)
  static constexpr int STB = XS + CB + DB;
};

template <int WF, int NR, int KW, int BN, int NST, int S, bool F32OUT, int NDW_, int KS, bool GR, int NSET>
__global__ void __launch_bounds__(WgCfg<WF, NR, KW, BN, NDW_, KS>::NTH, 1)
wg_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap xmap_last, const __grid_constant__ CUtensorMap wmap,
          const WgParams p) {
  static_assert(KS == 1 || WF == 0 || KW == 1, "KS > 1 with BF16 TMA: one k group");
  using C = WgCfg<WF, NR, KW, BN, NDW_, KS>;
  constexpr int NWG = C::NWG, NC = NWG * 128, R = NR * 64;
  constexpr int NDW = C::NDW;
  constexpr int XB = BN * 128, XS = C::XS, CB = C::CB, DB = C::DB;
  constexpr int KT = C::KT, BNW = BN / KT;     // tokens per warpgroup
  constexpr int NACC = BNW / 2;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t xs0 = sbase, ds0 = xs0 + NST * XS, cs0 = ds0 + NST * DB;
  const uint32_t full0 = cs0 + NST * CB, dec0 = full0 + 8 * NST, empty0 = dec0 + 8 * NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = S > 1 ? (GR ? (int)(blockIdx.x % S) : (int)cluster_rank()) : 0;
  const int cta_row = blockIdx.x / S;
  const int tok0 = blockIdx.y * BN;
  const int Kc = p.Kc;
  int NU, k0;
  if (p.Ut > 0) {   // uneven split: Ut / KW unit groups, rank owns groups [rank G / S, (rank + 1) G / S)
    const int G = p.Ut / KW;
    const int p0 = rank * G / S, p1 = (rank + 1) * G / S;
    NU = (p1 - p0) / KS;
    k0 = p0 * KW * 64;
  } else {
    NU = (Kc >> 6) / KW / KS;
    k0 = rank * Kc;
  }
  const uint32_t base4 = (k0 >= p.Kx) ? p.base4_1 : p.base4_0;
  const size_t cta_lin = blockIdx.x;
  if (tid == 0) {
    for (int i = 0; i < NST; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(dec0 + 8 * i, C::NDW);
      mbar_init(empty0 + 8 * i, NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int pwarp = NWG * 4 + C::NDW;
  if (warp == pwarp) {   // ---------------- producer
    if (lane == 0) {
      // the last token tile's x box holds only its valid rows: a box reaching past the tensor takes TMA's slow path
      const bool xlast = blockIdx.y == gridDim.y - 1;
      const CUtensorMap* xm = xlast ? &xmap_last : &xmap;
      const int xrows = xlast ? p.M - (int)blockIdx.y * BN : BN;
      asm volatile("prefetch.tensormap [%0];" :: "l"(xm) : "memory");
      if (WF == 1) asm volatile("prefetch.tensormap [%0];" :: "l"(&wmap) : "memory");
      const uint64_t pw = pol_evict_first(), px = pol_evict_last();
      const uint8_t* wsrc = p.w + cta_lin * CB;
      const size_t ustride = (size_t)gridDim.x * CB;
      for (int i = 0; i < NU; ++i) {
        const int slot = i % NST;
        if (i >= NST) mbar_wait(empty0 + 8 * slot, ((i / NST) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, ((WG_DIAG & 1) || WF == 3 ? 0 : (WF == 1 ? DB : CB)) + ((WG_DIAG & 2) ? 0 : KS * KW * xrows * 128));
        if (!(WG_DIAG & 1) && WF != 3) {
          if (WF == 1) {
#pragma unroll
            for (int kw = 0; kw < KW; ++kw)
#pragma unroll
              for (int us = 0; us < KS; ++us)
                tma2d(ds0 + slot * DB + (us * KW + kw) * NR * 8192, &wmap, k0 + ((kw * NU + i) * KS + us) * 64, cta_row * R, full0 + 8 * slot, pw);
          } else {
            bulk_g2s(cs0 + slot * CB, wsrc + (size_t)i * ustride, CB, full0 + 8 * slot, pw);
          }
        }
        if (!(WG_DIAG & 2)) {
#pragma unroll
          for (int kw = 0; kw < KW; ++kw)
#pragma unroll
            for (int us = 0; us < KS; ++us)
              tma2d(xs0 + slot * XS + (us * KW + kw) * XB, xm, (k0 + ((kw * NU + i) * KS + us) * 64) % p.Kx, tok0, full0 + 8 * slot, px);
        }
      }
    }
    if (S > 1 && !GR) { cluster_sync_all(); cluster_sync_all(); }
    return;
  }
  if (WF == 2 && warp >= NWG * 4) {   // ---------------- decoders: 12-bit units -> swizzled BF16 tiles
    const int dw = warp - NWG * 4;
    const uint32_t my_e = __ldg(p.esc + (cta_lin * NDW + dw) * 32 + lane);
    int ep = 0;
    uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
    for (int i = 0; i < NU; ++i) {
      const int slot = i % NST;
      mbar_wait(full0 + 8 * slot, (i / NST) & 1);
      // this warp decodes units u = dw, dw + NDW, ... of the stage (unit u: warpgroup u / 4, rows (u % 4) * 16 .. + 15)
#pragma unroll
      for (int uu = 0; uu < (NWG * 4) / NDW; ++uu) {
        const int u = dw + NDW * uu;
        const uint32_t wa = cs0 + slot * CB + u * 1536 + lane * 16;
        uint4 l0, l1, cw;
        if (WG_DIAG & 4) {
          l0 = l1 = cw = make_uint4(0x11u, 0x22u, 0x33u, 0x44u);
        } else {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(l0.x), "=r"(l0.y), "=r"(l0.z), "=r"(l0.w) : "r"(wa));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(l1.x), "=r"(l1.y), "=r"(l1.z), "=r"(l1.w) : "r"(wa + 512));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cw.x), "=r"(cw.y), "=r"(cw.z), "=r"(cw.w) : "r"(wa + 1024));
        }
        uint32_t af[16];
        decode8(l0.x, l0.y, cw.x, base4, af + 0);
        decode8(l0.z, l0.w, cw.y, base4, af + 4);
        decode8(l1.x, l1.y, cw.z, base4, af + 8);
        decode8(l1.z, l1.w, cw.w, base4, af + 12);
        fix_escapes(af, i * ((NWG * 4) / NDW) + uu, lane, my_e, ep, nxt);
        // lane: row (u % 4) * 16 + (lane >> 1) of warpgroup u / 4's tile, 16-B chunks (lane & 1) * 4 + q
        const int row = (u & 3) * 16 + (lane >> 1);
        const uint32_t tb = ds0 + slot * DB + (u >> 2) * 8192 + row * 128;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int c16 = (lane & 1) * 4 + q;
          asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(tb + ((c16 ^ (row & 7)) << 4)),
                       "r"(af[4 * q]), "r"(af[4 * q + 1]), "r"(af[4 * q + 2]), "r"(af[4 * q + 3]) : "memory");
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(dec0 + 8 * slot);
    }
    if (S > 1 && !GR) { cluster_sync_all(); cluster_sync_all(); }
    return;
  }
  // ---------------- consumers
  const int wg = warp >> 2, wq = warp & 3;
  const int kt = wg % KT, kw = (wg / KT) % KW, nr = wg / (KT * KW);
  const int ktok = kt * BNW;                   // this warpgroup's first token in the tile
  // NSET independent accumulator sets (k-steps alternate between them): consecutive wgmmas do not wait on each other
  float acc[NSET * NACC];
#pragma unroll
  for (int q = 0; q < NSET * NACC; ++q) acc[q] = 0.f;
  uint32_t my_e = 0xFFFFFFFFu;
  if (WF == 0 || WF == 3) my_e = __ldg(p.esc + (cta_lin * (NWG * 4) + warp) * 32 + lane);
  int ep = 0;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  if constexpr (WF == 3) {
    // ---- 12-bit weights straight into registers (P units in flight per warp), RS wgmma on the TMA'd x tiles
    constexpr int P = NDW_;
    const size_t ustride = (size_t)gridDim.x * NWG * 4 * 1536;
    const uint8_t* wnext = p.w + (cta_lin * (NWG * 4) + warp) * 1536 + lane * 16;
    const uint64_t pw = pol_evict_first();
    uint4 wb[P][3];
#pragma unroll
    for (int q = 0; q < P; ++q)
      if (q < NU) {
#pragma unroll
        for (int pt = 0; pt < 3; ++pt)
          asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                       : "=r"(wb[q][pt].x), "=r"(wb[q][pt].y), "=r"(wb[q][pt].z), "=r"(wb[q][pt].w) : "l"(wnext + pt * 512), "l"(pw));
        wnext += ustride;
      }
    uint32_t a3[2][16];
    auto st3 = [&](int i, uint4 (&wv)[3], uint32_t (&af)[16]) {
      decode8(wv[0].x, wv[0].y, wv[2].x, base4, af + 0);
      decode8(wv[0].z, wv[0].w, wv[2].y, base4, af + 4);
      decode8(wv[1].x, wv[1].y, wv[2].z, base4, af + 8);
      decode8(wv[1].z, wv[1].w, wv[2].w, base4, af + 12);
      fix_escapes(af, i, lane, my_e, ep, nxt);
      if (i + P < NU) {
#pragma unroll
        for (int pt = 0; pt < 3; ++pt)
          asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                       : "=r"(wv[pt].x), "=r"(wv[pt].y), "=r"(wv[pt].z), "=r"(wv[pt].w) : "l"(wnext + pt * 512), "l"(pw));
        wnext += ustride;
      }
      const int slot = i % NST;
      mbar_wait(full0 + 8 * slot, (i / NST) & 1);
      const uint32_t xb = xs0 + slot * XS + kw * XB + ktok * 128;
#pragma unroll
      for (int q = 0; q < NSET * NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgmma_bn<BNW>(acc + (j % NSET) * NACC, af[4 * j], af[4 * j + 1], af[4 * j + 2], af[4 * j + 3], desc_sw128(xb + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < NSET * NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      if (i >= 1 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NST));
    };
    for (int i0 = 0; i0 < NU; i0 += 2 * P) {
#pragma unroll
      for (int b = 0; b < 2 * P; ++b)
        if (i0 + b < NU) st3(i0 + b, wb[b % P], a3[b & 1]);
    }
  }
  constexpr int NB = (WF == 0 && NDW_ >= 3) ? NDW_ : 2;   // WF 0: A buffers = wgmma groups kept in flight + 1
  uint32_t abuf[NB][16 * KS];
  auto stage = [&](int i, uint32_t (&af)[16 * KS]) {
    const int slot = i % NST;
    if (WF == 2) mbar_wait(dec0 + 8 * slot, (i / NST) & 1);
    else mbar_wait(full0 + 8 * slot, (i / NST) & 1);
    const uint32_t xb = xs0 + slot * XS + kw * XB + ktok * 128;
    if (WF == 0) {
      if (WG_DIAG & 4) {
#pragma unroll
        for (int r = 0; r < 16 * KS; ++r) af[r] = 0x3f803f80u ^ (uint32_t)(i & 1);
      } else {
        uint4 l0[KS], l1[KS], cw[KS];
#pragma unroll
        for (int us = 0; us < KS; ++us) {   // all of this stage's shared loads first
          const uint32_t wa = cs0 + slot * CB + (warp * KS + us) * 1536 + lane * 16;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(l0[us].x), "=r"(l0[us].y), "=r"(l0[us].z), "=r"(l0[us].w) : "r"(wa));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(l1[us].x), "=r"(l1[us].y), "=r"(l1[us].z), "=r"(l1[us].w) : "r"(wa + 512));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cw[us].x), "=r"(cw[us].y), "=r"(cw[us].z), "=r"(cw[us].w) : "r"(wa + 1024));
        }
#pragma unroll
        for (int us = 0; us < KS; ++us) {
          decode8(l0[us].x, l0[us].y, cw[us].x, base4, af + 16 * us + 0);
          decode8(l0[us].z, l0[us].w, cw[us].y, base4, af + 16 * us + 4);
          decode8(l1[us].x, l1[us].y, cw[us].z, base4, af + 16 * us + 8);
          decode8(l1[us].z, l1[us].w, cw[us].w, base4, af + 16 * us + 12);
          fix_escapes(af + 16 * us, i * KS + us, lane, my_e, ep, nxt);
        }
      }
    }
#pragma unroll
    for (int q = 0; q < NSET * NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
    if (WF == 0) {
#pragma unroll
      for (int us = 0; us < KS; ++us)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_bn<BNW>(acc + ((us * 4 + j) % NSET) * NACC, af[16 * us + 4 * j], af[16 * us + 4 * j + 1], af[16 * us + 4 * j + 2], af[16 * us + 4 * j + 3],
                        desc_sw128(xb + us * KW * XB + j * 32));
    } else {
      // BF16 tile of this warpgroup: [kw][nr] (TMA box of R rows per kw), or [wg] for decoded tiles
      const uint32_t wt = ds0 + slot * DB + (WF == 1 ? (kw * NR + nr) : wg) * 8192;
#pragma unroll
      for (int us = 0; us < KS; ++us)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wgmma_ss<BNW>(acc + ((us * 4 + j) % NSET) * NACC, desc_sw128(wt + us * KW * NR * 8192 + j * 32), desc_sw128(xb + us * KW * XB + j * 32));
    }
    wg_commit();
    if (WF == 0 && NDW_ == 1) {   // single A buffer: drain before the next decode (other warpgroups keep the pipe busy)
      wg_wait<0>();
#pragma unroll
      for (int q = 0; q < NSET * NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * slot);
    } else {
      wg_wait<NB - 1>();
#pragma unroll
      for (int q = 0; q < NSET * NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      if (i >= NB - 1 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - (NB - 1)) % NST));
    }
  };
  int i = 0;
  if (WF == 3) {
  } else if (WF == 0 && NDW_ == 1) {
    for (; i < NU; ++i) stage(i, abuf[0]);
  } else {
    for (; i + NB - 1 < NU; i += NB) {
#pragma unroll
      for (int b = 0; b < NB; ++b) stage(i + b, abuf[b]);
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) if (i + b < NU) stage(i + b, abuf[b]);
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NSET * NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
#pragma unroll
  for (int st = 1; st < NSET; ++st)
#pragma unroll
    for (int q = 0; q < NACC; ++q) acc[q] += acc[st * NACC + q];
  const int g = lane >> 2, c = lane & 3;
  const int rowl = nr * 64 + wq * 16 + g;
  if (KW == 1 && S == 1 && !F32OUT && BN <= 32) {   // few tokens: direct 2-byte stores (else coalesced via smem)
#pragma unroll
    for (int j = 0; j < BNW / 8; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int tok = tok0 + ktok + 8 * j + 2 * c + (q & 1), n = cta_row * R + rowl + (q >> 1) * 8;
        if (tok < p.M && n < p.N) {
          if (F32OUT) reinterpret_cast<float*>(p.out)[(size_t)tok * p.N + n] = acc[4 * j + q];
          else reinterpret_cast<__nv_bfloat16*>(p.out)[(size_t)tok * p.N + n] = __float2bfloat16_rn(acc[4 * j + q]);
        }
      }
    return;
  }
  asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
  constexpr int RP = R + 4;
  float* red = reinterpret_cast<float*>(gbase);
#pragma unroll
  for (int j = 0; j < BNW / 8; ++j)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int tok = ktok + 8 * j + 2 * c + (q & 1), row = rowl + (q >> 1) * 8;
      red[((size_t)kw * BN + tok) * RP + row] = acc[4 * j + q];
    }
  asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
  if (KW > 1) {
    for (int idx = tid; idx < BN * R; idx += NC) {
      const int tok = idx / R, row = idx % R;
      float s = red[(size_t)tok * RP + row];
#pragma unroll
      for (int k2 = 1; k2 < KW; ++k2) s += red[((size_t)k2 * BN + tok) * RP + row];
      red[(size_t)tok * RP + row] = s;
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
  }
  if (S > 1 && !GR) cluster_sync_all();
  float* wsb = nullptr;
  if (S > 1 && GR) {   // split K over independent CTAs: partial tiles through L2, arrival counter, then reduce-scatter
    const size_t tile = (size_t)cta_row * gridDim.y + blockIdx.y;
    wsb = p.ws + tile * S * (size_t)(BN * R);
    float4* dst = reinterpret_cast<float4*>(wsb + (size_t)rank * BN * R);
    for (int idx = tid; idx < BN * R / 4; idx += NC) {
      const int tok = idx / (R / 4), r4 = (idx % (R / 4)) * 4;
      __stcg(dst + idx, *reinterpret_cast<const float4*>(red + (size_t)tok * RP + r4));
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
    if (tid == 0) {
      __threadfence();
      const int old = atomicAdd(p.cnt + tile, 1);
      const int target = (old / S + 1) * S;
      int v;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p.cnt + tile) : "memory");
      } while (v - target < 0);
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
  }
  // F32OUT (the router): W rows are stacked [32 hi rows | the same 32 lo rows] per 64-row block; output row o of the
  // CTA = red rows (o / 32) * 64 + o % 32 (hi) + 32 (lo)
  constexpr int RO = F32OUT ? R / 2 : R;
  const int tb = rank * BN / S, te = (rank + 1) * BN / S;
  constexpr int HH = F32OUT ? 2 : 1;
  constexpr int IB = (HH * S) <= 4 ? 4 : ((HH * S) <= 8 ? 2 : 1);   // items per thread per batch: all remote loads issued first
  const int nitems = (te - tb) * (RO / 4);
  for (int base = 0; base < nitems; base += IB * NC) {
    float4 v[IB][HH][S];
#pragma unroll
    for (int b = 0; b < IB; ++b) {
      const int idx = base + b * NC + tid;
      if (idx < nitems) {
        const int tok = tb + idx / (RO / 4), o = (idx % (RO / 4)) * 4;
        const int row = F32OUT ? (o >> 5) * 64 + (o & 31) : o;
#pragma unroll
        for (int h = 0; h < HH; ++h) {
          const uint32_t la = smem_u32(red + (size_t)tok * RP + row + 32 * h);
#pragma unroll
          for (int q = 0; q < S; ++q) {
            if (S > 1 && GR) v[b][h][q] = __ldcg(reinterpret_cast<const float4*>(wsb + ((size_t)q * BN + tok) * R + row + 32 * h));
            else if (S > 1) asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v[b][h][q].x), "=f"(v[b][h][q].y), "=f"(v[b][h][q].z), "=f"(v[b][h][q].w) : "r"(mapa(la, (rank + q) % S)) : "memory");
            else v[b][h][q] = *reinterpret_cast<const float4*>(red + (size_t)tok * RP + row + 32 * h);
          }
        }
      }
    }
#pragma unroll
    for (int b = 0; b < IB; ++b) {
      const int idx = base + b * NC + tid;
      if (idx < nitems) {
        const int tok = tb + idx / (RO / 4), o = (idx % (RO / 4)) * 4;
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int h = 0; h < HH; ++h)
#pragma unroll
          for (int q = 0; q < S; ++q) { s.x += v[b][h][q].x; s.y += v[b][h][q].y; s.z += v[b][h][q].z; s.w += v[b][h][q].w; }
        const int t = tok0 + tok, n = cta_row * RO + o;
        if (t < p.M && n < p.N) {
          if (F32OUT) *reinterpret_cast<float4*>(reinterpret_cast<float*>(p.out) + (size_t)t * p.N + n) = s;
          else {
            __nv_bfloat162 lo = __floats2bfloat162_rn(s.x, s.y), hi = __floats2bfloat162_rn(s.z, s.w);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)t * p.N + n) =
                make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
          }
        }
      }
    }
  }
  if (S > 1 && !GR) cluster_sync_all();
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
static CUtensorMap make_map(const void* ptr, int rows, int cols, int box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map");
  return m;
}

template <int WF, int NR, int KW, int BN, int NST, int S, bool F32OUT, int NDW_, int KS, bool GR, int NSET>
static void launch_wg(const WgParams& p, const void* xptr, const void* wptr, int wrows, int wcols, int gridx, cudaStream_t st,
                      int query, int64_t* res) {
  {
  using C = WgCfg<WF, NR, KW, BN, NDW_, KS>;
  constexpr size_t RED = (size_t)KW * BN * (NR * 64 + 4) * 4;
  constexpr size_t RING = (size_t)NST * C::STB;
  constexpr size_t smem = 1024 + (RING > RED ? RING : RED) + 24 * NST + 64;
  auto kern = wg_kernel<WF, NR, KW, BN, NST, S, F32OUT, NDW_, KS, GR, NSET>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (S > 1 && !GR) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(gridx, (p.M + BN - 1) / BN);
  lc.blockDim = dim3(C::NTH);
  lc.dynamicSmemBytes = smem;
  lc.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = GR ? 1 : S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  if (query) {   // occupancy with the cluster attribute (also for S = 1: the counts the cost model expects)
    int ncl = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&ncl, kern, &lc);
    res[0] = e == cudaSuccess ? ncl : -1;
    res[1] = (int64_t)smem;
    cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kern);
    res[2] = fa.numRegs; res[3] = fa.localSizeBytes;
    cudaGetLastError();
    return;
  }
  CUtensorMap xm = make_map(xptr, p.M, p.Kx, BN);
  const int last_rows = p.M - ((p.M - 1) / BN) * BN;
  CUtensorMap xml = last_rows == BN ? xm : make_map(xptr, p.M, p.Kx, last_rows);
  CUtensorMap wm = WF == 1 ? make_map(wptr, wrows, wcols, NR * 64) : xm;
  if (S == 1 || GR) lc.numAttrs = 0;   // plain launch
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, xml, wm, p));
  }
}

"""
RK_SRC = r"""
// ============================================================================ rk: router GEMM, m 33..256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is
// cleared inside the kernel: every CTA's helper warp reads the grid counter of this grid size (generation =
// value / grid: earlier launches' counts are complete and this CTA has not counted yet), clears its slice of out,
// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers'
// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.
#define RK_QS 6
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {
  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroup
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
typedef CUresult (*RkEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static RkEncodeFn rk_encode() {
  static RkEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<RkEncodeFn>(p);
  }
  return fn;
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
void rk_run(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  const int M = x.size(0);
  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && M >= 1, "rk: shape");
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384), mx = rk_map(x.data_ptr(), M, 8192);
  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>() + (ntt % 64));
  C10_CUDA_CHECK(cudaGetLastError());
}
"""

RT_CORE = r"""
__device__ __forceinline__ void rt_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; RTW: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra RTW; }" ::"r"(b),"r"(ph):"memory");
}
__device__ __forceinline__ void rt_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
__device__ __forceinline__ void rt_add(float4& a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
template <int MT, int S, int WK>
__global__ __launch_bounds__(WK * 32) void rt_kernel(const int4* wp, const __nv_bfloat16* x, float* out, int m) {
  constexpr int KU = 128 / S / WK, NI = MT * 32, P = 4, OWN = NI / P, PARTS = S;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rank = blockIdx.x % S, row = blockIdx.x / S * 16;
  const int gw = (rank * 16 + row / 16) * WK + warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv = (float4*)sm;
  float4* part = recv + PARTS * OWN;
  const uint32_t rb = smem_u32(sm + (PARTS * OWN + WK * NI) * 16);
  int4 w[KU][8]; uint4 xx[KU][MT][2];
#pragma unroll
  for (int k = 0; k < KU; k++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int4* q = wp + ((k * (16 * S * WK) + gw) * 8 + j) * 32 + lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(w[k][j].x), "=r"(w[k][j].y), "=r"(w[k][j].z), "=r"(w[k][j].w) : "l"(q));
    }
#pragma unroll
    for (int n = 0; n < MT; n++) {
      const __nv_bfloat16* q = x + min(n * 8 + (lane >> 2), m - 1) * 8192 + ((rank * WK + warp) * KU + k) * 64 + (lane & 3) * 16;
#pragma unroll
      for (int h = 0; h < 2; h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xx[k][n][h].x), "=r"(xx[k][n][h].y), "=r"(xx[k][n][h].z), "=r"(xx[k][n][h].w) : "l"(q + h * 8));
    }
  }
  if (rank < P && tid == 0) { mbar_init(rb, 1); asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
  __syncthreads();
  if (rank < P && tid == 0) { mbar_expect_tx(rb, PARTS * OWN * 16); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float c[2][MT][4] = {};
#pragma unroll
  for (int k = 0; k < KU; k++) {
#pragma unroll
    for (int n = 0; n < MT; n++) {
      uint32_t b[8] = {xx[k][n][0].x, xx[k][n][0].y, xx[k][n][0].z, xx[k][n][0].w, xx[k][n][1].x, xx[k][n][1].y, xx[k][n][1].z, xx[k][n][1].w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int4 a = w[k][q + h * 4];
          const uint32_t ar[4] = {(uint32_t)a.x, (uint32_t)a.y, (uint32_t)a.z, (uint32_t)a.w};
          mma16816(c[h][n], ar, b[2 * q], b[2 * q + 1]);
        }
      }
    }
  }
#pragma unroll
  for (int n = 0; n < MT; n++) part[warp * NI + n * 32 + lane] = make_float4(c[0][n][0] + c[1][n][0], c[0][n][1] + c[1][n][1], c[0][n][2] + c[1][n][2], c[0][n][3] + c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid < NI) {
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < WK; k++) rt_add(sum, part[k * NI + tid]);
    const int dst = tid / OWN, local = tid % OWN;
    rt_push(mapa(smem_u32(recv + rank * OWN + local), dst), sum, mapa(rb, dst));
  }
  if (rank < P && tid < OWN) {
    rt_wait(rb, 0);
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < PARTS; k++) rt_add(sum, recv[k * OWN + tid]);
    const int v = rank * OWN + tid, ln = v % 32, tok = (v / 32) * 8 + (ln & 3) * 2, wr = row + (ln >> 2);
    if (tok < m) { out[tok * 256 + wr] = sum.x; out[tok * 256 + wr + 8] = sum.z; }
    if (tok + 1 < m) { out[(tok + 1) * 256 + wr] = sum.y; out[(tok + 1) * 256 + wr + 8] = sum.w; }
  }
}
template <int MT, int S, int WK>
static void launch_rt(const int4* w, const __nv_bfloat16* x, float* out, int m, cudaStream_t st, int64_t* res) {
  auto fn = rt_kernel<MT, S, WK>;
  constexpr int bytes = (S + WK) * MT * 512 + 16;
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(16 * S); cfg.blockDim = dim3(WK * 32); cfg.dynamicSmemBytes = bytes; cfg.stream = st;
  cudaLaunchAttribute at; at.id = cudaLaunchAttributeClusterDimension; at.val.clusterDim.x = S; at.val.clusterDim.y = 1; at.val.clusterDim.z = 1;
  cfg.attrs = &at; cfg.numAttrs = 1;
  if (res) {
    int ncl = 0; cudaError_t e = cudaOccupancyMaxActiveClusters(&ncl, fn, &cfg);
    res[0] = e == cudaSuccess ? ncl : -1; res[1] = bytes; cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, fn);
    res[2] = fa.numRegs; res[3] = fa.localSizeBytes; (void)cudaGetLastError(); return;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, w, x, out, m));
}
"""

ENTRY = r"""
void rt_run(int64_t cfg, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor res) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  int64_t* rp = res.numel() > 0 ? res.data_ptr<int64_t>() : nullptr;
  const int4* wp = (const int4*)w.data_ptr(); const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  float* op = (float*)out.data_ptr(); const int M = (int)x.size(0);
  switch (cfg) {
@@RT_DISPATCH@@
    default: TORCH_CHECK(false, "rt: no config ", cfg);
  }
}

void sk_run(int64_t cfg, torch::Tensor w, torch::Tensor esc, torch::Tensor x, torch::Tensor out, int64_t N, int64_t Kx,
            int64_t Kc, int64_t b0, int64_t b1, int64_t grid, torch::Tensor res) {
  skn::SkParams p;
  p.w = (const uint8_t*)w.data_ptr(); p.x = (const __nv_bfloat16*)x.data_ptr(); p.out = out.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr(); p.M = (int)x.size(0); p.N = (int)N;
  p.Kx = (int)Kx; p.Kc = (int)Kc; p.nch = 1;
  p.base4_0 = (uint32_t)b0; p.base4_1 = (uint32_t)b1; p.dbg = nullptr;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int query = res.numel() > 0;
  int64_t* rp = query ? res.data_ptr<int64_t>() : nullptr;
  switch (cfg) {
@@SK_DISPATCH@@
    default: TORCH_CHECK(false, "sk: no config ", cfg);
  }
}

void wg_run(int64_t cfg, torch::Tensor w, torch::Tensor esc, torch::Tensor x, torch::Tensor out, int64_t N, int64_t Kx,
            int64_t Kc, int64_t Ut, int64_t b0, int64_t b1, int64_t gridx, torch::Tensor ws, torch::Tensor cnt,
            torch::Tensor res) {
  wgn::WgParams p;
  p.ws = ws.numel() ? ws.data_ptr<float>() : nullptr; p.cnt = cnt.numel() ? cnt.data_ptr<int>() : nullptr;
  p.w = (const uint8_t*)w.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.out = out.data_ptr();
  p.M = (int)x.size(0); p.N = (int)N; p.Kx = (int)Kx; p.Kc = (int)Kc; p.Ut = (int)Ut;
  p.base4_0 = (uint32_t)b0; p.base4_1 = (uint32_t)b1;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int query = res.numel() > 0;
  int64_t* rp = query ? res.data_ptr<int64_t>() : nullptr;
  const int wrows = w.dim() == 2 ? (int)w.size(0) : 0, wcols = w.dim() == 2 ? (int)w.size(1) : 0;
  switch (cfg) {
@@WG_DISPATCH@@
    default: TORCH_CHECK(false, "wg: no config ", cfg);
  }
}
"""

CPP_SRC = """
void rt_run(int64_t cfg, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor res);
void rk_run(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);
void sk_run(int64_t cfg, torch::Tensor w, torch::Tensor esc, torch::Tensor x, torch::Tensor out, int64_t N, int64_t Kx,
            int64_t Kc, int64_t b0, int64_t b1, int64_t grid, torch::Tensor res);
void wg_run(int64_t cfg, torch::Tensor w, torch::Tensor esc, torch::Tensor x, torch::Tensor out, int64_t N, int64_t Kx,
            int64_t Kc, int64_t Ut, int64_t b0, int64_t b1, int64_t gridx, torch::Tensor ws, torch::Tensor cnt,
            torch::Tensor res);
"""

# ---------------------------------------------------------------------------------------------------------- configs
# sk: (MT, NWR, WK, RW, P, FMT, S, F32OUT, QB). FMT 1 = 12-bit, 0 = BF16; QB > 0: the warp's units arrive by one bulk
# copy into shared memory (latency-bound small matrices); QB = 0: register stream with P units in flight; QB = 1000 + q:
# the register stream with the unit count q fixed at compile time (SK_BAKED below, derived from the layers' K).
SK_CONFIGS = [
    (1, 2, 16, 1, 1, 1, 1, False, 0),
    (1, 4, 8, 1, 1, 1, 1, False, 0),
    (1, 1, 4, 1, 1, 1, 4, False, 0),
    (1, 1, 8, 1, 1, 1, 2, False, 0),
    (1, 1, 32, 1, 1, 1, 2, False, 2),
    (1, 1, 16, 1, 1, 0, 8, True, 2),
    (1, 1, 8, 1, 1, 0, 16, True, 2),
    (2, 1, 16, 1, 1, 0, 8, True, 2),
    (4, 1, 16, 1, 1, 0, 8, True, 2),
    (4, 1, 16, 1, 1, 0, 4, True, 4),
    (2, 1, 4, 1, 1, 1, 4, False, 0),
    (4, 1, 4, 1, 1, 1, 4, False, 0),
    (2, 1, 8, 1, 1, 1, 2, False, 0),
    (4, 1, 8, 1, 1, 1, 2, False, 0),
    (1, 1, 16, 1, 2, 1, 2, False, 0),
    (1, 1, 16, 1, 1, 1, 4, False, 0),
    (1, 2, 16, 1, 2, 1, 1, False, 0),
    (1, 4, 8, 1, 2, 1, 1, False, 0),
    (1, 2, 8, 1, 2, 1, 1, False, 0),
    (1, 1, 32, 1, 1, 0, 4, True, 2),
    (1, 1, 16, 1, 2, 0, 8, True, 0),
    (1, 1, 8, 1, 2, 0, 8, True, 0),
    (2, 1, 32, 1, 1, 0, 4, True, 2),
    (2, 4, 8, 1, 1, 1, 1, False, 0),     # 16 tokens: 4 or 2 row tiles per CTA, no K split over CTAs
    (2, 2, 16, 1, 1, 1, 1, False, 0),
    (2, 2, 8, 1, 1, 1, 1, False, 0),
    (2, 4, 4, 1, 1, 1, 1, False, 0),
    (1, 1, 32, 1, 1, 1, 1, False, 0),    # one 16-row group per CTA, K over 8-32 warps (small matrices)
    (1, 1, 8, 1, 1, 1, 1, False, 0),
    (1, 1, 16, 1, 1, 1, 1, False, 0),
    (1, 1, 8, 1, 1, 1, 4, False, 0),
    (1, 1, 16, 1, 1, 1, 2, False, 0),
    (1, 2, 8, 1, 1, 1, 1, False, 0),
]
# rt (router, m <= 8 MT): (MT, S, WK): 16 row groups x cluster of S CTAs, WK warps, 128 / (S WK) hi|lo units per warp.
RT_CONFIGS = [(1, 8, 8), (2, 16, 4), (4, 16, 8)]
# wg: (WF, NR, KW, BN, NST, S, F32OUT, NDW). WF 0 = 12-bit decoded into registers (RS wgmma), 1 = BF16 by TMA (SS).
WG_CONFIGS = []
# (WF, NR, KW, BN, NST, S, F32OUT, AUX[, KS, GR, NSET]): WF 0 = 12-bit weights decoded into registers (RS wgmma),
# 1 = BF16 by TMA (SS wgmma); NR 64-row W tiles per CTA, KW warpgroups splitting K, BN tokens, NST ring stages, S K-split
# over a cluster (or over independent CTAs if GR); AUX = A buffers (WF 0, 3 = decode one group ahead) or warpgroups
# splitting the token tile (WF 1); KS 64-k units per stage; NSET independent accumulator sets.
# The menu was pruned from a timing sweep of ~180 configs: the structurally distinct ones that are within a few % of
# the best somewhere, keeping one ring / buffer variant per structure (the model does not tell those apart). Up to
# 16 tokens the sk engine beats every wg config, so the wg menu starts at 32-token tiles.
for _s in (1, 2):
    WG_CONFIGS.append((0, 1, 2, 32, 5, _s, False, 2, 2, False, 2))
    WG_CONFIGS.append((1, 1, 1, 128, 4, _s, False, 1, 2))
WG_CONFIGS.append((0, 1, 2, 32, 8, 3, False, 3))
WG_CONFIGS.append((1, 1, 1, 128, 8, 3, False, 1))
for _s in (1, 2, 3):
    WG_CONFIGS.append((0, 1, 2, 64, 6, _s, False, 2))
    WG_CONFIGS.append((0, 1, 2, 128, 4, _s, False, 2))
    WG_CONFIGS.append((1, 1, 1, 256, 5, _s, False, 1))
for _s in (2, 3, 4, 7):   # K split over independent CTAs (partials through L2, arrival counter)
    WG_CONFIGS.append((0, 2, 1, 32, 8, _s, False, 2, 1, True, 4))
for _s in (2, 3):
    WG_CONFIGS.append((1, 1, 1, 128, 8, _s, False, 1, 1, True))


def _wgmma_defs(bns):
    out = []
    for bn in bns:
        nacc = bn // 2
        regs = ", ".join(f"%{i}" for i in range(nacc))
        a0 = nacc
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
        out.append(f"""
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
  asm volatile("wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 {{{regs}}}, {{%{a0}, %{a0+1}, %{a0+2}, %{a0+3}}}, %{a0+4}, 1, 1, 1, 0;\\n"
      : {cons} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}}
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {{
  asm volatile("wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 {{{regs}}}, %{a0}, %{a0+1}, 1, 1, 1, 0, 0;\\n"
      : {cons} : "l"(da), "l"(db));
}}""")
    return "\n".join(out)


def _cuda_source():
    sk_lines = []
    for i, c in enumerate(SK_CONFIGS):
        MT, NWR, WK, RW, P, FMT, S, F32, QB = c
        sk_lines.append(f"    case {i}: skn::launch_sk<{MT},{NWR},{WK},{RW},{P},{FMT},{S},{'true' if F32 else 'false'},{QB}>(p, (int)grid, st, query, rp); break;")
    wg_lines = []
    for i, c in enumerate(WG_CONFIGS):
        WF, NR, KW, BN, NST, S, F32, AUX = c[:8]
        KS = c[8] if len(c) > 8 else 1
        GR = c[9] if len(c) > 9 else False
        NSET = c[10] if len(c) > 10 else 1
        wg_lines.append(f"    case {i}: wgn::launch_wg<{WF},{NR},{KW},{BN},{NST},{S},{'true' if F32 else 'false'},{AUX},{KS},{'true' if GR else 'false'},{NSET}>(p, x.data_ptr(), w.data_ptr(), wrows, wcols, (int)gridx, st, query, rp); break;")
    wg_head = WG_HEAD.replace("@@WGMMA_DEFS@@", _wgmma_defs(sorted({c[3] // (c[7] if c[0] == 1 else 1) for c in WG_CONFIGS})))
    rt_lines = [f"    case {i}: skn::launch_rt<{MT},{S},{WK}>(wp, xp, op, M, st, rp); break;" for i, (MT, S, WK) in enumerate(RT_CONFIGS)]
    entry = (ENTRY.replace("@@SK_DISPATCH@@", "\n".join(sk_lines)).replace("@@WG_DISPATCH@@", "\n".join(wg_lines))
             .replace("@@RT_DISPATCH@@", "\n".join(rt_lines)))
    return (CUDA_HEAD + "namespace skn {\n" + SK_CORE + RT_CORE + "\n}  // namespace skn\nnamespace wgn {\n" + wg_head + WG_CORE +
            "\n}  // namespace wgn\nnamespace rkn {\n" + RK_SRC + "\n}  // namespace rkn\n" + entry +
            "\nvoid rk_run(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc) "
            "{ rkn::rk_run(Wc, x, out, S, zc); }\n")


_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline("okc_bf16_proj_v1rt", cpp_sources=CPP_SRC, cuda_sources=_cuda_source(),
                           functions=["sk_run", "wg_run", "rk_run", "rt_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                           extra_ldflags=["-lcuda"], verbose=False)
    return _EXT


# ---------------------------------------------------------------------------------------------------------- lt engine
# cuBLASLt (the library under SGLang's own GEMM) with an explicitly chosen algorithm configuration: the default
# heuristic of torch.mm picks poorly for these skinny shapes. The descriptor / attribute conventions follow Nathen
# Fernandes's muse-bf16-proj (MIT); the descriptors are built for each call's actual token count (cached per shape).
LT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <array>

#define LTC(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "cuBLASLt: ", #x)
static cublasLtHandle_t g_lt = nullptr;
struct LtDesc { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, d; };
static std::map<std::tuple<int, int, int, int>, LtDesc> g_desc;

static cublasLtHandle_t handle() { if (!g_lt) LTC(cublasLtCreate(&g_lt)); return g_lt; }

// layout: bit 0 = row-major view (x is cuBLAS's A, tokens are its M); bit 1 = weights stored transposed ([K, N]).
static LtDesc& desc(int m, int n, int k, int layout) {
  auto key = std::make_tuple(m, n, k, layout);
  auto it = g_desc.find(key);
  if (it != g_desc.end()) return it->second;
  LtDesc D;
  LTC(cublasLtMatmulDescCreate(&D.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  bool row = layout & 1, packed = layout & 2;
  cublasOperation_t ta = (!row && !packed) ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t tb = (row && !packed) ? CUBLAS_OP_T : CUBLAS_OP_N;
  LTC(cublasLtMatmulDescSetAttribute(D.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LTC(cublasLtMatmulDescSetAttribute(D.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (row) {
    LTC(cublasLtMatrixLayoutCreate(&D.a, CUDA_R_16BF, m, k, k));
    LTC(cublasLtMatrixLayoutCreate(&D.b, CUDA_R_16BF, packed ? k : n, packed ? n : k, packed ? n : k));
    LTC(cublasLtMatrixLayoutCreate(&D.d, CUDA_R_16BF, m, n, n));
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    for (auto l : {D.a, D.b, D.d}) LTC(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
  } else {
    LTC(cublasLtMatrixLayoutCreate(&D.a, CUDA_R_16BF, packed ? n : k, packed ? k : n, packed ? n : k));
    LTC(cublasLtMatrixLayoutCreate(&D.b, CUDA_R_16BF, k, m, k));
    LTC(cublasLtMatrixLayoutCreate(&D.d, CUDA_R_16BF, n, m, n));
  }
  return g_desc.emplace(key, D).first->second;
}

static bool make_algo(std::vector<int64_t> c, cublasLtMatmulAlgo_t& a) {
  if (c.size() != 9) return false;
  if (cublasLtMatmulAlgoInit(handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                             CUDA_R_16BF, (int)c[0], &a) != CUBLAS_STATUS_SUCCESS) return false;
  for (int i = 1; i < 9; ++i) {
    cublasStatus_t s;
    if (i >= 7) { uint16_t v = (uint16_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v)); }
    else { uint32_t v = (uint32_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v)); }
    if (s != CUBLAS_STATUS_SUCCESS && c[i] != 0) return false;
  }
  return true;
}

// workspace bytes the configuration needs at this shape, or -1 if cuBLASLt rejects it
int64_t lt_check(int64_t m, int64_t n, int64_t k, int64_t layout, std::vector<int64_t> cfg) {
  cublasLtMatmulAlgo_t a;
  if (!make_algo(cfg, a)) return -1;
  auto& D = desc(m, n, k, layout);
  cublasLtMatmulHeuristicResult_t r{};
  if (cublasLtMatmulAlgoCheck(handle(), D.op, D.a, D.b, D.d, D.d, &a, &r) != CUBLAS_STATUS_SUCCESS) return -1;
  if (r.state != CUBLAS_STATUS_SUCCESS) return -1;
  return (int64_t)r.workspaceSize;
}

void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t layout, std::vector<int64_t> cfg) {
  int m = x.size(0), k = x.size(1), n = out.size(1);
  cublasLtMatmulAlgo_t a;
  TORCH_CHECK(make_algo(cfg, a), "lt: bad config");
  auto& D = desc(m, n, k, layout);
  const float alpha = 1.f, beta = 0.f;
  const void* A = (layout & 1) ? x.data_ptr() : w.data_ptr();
  const void* B = (layout & 1) ? w.data_ptr() : x.data_ptr();
  LTC(cublasLtMatmul(handle(), D.op, &alpha, A, D.a, B, D.b, &beta, out.data_ptr(), D.d, out.data_ptr(), D.d, &a,
                     ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()));
}
"""

# ---------------------------------------------------------------------------------------------------------- s2 engine
# Swapped-operand mma.sync GEMM for 9..32 tokens (see CREDITS: vjeux's sk2, Apache-2.0): A = x tile (16 tokens x 16 k,
# ldmatrix from a TMA-loaded 128B-swizzled tile shared by all warps of the CTA), B = weights (8 rows x 16 k) decoded to
# registers from 12-bit tile units, exact escape corrections by dedicated warps, R rows per CTA over the whole K (no
# cross-CTA reduction), a ring of NSTAGE stages refilled by a producer warp.
S2_EXPONENT_WINDOW = 8
S2_EXPONENT_VALUES = 128
S2_MAX_ESCAPE_DENOMINATOR = 200
S2_BASE4_REPLICATE = 0x01010101
S2_CUDA_SRC = r'''
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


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
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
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

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).
@@MBAR@@
@@BODY@@
'''
S2_MBAR_HELPERS = r'''
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
// L2 policies (v132: used by the 2-D TMA boxes of the m >= 33 routes only - gq/gqx/gemm90/wide): weights evict_first,
// x evict_last
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

'''
S2_MAP_SRC = r'''
#include <cudaTypedefs.h>
#include <cstring>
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
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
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

// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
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

'''
S2_SK2_SRC = r'''

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DIAG 0
// ============================================================================ sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg) {
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)
  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)
  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
  // read zrow); else the full TOKR-row tile with compile-time addressing
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);                      // stages over all of K
  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster
    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier
    // is initialized and fenced before the first copy.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
        // parity wait that aliases and wedges the ring: astra review 2B, reproduced with a delayed escape warp).
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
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
#pragma unroll
          for (int h = 0; h < (TOKS + 31) / 32; ++h) {   // lane = token (and token + 32 for the 48-token tile)
            const int tk = lane + 32 * h;
            if (tk < M && kk >= kbeg) {
              const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
              const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                  xs + u * XU + tk * 128 + (((kc >> 3) ^ ((u * Mb + tk) & 7)) << 4) + (kc & 7) * 2);
              cr[tk * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
            }
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  // ---------------- consumers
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
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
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
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      // 2) decode
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
      }
      // 3) tensor-core work: independent accumulators per k-step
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
  }

  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring's x tiles until it is done
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
    // ranks > 0: every accumulator goes straight into rank 0's peer buffer (slot crank - 1) by st.async
    // (completes rank 0's qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0's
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
    return;
  }
  named_bar(1, NC);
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
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  named_bar(1, NC);
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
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
    if (COMP && ptab_s[0].y != 0)   // escape-balanced row order (v135): 4-row groups moved whole, so they stay contiguous
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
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
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {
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
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK>;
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
    if constexpr (CL > 1) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R * CL);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[1];
      at_[0].id = cudaLaunchAttributeClusterDimension;
      at_[0].val.clusterDim.x = CL;
      at_[0].val.clusterDim.y = 1;
      at_[0].val.clusterDim.z = 1;
      lc.attrs = at_;
      lc.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  @@SK2_DISPATCH@@
  TORCH_CHECK(false, "sk2: no config");
}
'''

S2_CPP = ("#include <torch/extension.h>\nvoid sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax,"
          " int64_t base4, int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt);\n"
          "std::vector<int64_t> sk2_occ(int64_t cfg, int64_t tokr);\n"
          "void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,"
          " int64_t cfg);\n")
# (R rows per CTA, NT n8 tiles per warp, NWR row warps, WSK k warps, UPW units per warp per stage, NACC, CL, ring KB)
S2_GEOMS = [(32, 2, 2, 2, 2, 1, 1, 144), (24, 3, 1, 4, 2, 2, 1, 200), (64, 4, 2, 2, 2, 1, 1, 144),
            (32, 4, 1, 4, 1, 2, 1, 88), (32, 2, 2, 2, 2, 1, 1, 72), (32, 2, 2, 2, 2, 1, 1, 100)]
S2_TOKR = (16, 32, 48)
S2_SMEM_BUDGET = 232448


def _s2_tokr(m):
    """s2 token tile: 16, 32 or 48 rows of x per stage unit."""
    return 16 if m <= 16 else 32 if m <= 32 else 48


def _s2_stages(g, tokr):
    """Ring stages of geometry g at token tile tokr: as many stage buffers as the ring budget holds (2..16)."""
    R, NT, NWR, WSK, UPW, NACC, CL, ring_kb = g
    ups = WSK * UPW
    sst = ((ups * tokr * 128 + NWR * WSK * UPW * NT * 768) + 1023) // 1024 * 1024
    toks = 16 * max(1, tokr // 16)
    extra = 1024 + 16 * 16 + 32 + 4 * ((toks * (R + 1) + 3) // 4 * 4) * 4 + 64 * 8 + 128
    ring = min(ring_kb * 1024, S2_SMEM_BUDGET - extra)
    return max(2, min(16, ring // sst)), sst


def _s2_source():
    lines = []
    occ = []
    for ci, g in enumerate(S2_GEOMS):
        R, NT, NWR, WSK, UPW, NACC, CL, ring_kb = g
        for tokr in S2_TOKR:
            nstage, _ = _s2_stages(g, tokr)
            mt = max(1, tokr // 16)
            nacc = 1 if (mt >= 2 and nstage >= 4 and NT == 4) else NACC
            targs = f"{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, {nacc}, {CL}, __nv_bfloat16"
            lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{targs}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
            occ.append(f"if (cfg == {ci} && tokr == {tokr}) return s2_occ_t<{targs}>();")
    occ_fn = """
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT>
static std::vector<int64_t> s2_occ_t() {
  // resident CTAs per SM at the kernel's shared-memory size (pmax <= 64 escape entries, as sized by the ring budget)
  constexpr int NW = NWR * WSK, R = NWR * NT * 8, UPS = WSK * UPW, TU = 768, WBY = NW * UPW * NT * TU, XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023, TOKS = 16 * MT, CP = R + 1, NESC = NSTAGE >= 4 ? 4 : NSTAGE;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 + 64 * 8 + 128;
  auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, false>;
  int dev = 0, optin = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kern);
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
  int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, (NW + 1 + NESC) * 32, smem);
  (void)cudaGetLastError();
  return {(int64_t)nb, (int64_t)smem, (int64_t)fa.numRegs, (int64_t)fa.localSizeBytes};
}
std::vector<int64_t> sk2_occ(int64_t cfg, int64_t tokr) {
  @@S2_OCC@@
  return {0, 0, 0, 0};
}
"""
    cg_launch = """
template <int ROWS, int NTH>
static void cg_launch(const at::Tensor& L, const at::Tensor& C, const at::Tensor& x, const at::Tensor& etab, int64_t pmax,
                      at::Tensor& out, int64_t base4) {
  const int N = out.size(1);
  TORCH_CHECK(x.size(0) == 1 && x.size(1) == 16 * NTH && N % ROWS == 0 && L.size(1) == 16 * NTH, "cg: shape");
  cgemv_kernel<ROWS, NTH, 16 * NTH><<<N / ROWS, NTH + 32, 0, at::cuda::getCurrentCUDAStream()>>>(L.data_ptr<uint8_t>(),
      C.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const int2*>(etab.data_ptr<int>()),
      (int)pmax, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (uint32_t)base4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4, int64_t cfg) {
  switch (cfg) {
@@CG_DISPATCH@@
  }
  TORCH_CHECK(false, "cg: no config ", cfg);
}
"""
    cg_lines = [f"    case {i}: cg_launch<{CG_ROWS}, {nth}>(L, C, x, etab, pmax, out, base4); return;" for i, nth in enumerate(CG_NTH)]
    head = S2_CUDA_SRC.replace("@@MBAR@@", S2_MBAR_HELPERS).replace("@@BODY@@", "")
    return (head + S2_MAP_SRC + S2_SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines)) +
            occ_fn.replace("@@S2_OCC@@", "\n  ".join(occ)) + S2_CG_SRC + cg_launch.replace("@@CG_DISPATCH@@", "\n".join(cg_lines)))


_S2_EXT = None


def _s2_ext():
    global _S2_EXT
    if _S2_EXT is None:
        _S2_EXT = load_inline("okc_bf16_proj_s2t48", cpp_sources=S2_CPP, cuda_sources=_s2_source(), functions=["sk2", "sk2_occ", "cgemv"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"],
                              no_implicit_headers=True, verbose=False)
    return _S2_EXT


def _s2_exponent_window(e71):
    """Best S2_EXPONENT_WINDOW-wide window of BF16 exponent bits 7..1 for a matrix.

    Returns (base, offset): ``base`` is the window's lowest exponent, and
    ``offset`` is each weight's exponent clamped into [0, S2_EXPONENT_WINDOW).
    The window is chosen to cover the most weights, so the fewest weights
    need exact correction as escapes.
    """
    hist = torch.bincount(e71.flatten(), minlength=S2_EXPONENT_VALUES)
    win = torch.stack(
        [hist[b:b + S2_EXPONENT_WINDOW].sum() for b in range(S2_EXPONENT_VALUES - S2_EXPONENT_WINDOW + 1)]
    )
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, S2_EXPONENT_WINDOW - 1)


def _s2_escapes(e71, base):
    """Weights whose exponent falls outside [base, base + S2_EXPONENT_WINDOW)."""
    return (e71 < base) | (e71 > base + S2_EXPONENT_WINDOW - 1)


def sk2_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)          # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def sk2_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,
    then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if unsuitable."""
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    base, o = _s2_exponent_window(e71)
    code = (sign << 3) | o
    esc = _s2_escapes(e71, base)
    if int(esc.sum()) > n * k // S2_MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
    w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
    codes = torch.cat([w0, w1], dim=-1)                  # [T, U, 32, 8]
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()                                   # [E, 4]: tile, unit, lane, v
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()   # the original BF16 weights
    return {"packed": packed, "base4": base * S2_BASE4_REPLICATE, "rows": rows, "cols": cols, "wbits": wbits}


def sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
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


def sk2_table(comp, n_cfg, R):
    """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, the escaped weight's
    original BF16 bits); the kernel forms the exact correction (w - decode(w)) itself."""
    dev = comp["rows"].device
    rows, cols, delta = comp["rows"], comp["cols"], comp["wbits"]
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], delta[keep]
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())   # per CTA in k order (the kernel walks K once)
    cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return tab.contiguous(), pmax


def pack_s2(w, g, comp_cache):
    """(stream, escape table, pmax, base4) for BF16 W [N, K] and geometry g; None if the 12-bit form does not fit."""
    R, NT, NWR, WSK, UPW, NACC, CL, ring_kb = g
    key = (w.data_ptr(), tuple(w.shape))
    if key not in comp_cache:
        comp_cache[key] = sk2_compress(w.contiguous())
    comp = comp_cache[key]
    if comp is None:
        return None
    n = w.shape[0]
    tab, pmax = sk2_table(comp, n, R)
    return {"w": sk2_stream(comp["packed"], n, R, NT, NWR, WSK, UPW), "tab": tab, "pmax": pmax, "b4": comp["base4"], "N": n}


S2_T0 = 2.991        # s2: launch + ramp + epilogue (J-us, fitted on 12 timings of 6 geometries x 4 layers x m 16/32)
S2_US_MB = 0.2059    # s2: us per MB of 12-bit weights at full occupancy (~4.9 TB/s)
S2_BW_SM = 34.0      # s2: GB/s one busy CTA pulls (below sms * 4400 / 40 CTAs the stream is CTA-bound)
S2_US_GF = 94.41     # s2: us per GFLOP of (token-tile padded) tensor work per busy SM
S2_SHALLOW = 0.770   # s2: a ring of only 2 stages stalls the stream
S2_OFS = 0.20        # s2: J-us -> this file's cost scale (the sk / wg constants were fitted on the local eval's scale)
S2_T48 = 2.4         # s2: the 48-token tile (3 MMA token tiles per warp; J-us at m 33..48 sit 0.1..3.1 above the m <= 32 fit:
                     # qkv / o lose to mc there, pooler / unpooler win by 1.0-1.5; work_small/logs/calib_t48.log)
S2_T_WSK = 0.05      # s2: each k warp beyond 2 (one more partial per row in the smem reduction; (32,4,1,4,1) vs (32,2,2,2,2)
                     # at o / unpooler m 17..32: +0.04..+0.35 J-us, work_small/logs/s2_dev7*.log)


S2_CG_SRC = r"""
// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV
// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of
// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are
// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).
// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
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


"""
CG_ROWS = 2
CG_NTH = (64, 128, 256, 512)   # threads per CTA; every thread owns 16 k of both rows: K = 16 NTH (all loads in flight)
CG_T0 = 2.56          # cg: launch + one DRAM round trip + the block reduction (J-us, fitted on qkv / o / pooler / slice)
CG_US_MB = 0.2136     # cg: us per MB of 12-bit weights (~4.7 TB/s: every byte requested at t = 0)
CG_OFS = 0.30         # cg: J-us -> this file's cost scale (as S2_OFS)


def cost_cg(ci, N, Kp, m):
    """cg: one token only (CUDA-core FMAs), K = 16 NTH, N % 2 == 0."""
    if m != 1 or Kp != 16 * CG_NTH[ci] or N % CG_ROWS:
        return None
    return CG_T0 + CG_US_MB * N * Kp * 1.5 / 1e6 + CG_OFS


def cg_compress(w, rows_per_cta):
    """Row-major 12-bit planes for cgemv (lossless; escapes corrected exactly from a per-CTA table)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _s2_exponent_window(e71)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = _s2_escapes(e71, base)
    if int(esc.sum()) > n * k // S2_MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)          # row-major order
    dec = ((((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool(((dec + delta) == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)   # the original BF16 weights; the kernel forms the correction
    return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * S2_BASE4_REPLICATE}


def pack_cg(w):
    cg = cg_compress(w.contiguous(), CG_ROWS)
    if cg is None:
        return None
    cg["N"] = w.shape[0]
    return cg


def cost_s2(ci, N, Kp, m, sms, occ):
    """s2 for 9 <= m <= 48: weight stream bound by HBM or by the busy CTAs, plus the tensor work of a padded token tile."""
    R, NT, NWR, WSK, UPW, NACC, CL, ring_kb = S2_GEOMS[ci]
    if not 9 <= m <= 48 or N % R or Kp % (WSK * UPW * 64 * CL):
        return None
    tokr = _s2_tokr(m)
    nb = occ.get((ci, tokr), [0])[0]
    if nb <= 0:
        return None
    nstage, _ = _s2_stages(S2_GEOMS[ci], tokr)
    ctas = N // R
    waves = -(-ctas // (nb * sms))
    act = min(ctas, nb * sms)
    f = min(1.0, act * S2_BW_SM / 4400.0)
    gflop = 2.0 * tokr * N * Kp / max(1, min(ctas, sms)) / 1e9
    t = S2_T0 + (S2_US_MB * N * Kp * 1.5 / 1e6 / f + S2_US_GF * gflop + S2_SHALLOW * (nstage <= 2)) * waves
    return t + S2_OFS + S2_T48 * (tokr == 48) + S2_T_WSK * max(0, WSK - 2)


# ---------------------------------------------------------------------------------------------------------- dd engine
# 12-bit register-stream GEMV for m <= 16 (see CREDITS: Nathen Fernandes's decodediet kernel, MIT). One CTA = 8 warps =
# WR row warps x WK k warps, 16 rows per row warp, KU = K / (64 WK) units per warp: 2 in registers + 2 cp.async stages,
# a shared-memory reduction over the k warps, no cluster. N, K and the geometry are compile-time constants of the
# instance (generated in prepare from the weight shapes).
dd_decodediet_CPSSM_ESC_CAP = 32

dd_decodediet_CPSSM_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'

dd_decodediet_CPSSM_CUDA_TEMPLATE = '\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <algorithm>\n#include <type_traits>\n#include <cooperative_groups.h>\n\n#define CPSSD __device__ __forceinline__\n\nCPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {\n  int4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"\n               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nCPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n\nCPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {\n  uint32_t v;\n  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));\n  return v;\n}\n\nCPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));\n  return d;\n}\n\nCPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n\n// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.\nCPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {\n  uint32_t rotated;\n  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));\n  const uint32_t low_high = (C & 0x87878787u) + T0;\n  const uint32_t high_high = (rotated & 0x87878787u) + T0;\n  a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);\n  a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);\n  a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);\n  a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);\n}\n\n__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }\n\n// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.\nCPSSD void dd_cap2_b_cpssm_order_point(int m, void* p) {\n  uint32_t t;\n  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));\n  if ((t & (uint32_t)m) == 0x7fffffffu) dd_cap2_b_cpssm_never(p);\n}\n\nCPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n\nCPSSD uint32_t dd_cap2_b_cpssm_rank() {\n  uint32_t r;\n  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));\n  return r;\n}\n\nCPSSD uint32_t dd_cap2_b_cpssm_mapa(uint32_t a, uint32_t rank) {\n  uint32_t d;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));\n  return d;\n}\n\nCPSSD void dd_cap2_b_cpssm_mbar_init(uint32_t bar, uint32_t count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");\n}\n\nCPSSD void dd_cap2_b_cpssm_mbar_expect(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");\n}\n\nCPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }\nCPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }\nCPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }\n\nCPSSD void dd_cap2_b_cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");\n}\n\nCPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"\n               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");\n  return ok != 0;\n}\n\nCPSSD uint64_t dd_cap2_b_cpssm_gtime() {\n  uint64_t t;\n  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n  return t;\n}\n\n// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.\nCPSSD void dd_cap2_b_cpssm_wait_bar(uint32_t bar) {\n  if (dd_cap2_b_cpssm_mbar_try(bar)) return;\n  const uint64_t t0 = dd_cap2_b_cpssm_gtime();\n  while (!dd_cap2_b_cpssm_mbar_try(bar))\n    if (dd_cap2_b_cpssm_gtime() - t0 > 20000000ull) __trap();\n}\n\nCPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }\n\nCPSSD float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o) {\n  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),\n                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));\n}\n\nCPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }\nCPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }\n\ntemplate <int FMT> struct CpsSmFmt;\ntemplate <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };\ntemplate <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };\ntemplate <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };\ntemplate <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };\n\ntemplate <int FMT>\nCPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,\n                   uint32_t U0, uint32_t U1) {\n  if constexpr (FMT == 0 || FMT == 2) {\n#pragma unroll\n    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {\n      A[4 * l + 0] = (uint32_t)w[l].x;\n      A[4 * l + 1] = (uint32_t)w[l].y;\n      A[4 * l + 2] = (uint32_t)w[l].z;\n      A[4 * l + 3] = (uint32_t)w[l].w;\n    }\n  } else {\n#pragma unroll\n    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {\n      const int4* u = w + 3 * h;\n      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;\n      dd_cap2_b_cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);\n      dd_cap2_b_cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);\n      dd_cap2_b_cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);\n      dd_cap2_b_cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);\n    }\n  }\n}\n\n// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte\'s exponent bits.\ntemplate <int NR>\nCPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {\n  const uint32_t reg = (e >> 8) & 31u;\n  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);\n#pragma unroll\n  for (int r = 0; r < NR; ++r)\n    if (reg == (uint32_t)r) A[r] ^= xr;\n}\n\n// Adjacent lanes read adjacent float4 slots, with each lane summing that slot\'s split-K partials.\ntemplate <class Emit>\nCPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {\n  for (int idx = tid; idx < NI; idx += nt) {\n    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);\n    emit(idx, v);\n  }\n}\n\n// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,\n// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB\n// straight-line code block at the end, 128 (with 4) no output stores.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>\n__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(\n    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,\n    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,\n    uint32_t U0, uint32_t U1) {\n  const int m = CM ? CM : m_arg;\n  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;\n  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;\n  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;\n  constexpr bool C12 = FMT == 1 || FMT == 3;\n  constexpr bool HILO = FMT >= 2;\n  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;\n  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;\n  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;\n  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;\n  OutT* out = reinterpret_cast<OutT*>(outp);\n  extern __shared__ __align__(16) unsigned char smem[];\n  __shared__ __align__(8) uint64_t s_bar;\n  const int rawbytes = CP * WR * WK * RT * NL * 512;\n  if constexpr (EMPTY) {\n    return;\n  } else {\n    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;\n    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;\n    const int S = CS ? CS : gridDim.y;\n    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;\n    const int G = GX * S * NW;\n    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;\n    const int rt0 = (blockIdx.x * WR + wr) * RT;\n    const int c0 = (blockIdx.y * WK + wk) * KU;\n    const int TV = min(4 * MT, (m + 1) >> 1);\n    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);\n    uint32_t rank = 0;\n    if constexpr (PUSH) {\n      rank = dd_cap2_b_cpssm_rank();\n      if (rank == 0 && tid == 0) {\n        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);\n        dd_cap2_b_cpssm_mbar_init(bar, 1);\n        dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);\n        dd_cap2_b_cpssm_fence_init();\n      }\n      dd_cap2_b_cpssm_cl_arrive();\n    }\n\n    uint32_t my_e = 0xFFFFFFFFu;\n    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);\n\n    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;\n    const size_t sstride = (size_t)G * (RT * NL * 32);\n    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;\n\n    int4* rawring = reinterpret_cast<int4*>(smem);\n    auto stage_weights = [&](int slot, int si) {\n      if constexpr (CP > 0) {\n        if (si < KU) {\n#pragma unroll\n          for (int j=0; j<RT; ++j)\n#pragma unroll\n            for (int l=0; l<NL; ++l) {\n              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);\n              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;\n              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");\n            }\n        }\n        asm volatile("cp.async.commit_group;" ::: "memory");\n      }\n    };\n#pragma unroll\n    for (int q=0; q<CP; ++q) stage_weights(q,q);\n    int4 w[ST][RT][NL];\n    uint4 xv[ST][MT][2];\n    auto load = [&](int slot, int s) {\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);\n      if constexpr (!NOX && !RO) {\n#pragma unroll\n        for (int n = 0; n < MT; ++n) {\n          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;\n          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);\n          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);\n        }\n      }\n    };\n#pragma unroll\n    for (int s = 0; s < ST; ++s) load(s, s);\n    dd_cap2_b_cpssm_order_point(m, outp);\n\n    float acc[NA][RT][MT][4];\n#pragma unroll\n    for (int h = 0; h < NA; ++h)\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;\n    uint32_t fold = 0;\n    uint32_t nxt = 0xFFFFFFFFu;\n    int ep = 0;\n    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);\n\n#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {\n#pragma unroll\n      for (int s = 0; s < ST; ++s) {\n        const int si = i + s;\n        if (ST == 3 && si >= KU) break;\n        if constexpr (RO) {\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int l = 0; l < NL; ++l)\n              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);\n          if (si + ST < KU) load(s, si + ST);\n          dd_cap2_b_cpssm_order_point(m, outp);\n        } else {\n          if constexpr (CP > 0) {\n            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");\n#pragma unroll\n            for (int j=0; j<RT; ++j)\n#pragma unroll\n              for (int l=0; l<NL; ++l) {\n                const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);\n                int4& v=w[s][j][l];\n                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");\n              }\n          }\n          uint32_t A[RT][NA * 16];\n#pragma unroll\n          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);\n          if constexpr (CP > 0) stage_weights(si%CP,si+CP);\n          uint32_t b[MT][8];\n#pragma unroll\n          for (int n = 0; n < MT; ++n) {\n            if constexpr (NOX) {\n#pragma unroll\n              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;\n            } else {\n              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;\n              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;\n            }\n          }\n          if (si + ST < KU) load(s, si + ST);\n          dd_cap2_b_cpssm_order_point(m, outp);\n          if constexpr (C12) {\n#pragma unroll\n            for (int j = 0; j < RT; ++j) {\n              const uint32_t useq = (uint32_t)(si * RT + j);\n              if ((nxt >> 18) == useq) {\n                do {\n                  if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);\n                  ++ep;\n                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;\n                } while ((nxt >> 18) == useq);\n              }\n            }\n          }\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n#pragma unroll\n              for (int q = 0; q < 4; ++q) {\n                if constexpr (NOMMA) {\n#pragma unroll\n                  for (int h = 0; h < NA; ++h)\n                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^\n                            A[j][16 * h + 4 * q + 3];\n                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];\n                } else {\n                  dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);\n                  if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);\n                }\n              }\n        }\n      }\n    }\n\n    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");\n    if constexpr (RO) {\n      if constexpr (RO_CODE) {\n        if (warp == 0) {\n          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;\n          const uint32_t k = (uint32_t)m | 1u;\n#pragma unroll\n          for (int q = 0; q < 64; ++q)\n            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"\n                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));\n          fold = a ^ b ^ c ^ d;\n        }\n      }\n      if constexpr (RO_STORE) {\n        if ((lane & 3) == 0)\n          dd_cap2_b_cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));\n      } else {\n        if (fold == 0x9e3779b9u) dd_cap2_b_cpssm_store(out, 1.f);\n      }\n      return;\n    } else {\n      float r[RT][MT][4];\n#pragma unroll\n      for (int j = 0; j < RT; ++j)\n#pragma unroll\n        for (int n = 0; n < MT; ++n)\n#pragma unroll\n          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];\n      if constexpr (NOMMA) {\n        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;\n      }\n\n      const int RB = WR * RT * 16;\n      const int row0 = blockIdx.x * RB;\n      if (NORED || (RED == 0 && WK == 1)) {\n#pragma unroll\n        for (int j = 0; j < RT; ++j)\n#pragma unroll\n          for (int n = 0; n < MT; ++n)\n#pragma unroll\n            for (int c = 0; c < 4; ++c) {\n              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);\n              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);\n              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)\n                dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);\n            }\n        return;\n      }\n      if constexpr (!NORED) {\n        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.\n        auto emit_full = [&](int idx, float4 v) {\n          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);\n            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);\n            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        auto emit_compact = [&](int idx, float4 v) {\n          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;\n          const float vv[4] = {v.x, v.y, v.z, v.w};\n#pragma unroll\n          for (int c = 0; c < 4; ++c) {\n            const int tok = 2 * t + (c & 1);\n            const int row = row0 + tile * 16 + g + 8 * (c >> 1);\n            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);\n          }\n        };\n        if constexpr (RED == 0 || RED == 1) {\n          float4* part = reinterpret_cast<float4*>(smem + rawbytes);\n          const int NI = WR * RT * MT * 32;\n#pragma unroll\n          for (int j = 0; j < RT; ++j)\n#pragma unroll\n            for (int n = 0; n < MT; ++n)\n              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =\n                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n          __syncthreads();\n          if constexpr (RED == 0) {\n            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);\n          } else {\n            float4* csum = part + (size_t)NW * RT * MT * 32;\n            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });\n            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();\n            cl.sync();\n            const int rk = (int)cl.block_rank();\n            const int per = (NI + S - 1) / S;\n            const int e1 = min(NI, (rk + 1) * per);\n            for (int idx = rk * per + tid; idx < e1; idx += nt) {\n              float4 v = *cl.map_shared_rank(csum + idx, 0);\n              for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));\n              emit_full(idx, v);\n            }\n            cl.sync();\n          }\n        } else {\n          const int NIc = WR * RT * TV * 8;\n          const int t = lane & 3, g = lane >> 2;\n          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);\n          // The leader\'s own partials use plain shared stores; only remote CTAs push with st.async.\n          if constexpr (RED == 2) {\n            dd_cap2_b_cpssm_cl_wait();\n            if (t < TV) {\n              const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n) {\n                  const int tn = n * 4 + t;\n                  if (tn < TV) {\n                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;\n                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;\n                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n                    if (rank == 0) *dst = v;\n                    else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);\n                  }\n                }\n            }\n            if (rank != 0) return;\n            __syncthreads();\n            dd_cap2_b_cpssm_wait_bar(bar);\n            dd_cap2_b_cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);\n          } else {\n            float4* part = recv + (size_t)S * NIc;\n            if (t < TV) {\n#pragma unroll\n              for (int j = 0; j < RT; ++j)\n#pragma unroll\n                for (int n = 0; n < MT; ++n)\n                  if (n * 4 + t < TV)\n                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =\n                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);\n            }\n            __syncthreads();\n            dd_cap2_b_cpssm_cl_wait();\n            const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);\n            dd_cap2_b_cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {\n              float4* dst = recv + (size_t)rank * NIc + idx;\n              if (rank == 0) *dst = v;\n              else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);\n            });\n            if (rank != 0) return;\n            __syncthreads();\n            dd_cap2_b_cpssm_wait_bar(bar);\n            dd_cap2_b_cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);\n          }\n        }\n      }\n    }\n  }\n}\n\nstatic int dd_cap2_b_cpssm_smem_optin() {\n  static int v = -1;\n  if (v < 0) {\n    int dev = 0;\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n  }\n  return v;\n}\n\n// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.\ntemplate <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>\nstatic int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;\n  const int policy = query / 100;\n  query %= 100;\n  if (query == 2) {\n    cudaFuncAttributes fa;\n    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;\n    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);\n  }\n  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;\n  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;\n  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;\n  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;\n  if (N % RB) return -2;\n  if ((int64_t)S * WK * KU * 64 != K) return -3;\n  if ((ST != 3 && KU % ST) || KU < ST) return -4;\n  if (m < 1 || m > MT * 8) return -5;\n  const bool cl = RED != 0;\n  if (!cl && S != 1) return -9;\n  if (cl && (S < 2 || S > 16)) return -9;\n  const int TV = std::min(4 * MT, (m + 1) / 2);\n  size_t sm = 0;\n  if (!(DIAG & 28)) {\n    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;\n    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;\n    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;\n    else sm = (size_t)(S + WK) * WR * RT * TV * 128;\n  }\n  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;\n  static int max_dyn = -1;\n  if (max_dyn < 0) {\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);\n    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  }\n  if ((int64_t)sm > max_dyn) return -6;\n  cudaLaunchConfig_t lc = {};\n  cudaLaunchAttribute at[2];\n  lc.gridDim = dim3(N / RB, S, 1);\n  lc.blockDim = dim3(nt, 1, 1);\n  lc.dynamicSmemBytes = sm;\n  lc.stream = (cudaStream_t)stream;\n  if (cl) {\n    at[0].id = cudaLaunchAttributeClusterDimension;\n    at[0].val.clusterDim.x = 1;\n    at[0].val.clusterDim.y = S;\n    at[0].val.clusterDim.z = 1;\n    lc.attrs = at;\n    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;\n    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);\n    lc.numAttrs = 2;\n  }\n  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }\n  if (query == 4) return (int)sm;\n  if (query == 1) {\n    int v = 0;\n    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)\n                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);\n    cudaGetLastError();\n    return e == cudaSuccess ? v : -11;\n  }\n  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),\n                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,\n                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),\n                     (uint32_t)((uint64_t)u01 >> 32));\n  return cudaGetLastError() == cudaSuccess ? 0 : -8;\n}\n\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query) {\n  switch (inst) {\n@@CASES@@\n    default: return -99;\n  }\n}\n'

def dd_decodediet_cpstage___to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def dd_decodediet_cpstage___to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)


def dd_decodediet_dd_cap2_b_cpssm_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    (n, k) = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)


def dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v):
    (r, c) = v.shape[:2]
    words = dd_decodediet_cpstage___to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)


def dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    (r, c) = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = dd_decodediet_cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    (er, ec, el, ev) = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))


def dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc):
    """Inverse of dd_cap2_b_cpssm_c12_bytes, used to prove the packing is exact."""
    (r, c) = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    (er, ec, el, ev, xor7) = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val


def dd_decodediet_dd_cap2_b_cpssm_table(base):
    return base * 16843009


def dd_decodediet_dd_cap2_b_cpssm_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [dd_decodediet_dd_cap2_b_cpssm_units(hi), dd_decodediet_dd_cap2_b_cpssm_units(lo)]
    else:
        mats = [dd_decodediet_dd_cap2_b_cpssm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([dd_decodediet_dd_cap2_b_cpssm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    (parts, tabs, escs) = ([], [], [])
    for (h, v) in enumerate(mats):
        (data, base, esc) = dd_decodediet_dd_cap2_b_cpssm_c12_bytes(v)
        if not torch.equal(dd_decodediet_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(dd_decodediet_dd_cap2_b_cpssm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}


def dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)


def dd_decodediet_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    (R, C, B) = data.shape
    geo = dd_decodediet_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    (gx, nw, G) = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    (cta, warp) = (gw // nw, gw % nw)
    (by, bx) = (cta // gx, cta % gx)
    (wri, wki) = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, dd_decodediet_CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        (er, ec, el, ev, x7, half) = pk['esc']
        (bx_e, rem) = (er // (wr * rt), er % (wr * rt))
        (wr_e, j_e) = (rem // rt, rem % rt)
        (by_e, rem2) = (ec // (wk * ku), ec % (wk * ku))
        (wk_e, s_e) = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > dd_decodediet_CPSSM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        (g_s, seq_s) = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = dd_decodediet_cpstage___to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}


def dd_decodediet_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    (wr, wk, ku, s) = cfg
    (m, k) = x.shape
    return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)




DD_GEOMS = [(2, 4), (1, 8), (4, 2)]   # (WR row warps, WK k warps): 8 warps per CTA (ties: the listing order)
_DD_INST = []
_DD_EXT = None


def _dd_inst(mt, n, k, wr, wk):
    return (1, mt, 1, 2, 0, 0, 256, 0, n, k, wr, wk, k // (64 * wk), 1, 2)


def _dd_build(shapes, sms):
    """Compile one instance per (token tile, matrix shape, geometry) that cost_dd may pick."""
    global _DD_EXT
    for n, k in shapes:
        for mt in (2,):   # m 9..16 only: at m <= 8 the baked sk instances tie or win (calib_nodd8.log)
            for wr, wk in DD_GEOMS:
                if _dd_feasible(n, k, wr, wk, sms):
                    inst = _dd_inst(mt, n, k, wr, wk)
                    if inst not in _DD_INST:
                        _DD_INST.append(inst)
    prefix = "dd_cap2_b_cpssm_"
    cases = [f"case {i}: return {prefix}launch_t<{', '.join(map(str, inst))}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);"
             for i, inst in enumerate(_DD_INST)]
    src = dd_decodediet_CPSSM_CUDA_TEMPLATE.replace("@@CASES@@", "\n".join(cases))
    _DD_EXT = load_inline("okc_bf16_proj_dd_" + str(abs(hash(src)) % 10 ** 12), cpp_sources=dd_decodediet_CPSSM_CPP,
                          cuda_sources=src, functions=[prefix + "launch"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], no_implicit_headers=True,
                          with_pytorch_error_handling=False, verbose=False)


def _dd_feasible(n, k, wr, wk, sms):
    ku = k // (64 * wk) if k % (64 * wk) == 0 else 0
    return ku >= 2 and ku % 2 == 0 and n % (16 * wr) == 0 and n // (16 * wr) >= sms


DD_T0 = 2.20          # dd: launch + ramp + reduction (J-us; fitted on pooler / unpooler / o / slice / qkv at m 8 and 16)
DD_T_MT = 0.24        # dd: the second n8 token tile (m 9..16)
DD_BW = 4.4e6         # dd: bytes / us of HBM
DD_BW_SM = 3.45e4     # dd: bytes / us one SM's CTAs pull (the per-SM stream rate of 8 warps x 4 units in flight)
DD_T_WARP = 0.96      # dd: each warp's prologue (escape list, first loads) and reduction, amortized over its KU units
DD_OFS = 0.30         # dd: J-us -> this file's cost scale (as S2_OFS)


def cost_dd(wr, wk, N, Kp, m, sms):
    """dd: the larger of the HBM stream and the busiest SM's stream (ceil(CTAs / SMs) CTAs of WR x 16 rows).
    Domain m 9..16: at m <= 8 the baked sk instances (SK_BAKED) are as fast on pooler (13.9-14.05 J-us both) and
    0.4-0.5 J-us faster on o (5.4-5.5 vs 5.8-6.0; work_small/logs/calib_nodd8.log)."""
    if m <= 8 or m > 16 or not _dd_feasible(N, Kp, wr, wk, sms) or _dd_inst(1 if m <= 8 else 2, N, Kp, wr, wk) not in _DD_INST:
        return None
    ctas = N // (16 * wr)
    ku = Kp // (64 * wk)
    t = DD_T0 + DD_T_MT * (m > 8) + DD_T_WARP / ku + max(N * Kp * 1.5 / DD_BW, -(-ctas // sms) * 16 * wr * Kp * 1.5 / DD_BW_SM)
    return t + DD_OFS


def pack_dd(w, wr, wk):
    pk = dd_decodediet_dd_cap2_b_cpssm_pack_format(w.contiguous(), 1)
    if pk is None:
        return None
    k = w.shape[1]
    sp = dd_decodediet_dd_cap2_b_cpssm_stream(pk, 1, wr, wk, k // (64 * wk), 1)
    if sp is None:
        return None
    sp.update(N=w.shape[0], K=k, WR=wr, WK=wk, KU=k // (64 * wk))
    return sp


_LT_EXT = None


def _lt_ext():
    global _LT_EXT
    if _LT_EXT is None:
        _LT_EXT = load_inline("okc_bf16_proj_lt1", cpp_sources=LT_CPP, functions=["lt_check", "lt_run"], with_cuda=True,
                              extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-l:libcublasLt.so.13"], verbose=False)
    return _LT_EXT


# ---------------------------------------------------------------------------------------------------------- packing
EXP_WINDOW = 8
ESC_CAP = 32


def _frag_units_perm(w):
    """W [N, K] -> [N/16, K/64, 32 lanes, 32 weights], A-fragment order with k permuted inside the 64-k unit:
    lane (g, c) weight v = 8 j + 2 a + p (k-step j, register a = 2 h + hr) is W[8 hr + g][16 c + 4 j + 2 h + p]."""
    n, k = w.shape
    t = w.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)       # [G, hr, g, U, c, j, h, p]
    return t.permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)


def _frag_units_natural(w):
    """Same fragment order with natural k: v = 8 j + 2 a + p is W[8 hr + g][16 j + 8 h + 2 c + p]."""
    n, k = w.shape
    t = w.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2)       # [G, hr, g, U, j, h, c, p]
    return t.permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(n // 16, k // 64, 32, 32)


def _window(e71):
    hist = torch.bincount(e71.flatten().long(), minlength=128)
    cs = torch.cat([torch.zeros(1, dtype=hist.dtype, device=hist.device), hist.cumsum(0)])
    return int((cs[EXP_WINDOW:] - cs[:-EXP_WINDOW]).argmax())


def _pack_c12(fu):
    """[G, U, 32, 32] BF16 fragments -> (packed [G, U, 1536] uint8, base4, escapes [E, 4] (g, u, lane, v), xor7 [E]).
    Lossless: low byte raw; 4-bit code = sign << 3 | (exponent bits 7..1 - base) clamped to the window; weights outside
    the window are exact after XOR-ing xor7 into their decoded exponent bits."""
    bits = fu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base = _window(e71)
    o = (e71 - base).clamp(0, EXP_WINDOW - 1)
    esc = (e71 < base) | (e71 > base + EXP_WINDOW - 1)
    G, U = fu.shape[0], fu.shape[1]
    lowb = low.to(torch.uint8)
    # code word per 8 weights: offset o_v at bit NIB[v], sign at bit POS[v] (decode8: one AND per 4 weights)
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=fu.device, dtype=torch.int64)
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=fu.device, dtype=torch.int64)
    word = ((o.view(G, U, 32, 4, 8).long() << nib) | (sign.view(G, U, 32, 4, 8).long() << pos)).sum(-1)   # [G, U, 32, 4]
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    codes = word.contiguous().view(torch.uint8).view(G, U, 32, 16)
    packed = torch.stack([lowb[..., 0:16], lowb[..., 16:32], codes], dim=2).reshape(G, U, 1536).contiguous()
    idx = esc.nonzero()
    xor7 = (e71[esc] ^ (base + o[esc])) & 0x7F
    dec_hi = (sign << 7) | (base + o)
    fixed = dec_hi.clone()
    fixed[esc] ^= xor7
    if not bool((((fixed << 8) | low) == bits).all()):
        raise ValueError("12-bit packing is not exact")
    return packed, base * 0x01010101, idx, xor7


def _pack_bf16(fu):
    G, U = fu.shape[0], fu.shape[1]
    return fu.contiguous().view(G, U, 32, 4, 8).permute(0, 1, 3, 2, 4).contiguous().view(torch.uint8).reshape(G, U, 2048)


def _pad_rows(w, Np):
    """Rows N..Np-1 repeat real rows (their outputs are discarded), so padding never adds escapes."""
    N = w.shape[0]
    if Np == N:
        return w.contiguous()
    out = torch.empty(Np, w.shape[1], dtype=w.dtype, device=w.device)
    out[:N] = w
    reps = -(-(Np - N) // N)
    out[N:] = w.repeat(reps, 1)[:Np - N]
    return out


def _esc_lists(lst, ent, nl):
    """Escape entries -> [nl][32] int32 lists sorted by entry (the unit sequence is in the high bits)."""
    dev = ent.device
    counts = torch.bincount(lst, minlength=nl)
    maxc = int(counts.max()) if counts.numel() else 0
    if maxc > ESC_CAP:
        raise ValueError(f"too many escapes in one list ({maxc})")
    tab = torch.full((max(nl, 1), ESC_CAP), -1, dtype=torch.int64, device=dev)
    if ent.numel():
        order = torch.argsort(lst * (1 << 32) + ent)
        wl, en = lst[order], ent[order]
        start = torch.zeros(nl + 1, dtype=torch.long, device=dev)
        start[1:] = torch.cumsum(counts, 0)
        slot = torch.arange(wl.numel(), device=dev) - start[wl]
        tab[wl, slot] = en
    tab = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab)
    return tab.to(torch.int32).contiguous()


def _parts(w):
    return list(w) if isinstance(w, (list, tuple)) else [w]


def pack_sk(w, Kx, cfg):
    """sk stream for config cfg. Register stream: [iter][cta][rank][warp][1536 or 2048 B]; bulk: [cta][rank][warp][iter]."""
    MT, NWR, WK, RW, P, FMT, S, F32, QB = cfg
    parts = _parts(w)
    N = parts[0].shape[0]
    R16 = NWR * RW * 16
    ncta = -(-N // R16)
    Np = ncta * R16
    packs, bases, idxs, xors = [], [], [], []
    U_off = 0
    for pw in parts:
        fu = _frag_units_perm(_pad_rows(pw, Np))
        if FMT == 1:
            pk, b4, idx, x7 = _pack_c12(fu)
            idx = idx.clone()
            idx[:, 1] += U_off
            idxs.append(idx); xors.append(x7); bases.append(b4)
        else:
            pk = _pack_bf16(fu)
            bases.append(0)
        packs.append(pk)
        U_off += fu.shape[1]
    packed = torch.cat(packs, dim=1)
    G, U, UB = packed.shape
    UK = U // S
    ITER = UK // WK
    dev = packed.device
    ar = lambda v: torch.arange(v, device=dev)
    it = ar(ITER).view(-1, 1, 1, 1, 1, 1)
    cta = ar(ncta).view(1, -1, 1, 1, 1, 1)
    rank = ar(S).view(1, 1, -1, 1, 1, 1)
    wr = ar(NWR).view(1, 1, 1, -1, 1, 1)
    wk = ar(WK).view(1, 1, 1, 1, -1, 1)
    rw = ar(RW).view(1, 1, 1, 1, 1, -1)
    g = cta * (NWR * RW) + wr * RW + rw
    u = rank * UK + it * WK + wk
    g, u = torch.broadcast_tensors(g, u)
    if 0 < QB < 1000:
        g, u = g.permute(1, 2, 3, 4, 0, 5), u.permute(1, 2, 3, 4, 0, 5)
    stream = packed[g, u].contiguous()
    NW = NWR * WK
    if FMT == 1:
        idx = torch.cat(idxs)
        x7 = torch.cat(xors)
        eg, eu, lane, v = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
        ecta, gl = eg // (NWR * RW), eg % (NWR * RW)
        ewr, erw = gl // RW, gl % RW
        erank, ul = eu // UK, eu % UK
        eit, ewk = ul // WK, ul % WK
        q = eit * RW + erw
        lst = (ecta * S + erank) * NW + ewr * WK + ewk
        ent = (q << 18) | (lane << 13) | ((v // 2) << 8) | ((v % 2) << 7) | x7
        esc = _esc_lists(lst, ent, ncta * S * NW)
    else:
        esc = torch.full((1, ESC_CAP), -1, dtype=torch.int32, device=dev)
    return {"w": stream, "esc": esc, "b0": bases[0], "b1": bases[-1], "N": N, "Kx": Kx, "Kc": UK * 64, "grid": ncta * S}


def pack_wg(w, Kx, cfg):
    """wg stream. WF 0: [i][cta][wg][warp][1536 B] natural-k fragment units; WF 1: the BF16 matrix [Np, K'] (TMA)."""
    WF, NR, KW, BN, NST, S, F32, AUX = cfg[:8]
    parts = _parts(w)
    N = parts[0].shape[0]
    R = NR * 64
    ncr = -(-N // R)
    Np = ncr * R
    dev = parts[0].device
    if WF == 1:
        if F32:   # router: rows stacked per 64-row block as [32 hi rows | the same 32 lo rows], K = 8192
            hi, lo = parts
            Nr = -(-N // 32) * 32
            hp, lp = _pad_rows(hi, Nr), _pad_rows(lo, Nr)
            wcat = torch.stack([hp.view(Nr // 32, 32, -1), lp.view(Nr // 32, 32, -1)], dim=1).reshape(2 * Nr, -1)
            ncr = -(-(2 * Nr) // R)
            wcat = _pad_rows(wcat, ncr * R).contiguous()
        else:
            wcat = torch.cat([_pad_rows(pw, Np) for pw in parts], dim=1).contiguous()
        Ut = wcat.shape[1] // 64
        return {"w": wcat, "esc": torch.full((1, ESC_CAP), -1, dtype=torch.int32, device=dev), "b0": 0, "b1": 0, "N": N,
                "Kx": Kx, "Kc": 0, "Ut": Ut, "grid": ncr * S}
    packs, bases, idxs, xors = [], [], [], []
    U_off = 0
    for pw in parts:
        fu = _frag_units_natural(_pad_rows(pw, Np))
        pk, b4, idx, x7 = _pack_c12(fu)
        idx = idx.clone()
        idx[:, 1] += U_off
        packs.append(pk); bases.append(b4); idxs.append(idx); xors.append(x7)
        U_off += fu.shape[1]
    if len(parts) > 1 and bases[0] != bases[-1]:
        raise ValueError("one window base per matrix")
    packed = torch.cat(packs, dim=1)
    G, U, _ = packed.shape
    NWG = NR * KW
    # rank r owns unit groups [r Gk / S, (r + 1) Gk / S) of Gk = U / KW groups; warpgroup kw of the rank takes the
    # contiguous units [u0 + kw NU_r, u0 + (kw + 1) NU_r), u0 = KW p0
    KS = cfg[8] if len(cfg) > 8 else 1
    Gk = U // KW
    p0 = torch.tensor([r * Gk // S for r in range(S + 1)], device=dev)
    nu = p0[1:] - p0[:-1]
    if bool((nu % KS).any()):
        raise ValueError("units per rank must be a multiple of KS")
    NUm = int(nu.max()) // KS
    ar = lambda v: torch.arange(v, device=dev)
    i_ = ar(NUm).view(-1, 1, 1, 1, 1, 1, 1)
    cr = ar(ncr).view(1, -1, 1, 1, 1, 1, 1)
    rk = ar(S).view(1, 1, -1, 1, 1, 1, 1)
    nr = ar(NR).view(1, 1, 1, -1, 1, 1, 1)
    kw = ar(KW).view(1, 1, 1, 1, -1, 1, 1)
    wq = ar(4).view(1, 1, 1, 1, 1, -1, 1)
    us = ar(KS).view(1, 1, 1, 1, 1, 1, -1)
    grp = cr * NR * 4 + nr * 4 + wq
    nur = nu[rk]
    unit = p0[rk] * KW + kw * nur + torch.minimum(i_ * KS + us, nur - 1)
    grp, unit = torch.broadcast_tensors(grp, unit)
    stream = packed[grp, unit].contiguous()          # [i < NU_max][cta][wg][wq][KS][1536]; slots past NU_r unused
    idx = torch.cat(idxs)
    x7 = torch.cat(xors)
    g_, u_, lane, v = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
    e_cr, rem = g_ // (NR * 4), g_ % (NR * 4)
    e_nr, e_wq = rem // 4, rem % 4
    e_rk = torch.searchsorted(p0[1:] * KW, u_, right=True)
    e_off = u_ - p0[e_rk] * KW
    e_kw, e_i = e_off // nu[e_rk], e_off % nu[e_rk]
    lst = (e_cr * S + e_rk) * (NWG * 4) + (e_nr * KW + e_kw) * 4 + e_wq
    ent = (e_i << 18) | (lane << 13) | ((v // 2) << 8) | ((v % 2) << 7) | x7
    esc = _esc_lists(lst, ent, ncr * S * NWG * 4)
    return {"w": stream, "esc": esc, "b0": bases[0], "b1": bases[-1], "N": N, "Kx": Kx, "Kc": 0, "Ut": U,
            "grid": ncr * S}


# ---------------------------------------------------------------------------------------------------------- cost model
# Calibrated on this GPU class (H200: ~3.3 TB/s effective weight streaming, ~1 us per dependent memory round trip,
# ~2.5 us of launch + ramp + epilogue). Times in us.
BW = 4.8e+06          # bytes / us, HBM weight streaming (fitted)
T_FIXED = 4.315      # launch + ramp + epilogue
T_ROUND = 0.6873      # one dependent memory round trip of a warp's weight stream
T_CLUSTER = 0.207    # K split over a cluster (DSMEM reduction)
T_WARPRED = 0.04891    # K split over the warps of a CTA (smem reduction)
TC_RS = 5.717e+08      # flops / us, register-sourced wgmma with in-register 12-bit decode
TC_SS = 9.5e+08      # flops / us, SS wgmma (never the binding term in practice: the x / weight traffic is)
WARPS_TO_SATURATE = 4.332   # resident warps per SM needed to keep the weight stream at full rate
BW_SM = 9.852e+04      # bytes / us one SM pulls from HBM
ING = 7.41e+05        # bytes / us one SM ingests by TMA / bulk copies (weights + x tiles)
# (constants fitted to minimize the regret of the configuration choice on timing sweeps of this GPU class; work_solo/fit.py)


def _occupancy(kind, ci, x_like, out_like):
    """(max co-resident clusters, smem bytes, regs, local bytes) for a compiled config."""
    res = torch.zeros(4, dtype=torch.int64)
    dummy = torch.empty(1, dtype=torch.int32, device=x_like.device)
    if kind == "sk":
        _ext().sk_run(ci, dummy, dummy, x_like, out_like, 16, 64, 64, 0, 0, 48, res)
    else:
        _ext().wg_run(ci, dummy, dummy, x_like, out_like, 16, 64, 64, 0, 0, 0, 48, _NOWS, _NOCNT, res)
    return [int(v) for v in res.tolist()]


def cost_sk(cfg, N, Kp, m, sms, occ, bpw):
    MT, NWR, WK, RW, P, FMT, S, F32, QB = cfg
    if m > MT * 8 or Kp % (S * WK * 64):
        return None
    if MT > 1 and not F32:   # BF16 layers at m > 8: x fragments from global per warp scale with the token tiles (iter 2:
        return None          # MT 2 / 4 +0.7..+5 J-us vs s2 / dd; qkv m16 (2,2,16) 10.93 vs s2 10.24, rq 10.10)
    G = -(-N // 16)
    U = Kp // 64
    Q = U // (S * WK)
    if Q < 1 or (0 < QB < 1000 and Q > QB) or (QB >= 1000 and Q != QB - 1000):
        return None
    ncl, smem = occ[0], occ[1]
    if ncl <= 0 or occ[3] > 0:
        return None
    ctas = -(-G // (NWR * RW)) * S
    waves = -(-ctas // (ncl * S))
    nw = NWR * WK
    resident = min(ctas, ncl * S) * nw
    active = min(sms, min(ctas, ncl * S))
    rounds = 1 if 0 < QB < 1000 else -(-Q // P)
    nbytes = -(-G // (NWR * RW)) * NWR * RW * 16 * Kp * bpw
    t_bw = nbytes / min(BW, active * BW_SM) * max(1.0, sms * WARPS_TO_SATURATE / resident)
    t = T_FIXED + max(t_bw, rounds * T_ROUND) * waves
    if S > 1:
        t += T_CLUSTER
    if WK > 1:
        t += T_WARPRED
    return t + T_MT * (MT - 1) - (SK_BAKE_GAIN if QB >= 1000 else 0.0)


def cost_wg(cfg, N, Kp, m, sms, occ, bpw_c12):
    WF, NR, KW, BN, NST, S, F32, AUX = cfg[:8]
    KS = cfg[8] if len(cfg) > 8 else 1
    GR = cfg[9] if len(cfg) > 9 else False
    if BN < min(m, 128) or (BN > 16 and BN // 2 >= m):
        return None
    if F32:      # router: hi | lo stacked as rows
        N, Kp = 2 * N, Kp // 2
    U = Kp // 64
    if U % KW or U // KW < S:
        return None
    if KS > 1 and (any(((r + 1) * (U // KW) // S - r * (U // KW) // S) % KS for r in range(S))):
        return None
    ncl = occ[0]
    if ncl <= 0 or occ[3] > 0:
        return None
    tiles = -(-m // BN)
    rt = -(-N // (NR * 64))
    ctas = rt * S * tiles
    cap = ncl if GR else ncl * S
    waves = -(-ctas // cap)
    if GR and waves > 1:      # the split-K arrival wait needs every CTA resident
        return None
    active = min(ctas, cap)
    bpw = bpw_c12 if WF in (0, 3) else 2.0
    nbytes = rt * NR * 64 * Kp * bpw
    flops = 2.0 * BN * tiles * N * Kp
    # shared-memory bytes per clock at the full tensor rate (4096 flop / clk / SM): x (B) reads, weight tile writes and
    # reads (A), x tile writes; above 128 B / clk the tensor pipe waits on shared memory
    BNW = BN // (AUX if WF == 1 else 1)
    smem_bpc = 64.0 + (2.0 if WF == 1 else 1.5) * 4096 / BNW + 4096.0 / (NR * 64)
    tc = (TC_RS if WF in (0, 3) else TC_SS) * min(1.0, 128.0 / smem_bpc)
    frac = min(1.0, active / sms)
    ingest = ((NR * 64 * bpw if WF != 3 else 0) + BN * 2.0) * Kp / S    # one CTA's TMA / bulk bytes (weight + x)
    ring = -(-(U // (KW * KS * S)) // NST) * T_RING     # each (partial) ring refill waits one weight round trip
    t = T_FIXED + max(nbytes / BW / frac, flops / tc / frac, ingest / ING, ring) * waves
    if S > 1:
        t += (T_GRED if GR else T_CLUSTER) * (1 + BN / 128)
    if KW > 1:
        t += T_WARPRED * (1 + BN / 128)
    return t


T_RING = 2.383        # one round trip of the weight ring (TMA / bulk copy from HBM)
T_GRED = 1.919       # split K over independent CTAs: partials through L2 + arrival wait
T_RK = 6.276          # rk: launch + in-kernel clear + grid counter + FP32 adds of the partial tiles (latency-bound)
T_MT = 0.3274          # sk: each extra 8-token tile (x fragments from L1, mma)


CB_T0 = 3.319         # cuBLAS (SGLang's path): launch + ramp
CB_TK = 1.389         # per 1024 of K (cuBLAS's serial k loop at these widths)
CB_BW = 4.8e+06       # bytes / us of BF16 weights
CB_TC = 7.197e+06       # flops / us per SM


def cost_cb(N, Kp, m, sms):
    """cuBLAS on the BF16 weights (the baseline's own GEMM): a candidate like any other engine."""
    return CB_T0 + CB_TK * Kp / 1024 + max(N * Kp * 2.0 / CB_BW, 2.0 * m * N * Kp / (CB_TC * sms))



# lt: one regular family of cuBLASLt's SM90 kernels (algo 66, "nvjet"): token tile 64, a tile height of `tm` weight
# rows, no cluster, no split-K, default schedule (custom option 0). Measured over tm = 16..768 and m = 64..1024 on the
# four BF16 layers (work_integrator/logs/menu3.json; fit: work_integrator/ltfit10.py, rms error 8%): in one wave of
# tiles the time is one SM's tile work (operand ingest vs tensor time) or the grid's weight stream, whichever binds.
# Only single-wave grids are candidates, and only token counts that 64 divides (a partial token tile is 1.3-2x
# slower). Tile heights that are multiples of 64 run on a transposed weight copy ([K, N], row-major descriptors,
# ~3% faster); others on W as given ([N, K]); other heights on the transposed copy are 1.5-2.5x slower.
LT_TILE_IDS = {16: 47, 24: 59, 32: 12, 40: 80, 48: 92, 56: 104, 64: 15, 72: 124, 80: 134, 88: 143, 96: 27, 104: 157,
               112: 164, 120: 170, 128: 18, 136: 178, 144: 183, 152: 188, 160: 193, 168: 196, 176: 200, 184: 204,
               192: 208, 200: 211, 208: 214, 216: 217, 224: 220, 232: 223, 240: 226, 248: 229, 256: 21, 320: 247,
               384: 263, 448: 272, 512: 25}       # cublasLtMatmulTile_t values of the <tm>x64 tiles (cuBLASLt 13.1)
LT_TILES = tuple(sorted(LT_TILE_IDS))
LT_T0, LT_ING, LT_TC, LT_BW, LT_L3, LT_P, LT_P2, LT_KX = 3.9809, 19.428, 7.2105, 4.8365, 0.97342, 2.6869, 30, 1.2213
LT_T_OFS = 1.04        # the lt fit uses the judge's replay-overhead convention; the other engines' constants the eval's
LT_WS_BYTES = 32 << 20
LT_TOK = 64            # token tile


def _lt_layout(tm):
    return 3 if tm % 64 == 0 else 1


def _lt_cfg(tm):
    # [ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE, CLUSTER_SHAPE]
    return [66, LT_TILE_IDS[tm], 1, 0, 0, 0, 35, 0, 2]   # stages 64xAUTO, cluster 1x1x1


def _lt_slots(sms):
    """Tiles cuBLASLt's nvjet kernels run in one wave: measured 128 on a 132-SM H200 (grids of 124-132 tiles run
    ~20-40% slower than 128); modelled as the SM count rounded down to the smallest GPC size (16 SMs)."""
    return max(16, sms // 16 * 16)


def cost_lt(tm, N, Kp, m, sms):
    if m % LT_TOK or N % tm:       # full tiles only (partial tiles in either dimension are irregular / slow)
        return None
    tiles = -(-N // tm) * (m // LT_TOK)
    if tiles > _lt_slots(sms):     # fitted on single-wave grids only
        return None
    ingest = 2.0 * (tm + LT_KX * LT_TOK) * Kp / (LT_ING * 1e4)   # one SM's W tile + x tile bytes / its ingest rate
    tensor = 2.0 * tm * LT_TOK * Kp / (LT_TC * 1e6)              # one SM's tensor work
    a = (ingest ** LT_P2 + tensor ** LT_P2) ** (1.0 / LT_P2)
    b = 2.0 * N * Kp / (LT_BW * 1e6)                            # the weight stream of the whole grid
    t = (a ** LT_P + b ** LT_P) ** (1.0 / LT_P)                 # smooth maxima (the terms overlap imperfectly)
    return LT_T0 + t * (LT_L3 if _lt_layout(tm) == 3 else 1.0) + LT_T_OFS


# ---------------------------------------------------------------------------------------------------------- mc engine
# mc (m 33..256, BF16): SS wgmma m64nBNk16 with 64 weight rows as the A operand and the whole token tile (BN <= 256, one
# tile per grid row) as B by TMA; the weights pre-packed in prepare() as contiguous, pre-swizzled 64-k unit tiles per
# CTA stream, each fetched by one 1-D bulk copy into an NST-deep ring (one producer warp). K split over an S-CTA
# cluster: the non-owned n-blocks of 8 tokens (round-robin ownership) are pushed with st.async into the owner's receive
# buffer, the owner adds them and writes BF16 rows through a shared-memory transpose as 16-byte stores.
MC_HEAD = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/types.h>
namespace mbn {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(addr), "r"(rank)); return d;
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024 B
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
"""
MC_MAPS = r"""typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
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
static CUtensorMap make_map(const void* ptr, int rows, int cols, int box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map");
  return m;
}

"""
MC_CORE = r"""
#ifndef MC_DIAG
#define MC_DIAG 0
#endif
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes, uint64_t pol) {
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(src), "r"(bytes), "l"(pol) : "memory");
}
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
struct McParams {
  const uint8_t* w;       // [tile][U][BR][128] pre-swizzled BF16 units
  void* out;              // [M][N] BF16
  int M, N, K;
  unsigned long long* dbg;
  float* ws;              // PR: [tile][S][J][NC] float4 partial n-blocks (fragment order)
  int* cnt;               // PR: [tile] monotonic arrival counters
};

template <int XC, int XSL>
__device__ __forceinline__ void xload(uint32_t dst, const CUtensorMap* xm, int k, int tok0, uint32_t bar, uint64_t pol, int cm) {
  if (XC == 1) {
    tma2d(dst, xm, k, tok0, bar, pol);
  } else {   // this CTA's XSL-row slice of the x tile, multicast to the cluster (same smem offset, same barrier offset)
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
                 " [%0], [%1, {%2, %3}], [%4], %5, %6;"
                 :: "r"(dst + cm * XSL * 128), "l"(xm), "r"(k), "r"(tok0 + cm * XSL), "r"(bar), "h"((uint16_t)((1 << XC) - 1)), "l"(pol)
                 : "memory");
  }
}

// S: K split over an S-CTA cluster (DSMEM push reduction); XC: S = 1 only, a cluster of XC adjacent row tiles sharing
// the x tiles by TMA multicast.
// PR (S > 1): no cluster; consecutive CTAs 2c, 2c + 1 (TPC partners on this GPU) take adjacent row tiles at the same
// K rank, so they stream identical x tiles (the L2 merges the partners' identical reads); the K split is reduced
// through L2 (non-owned n-blocks written in fragment order, a per-tile arrival counter, owners add).
template <int NWG, int BN, int NST, int S, int XC, int PF, int PR, int PW, int WD, int ST>
__global__ void __launch_bounds__(NWG * 128 + 32 * PW, 1)
mc_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap xmap_last,
          const __grid_constant__ CUtensorMap omap, const McParams p) {
  constexpr int BR = NWG * 64, NC = NWG * 128, WB = BR * 128, XB = BN * 128, STB = WB + XB, NACC = BN / 2;
  constexpr int J = BN / 8, JO = (J + S - 1) / S;  // n-blocks of 8 tokens per tile / max per owner (block j -> rank j % S)
  constexpr int RECV = (S > 1) ? (S - 1) * JO * NC * 16 : 0;   // receive buffer bytes
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t rbuf = sbase + NST * STB;
  const uint32_t full0 = rbuf + RECV, empty0 = full0 + 8 * NST, rbar = empty0 + 8 * NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // PR 2: clusters of 2 S = (2 adjacent tiles) x (S ranks), cluster rank = 2 rank + member, so TPC partners stream the
  // same x and the K split still reduces through DSMEM
  const int crk = (S > 1 && PR != 1) ? (int)cluster_rank() : 0;
  const int rank = S > 1 ? (PR == 1 ? (int)((blockIdx.x >> 1) % S) : (PR == 2 ? (crk >> 1) : crk)) : (int)blockIdx.z;   // (S = 1: a runtime 0 keeps ptxas from serializing the wgmmas)
  static_assert(S == 1 || XC == 1, "x multicast only without a K split");
  constexpr int XSL = BN / XC;
  const int cm = XC > 1 ? (int)cluster_rank() : 0;
  const int tile = (PR == 1 && S > 1) ? (int)(2 * ((blockIdx.x >> 1) / S) + (blockIdx.x & 1))
                 : (PR == 2 && S > 1) ? (int)(2 * (blockIdx.x / (2 * S)) + (crk & 1)) : (int)(blockIdx.x / S);
  const int row0 = tile * BR, tok0 = blockIdx.y * BN;
  const int U = p.K >> 6;
  const int u0 = rank * U / S, NU = (rank + 1) * U / S - u0;
  unsigned long long* dbg = (MC_DIAG & 8) ? p.dbg + (blockIdx.y * gridDim.x + blockIdx.x) * 4 : nullptr;
  if ((MC_DIAG & 8) && tid == 0) dbg[0] = gtime();
  const bool xlast = blockIdx.y == gridDim.y - 1;
  const CUtensorMap* xm = xlast ? &xmap_last : &xmap;
  const uint32_t xbytes = (MC_DIAG & 2) ? 0 : (XC > 1 ? BN * 128 : (uint32_t)(xlast ? p.M - (int)blockIdx.y * BN : BN) * 128);
  const uint32_t wbytes = (MC_DIAG & 1) ? 0 : WB;
  const uint8_t* wsrc = p.w + ((size_t)tile * U + u0) * WB;
  if (tid == NC) {   // producer lane: barriers, then the first NST stages right away
    for (int i = 0; i < NST; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG * XC); }
    mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(xm) : "memory");
    const uint64_t pw = pol_evict_first(), px = pol_evict_last();
    if (PF > 0 && !(MC_DIAG & 1)) {   // W units [NST, NST + PF) into L2 ahead of the ring (diagnostic: slower)
      for (int i = NST; i < NST + PF && i < NU; ++i) prefetch_l2(wsrc + (size_t)i * WB, WB, pw);
    }
    if (XC == 1 && PW == 1) {   // (with multicast the peers' barriers must be initialized first)
      for (int i = 0; i < NST && i < NU; ++i) {
        mbar_expect_tx(full0 + 8 * i, wbytes + xbytes);
        if (!(MC_DIAG & 1)) bulk_g2s(sbase + i * STB, wsrc + (size_t)i * WB, WB, full0 + 8 * i, pw);
        if (!(MC_DIAG & 2)) tma2d(sbase + i * STB + WB, xm, (u0 + i) * 64, tok0, full0 + 8 * i, px);
      }
    }
    if (S > 1 && PR != 1) mbar_expect_tx(rbar, (S - 1) * ((J - rank + S - 1) / S) * NC * 16);   // owned n-blocks x (S - 1) senders
  }
  if ((S > 1 && PR != 1) || XC > 1) cluster_sync_all(); else __syncthreads();
  if (warp >= NWG * 4) {   // ---------------- producer warps: warp q issues stages i = q (mod PW)
    if (lane == 0) {
      const int q = warp - NWG * 4;
      const uint64_t pw = pol_evict_first(), px = pol_evict_last();
      for (int i = (XC > 1 || PW > 1) ? q : NST; i < NU; i += PW) {
        const int slot = i % NST;
        if (PF > 0 && i >= NST && i + PF < NU && !(MC_DIAG & 1)) prefetch_l2(wsrc + (size_t)(i + PF) * WB, WB, pw);
        if (i >= NST) mbar_wait(empty0 + 8 * slot, ((i / NST) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, wbytes + xbytes);
        if (!(MC_DIAG & 1)) bulk_g2s(sbase + slot * STB, wsrc + (size_t)i * WB, WB, full0 + 8 * slot, pw);
        if (!(MC_DIAG & 2)) xload<XC, XSL>(sbase + slot * STB + WB, xm, (u0 + i) * 64, tok0, full0 + 8 * slot, px, cm);
      }
    }
    return;
  }
  // ---------------- consumers: warpgroup wg owns W rows [64 wg, 64 wg + 64) of the tile
  const int wg = warp >> 2, wq = warp & 3, g = lane >> 2, c = lane & 3;
  float acc[NACC];   // zeroed by scale-d = 0 on the first wgmma (a MOV zero-init serializes the wgmma pipeline)
  auto unit = [&](int i, auto first) {
    const int slot = i % NST;
    mbar_wait(full0 + 8 * slot, (i / NST) & 1);
    const uint32_t st = sbase + slot * STB;
    wg_fence();
    if (!(MC_DIAG & 4)) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (decltype(first)::value && j == 0) wgmma_ss_z<BN>(acc, desc_sw128(st + wg * 8192), desc_sw128(st + WB));
        else wgmma_ss<BN>(acc, desc_sw128(st + wg * 8192 + j * 32), desc_sw128(st + WB + j * 32));
      }
    }
    wg_commit();
    wg_wait<WD>();                  // WD wgmma groups stay in flight; unit i - WD is done
    if (i >= WD && i - WD + NST < NU && (tid & 127) == 0) {   // (slots of the last NST units are never refilled)
      if (XC == 1) mbar_arrive(empty0 + 8 * ((i - WD) % NST));
      else {
#pragma unroll
        for (int q = 0; q < XC; ++q)
          asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(mapa(empty0 + 8 * ((i - WD) % NST), q)) : "memory");
      }
    }
  };
  unit(0, std::true_type{});
  for (int i = 1; i < NU; ++i) unit(i, std::false_type{});
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
  if ((MC_DIAG & 8) && tid == 0) dbg[1] = gtime();
  // ---------------- K-split reduction: push non-owned n-blocks (fragment order) to their owners
  if (S > 1 && PR == 1) {
    float4* wsb = reinterpret_cast<float4*>(p.ws) + ((size_t)(tile * gridDim.y + blockIdx.y) * S) * J * NC;
#pragma unroll
    for (int j = 0; j < J; ++j)
      if (j % S != rank) __stcg(wsb + ((size_t)rank * J + j) * NC + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
    asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
    if (tid == 0) {
      int* cnt = p.cnt + tile * gridDim.y + blockIdx.y;
      __threadfence();
      const int old = atomicAdd(cnt, 1);
      const int target = (old / S + 1) * S;
      int v;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory"); } while (v - target < 0);
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
    if ((MC_DIAG & 8) && tid == 0) dbg[2] = gtime();
#pragma unroll
    for (int j = 0; j < J; ++j)
      if (j % S == rank) {
#pragma unroll
        for (int q = 0; q < S; ++q)
          if (q != rank) {
            const float4 v = __ldcg(wsb + ((size_t)q * J + j) * NC + tid);
            acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
          }
      }
  } else if (S > 1) {
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int dst = j % S;
      if (dst != rank) {
        const int slotr = rank - (rank > dst);            // my slot in dst's buffer
        const uint32_t la = rbuf + ((uint32_t)(slotr * JO + j / S) * NC + tid) * 16;
        const uint32_t dcr = PR == 2 ? (uint32_t)(2 * dst + (crk & 1)) : (uint32_t)dst;
        st_async_v4(mapa(la, dcr), make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]), mapa(rbar, dcr));
      }
    }
    mbar_wait(rbar, 0);
    if ((MC_DIAG & 8) && tid == 0) dbg[2] = gtime();
    const float4* rb = reinterpret_cast<const float4*>(gbase + NST * STB);
#pragma unroll
    for (int j = 0; j < J; ++j)
      if (j % S == rank) {
#pragma unroll
        for (int q = 0; q < S - 1; ++q) {
          const float4 v = rb[(q * JO + j / S) * NC + tid];
          acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
        }
      }
  }
  if (ST == 2 && S == 1) {
    // ---------------- S = 1: BF16 straight from the accumulators (2-byte stores: lanes g of a quad row cover 8
    // consecutive output columns = 16 B per token), no shared-memory pass, no barrier
    const int rl = wq * 16 + g;
    const int cols = min(BR, p.N - row0);
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out);
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int tok = tok0 + 8 * j + 2 * c + (q & 1), col = wg * 64 + rl + (q >> 1) * 8;
        if (tok < p.M && col < cols) ob[(size_t)tok * p.N + row0 + col] = __float2bfloat16_rn(acc[4 * j + q]);
      }
  } else if (ST == 1) {
    // ---------------- owned n-blocks -> 8-token x 64-row BF16 tiles in smem (128B swizzle: conflict-free scattered
    // 2-byte writes), then one TMA store per block (OOB tokens / rows are clipped by the tensor map)
    static_assert(!ST || NWG == 1, "TMA-store epilogue: 64-row tiles");
    asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
    unsigned char* ob = gbase;              // block jj at ob + jj * 1024 (1024-aligned: sbase is)
    const int rl = wq * 16 + g;
#pragma unroll
    for (int j = 0; j < J; ++j)
      if (j % S == rank) {
        unsigned char* blk = ob + (j / S) * 1024;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int t = 2 * c + (q & 1), col = rl + (q >> 1) * 8;
          *reinterpret_cast<__nv_bfloat16*>(blk + t * 128 + ((((col >> 3) ^ t) & 7) << 4) + (col & 7) * 2) = __float2bfloat16_rn(acc[4 * j + q]);
        }
      }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
    if (tid == 0) {
      const int nown = (J - rank + S - 1) / S;
      for (int jj = 0; jj < nown; ++jj) {
        const int tok = tok0 + 8 * (rank + S * jj);
        if (tok < p.M)
          asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                       :: "l"(&omap), "r"(row0), "r"(tok), "r"(smem_u32(ob + jj * 1024)) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  } else {
  // ---------------- owned tokens [8 jb, 8 jb + 8 JO): BF16 transpose through the (now idle) ring, 16-B row stores
  constexpr int RP = BR + 8;
  __nv_bfloat16* tb = reinterpret_cast<__nv_bfloat16*>(gbase);
  asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
  const int rl = wg * 64 + wq * 16 + g;
#pragma unroll
  for (int j = 0; j < J; ++j)
    if (j % S == rank) {
      const int t = 8 * (j / S) + 2 * c;
      tb[t * RP + rl] = __float2bfloat16_rn(acc[4 * j]);
      tb[(t + 1) * RP + rl] = __float2bfloat16_rn(acc[4 * j + 1]);
      tb[t * RP + rl + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
      tb[(t + 1) * RP + rl + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
    }
  asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
  const int nown = (J - rank + S - 1) / S;          // owned n-blocks
  const int cols = min(BR, p.N - row0);
  constexpr int C8 = BR / 8;
  for (int idx = tid; idx < nown * 8 * C8; idx += NC) {
    const int t = idx / C8, o = (idx % C8) * 8;
    const int tok = 8 * (rank + S * (t >> 3)) + (t & 7);
    if (o < cols && tok0 + tok < p.M)
      *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)(tok0 + tok) * p.N + row0 + o) =
          *reinterpret_cast<const uint4*>(tb + t * RP + o);
  }
  }
  if ((MC_DIAG & 8) && tid == 0) dbg[3] = gtime();
}

template <int NWG, int BN, int NST, int S, int XC, int PF, int PR, int PW, int WD, int ST>
static void launch_mc(const McParams& p0, torch::Tensor x, int tiles, int query, int64_t* res) {
  constexpr int BR = NWG * 64, NC = NWG * 128;
  constexpr size_t RING = (size_t)NST * (BR + BN) * 128;
  constexpr size_t RECV = S > 1 ? (size_t)(S - 1) * ((BN / 8 + S - 1) / S) * NC * 16 : 0;
  constexpr size_t smem = 1024 + RING + RECV + 16 * NST + 64;
  static_assert((size_t)BN * (BR + 8) * 2 <= RING, "transpose buffer");
  auto kern = mc_kernel<NWG, BN, NST, S, XC, PF, PR, PW, WD, ST>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  McParams p = p0;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(((tiles + XC - 1) / XC) * XC * S, (p.M + BN - 1) / BN);
  lc.blockDim = dim3(NC + 32 * PW);
  lc.dynamicSmemBytes = smem;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  constexpr int CL = (S == 1 ? 1 : (PR == 1 ? 1 : (PR == 2 ? 2 * S : S))) * XC;
  at[0].val.clusterDim.x = (MC_DIAG & 128) ? 2 : CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = (CL > 1 || (MC_DIAG & 128)) ? 1 : 0;   // diag 128: an idle 2-CTA cluster launch
  if (query) {
    lc.numAttrs = 1;
    int nb = 0;
    cudaOccupancyMaxActiveClusters(&nb, kern, &lc);
    res[0] = nb; res[1] = (int64_t)smem;
    cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kern);
    res[2] = fa.numRegs; res[3] = fa.localSizeBytes;
    cudaGetLastError();
    return;
  }
  CUtensorMap xm = make_map(x.data_ptr(), p.M, p.K, BN / XC);
  const int xl = p.M - ((p.M - 1) / BN) * BN;
  CUtensorMap xml = XC > 1 ? xm : make_map(x.data_ptr(), p.M, p.K, xl);
  CUtensorMap om = xm;
  if (ST) {   // output [M][N] BF16, 8-token x 64-column boxes, 128B swizzle (rows of 128 B)
    cuuint64_t dims[2] = {(cuuint64_t)p.N, (cuuint64_t)p.M};
    cuuint64_t strides[1] = {(cuuint64_t)p.N * 2};
    cuuint32_t box[2] = {64, 8};
    cuuint32_t es[2] = {1, 1};
    CUresult rr = get_encode()(&om, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, p.out, dims, strides, box, es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rr == CUDA_SUCCESS, "out tensor map");
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, xml, om, p));
}
"""
MC_BNS = (64, 96, 128, 160, 192)     # (BN = 256 leaves a 4-5 stage ring: not competitive, left out)
# (BN, S) -> ring stages: the deepest ring that fits 227 KB with the receive buffer
MC_NST = {(64, 1): 12, (64, 2): 12, (64, 3): 12, (96, 1): 11, (96, 2): 10, (96, 3): 10, (128, 1): 9, (128, 2): 8,
          (128, 3): 8, (160, 1): 8, (160, 2): 7, (160, 3): 7, (192, 1): 7, (192, 2): 6, (192, 3): 6}
MC_CONFIGS = [(bn, s, MC_NST[(bn, s)]) for bn in MC_BNS for s in (1, 2, 3)]
# K-split configs with rings of >= 7 stages: two producer warps (stage i issued by warp i % 2: one issuing thread caps
# a CTA's TMA rate) and two wgmma groups in flight (measured -0.6..-0.9 us; S = 1: 0..+0.4 us; 6 stages: +0.6 us)
MC_PW = lambda nst, s: 2 if nst >= 7 and s > 1 else 1
# cost model (eval convention, us), fitted on single-wave grids of >= 96 CTAs over the four BF16 layers x m = 40..256
# x S = 1..3 (work_mid/fit_mc.py on logs/sweep2n.json: GPU 4 timings scaled by its cuBLAS ratio to GPU 1, rms 2.4%): the weight stream is bounded by the HBM rate and by the bytes the
# rings keep in flight (NST x 8 KB per CTA over one round trip), plus the x re-reads through L2, the cluster push of
# (S-1)/S of the FP32 tile and the BF16 epilogue.
MC_T0, MC_BWH, MC_BL2, MC_LAT, MC_EX, MC_TS = 3.214, 4.422e6, 19.56e6, 1.085, 3.047, 0.9988
# TMA-issue-bound kernels slow down more than cuBLAS on the slower GPUs of this node (per-thread TMA round 144-250 ns,
# large_m); mc must beat the other engines by this factor to be picked (near-ties go to lt / cb)
MC_RISK = 1.04


def _mc_source():
    lines = [f"    case {i}: mbn::launch_mc<1,{bn},{nst},{s},1,0,0,{MC_PW(nst, s)},{MC_PW(nst, s)},0>(p, x, (int)tiles, (int)query, r); break;"
             for i, (bn, s, nst) in enumerate(MC_CONFIGS)]
    defs = ["#include <type_traits>"]
    for n in MC_BNS:
        nacc = n // 2
        regs = ", ".join(f"%{i}" for i in range(nacc))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
        for name, scd in (("wgmma_ss", "1"), ("wgmma_ss_z", "0")):
            defs.append(f"""
template <int N_> __device__ __forceinline__ typename std::enable_if<N_ == {n}>::type
{name}(float* d, uint64_t da, uint64_t db) {{
  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nacc}, %{nacc+1}, {scd}, 1, 1, 0, 0;\\n"
      : {cons} : "l"(da), "l"(db));
}}""")
    entry = r"""
}  // namespace mbn
std::vector<int64_t> mc_run(int64_t ci, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor dbg, int64_t N,
                            int64_t tiles, int64_t query) {
  int64_t r[4] = {0, 0, 0, 0};
  mbn::McParams p;
  p.w = (const uint8_t*)w.data_ptr(); p.out = out.data_ptr();
  p.M = x.size(0); p.K = x.size(1); p.N = (int)N;
  p.dbg = nullptr; p.ws = nullptr; p.cnt = nullptr;
  switch (ci) {
@@D@@
    default: TORCH_CHECK(false, "mc cfg");
  }
  return std::vector<int64_t>(r, r + 4);
}
""".replace("@@D@@", "\n".join(lines))
    return MC_HEAD + "\n".join(defs) + MC_MAPS + MC_CORE + entry


_MC_EXT = None


def _mc_ext():
    global _MC_EXT
    if _MC_EXT is None:
        _MC_EXT = load_inline("okc_bf16_proj_mc1", cpp_sources="#include <torch/extension.h>\nstd::vector<int64_t> mc_run("
                              "int64_t ci, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor dbg, int64_t N, "
                              "int64_t tiles, int64_t query);", cuda_sources=_mc_source(), functions=["mc_run"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                              extra_ldflags=["-lcuda"], verbose=False)
    return _MC_EXT


_OCC_MC = []


def _mc_occupancy(dev):
    """Co-resident clusters per mc config (cudaOccupancyMaxActiveClusters with the config's cluster size)."""
    if not _OCC_MC:
        xq = torch.empty((8, 64), dtype=torch.bfloat16, device=dev)
        e = torch.empty(0, dtype=torch.int64, device=dev)
        for ci in range(len(MC_CONFIGS)):
            r = _mc_ext().mc_run(ci, e, xq, e, e, 8, 1, 1)
            _OCC_MC.append(int(r[0]) if int(r[3]) == 0 else 0)
    return _OCC_MC


def _mc_tiles(N):
    t = -(-N // 64)
    return t + t % 2


def cost_mc(ci, N, Kp, m, sms):
    bn, S, nst = MC_CONFIGS[ci]
    if not (32 < m <= bn) or bn != min(b for b in MC_BNS if b >= m) or Kp % 64 or not _OCC_MC:
        return None
    ctas = _mc_tiles(N) * S
    cap = _OCC_MC[ci] * S
    if ctas > cap or ctas * 132 < 96 * sms:      # the fitted domain: one wave of >= 96 / 132 of the SMs
        return None
    W = 2.0 * N * Kp
    X = 2.0 * ctas * m * Kp / S
    rate = min(MC_BWH, ctas * nst * 64 * 128 / MC_LAT)
    loop = max(W / rate, (2 * W + X) / MC_BL2)
    ex = MC_EX * (S - 1) / S * bn / 128 if S > 1 else 0.0
    return (MC_T0 + loop + ex + MC_TS * bn / 128) * MC_RISK


def pack_mc(w):
    """W [N, K] BF16 -> [tiles][K/64][64 rows][64] BF16 with the 128B swizzle applied (16-byte chunk c of row r stored
    at c ^ (r % 8)), tiles padded to an even count with zero rows."""
    N, K = w.shape
    tiles = _mc_tiles(N)
    wp = torch.zeros(tiles * 64, K, dtype=w.dtype, device=w.device)
    wp[:N] = w
    t = wp.view(tiles, 64, K // 64, 8, 8).permute(0, 2, 1, 3, 4)          # [tile][u][r][chunk][8]
    r = torch.arange(64, device=w.device).view(64, 1)
    ch = torch.arange(8, device=w.device).view(1, 8)
    idx = (ch ^ (r % 8)).view(1, 1, 64, 8, 1).expand(tiles, K // 64, 64, 8, 8)
    return {"w": torch.gather(t, 3, idx).contiguous(), "tiles": tiles, "N": N}


_NOMC = torch.empty(0, dtype=torch.int64)


# ---------------------------------------------------------------------------------------------------------- sx engine
# sx (qkv_gate-like skinny GEMMs at m 129..256; skinny_gemm_engineer, iteration 3): SS wgmma m64nBRk16 with the TOKENS
# as the A operand (NWG consumer warpgroups x NH token halves of 64) and BR weight rows as B (any multiple of 8:
# qkv_gate 2304 = 32 x 72, so 32 tiles x 2 token tiles x a K split of 2 = 128 CTAs); W pre-packed per tile as contiguous
# pre-swizzled 64-k units, one 1-D bulk copy per round of KS units, x by one 3-D TMA per round (the last token tile by
# 2-D boxes of exactly its rows). K split over S CTAs: each CTA zeroes a 1/S token slice of its output tile (zeroing
# warp, release counter, smem flag), then reduce-adds its BF16 partial tile with one TMA; a full wait + async-proxy
# fence before exit orders those adds before the next launch's zero stores. 1-D grid, token tile fastest: the CTAs
# that read the same W tile and K range are consecutive (TPC partners), so their loads of the same lines merge in L2.
SX_CONFIGS = [(144, 1, 1, 8, 2, 2, 1, 1)]
SX_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/types.h>
namespace sxn {
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(addr), "r"(rank)); return d;
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024 B
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#include <type_traits>

template <int N_> __device__ __forceinline__ typename std::enable_if<N_ == 144>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]) : "l"(da), "l"(db));
}
template <int N_> __device__ __forceinline__ typename std::enable_if<N_ == 144>::type
wgmma_ss_z(float* d, uint64_t da, uint64_t db) {   // scale-d = 0: d = a * b (zero-init without MOVs)
  asm volatile("wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, 0, 1, 1, 0, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]) : "l"(da), "l"(db));
}
template <int N_> __device__ __forceinline__ typename std::enable_if<N_ == 144>::type
wgmma_ss_s(float* d, uint64_t da, uint64_t db, int scd) {   // scale-d = (scd != 0): 0 overwrites d (zero-init)
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %74, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]) : "l"(da), "l"(db), "r"(scd));
}typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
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
static CUtensorMap make_map(const void* ptr, int rows, int cols, int box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map");
  return m;
}


__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
struct SxParams {
  const uint8_t* w;       // [tile][U][BR][128 B] pre-swizzled BF16 units
  void* out;              // [M][N] BF16
  int M, N, K, tiles, ny;
  int* cnt;               // [tile][ny][2]: zeroed-slice counter, poller counter
};

template <int BR, int NWG, int NH, int NST, int S, int PW, int WD, int KS>
__global__ void __launch_bounds__(NWG * 128 + 32 * PW + (S > 1 ? 32 : 0), 1)
sx_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap xmap_last,
          const __grid_constant__ CUtensorMap omap, const SxParams p) {
  constexpr int BN = 64 * NWG * NH, NC = NWG * 128, WB = BR * 128, XB = BN * 128, STB = KS * (WB + XB);
  static_assert(PW <= NST && BN * BR * 2 <= NST * STB, "sxl configuration");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t full0 = sbase + NST * STB, empty0 = full0 + 8 * NST, zflag = empty0 + 8 * NST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int NY = p.ny, ty = blockIdx.x % NY, q = blockIdx.x / NY, rank = q % S, tile = q / S;
  const int row0 = tile * BR, tok0 = ty * BN;
  const int U = p.K >> 6, CH = U / KS;                // KS 64-k units per ring stage (KS divides U)
  const int c0 = rank * CH / S, NU = (rank + 1) * CH / S - c0, u0 = c0 * KS;
  const bool xlast = ty == NY - 1;
  const CUtensorMap* xm = xlast ? &xmap_last : &xmap;
  const int xrows = xlast ? p.M - ty * BN : BN;
  const uint32_t xbytes = (uint32_t)xrows * 128;
  const uint8_t* wsrc = p.w + ((size_t)tile * U + u0) * WB;
  if (tid == NC) {
    for (int i = 0; i < NST; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    asm volatile("st.shared.u32 [%0], 0;" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(xm) : "memory");
  }
  __syncthreads();
  if (S > 1 && warp == NWG * 4 + PW) {
    // ---------------- zeroing warp: this CTA's 1/S token slice of the output tile, then a release increment of the
    // tile's counter; waits (off the critical path) until all S CTAs of the tile zeroed, publishes it in smem
    const int cols = min(BR, p.N - row0), rs = BN / S;
    const int r0 = tok0 + rank * rs, r1 = min(tok0 + (rank + 1) * rs, p.M);
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out);
    for (int e = lane; e < (r1 - r0) * (cols / 8); e += 32)
      asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};" :: "l"(ob + (size_t)(r0 + e / (cols / 8)) * p.N + row0 + (e % (cols / 8)) * 8), "r"(0) : "memory");
    asm volatile("fence.proxy.async.global;" ::: "memory");   // generic zero stores -> the TMA (async proxy) adds
    __syncwarp();
    if (lane == 0) {
      int* c0p = p.cnt + 2 * (tile * NY + ty);
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(c0p) : "memory");
      int c = 0;
      for (int it = 0; it < (1 << 22); ++it) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(c0p) : "memory");
        if (c >= S) break;
        __nanosleep(64);
      }
      if (c < S) asm volatile("trap;");                       // not co-resident: fail loudly, never add into garbage
      asm volatile("fence.proxy.async.global;" ::: "memory");
      asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(zflag) : "memory");
      if (atomicAdd(c0p + 1, 1) == S - 1) { c0p[0] = 0; c0p[1] = 0; }   // the last poller resets (kernel boundary orders it)
    }
    return;
  }
  if (warp >= NWG * 4) {   // ---------------- producer warps: warp q issues stages i = q (mod PW)
    if (lane == 0) {
      const int qw = warp - NWG * 4;
      const uint64_t pw = pol_evict_first(), px = pol_evict_last();
      for (int i = qw; i < NU; i += PW) {
        const int slot = i % NST;
        if (i >= NST) mbar_wait(empty0 + 8 * slot, ((i / NST) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, KS * (WB + xbytes));
        bulk_g2s(sbase + slot * STB, wsrc + (size_t)i * KS * WB, KS * WB, full0 + 8 * slot, pw);   // KS units are contiguous
        if (!xlast) {   // one 3-D box {64 k, BN rows, KS k-blocks}
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
                       :: "r"(sbase + slot * STB + KS * WB), "l"(xm), "r"(0), "r"(tok0), "r"(u0 + i * KS), "r"(full0 + 8 * slot), "l"(px) : "memory");
        } else {
#pragma unroll
          for (int kk = 0; kk < KS; ++kk) tma2d(sbase + slot * STB + KS * WB + kk * XB, xm, (u0 + i * KS + kk) * 64, tok0, full0 + 8 * slot, px);
        }
      }
    }
    return;
  }
  // ---------------- consumer warpgroups
  const int wg = warp >> 2, wq = warp & 3, g = lane >> 2, c = lane & 3;
  float acc[NH][BR / 2];
  auto unit = [&](int i, auto first) {
    const int slot = i % NST;
    mbar_wait(full0 + 8 * slot, (i / NST) & 1);
    const uint32_t st = sbase + slot * STB;
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < KS; ++kk)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const uint32_t xa = st + KS * WB + kk * XB + (wg * NH + h) * 8192 + j * 32, wa = st + kk * WB + j * 32;
        if (decltype(first)::value && kk == 0 && j == 0) wgmma_ss_z<BR>(acc[h], desc_sw128(xa), desc_sw128(wa));
        else wgmma_ss<BR>(acc[h], desc_sw128(xa), desc_sw128(wa));
      }
    wg_commit();
    wg_wait<WD>();
    if (i >= WD && i - WD + NST < NU && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - WD) % NST));
  };
  unit(0, std::true_type{});
  for (int i = 1; i < NU; ++i) unit(i, std::false_type{});
  wg_wait<0>();
#pragma unroll
  for (int h = 0; h < NH; ++h)
#pragma unroll
    for (int qq = 0; qq < BR / 2; ++qq) asm volatile("" : "+f"(acc[h][qq]) :: "memory");
  // ---------------- epilogue: BF16 partial tile -> smem [BN][BR] -> one TMA reduce-add into the zeroed output
  asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");   // the ring is free (every consumer is past its last wgmma)
  __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const int tr = (wg * NH + h) * 64 + wq * 16 + g;
#pragma unroll
    for (int j = 0; j < BR / 8; ++j) {
      const int col = 8 * j + 2 * c;
      *reinterpret_cast<__nv_bfloat162*>(stg + tr * BR + col) = __floats2bfloat162_rn(acc[h][4 * j], acc[h][4 * j + 1]);
      *reinterpret_cast<__nv_bfloat162*>(stg + (tr + 8) * BR + col) = __floats2bfloat162_rn(acc[h][4 * j + 2], acc[h][4 * j + 3]);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, %0;" :: "n"(NC) : "memory");
  if (S == 1 && tid == 0) {   // no K split: one TMA store of the tile (OOB rows / cols clipped by the map)
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(&omap), "r"(row0), "r"(tok0), "r"(smem_u32(stg)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
  if (S > 1 && tid == 0) {
    uint32_t f = 0;
    for (int it = 0; it < (1 << 24) && !f; ++it) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(f) : "r"(zflag) : "memory");
    if (!f) asm volatile("trap;");
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(&omap), "r"(row0), "r"(tok0), "r"(smem_u32(stg)) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    asm volatile("fence.proxy.async.global;" ::: "memory");   // the async-proxy adds before any later generic access
  }
}

template <int BR, int NWG, int NH, int NST, int S, int PW, int WD, int KS>
static void launch_sx(const SxParams& p0, torch::Tensor x, int query, int64_t* res) {
  constexpr int BN = 64 * NWG * NH;
  constexpr size_t smem = 1024 + (size_t)NST * KS * (BR + BN) * 128 + 16 * NST + 16;
  auto kern = sx_kernel<BR, NWG, NH, NST, S, PW, WD, KS>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  SxParams p = p0;
  p.ny = (p.M + BN - 1) / BN;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(p.tiles * S * p.ny, 1);
  lc.blockDim = dim3(NWG * 128 + 32 * PW + (S > 1 ? 32 : 0));
  lc.dynamicSmemBytes = smem;
  lc.stream = at::cuda::getCurrentCUDAStream();
  int nb = 0, dev = 0, sms = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, NWG * 128 + 32 * PW + (S > 1 ? 32 : 0), smem);
  cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (query) {   // co-resident CTAs, smem, registers, local memory
    res[0] = (int64_t)nb * sms; res[1] = (int64_t)smem;
    cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kern);
    res[2] = fa.numRegs; res[3] = fa.localSizeBytes;
    cudaGetLastError();
    return;
  }
  // the zeroing handshake spins on the tile's partner CTAs: the whole grid must be co-resident
  TORCH_CHECK(S == 1 || (int64_t)lc.gridDim.x <= (int64_t)nb * sms, "sx: grid exceeds co-resident CTAs");
  const int xl = p.M - ((p.M - 1) / BN) * BN;
  CUtensorMap xm, xml, om;
  {   // x as [K/64][M][64]: box {64, BN rows, KS}; 128B swizzle per 1024-B row block
    cuuint64_t dims[3] = {64, (cuuint64_t)p.M, (cuuint64_t)(p.K / 64)};
    cuuint64_t strides[2] = {(cuuint64_t)p.K * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)BN, (cuuint32_t)KS};
    cuuint32_t es[3] = {1, 1, 1};
    CUresult rr = get_encode()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rr == CUDA_SUCCESS, "sx: x 3-D map");
  }
  xml = make_map(x.data_ptr(), p.M, p.K, xl);   // the last token tile: 2-D boxes of exactly its rows (zero-filled boxes are slow)
  {   // output [M][N] BF16, box {BR cols, BN tokens}, no swizzle (OOB rows / cols clipped)
    cuuint64_t dims[2] = {(cuuint64_t)p.N, (cuuint64_t)p.M};
    cuuint64_t strides[1] = {(cuuint64_t)p.N * 2};
    cuuint32_t box[2] = {(cuuint32_t)BR, (cuuint32_t)BN};
    cuuint32_t es[2] = {1, 1};
    CUresult rr = get_encode()(&om, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, p.out, dims, strides, box, es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rr == CUDA_SUCCESS, "sx: out tensor map");
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, xml, om, p));
}

"""


def _sx_source():
    lines = [f"    case {i}: sxn::launch_sx<{','.join(str(v) for v in c)}>(p, x, (int)query, r); break;"
             for i, c in enumerate(SX_CONFIGS)]
    entry = r"""
}  // namespace sxn
std::vector<int64_t> sx_run(int64_t ci, torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N, int64_t tiles,
                            int64_t query, torch::Tensor cnt) {
  int64_t r[4] = {0, 0, 0, 0};
  sxn::SxParams p;
  p.w = (const uint8_t*)w.data_ptr(); p.out = out.data_ptr();
  p.M = x.size(0); p.K = x.size(1); p.N = (int)N; p.tiles = (int)tiles; p.ny = 1;
  p.cnt = cnt.numel() ? cnt.data_ptr<int>() : nullptr;
  switch (ci) {
@@D@@
    default: TORCH_CHECK(false, "sx cfg");
  }
  return std::vector<int64_t>(r, r + 4);
}
""".replace("@@D@@", "\n".join(lines))
    return SX_SRC + entry


_SX_EXT = None


def _sx_ext():
    global _SX_EXT
    if _SX_EXT is None:
        _SX_EXT = load_inline("okc_bf16_proj_sx2", cpp_sources="#include <torch/extension.h>\nstd::vector<int64_t> sx_run("
                              "int64_t ci, torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N, int64_t tiles, "
                              "int64_t query, torch::Tensor cnt);",
                              cuda_sources=_sx_source(), functions=["sx_run"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                              extra_ldflags=["-lcuda"], verbose=False)
    return _SX_EXT


_OCC_SX = []


def _sx_occupancy(dev):
    """Co-resident CTAs per sx configuration (blocks per SM x SMs)."""
    if not _OCC_SX:
        xq = torch.empty((8, 64), dtype=torch.bfloat16, device=dev)
        e = torch.empty(0, dtype=torch.int64, device=dev)
        ei = torch.empty(0, dtype=torch.int32, device=dev)
        for ci in range(len(SX_CONFIGS)):
            r = _sx_ext().sx_run(ci, e, xq, e, 8, 1, 1, ei)
            _OCC_SX.append(int(r[0]) if int(r[3]) == 0 else 0)
    return _OCC_SX


# sx cost (eval convention, us): fitted on qkv_gate m=256 timelines (work_skinny/logs/rm2b/rm2c: per-round arrival times,
# no-MMA / MMA-only diagnostics, bench E-style totals). Per CTA the loop is the first round's latency plus, per round,
# the slower of its operand ingest (W + x bytes at the per-SM ring rate) and its tensor work (at the measured wgmma
# efficiency of the mbarrier-paced ring); the grid's weight stream from HBM bounds it from below. The K split adds the bf16
# reduce-add of the CTA partial tile.
SX_T0 = 1.33          # launch + graph overhead (eval convention) + drain, fitted on the shipped geometry (qkv m256 15.5 J = ~16.5 E)
SX_T1 = 2.0           # first ring round: cold HBM / L2 latency with the whole grid's first rounds in flight
SX_ING = 1.39e5       # bytes / us one SM ingests through a ring of >= 32 KB rounds
SX_TC = 1800.0        # tensor clocks / us per SM (1.8 GHz); x 0.85 when the consumers wait_group 0 every round (pipe drains)
SX_BW = 3.6e6         # bytes / us of HBM for the weight stream at ~114-128 CTAs (pooler m128: 67 MB in ~18.6 us, slowest CTA)
SX_RED0, SX_RBW = 0.45, 4.0e4   # reduce-add of the bf16 partial tile: issue/drain + bytes / us per SM
SX_ST = 0.6           # S = 1: direct 16-byte epilogue stores


def cost_sx(ci, N, Kp, m, sms):
    BR, NWG, NH, NST, S, PW, WD, KS = SX_CONFIGS[ci]
    BN = 64 * NWG * NH
    if m <= 32 or Kp % (64 * KS) or N % 8 or not _OCC_SX:
        return None
    tiles, Y = -(-N // BR), -(-m // BN)
    ctas = tiles * S * Y
    if S < 2 or ctas > _OCC_SX[ci] or ctas * 132 < 96 * sms:   # one co-resident wave (the zeroing handshake spins), >= 96/132 SMs busy
        return None
    rounds = Kp // 64 // S // KS
    t_data = KS * (BR + BN) * 128 / SX_ING
    t_mma = KS * 4 * NWG * NH * (BR / 2) / (SX_TC * (0.85 if WD == 0 else 1.0))
    loop = max(SX_T1 + rounds * max(t_data, t_mma), SX_T1 + 2.0 * N * Kp / SX_BW)
    tail = (SX_RED0 + BN * BR * 2 / SX_RBW) if S > 1 else SX_ST
    return SX_T0 + loop + tail



def pack_sx(w, BR):
    """W [N, K] BF16 -> [tiles][K/64][BR][64] BF16, 128B swizzle (16-byte chunk c of row r at c ^ (r % 8))."""
    N, K = w.shape
    tiles = -(-N // BR)
    wp = torch.zeros(tiles * BR, K, dtype=w.dtype, device=w.device)
    wp[:N] = w
    t = wp.view(tiles, BR, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(BR, device=w.device).view(BR, 1)
    ch = torch.arange(8, device=w.device).view(1, 8)
    idx = (ch ^ (r % 8)).view(1, 1, BR, 8, 1).expand(tiles, K // 64, BR, 8, 8)
    return {"w": torch.gather(t, 3, idx).contiguous(), "tiles": tiles, "N": N}


def _sx_workspace(ci, tiles, m_max, dev):
    """Two counters per output tile (zeroed slices / pollers), sized for the plan's largest token count."""
    BR, NWG, NH = SX_CONFIGS[ci][:3]
    return torch.zeros(2 * tiles * -(-m_max // (64 * NWG * NH)), dtype=torch.int32, device=dev)


T_RT = 5.62          # rt: launch + one DRAM round trip for the whole 8 MB hi | lo burst + one cluster push (MT = 1)
T_RT_MT = 0.19       # rt: each further n8 token tile (x fragments, mma, a larger push)


def cost_rt(cfg, m, sms, occ):
    """rt: every byte of the router in flight at once; latency-bound, so a constant plus the token tiles. The grid
    (16 S CTAs in clusters of S) must be co-resident."""
    MT, S, WK = cfg
    if m > 8 * MT or occ[0] <= 0 or 16 > occ[0] or occ[3] > 0:
        return None
    return T_RT + T_RT_MT * (MT - 1)


RF_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
// rf (router, m <= MT <= 2): out[t, r] = sum_k x[t, k] * W[r, k] with the raw FP32 weights on CUDA cores (exact FP32
// weights, FP32 accumulation). One CTA per row, NTH threads x K / NTH weights each, every weight / x load issued before
// the first FMA, then a warp-shuffle + shared-memory reduction in a fixed order (deterministic).
template <int NTH, int MT>
__global__ void __launch_bounds__(NTH) rf_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                 float* __restrict__ out, int m, int N) {
  constexpr int K = 8192, V = K / NTH / 4;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = blockIdx.x;
  float4 w[V];
#pragma unroll
  for (int v = 0; v < V; ++v)
    asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w[v].x), "=f"(w[v].y), "=f"(w[v].z), "=f"(w[v].w)
                 : "l"(W + (size_t)r * K + v * 4 * NTH + tid * 4));
  uint2 xv[MT][V];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int v = 0; v < V; ++v)
      xv[t][v] = __ldg(reinterpret_cast<const uint2*>(x + (size_t)min(t, m - 1) * K + v * 4 * NTH + tid * 4));
  __shared__ float red[MT][NTH / 32];
#pragma unroll
  for (int t = 0; t < MT; ++t) {
    float a = 0.f;
#pragma unroll
    for (int v = 0; v < V; ++v) {
      a = fmaf(w[v].x, __uint_as_float(xv[t][v].x << 16), a); a = fmaf(w[v].y, __uint_as_float(xv[t][v].x & 0xFFFF0000u), a);
      a = fmaf(w[v].z, __uint_as_float(xv[t][v].y << 16), a); a = fmaf(w[v].w, __uint_as_float(xv[t][v].y & 0xFFFF0000u), a);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) red[t][warp] = a;
  }
  __syncthreads();
  if (tid < MT && tid < m) {
    float a = 0.f;
#pragma unroll
    for (int q = 0; q < NTH / 32; ++q) a += red[tid][q];
    out[(size_t)tid * N + r] = a;
  }
}
void rf_run(int64_t ci, at::Tensor W, at::Tensor x, at::Tensor out) {
  const int m = x.size(0), N = W.size(0);
  TORCH_CHECK(W.size(1) == 8192 && x.size(1) == 8192 && m >= 1 && m <= (int)ci + 1, "rf: shape");
  auto st = at::cuda::getCurrentCUDAStream();
  const float* wp = W.data_ptr<float>(); const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr(); float* op = out.data_ptr<float>();
  if (ci == 0) rf_kernel<1024, 1><<<N, 1024, 0, st>>>(wp, xp, op, m, N);
  else rf_kernel<1024, 2><<<N, 1024, 0, st>>>(wp, xp, op, m, N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""
RF_CONFIGS = (1, 2)   # token tile MT of each rf instance
T_RF = 5.40           # rf: launch + one DRAM round trip of the 8 MB FP32 burst + the block reduction (rt's scale: rf 0.22 J-us
T_RF_MT = 0.06        # under rt at m = 1, 0.24 at m = 2; work_latency/logs/rf2.log); each further token
_RF_EXT = None


def _rf_ext():
    global _RF_EXT
    if _RF_EXT is None:
        _RF_EXT = load_inline("okc_bf16_proj_rf1", cpp_sources="void rf_run(int64_t ci, at::Tensor W, at::Tensor x, at::Tensor out);",
                              cuda_sources=RF_SRC, functions=["rf_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                              verbose=False)
    return _RF_EXT


def cost_rf(ci, N, Kx, m):
    """rf: raw FP32 router rows on CUDA cores, every load in flight; one 8 MB burst, so a constant plus the token tile."""
    MT = RF_CONFIGS[ci]
    if m > MT or Kx != 8192:
        return None
    return T_RF + T_RF_MT * (MT - 1)


def rk_splits(m, sms):
    """rk grid = 4 row tiles x ceil(m / 64) token tiles x S splits, one CTA per SM (all resident)."""
    ntt = -(-m // 64)
    if 4 * ntt > sms:
        return 0
    return max(1, min(16, sms // (4 * ntt)))


def cost_rk(m, sms):
    S = rk_splits(m, sms)
    if S == 0:
        return None
    kc = 8192 // S
    ingest = (2 * 64 + 64) * 2.0 * kc       # one CTA's hi + lo + x tiles
    return T_RK + ingest / ING


# ---------------------------------------------------------------------------------------------------------- prepare
LAYER_K = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}
UNPOOL_SLICE = 1024
# sk register streams with the per-warp unit count baked in (QB = 1000 + q, fully unrolled): 0.25-0.43 J-us faster than
# v14 picks on qkv / the unpooler slice at m 2..8 (work_small/logs/calib_d5.log); one instance per (geometry, K).
SK_BAKED = [(1, 1, 16, 1, 1, 1, 1, False), (1, 1, 32, 1, 1, 1, 1, False), (1, 1, 8, 1, 1, 1, 1, False)]
SK_BAKE_MAXQ = 8
SK_BAKE_GAIN = 0.10   # J-us, below the runtime-count twin (ties go to the baked instance)
SK_CONFIGS += [c + (1000 + q,) for c in SK_BAKED for q in sorted({k // 64 // (c[6] * c[2]) for k in LAYER_K.values()
               if k // 64 % (c[6] * c[2]) == 0}) if 1 <= q <= SK_BAKE_MAXQ]
SLICED_MAX_TOKENS = 8
# token-count buckets: a plan is made per (layer, bucket) for the bucket's largest m
M_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256, 384, 512)


# ---------------------------------------------------------------------------------------------------------- rq engine
# rq (m <= 128, BF16 layers with 128 | N): chenwainuo's "rq" kernel, https://github.com/chenwainuo/okc
# (muse_bf16_proj/submission.py at 3d418e1, Apache-2.0), taken verbatim: the CUDA string RQCU (template rq / rq_go /
# rqrun), its wgmma emitters _rqwg / _rqss / _rqsrc, the 12-bit fragment codec _c12 / _unc12 (+ _OS / _SS), the
# packing helpers _pack_nat / _rqpack / _rqunpack and the escape-list builders _rqesc / _rqesc2, and the five RQV
# variant tuples below (names and flag words unchanged). 128 W rows per CTA, 12-bit W in wgmma A registers decoded
# from one 12 KB bulk copy per k64 stage (5-6 slot ring, a producer warpgroup + 2 math warpgroups), x as the smem B
# operand by 2-D TMA, K split over a one-wave grid, partials summed by TMA reduce-add (BF16) into an output the kernel
# zeroes itself. New here: the split count from (N, SM count, occupancy), the cost function cost_rq (fitted on this
# GPU) and the dispatch; chenwainuo's prepare-time timing bake is not used. Modified here: the reduce-add epilogue
# waits for the bulk writes to complete (cp.async.bulk.wait_group 0, not .read) and fences the async proxy before the CTA
# exits, so one launch's adds are ordered before the next launch's generic zero stores (skinny engineer, iter 3).
_OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
_SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))


def _c12(fr, dv=1):
    """bf16 fragments [T, KC, 4, 32, 8] -> (uint8 [T, KC, 3, 32, 16], table, escapes [E, 6] (tile, ch, j, lane, v, xor)) or None"""
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
    h7, sg = (b >> 8) & 127, b >> 15
    win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
    B = int(win.argmax())
    d = h7 - B
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, 0).long()
    C = ((d << torch.tensor(_OS[dv], device=dev)) | (sg.long() << torch.tensor(_SS[dv], device=dev))).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero()
    esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
    tab = B * 0x01010101 if dv else sum((B + i) << (8 * i) for i in range(8))
    if not torch.equal(_unc12(data, tab, esc, dv), b):
        return None
    return data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc


def _unc12(data, tab, esc, dv):
    """independent decoder (mirrors the kernel's byte permutes) for the exactness proof"""
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
    L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = (C[..., None] >> torch.tensor(_OS[dv], device=dev)) & 7
    sgn = (C[..., None] >> torch.tensor(_SS[dv], device=dev)) & 1
    tb = torch.tensor([(tab >> (8 * i)) & 255 for i in range(8)], device=dev)
    hi = ((tab & 255) + off if dv else tb[off]) | (sgn << 7)
    lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
    val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, vv, x = esc.t()
        val[t, c, j, l, vv] ^= x << 8
    return val.int()


RQV = [  # (name, NT, ST, GS, PRB, WM, INS, FL) -- chenwainuo's tuples, the subset built here
    ("t32s6hzwE", 32, 6, 1, 0, 0, 0, 9437219),   # + FL bit 5 (EARLY: the W lane issues the first chunks before the CTA barrier)
    ("t16s5hzwE", 16, 5, 1, 0, 0, 0, 9437219),
    ("h32s5hze2", 32, 5, 1, 0, 0, 0, 1075),
    ("d2s5hzwP", 128, 5, 1, 0, 0, 0, 42999939),  # d2s5hzw + FL bit 25 (9449507 | 33554432)
    ("s4s5hzwP", 128, 5, 1, 0, 0, 0, 42991619),  # s4s5hzw + FL bit 25 (9437187 | 33554432)
    ("d2s5hzwP-n64", 64, 5, 1, 0, 0, 0, 42999939),   # integrator: d2s5hzwP at token tiles 64 / 96 (new instances of the
    ("d2s5hzwP-n96", 96, 5, 1, 0, 0, 0, 42999939),   # same template; wgmma n64 / n96 emitted below)
]
RQMS = {}
RQI = {v[0]: i for i, v in enumerate(RQV)}
RQCUR = {RQI[n] for n in ("d2s5hzwP", "s4s5hzwP", "t32s6hzwE", "t16s5hzwE", "d2s5hzwP-n64", "d2s5hzwP-n96")}  # variants that need the FL bit 20 cursor array
RQCU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;                  // packed [NB][KC][8 tiles][1536]
  const uint32_t* esc;               // escape entries, [KS][NB][8][ecap] sentinel-terminated lists (+32 sentinels)
  const uint32_t* esc2;              // FL bit 20: per-(warp,lane) sub-lists [KS][NB][8][32][4], sentinel-terminated
  int ecap;                          // entries per (ks, nb, warp) list slot: fixed stride, so no offset load
  __nv_bfloat16* out;                // [m][N] (in-kernel zeroing only; the reduce-adds go through the out tensor map)
  int* cnt;                          // [2][NB] zero / poll counters (FL bit 1), all zero between launches
  unsigned long long* prof;          // INS stamps [KS][NB][2 WG][16]
  uint32_t* sink;
  int m, N, K, KC, NB, walias, ncnt;
  uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
// wf_rq128b: relaxed (non-release) arrive. The x/W slots are only ever *read* by the consumer (LDS + wgmma, the latter
// retired by wait_group), so the release ordering of the default arrive -- which makes the arrive wait for the LDS just
// issued (P4: 95 clk) -- is not needed.
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
// r6 c12 decode (variant 1), pw10 pw_dec / pw_unit unchanged
__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);
  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);
}
// wf_dilp DILP (FL bit 12): the same 36 ALU ops, written as four independent 3-deep chains: every (hl, hh) pair is
// computed first (8 words, 20 ops, all independent), then the 16 PRMTs (all independent). rq_unit's per-dec form makes the
// compiler walk the four sub-blocks in order (each PRMT waits on its own LDS->LOP3->IADD chain); here the four chains'
// latencies overlap. Same values, same order of A[] writes.
__device__ __forceinline__ void rq_unit_ilp(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  const uint32_t hl0 = (q2.x & 0x87878787u) + Tb, hh0 = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  const uint32_t hl1 = (q2.y & 0x87878787u) + Tb, hh1 = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  const uint32_t hl2 = (q2.z & 0x87878787u) + Tb, hh2 = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  const uint32_t hl3 = (q2.w & 0x87878787u) + Tb, hh3 = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
  A[0] = rq_prmt(q0.x, hl0, 0x5140); A[1] = rq_prmt(q0.x, hl0, 0x7362);
  A[2] = rq_prmt(q0.y, hh0, 0x5140); A[3] = rq_prmt(q0.y, hh0, 0x7362);
  A[4] = rq_prmt(q0.z, hl1, 0x5140); A[5] = rq_prmt(q0.z, hl1, 0x7362);
  A[6] = rq_prmt(q0.w, hh1, 0x5140); A[7] = rq_prmt(q0.w, hh1, 0x7362);
  A[8] = rq_prmt(q1.x, hl2, 0x5140); A[9] = rq_prmt(q1.x, hl2, 0x7362);
  A[10] = rq_prmt(q1.y, hh2, 0x5140); A[11] = rq_prmt(q1.y, hh2, 0x7362);
  A[12] = rq_prmt(q1.z, hl3, 0x5140); A[13] = rq_prmt(q1.z, hl3, 0x7362);
  A[14] = rq_prmt(q1.w, hh3, 0x5140); A[15] = rq_prmt(q1.w, hh3, 0x7362);
}
// wf_rq128b WK: apply one patch-table word (bit 15 valid, 11:8 reg, 7 half, 6:0 xor7) to a decoded A fragment. The
// predicate is per-lane but the *instruction count* is warp-uniform, so the wgmma.fence no longer waits for a walker.
__device__ __forceinline__ void rq_patch(uint32_t (&A)[16], uint32_t w) {
  if (w & 0x8000u) {
    const int r = (int)((w >> 8) & 15);
    const uint32_t xr = (w & 0x7fu) << (8 + ((w >> 7) & 1) * 16);
#pragma unroll
    for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
  }
}
// wf_rq128b FX2: the same walk with a fixed iteration count (warp-uniform instruction count, so the wgmma.fence of the
// warpgroup no longer waits for the warp that happens to walk the longest list). K must be >= the max hits per stage.
__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
#pragma unroll
  for (int it = 0; it < 2; it++) {
    if (nxs == (uint32_t)seq) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
      const bool me = lane == (int)((nx >> 12) & 31);
#pragma unroll
      for (int i = 0; i < 16; i++) if (me && i == r) A[i] ^= xr;
      ++ei;
      if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
      nx = __shfl_sync(0xffffffffu, ec, ei & 31);
      nxs = nx >> 17;
    }
  }
}
// escape fix (pw10 pw_fix3 entry format): entry = seq << 17 | lane << 12 | reg << 8 | half << 7 | xor7, seq = stage within
// the CTA's range. The warp's list is cached in registers, 32 entries per lane-spread window (entry i in lane i % 32), read
// by shfl: no dependent global load per hit (pw10 reloaded the next entry from L2 after every hit, ~600 clk per escape).
__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
// wf_dilp WPF (FL bit 13): the same walk with the next entry's shfl issued before the current entry's 16 predicated XORs,
// so the shfl latency (the only dependent chain in the walk) hides under the apply instead of stalling the wgmma.fence.
__device__ __forceinline__ void rq_fixp(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    uint32_t nxn = __shfl_sync(0xffffffffu, ec, (ei + 1) & 31);
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) { ec = __ldg(el + ei + lane); nxn = __shfl_sync(0xffffffffu, ec, 0); }
    nx = nxn;
    nxs = nx >> 17;
  }
}
// FL bit 20: per-thread staged cursor.  E holds this thread's own escape entries sorted by stage (head = E.x),
// hs = E.x >> 17 kept pre-shifted so the common path is one compare + one branch; no shfl, no cross-lane dependency.
// The apply needs a runtime register index, so it is either 16 predicated XORs (if-converted -> 32 instrs EVERY stage,
// measured: loop body 2120 vs 1120 no-escape) or a real branch around them.  asm volatile cannot be if-converted, so
// rq_xor16 keeps the branch: common path = ISETP + BRA.  FL bit 22 = the __any_sync (warp-uniform branch) flavour.
__device__ __forceinline__ void rq_xor16(uint32_t (&A)[16], uint32_t nx) {
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16), r = (nx >> 8) & 15;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %16, 0;\n\t@p xor.b32 %0, %0, %17;\n\t"
      "setp.eq.u32 p, %16, 1;\n\t@p xor.b32 %1, %1, %17;\n\t"
      "setp.eq.u32 p, %16, 2;\n\t@p xor.b32 %2, %2, %17;\n\t"
      "setp.eq.u32 p, %16, 3;\n\t@p xor.b32 %3, %3, %17;\n\t"
      "setp.eq.u32 p, %16, 4;\n\t@p xor.b32 %4, %4, %17;\n\t"
      "setp.eq.u32 p, %16, 5;\n\t@p xor.b32 %5, %5, %17;\n\t"
      "setp.eq.u32 p, %16, 6;\n\t@p xor.b32 %6, %6, %17;\n\t"
      "setp.eq.u32 p, %16, 7;\n\t@p xor.b32 %7, %7, %17;\n\t"
      "setp.eq.u32 p, %16, 8;\n\t@p xor.b32 %8, %8, %17;\n\t"
      "setp.eq.u32 p, %16, 9;\n\t@p xor.b32 %9, %9, %17;\n\t"
      "setp.eq.u32 p, %16, 10;\n\t@p xor.b32 %10, %10, %17;\n\t"
      "setp.eq.u32 p, %16, 11;\n\t@p xor.b32 %11, %11, %17;\n\t"
      "setp.eq.u32 p, %16, 12;\n\t@p xor.b32 %12, %12, %17;\n\t"
      "setp.eq.u32 p, %16, 13;\n\t@p xor.b32 %13, %13, %17;\n\t"
      "setp.eq.u32 p, %16, 14;\n\t@p xor.b32 %14, %14, %17;\n\t"
      "setp.eq.u32 p, %16, 15;\n\t@p xor.b32 %15, %15, %17;\n\t}"
      : "+r"(A[0]), "+r"(A[1]), "+r"(A[2]), "+r"(A[3]), "+r"(A[4]), "+r"(A[5]), "+r"(A[6]), "+r"(A[7]),
        "+r"(A[8]), "+r"(A[9]), "+r"(A[10]), "+r"(A[11]), "+r"(A[12]), "+r"(A[13]), "+r"(A[14]), "+r"(A[15])
      : "r"(r), "r"(xr));
}
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
__device__ __forceinline__ void rq_xor16s(uint32_t (&A)[16], uint32_t nx) {  // if-convertible 16-way select
  const int r = (int)((nx >> 8) & 15);
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
  for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
}
__device__ __forceinline__ void rq_fixc(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 20: real branch
  while (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
}
__device__ __forceinline__ void rq_fixv(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 22: warp-uniform
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16s(A, E.x); rq_adv(E, hs); }
  }
}
// bit 23: warp-uniform branch (__any_sync) around the asm apply -> the apply is neither if-converted nor hoisted out of
// the loop (micro: loop body 107 vs 101 no-escape, 115 vote+select, 199 asm alone), so wgmma.fence has nothing to wait for
__device__ __forceinline__ void rq_fixw(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
  }
}
// FL bit 25 (wf_escur3 H2b, ported): patch the 8 hi-byte registers instead of the 16 A registers.
// rq_unit_ilp builds A[4g+0]=PRMT(q0,hl_g,0x5140) A[4g+1]=PRMT(q0,hl_g,0x7362) A[4g+2]=PRMT(q0,hh_g,0x5140)
// A[4g+3]=PRMT(q0,hh_g,0x7362), so entry (reg, half) -> H[reg>>1], byte (reg&1)*2 + half => 8 predicated XORs
// instead of 16 (half the apply block, so the taken branch over it is cheap).
__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {
  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
      "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
      "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
      "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
      "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
      "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
      "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
      "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
      : "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {  // K-major SW128: LBO 1, SBO 1024 B, base offset 0
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises the RS pipeline (P4)
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
@@WGMMA@@

template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
struct RqC {
  static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;  // FL bit 4 (rs32): HALF, 64 W rows per CTA
  static constexpr int XBS = MS * XB, WBS = MS * WB;  // MS k64 stages per ring slot (MS = 2: merged k128 slot)
  static constexpr int PTW = 68;  // u32 per (slot, warp): hdr, u0 mask, u1 mask, 2 patch words per lane
  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0);  // WK patch table
};

// Ring: ST k64 slots, slot i = x tile (XB, 1024-aligned) in the x ring + 12 KB W chunk in the W ring. ONE full barrier
// per slot (count 2: the W lane and the x lane each arrive.expect_tx their own bytes; pw24h P4 lesson), a W empty barrier
// (released by every math warp right after its LDS: W is dead once in registers) and an x empty barrier (released after
// the wait_group that retires the slot's wgmmas). The W lane may refill a slot before the x lane: its next arrive on the
// slot's full barrier can only happen after the consumers saw the current phase complete (they LDS after the full wait),
// so phases never mix. Consumers run GS k64 stages per round: GS full waits, one wgmma.fence, 4*GS wgmma, one commit,
// one wait_group 1 (P4: k128 rounds amortise the per-round bookkeeping).
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
__global__ void __launch_bounds__((FL & 1024) ? 256 : 384, (FL & 3072) ? 2 : 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;
  constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;
  constexpr bool MRG = (FL & 64) != 0;    // one empty barrier per slot: the x release is folded into the W release
  constexpr bool RLAX = (FL & 128) != 0;  // relaxed (non-release) empty arrive
  constexpr bool NOE = (FL & 512) != 0;   // PROBE: no escape walk (wrong output, times the floor)
  constexpr bool FX2 = (FL & 16384) != 0;  // fixed-iteration uniform escape loop (bit 14: bit 10 is pw47's H2)
  constexpr bool WK = (FL & 32768) != 0;   // patch-table walker (warp PW+3) instead of the per-warp escape list walk (bit 15: bit 11 is pw47's F2)
  constexpr bool DILP = (FL & 4096) != 0; // wf_dilp: 4 independent decode chains (rq_unit_ilp)
  constexpr bool WPF = (FL & 8192) != 0;  // wf_dilp: escape walk with the next-entry shfl prefetched
  static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");  // ZI: in-kernel zeroing of out (no memset node)
  constexpr bool RES = PRB == 8 || PRB == 10;                           // resident: no TMA, no barriers
  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;       // x streamed
  constexpr bool WON = PRB != 7 && !RES;                               // W streamed
  constexpr bool SELF = PRB == 5 || PRB == 6;                          // producers self-paced (no consumer)
  // rs32 HALF (FL bit 4): one math warpgroup, 64 W rows per CTA (= half h of the 128-row pack block: tiles 4h..4h+3, a
  // contiguous 6,144 B within each 12,288 B chunk); grid x = 2 NB; math WG1 exits at once; NW = math warps
  constexpr bool HALF = (FL & 16) != 0;
  static_assert(!(FL & 65536) || (NT == 128 && GS == MS && (ST >= 5 && ST <= 8) && PRB == 0 && WM <= 1 && INS == 0 && (FL == 65538 || FL == 65539 || FL == 65570 || FL == 65571))
                || (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603), "EH backport approved M128/ST5-8/selfzero full-output variants only");
  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
  // wf_rq32b: 2 CTAs per SM. FL bit 10 (H2): 256-thread CTA = 4 math warps + W lane + x lane + 2 zeroing warps, HALF
  // (64 W rows) only, launch cap 128 regs, math 216 / producer 40. FL bit 11 (F2): 384 threads, full 128 rows, launch
  // cap 84 regs, math 104 / producer 40 (KS must double so the grid still fills 2 x 132 SMs).
  constexpr bool H2 = (FL & 1024) != 0, F2 = (FL & 2048) != 0;
  static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");
  constexpr int PW = H2 ? 4 : 8;                       // first producer warp (W lane = PW, x lane = PW+1, zero = PW+2..)
  constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);     // math-warp setmaxnreg target (H2 pool = 256*128, F2 = 384*80)
  // rs32 EARLY (FL bit 5): the W lane thread itself inits the barriers and issues the first min(ST, KCS) W chunks and x
  // tiles before the CTA-wide __syncthreads (consumers touch the barriers only after it); the lanes resume at stage ST
  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
  // MS (k64 stages per ring slot): one full/empty barrier pair, one MS*12 KB W bulk and MS x tiles per slot; the consumer
  // round must cover a whole slot (GS == MS) so a slot is released exactly once per round
  static_assert(MS == 1 || (GS == MS && !HALF), "MS > 1: GS == MS and no HALF");
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const uint32_t ptab = bars + 24 * ST + 16;  // WK patch table: [slot][warp][hdr + 2 words per lane]
  uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128 + 64 * hh;  // first out column of this CTA
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  const unsigned long long gt0 = INS ? rq_gt() : 0;
  constexpr bool CUR = (FL & 1048576) != 0, NOESC = (FL & 2097152) != 0, VOTE = (FL & 4194304) != 0,
                 VASM = (FL & 8388608) != 0;
  constexpr bool CURP = (FL & 33554432) != 0;  // wf_escur3 H2b: cursor + 8-way hi-byte apply (rq_hi8/rq_fixp8/rq_prmtA)
  // escape-list window issued before the producers start the W flood (a load issued after it waits behind ~28 MB)
  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
  // wf_rq32 FL bit 8 (ESPLIT): the entry x tiles are issued by the x lane (warp 9) in parallel with the W lane's bulks
  // (one bar.sync 6,64 after the init fence); bit 9 (EFENCE): the epilogue's fence.proxy.async.global is dropped (the
  // zeroing warp already fenced its own stores before publishing zflag).  Both measured within noise (batch 3):
  // ESPLIT -0.06..+0.11 us, EFENCE -0.22..+0.05 us on qkv m=32/16 -> no RQV entry uses them (dead code, kept for the
  // record; FL 35 is unchanged).
  constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;
  uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (CUR && warp < NW)  // 16 B per thread, 512 B per warp, coalesced; latency hidden behind the first TMA wait
    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * 32 + lane) * 4);
  uint32_t hs = E4.x >> 17;
  if (ESPLIT && EARLY) {
    if (warp == PW && lane == 0) {
      for (int i = 0; i < ST; i++) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
      }
      asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == PW || (warp == PW + 1 && XON)) asm volatile("bar.sync 6, 64;\n" ::: "memory");
    if (warp == PW && lane == 0) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, WB);
        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);
        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);
      }
    }
    if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t px = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, XB);
        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);
        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);
      }
    }
  } else if (tid == (EARLY ? PW * 32 : 0)) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"((XON ? 2 : 1) + (WK ? 1 : 0)));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (EARLY) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0, px = 0;
      if (HINT) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      }
      for (int s = 0; s < MS * ST && s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS, slot = (s / MS) % ST;
        rq_expect(full + 8 * slot, n * WB);  // two arrivals (count 2), as the W and x lanes would make
        rq_expect(full + 8 * slot, n * XB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pw);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, px);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
      }
    }
  }
  if (tid == (PW + 2) * 32 && XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
  uint32_t ec0 = 0xffffffffu;
  if (WK && warp == PW + 3 && lane < 8) ec0 = __ldg(p.esc + (size_t)((ks * p.NB + nb) * 8 + (lane & 7)) * p.ecap);
  auto walk = [&]() {  // WK patch-table walker (warp PW+3): lane l walks math warp l's escape list and publishes
    // (hdr, 2 words per lane) into the slot's table before arriving on the slot's full barrier
    const int lw = lane & 7;
    const uint32_t* myel = p.esc + (size_t)((ks * p.NB + nb) * 8 + lw) * p.ecap;
    uint32_t* const tb0 = ptabp + lw * C::PTW;
    int ei = 0, slot = 0, r = 0;
    uint32_t ec = ec0, u0 = 0, u1 = 0;
    for (int s = 0; s < KCS; s++) {
      if (s >= ST) rq_wait((MRG ? wempty : xempty) + 8 * slot, (r & 1) ^ 1);
      uint32_t* const tb = tb0 + slot * 8 * C::PTW;
      if (lane < 8) {  // clear the words this slot's previous fill set (the consumer is done with them: xempty)
        uint32_t q0 = tb[1], q1 = tb[2];
        while (q0) { const int l = __ffs((int)q0) - 1; tb[3 + l * 2] = 0u; q0 &= q0 - 1; }
        while (q1) { const int l = __ffs((int)q1) - 1; tb[4 + l * 2] = 0u; q1 &= q1 - 1; }
        tb[0] = 0u; tb[1] = 0u; tb[2] = 0u; u0 = u1 = 0u;
      }
      while (lane < 8 && (ec >> 17) == (uint32_t)s) {
        const int lf = (int)((ec >> 12) & 31), idx = (int)((u0 >> lf) & 1);
        tb[3 + lf * 2 + idx] = 0x8000u | (((ec >> 8) & 15u) << 8) | (((ec >> 7) & 1u) << 7) | (ec & 0x7fu);
        if (idx) u1 |= 1u << lf; else u0 |= 1u << lf;
        ++ei;
        ec = __ldg(myel + ei);
      }
      if (lane < 8) { tb[1] = u0; tb[2] = u1; tb[0] = (u0 | u1) ? 1u : 0u; }
      __syncwarp();
      if (lane == 0) rq_arrive(full + 8 * slot);
      if (++slot == ST) { slot = 0; r++; }
    }
  };
  if (warp >= PW) {  // ---------------- producer warpgroup: W lane (warp PW), x lane (warp PW+1)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0 && WON) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * WB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pol);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF && !XON) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }
    } else if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : (MRG ? wempty : xempty)) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * XB);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) p.prof[cta * 32 + 10] = tw;
    } else if (ZI && warp >= PW + 2) {  // in-kernel zeroing: this CTA's 1/KS token slice of its row block's 128 out columns,
      // then a release increment of the block's counter; every reduce-add into the block first acquires counter == KS
      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        // wait (off the critical path, while the mainloop runs) until every CTA of the block zeroed its slice; publish it
        // to the epilogue through a shared flag. Bounded: a non-co-resident grid traps instead of hanging.
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");  // not co-resident: fail loudly rather than reduce into unzeroed memory
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        // the last of the block's KS pollers resets both counters for the next launch (the kernel boundary orders it)
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
      if (WK && warp == PW + 3) walk();
    } else if (WK && warp == PW + 3) {
      walk();
    }
    return;
  }
  // ---------------- math warpgroups: warp w of WG g decodes W rows 64g + 16w .. +15 of the block (= tile 4g + w = warp)
  if constexpr (MREG == 232) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  else if constexpr (MREG == 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n");
  if (SELF || (HALF && warp >= 4)) return;
  const int g = warp >> 2, w = warp & 3;
  int ei = 0;
  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];  // never zero-filled: scale-d 0 on the CTA's first k16 (a generic write would serialise the pipe, C7515)
  uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
  for (int j = 0; j < GS; j++)
#pragma unroll
    for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
  uint4 Q[GS][3];
#pragma unroll
  for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
  uint32_t sink = 0;
  unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() do { if (INS) tq = clock64(); } while (0)
#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)
  if (INS) { tq0 = clock64(); tq = tq0; }
  const unsigned long long gtl0 = INS ? rq_gt() : 0;
  unsigned long long gtw0 = 0;
  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;  // full rounds, all rounds
  // round G = stages GS*G .. GS*G + GS - 1 (the last round may be partial)
  auto ldr = [&](int G) {  // full waits, LDS of this warp's 48 B per lane per stage, W slots released
#pragma unroll
    for (int j = 0; j < GS; j++) {
      const int s = GS * G + j;
      if (s < KCS) {
        const int slot = RES ? 0 : (s / MS) % ST;
        if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);
        if (PRB != 1 && PRB != 2) {
          const uint32_t a = wl + slot * WBS + (s % MS) * WB;
          Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);
        }
      }
    }
    RQ_T1(1);
    if (!RES && !MRG) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) rq_arrive(wempty + 8 * (((GS * G + j) / MS) % ST));
      }
    }
    RQ_T1(2);
  };
  auto xrel = [&](int G) {
    if (!RES) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) {
          const uint32_t b = (MRG ? wempty : xempty) + 8 * (((GS * G + j) / MS) % ST);
          if (RLAX) rq_arrive_r(b); else rq_arrive(b);
        }
      }
    }
    RQ_T1(7);
  };
  auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {
    if (INS) {  // force the LDS results in: time the data wait separately from the decode ALU work
      uint32_t t = 0;
#pragma unroll
      for (int j = 0; j < GS; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;
      asm volatile("" : "+r"(t));
      sink += t & 1;
      RQ_T1(4);
    }
#pragma unroll
    for (int j = 0; j < GS; j++) {
      if (j < ns) {
        if (PRB == 10) {
#pragma unroll
          for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;
        } else {
          if constexpr (CURP) {
            uint32_t H[8];
            rq_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);
            rq_fixp8(H, GS * G + j, E4, hs);
            rq_prmtA(Q[j][0], Q[j][1], H, A[j]);
          } else {
          const uint32_t* const tb = ptabp + ((((GS * G + j) / MS) % ST) * 8 + (warp & 7)) * C::PTW;
          const uint32_t ph = WK ? tb[0] : 0u, pw0 = WK ? tb[3 + lane * 2] : 0u, pw1 = WK ? tb[4 + lane * 2] : 0u;
          if (DILP) rq_unit_ilp(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          else rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          if (WK) {
            if (__builtin_expect(ph != 0u, 0)) { rq_patch(A[j], pw0); rq_patch(A[j], pw1); }
          } else if constexpr (CUR && VASM) rq_fixw(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR && VOTE) rq_fixv(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR) rq_fixc(A[j], GS * G + j, E4, hs);
          else if (NOE) { } else if (FX2) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else if (WPF) rq_fixp(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          }
        }
      }
    }
    RQ_T1(3);
  };
  auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {  // NSC: compile-time stage count of this round
    constexpr int NS = decltype(NSC)::value;
    rq_facc<ND>(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < NS; j++) {
      const int s = GS * G + j;
      const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);
#pragma unroll
      for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc<ND>(D);
    if (INS && G == 0) gtw0 = rq_gt();
    RQ_T1(5);
  };
  auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
    for (int j = 0; j < GS; j++) rq_fa(A[j]);
  };
  if (PRB == 1 || PRB == 2 || PRB == 3) {
#pragma unroll 1
    for (int G = 0; G < NGT; G++) {
      ldr(G);
      if (PRB == 3) {
        dec(G, KCS - GS * G, A0);
#pragma unroll
        for (int j = 0; j < GS; j++)
#pragma unroll
          for (int i = 0; i < 16; i++) sink ^= A0[j][i];
      }
      if (PRB != 1) xrel(G);
    }
  } else if (PRB == 0 || PRB == 4 || RES) {
    // WM 0: dec(G) -> issue(G) -> LDS(G+1) -> wait_group 1 -> release x(G-1)  (decode on the wait->issue chain)
    // WM 1: issue(G) -> LDS(G+1) + dec(G+1) under wgmma(G) -> wait_group 0 -> release x(G) at once
    // WM 2: issue(G) -> LDS(G+1) + dec(G+1) -> wait_group 1 -> release x(G-1): the decode of the next round runs under
    //       the two queued groups; A triple-buffered (G-1 still in flight, G queued, G+1 being written)
    uint32_t A2[GS][16];
#pragma unroll
    for (int j = 0; j < GS; j++)
#pragma unroll
      for (int i = 0; i < 16; i++) A2[j][i] = 0u;
    auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {
      if (WM == 0) {
        dec(G, decltype(NSC)::value, A);
        mma(G, NSC, A);
        if (G + 1 < NGT) ldr(G + 1);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      } else if (WM == 1) {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fa(A);
        RQ_T1(6);
        xrel(G);
      } else {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      }
    };
    using FULLR = std::integral_constant<int, GS>;
    using ONER = std::integral_constant<int, 1>;
    ldr(0);
    if (WM != 0) dec(0, GS, A0);
    int G = 0;
    if (WM == 2) {  // buffer of round G = G % 3; host guarantees KCS >= GS
      round(0, FULLR{}, A0, A1, A2);
      G = 1;
#pragma unroll 1
      for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }
      if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }
      if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }
      if (GS > 1 && NGT > NGF) {
        const int b = G % 3;
        if (b == 0) round(G, ONER{}, A0, A1, A2);
        else if (b == 1) round(G, ONER{}, A1, A2, A0);
        else round(G, ONER{}, A2, A0, A1);
        G++;
      }
    } else {
      round(0, FULLR{}, A0, A1, A1);
      G = 1;
#pragma unroll 1
      for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }
      if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }
      if (GS > 1 && NGT > NGF) {  // partial last round (KCS % GS stages; GS = 2: one stage), buffer parity by G
        if (G & 1) round(G, ONER{}, A1, A0, A0);
        else round(G, ONER{}, A0, A1, A1);
        G++;
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    rq_facc<ND>(D);
    fa(A0); fa(A1); fa(A2);
    if (WM != 1) xrel(NGT - 1);
  }
  if (INS) pc[0] = clock64() - tq0;
  const unsigned long long gtl1 = INS ? rq_gt() : 0;
  RQ_T0();
  if (PRB == 0 || PRB == 7) {  // ---------------- epilogue: stmatrix.trans -> SW128 slab [NT tok][64 n] -> TMA reduce-add
    if (PRB == 7) {
#pragma unroll
      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;
    }
    if constexpr (FL & 65536) {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
    // rs128b FL bit 16 (EH): two token halves per warpgroup slab, the first half's reduce-add issued before the second
    // half's stmatrix (the TMA read of half 0 overlaps the stmatrix of half 1); the out map's box is NT / 2 tokens.
    // FL bit 17 (EP): the issuing thread polls the zero flag before its stmatrix instead of after the slab barrier.
    constexpr bool EH = (FL & 65536) != 0, EP = false;  // EH only: historical EP is deliberately unported
    const bool issuer = (w == 0 && lane == 0);
    auto zpoll = [&]() {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
    };
    if (EP && issuer) zpoll();
    auto stsm = [&](int pp) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    auto issue = [&](int tok0, uint32_t src) {
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
    };
    if (EH) {
#pragma unroll
      for (int pp = 0; pp < NT / 32; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (issuer) {
        if (!EP) zpoll();
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
#pragma unroll
      for (int pp = NT / 32; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (INS) ce[2] = clock64() - ce0;
        issue(NT / 2, slab + (NT / 2) * 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");  /* integrator: full wait + proxy fence (was .read) */ asm volatile("fence.proxy.async.global;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    } else {
#pragma unroll
      for (int pp = 0; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (!EP) zpoll();
        if (INS) ce[2] = clock64() - ce0;
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");  /* integrator: full wait + proxy fence (was .read) */ asm volatile("fence.proxy.async.global;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    } else {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int pp = 0; pp < NT / 16; pp++) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    if (INS) ce[1] = clock64() - ce0;
    if (w == 0 && lane == 0) {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        if (!EFENCE) asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      if (INS) ce[2] = clock64() - ce0;
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (INS) ce[3] = clock64() - ce0;
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");  /* integrator: full wait + proxy fence (was .read) */ asm volatile("fence.proxy.async.global;\n" ::: "memory");
      if (INS) ce[4] = clock64() - ce0;
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    }
  } else {
    if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;
  }
  if (INS && w == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];
    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }
  }
#undef RQ_T0
#undef RQ_T1
#endif
}

typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128B swizzle; out-of-range rows read as 0 and are not written
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  auto k = rq<NT, ST, GS, PRB, WM, INS, FL, MS>;
  if (info) {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
    if (info == 4) {  // wf_rq32b: CTAs per SM at this launch geometry (regs + smem)
      int nb = 0;
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (FL & 1024) ? 256 : 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
      return nb;
    }
    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
  }
  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
  if constexpr (NT == 32 && (ST == 4 || ST == 5) && FL == 52) {
    if (p.m != 32 || p.N != 8192 || p.K != 1024 || p.KC != 16 || KS != 1 || p.walias != 0) return -45;
  }
  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
  RqTmap tx, to;
  int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3((FL & 1024) ? 256 : 384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,
              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
  RqP p = {};
  if (!info) {
    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
    if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
    const int64_t nl = KS * W.size(0) * 8;
    if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
    if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
    p.ncnt = (int)cnt.numel();
    if (esc2.numel() && esc2.numel() < nl * 128) return -14;
    p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);
    p.esc2 = esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;
    p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
    p.prof = prof.numel() >= 2 * KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
    p.sink = (uint32_t*)sink.data_ptr();
    p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
    p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);
  }
  switch (v) {
@@CASES@@
  }
  return -2;
}
"""


def _rqwg(n):
    """rq_wgmma<n>: wgmma.mma_async m64n<n>k16 f32 += bf16 (A: 4 registers) x bf16 (B: smem descriptor), scale-d from a
    register (0 on the CTA's first k16: no accumulator zero-fill), scale-a = scale-b = 1, trans-b = 0"""
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    a = ", ".join("%%%d" % (nd + i) for i in range(4))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
             "    : %s\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(scd));\n}\n")
            % (n, nd, nd + 5, n, d, a, nd + 4, outs))


def _rqss(n):
    nd = n // 2
    d = ", ".join("%%%d" % i for i in range(nd))
    outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
    return (("template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n"
             "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
             "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n\"\n"
             "    : %s\n    : \"l\"(da), \"l\"(db), \"r\"(scd));\n}\n")
            % (n, nd, nd + 2, n, d, nd, nd + 1, outs))


def _rqsrc(vs):
    cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % (i, ", ".join(str(a) for a in v[1:8] + (RQMS.get(v[0], 1),)))
                      for i, v in enumerate(vs))
    return RQCU.replace("@@WGMMA@@", _rqwg(16) + _rqwg(32) + _rqwg(64) + _rqwg(96) + _rqwg(128) + _rqwg(256) + _rqss(128) + _rqss(256)).replace("@@CASES@@", cases)


RQFLAGS = ["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr"]
def _pack_nat(w):
    """pw10 _pack_nat: bf16 [N, K] -> A fragments [N/16, K/64, 4 steps, 32 lanes, 8] in natural k order (wgmma B = x
    in natural k): step q, lane g*4+t, value v = (kh, half, e) holds W[16T + 8*half + g][64c + 16q + 8*kh + 2t + e]"""
    N, K = w.shape
    W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)  # T, half, g, c, q, kh, t, e
    return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()


def _rqpack(w):
    """12-bit pack re-blocked to 128-row blocks: [N/128][K/64][8 tiles][1536 B] (one 12,288 B bulk copy per stage),
    the decode table word, and the escape rows (tile, chunk, step, lane, value, xor); None if the pack is not exact"""
    N, K = w.shape
    c = _c12(_pack_nat(w), 1)
    if c is None or N % 128:
        return None
    data, tab, esc = c
    T, KC = data.shape[:2]
    lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
    return lay, tab, esc


def _rqunpack(lay, tab, esc, N, K):
    """independent check of the re-blocking: unpack [NB][KC][8][1536] with _unc12 and undo _pack_nat -> bf16 [N, K]"""
    NB, KC = lay.shape[:2]
    data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
    v = _unc12(data, tab, esc, 1)  # [T, KC, 4, 32, 8] int32 bf16 bits
    W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)  # T, c, q, g, t, kh, half, e
    return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)  # int32 bf16 bits (compare with w.view(int16) & 0xffff)


def _rqesc(esc6, NB, KC, KS, dev):
    """escape lists for grid (NB, KS): one fixed-stride slot of CAP entries per (ks, nb, warp) (CAP a multiple of 32,
    > the longest list, so every list ends in a sentinel), + 32 trailing sentinels; int32 [KS*NB*8*CAP + 32]"""
    G = KS * NB * 8
    if len(esc6):
        tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
        nb, wt = tile // 8, tile % 8
        s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
        ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
        u = ch - s0[ks]
        ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
        gw = (ks * NB + nb) * 8 + wt
        o = torch.argsort(gw * 65536 + u)
        gw, ent = gw[o], ent[o]
        rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
        cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
    else:
        cap = 32
    arr = torch.full((G * cap + 32,), 0xffffffff, dtype=torch.long, device=dev)
    if len(esc6):
        arr[gw * cap + rank] = ent
    arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
    return arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev)


def _rqesc2(esc6, NB, KC, KS, dev, CAPT=4):
    """FL bit 20 lists: one fixed slot of CAPT entries per (ks, nb, warp, lane), sorted by stage, sentinel-terminated
    -> int32 [KS*NB*8*32*CAPT].  Returns (arr, max entries in any slot); arr is None if a slot overflows CAPT."""
    G = KS * NB * 8
    if not len(esc6):
        return torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.int32, device=dev), 0
    tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
    nb, wt = tile // 8, tile % 8
    s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
    ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
    u = ch - s0[ks]
    ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
    slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
    o = torch.argsort(slot * 65536 + u)
    slot, ent = slot[o], ent[o]
    rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
    mx = int(rank.max()) + 1
    if mx > CAPT:
        return None, mx
    arr = torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.long, device=dev)
    arr[slot * CAPT + rank] = ent
    return torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx




_RQ_EXT = None
_OCC_RQ = {}
_RQ_PROF = torch.empty(0, dtype=torch.int64)
# cost_rq constants, fitted on rq_bench over 4 layers x m 16..128 x 5 variants (logs3/rq_bench1.log), judge convention:
RQ_T0, RQ_TN = 3.1, 2.8      # fixed us: launch + ring fill + the reduce-add epilogue, which grows with the token tile
RQ_R = 33.6e3                # bytes / us of 12-bit W per SM (the loop is the weight stream at every token tile)
RQ_Q = 2.4e-5                # us per k64 stage per (out-of-range token row)^2: TMA zero-fill of a partial x tile


def _rq_ext():
    global _RQ_EXT
    if _RQ_EXT is None:
        src = _rqsrc(RQV)
        name = "okc_bf16_proj_rq_%08x" % zlib.crc32(src.encode())   # one build per variant set (no cache collisions)
        _RQ_EXT = load_inline(name, cpp_sources="int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, "
                              "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, "
                              "torch::Tensor, torch::Tensor, int64_t);", cuda_sources=src, functions=["rqrun"],
                              extra_cuda_cflags=RQFLAGS, verbose=False)
    return _RQ_EXT


def _rq_occupancy(dev):
    """CTAs per SM of each rq variant at its launch geometry (registers + shared memory), from the driver."""
    if not _OCC_RQ:
        e = torch.empty(0, dtype=torch.int32, device=dev)
        for vi in range(len(RQV)):
            _OCC_RQ[vi] = max(0, int(_rq_ext().rqrun(vi, e, e, e, e, e, e, 1, 0, 0, _RQ_PROF, e, 4)))
    return _OCC_RQ


def rq_split(vi, N, Kp, sms):
    """K split of variant vi: the largest grid of 128-row blocks x splits that is co-resident in one wave (the in-kernel
    zeroing handshake waits for all splits of a block), at least GS k64 stages per split; 0 if none."""
    _, NT, ST, GS, PRB, WM, INS, FL = RQV[vi]
    gx = (N // 128) * (2 if FL & 16 else 1)
    occ = _OCC_RQ.get(vi, 0)
    if N % 128 or Kp % 64 or occ < 1 or gx > occ * sms:
        return 0
    KS = min(64, occ * sms // gx, Kp // 64 // GS)
    return KS if KS >= 1 else 0


def cost_rq(vi, N, Kp, m, sms, m_lo=None):
    NT, FL = RQV[vi][1], RQV[vi][7]
    KS = rq_split(vi, N, Kp, sms)
    if m > NT or KS == 0:
        return None
    grid = (N // 128) * (2 if FL & 16 else 1) * KS
    used = -(-grid // _OCC_RQ[vi])                           # SMs the one-wave grid occupies
    stages = -(-Kp // 64 // KS)
    short = NT - (m if m_lo is None else m_lo)               # x tile rows past the token count (zero-filled by TMA)
    return (RQ_T0 + RQ_TN * NT / 128.0 + 1.5 * N * Kp / (used * RQ_R) + RQ_Q * stages * short ** 2
            + LT_T_OFS)                                      # (to the eval convention of the other engines' constants)


def pack_rq(w, vi, sms, cache):
    """12-bit pack (exactness proven by an independent unpack; one per matrix) + the escape lists for the variant's
    split count."""
    N, K = w.shape
    key = (w.data_ptr(), N, K)
    if key not in cache:
        pk = _rqpack(w)
        ok = pk is not None and torch.equal(_rqunpack(*pk, N, K), w.view(torch.int16).int() & 0xffff)
        cache[key] = pk if ok else None
    if cache[key] is None:
        return None
    lay, tab, esc6 = cache[key]
    KS = rq_split(vi, N, K, sms)
    esc = _rqesc(esc6, lay.shape[0], lay.shape[1], KS, w.device)[0]
    esc2 = torch.empty(0, dtype=torch.int32, device=w.device)
    if vi in RQCUR:
        esc2, _ = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, w.device)
        if esc2 is None:
            return None             # a lane's escape list overflows the cursor's 4 slots
    return {"lay": lay, "tab": tab, "esc": esc, "esc2": esc2, "KS": KS, "N": N,
            "cnt": torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=w.device),
            "sink": torch.zeros(4, dtype=torch.int32, device=w.device)}


def _bucket_lo(b):
    """Smallest token count served by bucket b."""
    lo = [c for c in M_BUCKETS if c < b]
    return lo[-1] + 1 if lo else 1


def _bucket(m):
    for b in M_BUCKETS:
        if m <= b:
            return b
    return 1 << 30


def _rows(layer, m, n_full):
    return UNPOOL_SLICE if layer == "unpooler" and m <= SLICED_MAX_TOKENS else n_full


def _plans(layer, w_list, m, sms, occ_sk, occ_wg, open_ended=False, m_lo=None):
    """All feasible (engine, cfg index, est us) for token count m, cheapest first (ties: listing order).
    open_ended: the plan also serves larger m, so configs whose grid must be fully resident (GR) are excluded.
    m_lo: the smallest token count the plan serves (engines whose cost grows as m falls are costed there)."""
    m_lo = m if m_lo is None else m_lo
    N = w_list[0].shape[0]
    Kp = sum(p.shape[1] for p in w_list)
    router = layer == "router"
    cands = []
    for ci, cfg in enumerate(SK_CONFIGS):
        if cfg[7] != router:
            continue
        bpw = 1.5 if cfg[5] == 1 else 2.0
        t = cost_sk(cfg, N, Kp, m, sms, occ_sk[ci], bpw)
        if t is not None:
            cands.append(("sk", ci, t))
    if router:
        t = cost_rk(m, sms)
        if t is not None:
            cands.append(("rk", rk_splits(m, sms), t))
        for ci in range(len(RF_CONFIGS)):
            t = cost_rf(ci, N, Kp // 2, m)
            if t is not None:
                cands.append(("rf", ci, t))
        if N == 256 and Kp == 2 * 8192:     # rt's layout: the router's 16 row groups x 128 hi | lo units
            for ci, cfg in enumerate(RT_CONFIGS):
                t = cost_rt(cfg, m, sms, _OCC_RT[ci])
                if t is not None:
                    cands.append(("rt", ci, t))
    else:
        cands.append(("cb", 0, cost_cb(N, Kp, m, sms)))
        for wr, wk in DD_GEOMS:
            t = cost_dd(wr, wk, N, Kp, m, sms)
            if t is not None:
                cands.append(("dd", _DD_INST.index(_dd_inst(1 if m <= 8 else 2, N, Kp, wr, wk)), t))
        for ci in range(len(S2_GEOMS)):
            t = cost_s2(ci, N, Kp, m, sms, _OCC_S2)
            if t is not None:
                cands.append(("s2", ci, t))
        for ci in range(len(CG_NTH)):
            t = cost_cg(ci, N, Kp, m)
            if t is not None:
                cands.append(("cg", ci, t))
        if m > 8:
            for ci in LT_TILES:
                t = cost_lt(ci, N, Kp, m, sms)
                if t is not None:
                    cands.append(("lt", ci, t))
        for vi in range(len(RQV)):
            t = cost_rq(vi, N, Kp, m, sms, m_lo)
            if t is not None:
                cands.append(("rq", vi, t))
        if 32 < m <= MC_BNS[-1]:
            for ci in range(len(MC_CONFIGS)):
                t = cost_mc(ci, N, Kp, m, sms)
                if t is not None:
                    cands.append(("mc", ci, t))
        if m > 32:
            for ci in range(len(SX_CONFIGS)):
                if open_ended:
                    continue      # the zeroing handshake spins on partner CTAs: never for the open-ended bucket
                t = cost_sx(ci, N, Kp, m, sms)
                if t is not None:
                    cands.append(("sx", ci, t))
    if m > 8:
        for ci, cfg in enumerate(WG_CONFIGS):
            if cfg[6] != router or (router and cfg[0] != 1):
                continue
            if open_ended and len(cfg) > 9 and cfg[9]:
                continue
            t = cost_wg(cfg, N, Kp, m, sms, occ_wg[ci], 1.5)
            if t is not None:
                cands.append(("wg", ci, t))
    return sorted(cands, key=lambda c: c[2])   # stable: equal estimates keep the listing order


def _plan(layer, w_list, m, sms, occ_sk, occ_wg):
    """Cheapest (engine, cfg index, est us) for token count m."""
    cands = _plans(layer, w_list, m, sms, occ_sk, occ_wg)
    return cands[0] if cands else None


def _gr_buffers(pk, cfg, m_max):
    """Workspace [tiles][S][BN][R] FP32 and monotonic counters for the split-K-over-CTAs reduction."""
    WF, NR, KW, BN, NST, S = cfg[:6]
    tiles = (pk["grid"] // S) * -(-m_max // BN)
    pk["ws"] = torch.empty(tiles * S * BN * NR * 64, dtype=torch.float32, device=pk["w"].device)
    pk["cnt"] = torch.zeros(tiles, dtype=torch.int32, device=pk["w"].device)


def pack_rt(w, S, WK):
    """Router FP32 [256, 8192] -> BF16 hi | lo units in mma A-fragment order, [KU][S][16 groups][WK][8][32 lanes][8]
    (layout of Nathen Fernandes's pack_small_router, MIT)."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // S // WK
    return data.view(16, S, WK, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()


def _layer_parts(weights, layer, n):
    if layer == "router":
        w = weights["router"][:n]
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        return [hi.contiguous(), lo.contiguous()], w
    return [weights[layer][:n].contiguous()], weights[layer][:n]


def _run(entry, x, out):
    kind, ci, pk = entry
    if kind == "cb":
        torch.mm(x, pk["w"].t(), out=out)
        return
    if kind == "lt":
        _lt_ext().lt_run(x, pk["w"], out, pk["ws"], _lt_layout(ci), _lt_cfg(ci))
        return
    if kind == "rt":
        _ext().rt_run(ci, pk["w"], x, out, _NORES)
        return
    if kind == "rf":
        _rf_ext().rf_run(ci, pk["w"], x, out)
        return
    if kind == "rq":
        rc = _rq_ext().rqrun(ci, pk["lay"], x, out, pk["esc"], pk["esc2"], pk["cnt"], pk["KS"], pk["tab"], 0, _RQ_PROF,
                             pk["sink"], 0)
        if rc:
            raise RuntimeError(f"rq: launch failed ({rc})")
        return
    if kind == "mc":
        _mc_ext().mc_run(ci, pk["w"], x, out, _NOMC, pk["N"], pk["tiles"], 0)
        return
    if kind == "sx":
        _sx_ext().sx_run(ci, pk["w"], x, out, pk["N"], pk["tiles"], 0, pk["cnt"])
        return
    if kind == "dd":
        rc = _DD_EXT.dd_cap2_b_cpssm_launch(ci, pk["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), pk["esc"].data_ptr(), x.shape[0],
                                            pk["N"], pk["K"], pk["WR"], pk["WK"], pk["KU"], 1, pk["t01"], pk["u01"],
                                            torch.cuda.current_stream().cuda_stream, 0)
        if rc:
            raise RuntimeError(f"dd: launch failed ({rc})")
        return
    if kind == "cg":
        _s2_ext().cgemv(pk["L"], pk["C"], x, pk["tab"], pk["pmax"], out, pk["base4"], ci)
        return
    if kind == "s2":
        m = x.shape[0]
        _s2_ext().sk2(pk["w"], x, out, pk["tab"], pk["pmax"], pk["b4"], m, pk["N"], x.shape[1], ci, _s2_tokr(m), 0,
                      _S2_DUMMY)
        return
    if kind == "rk":   # split count from the actual token count (the plan may serve a bucket of them)
        _ext().rk_run(pk["w"], x, out, rk_splits(x.shape[0], pk["sms"]), pk["zc"])
        return
    if kind == "sk":
        _ext().sk_run(ci, pk["w"], pk["esc"], x, out, pk["N"], pk["Kx"], pk["Kc"], pk["b0"], pk["b1"], pk["grid"], _NORES)
    else:
        _ext().wg_run(ci, pk["w"], pk["esc"], x, out, pk["N"], pk["Kx"], pk["Kc"], pk["Ut"], pk["b0"], pk["b1"],
                      pk["grid"], pk.get("ws", _NOWS), pk.get("cnt", _NOCNT), _NORES)


_NORES = torch.empty(0, dtype=torch.int64)
_OCC_RT = [[0, 0, 0, 0] for _ in range(8)]
_OCC_S2 = {}
_S2_DUMMY = torch.empty(0, dtype=torch.int64)
_NOWS = torch.empty(0, dtype=torch.float32)
_NOCNT = torch.empty(0, dtype=torch.int32)


def _selftest(entry, layer, w_list, w_ref, m, dev):
    """Random x with a power-of-two probe row against an FP64 reference (a quarter of the judge's tolerances)."""
    N = w_list[0].shape[0]
    K = w_list[0].shape[1]
    gen = torch.Generator(device=dev).manual_seed(1234 + m)
    x = torch.randn((m, K), generator=gen, device=dev)
    x[m - 1].zero_()
    x[m - 1, (m * 131) % K] = 16.0
    x = x.to(torch.bfloat16).contiguous()
    f32 = layer == "router"
    out = torch.empty((m, N), dtype=torch.float32 if f32 else torch.bfloat16, device=dev)
    _run(entry, x, out)
    if f32:
        hi, lo = w_list
        ref = x.double() @ (hi.double() + lo.double()).T
    else:
        ref = x.double() @ w_list[0].double().T
    tol = 1e-4 if f32 else 1e-2
    d = out.double() - ref
    rows = d.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
    lim = tol / 2 if entry[0] in ("rq", "sx") else tol / 4    # rq / sx add their K-split partials in BF16 (TMA reduce-add)
    ok = bool(torch.isfinite(out).all()) and float(d.norm() / ref.norm()) <= lim and float(rows.max()) <= tol
    ok = ok and float(rows[m - 1]) <= 2.5e-4
    return ok


def prepare(weights):
    dev = weights["o"].device
    ext = _ext()
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    xq = torch.empty((8, 64), dtype=torch.bfloat16, device=dev)
    oq = torch.empty((8, 16), dtype=torch.bfloat16, device=dev)
    occ_sk = [_occupancy("sk", ci, xq, oq) for ci in range(len(SK_CONFIGS))]
    occ_wg = [_occupancy("wg", ci, xq, oq) for ci in range(len(WG_CONFIGS))]
    for ci in range(len(RT_CONFIGS)):
        res = torch.zeros(4, dtype=torch.int64)
        ext.rt_run(ci, xq, xq, oq, res)
        _OCC_RT[ci] = [int(v) for v in res.tolist()]
    s2x = _s2_ext()
    for ci in range(len(S2_GEOMS)):
        for tokr in S2_TOKR:
            _OCC_S2[(ci, tokr)] = [int(v) for v in s2x.sk2_occ(ci, tokr)]
    s2_comp = {}
    _mc_occupancy(dev)
    _sx_occupancy(dev)
    _rq_occupancy(dev)
    rq_cache = {}
    _dd_build(sorted({(_rows(l, mm, weights[l].shape[0]), LAYER_K[l]) for l in ("qkv_gate", "o", "pooler", "unpooler")
                      for mm in (1, 16)}), sms)
    packs, plans, plans_tok = {}, {}, {}
    rk_counters = torch.zeros(64, dtype=torch.int32, device=dev)   # monotonic grid counters of rk (one per grid size)
    lt_ws = torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=dev)    # cuBLASLt workspace
    for layer in ("qkv_gate", "o", "pooler", "unpooler", "router"):
        n_full = weights[layer].shape[0]
        for b in M_BUCKETS + (1 << 30,):
            m = min(b, 512)
            n = _rows(layer, b if b < (1 << 30) else 512, n_full)
            w_list, w_ref = _layer_parts(weights, layer, n)
            cands = _plans(layer, w_list, m, sms, occ_sk, occ_wg, b >= (1 << 30), _bucket_lo(b))
            for slot, allowed in (("plans", None), ("plans_tok", "lt")):
                # plans_tok: the cheapest plan without lt, for token counts in the bucket that 64 does not divide
                if slot == "plans_tok" and (plans[(layer, b)] is None or plans[(layer, b)][0] != "lt"):
                    continue
                entry = None
                # the cheapest plan that packs (a matrix may exceed a format's escape capacity) and passes its self-test
                for kind, ci, _ in [c for c in cands if c[0] != allowed][:4]:
                    if kind == "lt":
                        cfg = _lt_layout(ci) & 2     # one copy per weight layout ([N, K] or transposed [K, N])
                    elif kind == "rt":
                        cfg = RT_CONFIGS[ci]
                    elif kind == "rf":
                        cfg = "f32"                      # the raw FP32 rows serve every rf instance
                    elif kind == "mc":
                        cfg = 0                          # one pack serves every mc configuration
                    elif kind == "sx":
                        cfg = SX_CONFIGS[ci][0]          # one pack per tile height
                    elif kind == "rq":
                        cfg = ci
                    elif kind == "s2":
                        cfg = S2_GEOMS[ci][:5]   # the stream depends on the row / warp geometry only
                    elif kind == "cg":
                        cfg = "planes"           # one row-major 12-bit copy serves every cg config
                    elif kind == "dd":
                        cfg = _DD_INST[ci][10:12]   # the stream depends on the warp geometry only
                    else:
                        cfg = ci if kind in ("rk", "cb") else (SK_CONFIGS if kind == "sk" else WG_CONFIGS)[ci]
                    key = (layer, n, kind, cfg if kind not in ("rk", "cb") else 0)
                    try:
                        if key not in packs:
                            if kind == "cb":
                                packs[key] = {"w": w_list[0].contiguous(), "N": n}
                            elif kind == "lt":
                                packs[key] = {"w": (w_list[0].t() if cfg else w_list[0]).contiguous(), "N": n, "ws": lt_ws,
                                                  "sms": sms}
                            elif kind == "rk":
                                packs[key] = {"w": torch.cat(w_list, dim=1).contiguous(), "zc": rk_counters, "N": n, "sms": sms}
                            elif kind == "rt":
                                packs[key] = {"w": pack_rt(weights["router"], cfg[1], cfg[2]), "N": n}
                            elif kind == "rf":
                                packs[key] = {"w": weights["router"][:n].float().contiguous(), "N": n}
                            elif kind == "mc":
                                packs[key] = pack_mc(w_list[0])
                            elif kind == "sx":
                                packs[key] = pack_sx(w_list[0], cfg)
                            elif kind == "rq":
                                pk = pack_rq(w_list[0], ci, sms, rq_cache)
                                if pk is None:
                                    raise ValueError("rq: 12-bit pack not exact or escape cursor overflow")
                                packs[key] = pk
                            elif kind == "dd":
                                pk = pack_dd(w_list[0], cfg[0], cfg[1])
                                if pk is None:
                                    raise ValueError("dd: 12-bit packing or escape lists do not fit")
                                packs[key] = pk
                            elif kind == "cg":
                                pk = pack_cg(w_list[0])
                                if pk is None:
                                    raise ValueError("cg: too many escapes for the 12-bit planes")
                                packs[key] = pk
                            elif kind == "s2":
                                pk = pack_s2(w_list[0], S2_GEOMS[ci], s2_comp)
                                if pk is None:
                                    raise ValueError("s2: too many escapes for the 12-bit tile units")
                                packs[key] = pk
                            else:
                                packs[key] = (pack_sk if kind == "sk" else pack_wg)(w_list, LAYER_K[layer], cfg)
                                if kind == "wg" and len(cfg) > 9 and cfg[9]:
                                    _gr_buffers(packs[key], cfg, 1024)
                        if kind == "lt" and not (0 <= _lt_ext().lt_check(m, n, LAYER_K[layer], _lt_layout(ci),
                                                                         _lt_cfg(ci)) <= lt_ws.numel()):
                            raise ValueError("lt: configuration rejected at this shape")
                        entry = (kind, ci, packs[key])
                        if kind == "sx":   # per-plan L2 split-K workspace, sized for the bucket's largest m
                            entry = (kind, ci, dict(packs[key], cnt=_sx_workspace(ci, packs[key]["tiles"], m, dev)))
                        if not _selftest(entry, layer, w_list, w_ref, max(1, min(m, 300)), dev):
                            entry = None
                    except (ValueError, RuntimeError):
                        entry = None
                    if entry is not None:
                        break
                (plans if slot == "plans" else plans_tok)[(layer, b)] = entry
    torch.cuda.synchronize()
    state = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    state["plans"] = plans
    state["plans_tok"] = plans_tok
    return state


def _fallback(x, layer, n, state):
    """cuBLAS (SGLang's own path), used only if a plan failed its self-test."""
    if layer != "router":
        return F.linear(x, state[layer][:n])
    if x.shape[0] <= 8:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m = x.shape[0]
    entry = state["plans"].get((layer, _bucket(m)))
    if entry is not None and entry[0] == "lt" and (m % LT_TOK or -(-n // entry[1]) * (m // LT_TOK) > _lt_slots(entry[2]["sms"])):
        entry = state["plans_tok"].get((layer, _bucket(m)))     # lt only for full token tiles in one wave
    if entry is None or entry[2]["N"] != n or (entry[0] == "rk" and rk_splits(m, entry[2]["sms"]) == 0):
        return _fallback(x, layer, n, state)
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    _run(entry, x.contiguous(), out)
    return out
