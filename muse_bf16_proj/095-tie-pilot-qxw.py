# okc: problem=muse_bf16_proj
"""Dense projections for Muse Spark Open on H200: one custom Hopper kernel per call.

out^T = W x^T (swap-AB): the weight rows are the wgmma M dimension (64 per tile) and the tokens the wgmma N
dimension (8..256), so a handful of tokens wastes nothing. Weights stream once through a TMA / bulk-copy
pipeline (repacked in prepare() into a tile-major, pre-swizzled layout so every stage is one contiguous copy);
split-K runs across a thread-block cluster, the partials meet in shared memory via st.async (no workspace, no
second kernel). The router's FP32 weights run as a BF16 hi + lo pair with FP32 accumulation, both halves in
one kernel. A second kernel (mma.sync m16n8k16, CTA = 16-64 weight rows over all of K, no split-K) serves the m <= 16 shapes
whose weights are too narrow for 64-row split-K tiles. The router splits K across CTAs and adds FP32 partials
straight into its FP32 output with red.global.add (every CTA zeroes a share first, ordered by a resident-grid
count/generation barrier). A third kernel takes qkv_gate at 33-192 tokens and the pooler at 33-64 and 129-256: 64 weight rows x
64-256 tokens per CTA (x by a TMA tensor map), K split into an owner and helpers whose FP32 partials come back
through an L2 workspace while the owner still streams (see the kernel comment). Shapes the kernels do not win
go to cuBLAS exactly as SGLang does.
"""

from typing import TypedDict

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
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


CUDA_SRC = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
                      uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

// K-major operand, 128B swizzle, 8-row atoms of 1024 B.
DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
// after fence.mbarrier_init the barrier itself needs no release (CUTLASS: cluster_arrive_relaxed)
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<8>(float (&d)[4], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<16>(float (&d)[8], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<32>(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<64>(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(1));
}

DEVI uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

template <bool OUTF32>
DEVI void store4(void* out, size_t o, float4 v) {
  if (OUTF32) {
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + o) = v;
  } else {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + o) = pk;
  }
}
template <bool OUTF32>
DEVI void store1(void* out, size_t o, float v) {
  if (OUTF32) reinterpret_cast<float*>(out)[o] = v;
  else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(v);
}

// out[M, N] = x[M, K] @ W[N, K]^T, computed as out^T = W x^T: wgmma M = 64 rows of W, wgmma N = MT tokens.
// A CTA owns BN = 64 * RT * NWG rows (each consumer warpgroup RT row tiles) and MT tokens, over a range of
// K. Stages hold CPS 64-wide K chunks. grid (N / BN, ceil(M / MT), S), cluster (R, 1, S): the R CTAs of a
// cluster row share x tiles (each loads MT / R token rows and multicasts them); the S CTAs of a cluster
// column split K: ranks 1.. push their fp32 partials into rank 0's shared memory with st.async, rank 0 sums.
// W: tile-major [N/64][KCW][64][64] (KCW = KC, or 2 KC with HILO: hi and lo chunks alternate); either a 4D
// map (kk, r, chunk, tile) or, WBULK, 1D bulk copies of the same layout pre-swizzled (128B pattern).
// X map 3D (kk, token, chunk), box (64, MT / R, R == 1 ? CPS : 1).
template <int MT, int NWG, int RT, int CPS, int STAGES, bool HILO, bool OUTF32, bool WBULK, bool KS, int NACC_, bool CLU, bool XTHR, bool ATOM, bool FIN>
__global__ void __launch_bounds__((NWG + 1) * 128, 1)
skinny_gemm(const CUtensorMap* __restrict__ tmWp, const CUtensorMap* __restrict__ tmXp,
            const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, void* __restrict__ out, int M, int N, int KC,
            int R, int S, unsigned long long* __restrict__ ctr, float* __restrict__ wsf,
            unsigned long long* dbg, int diag) {
  dbg = nullptr;  // timestamps compiled out (their branches cost 2-4 % on H200 even when null)
  const int S_k = S;          // K splits (grid z)
  // ATOM: splits meet through FP32 atomics in the output; FIN: through FP32 atomics in a zeroed workspace that
  // the tile's last-arriving CTA converts to the BF16 output and zeroes again. Neither uses a cluster.
  if (ATOM || FIN) { R = 1; }
  if (!CLU) { R = 1; if (!ATOM && !FIN) S = 1; }
  if (XTHR) R = 1;
  const CUtensorMap& tmW = *tmWp;
  const CUtensorMap& tmX = *tmXp;
  constexpr int NH = HILO ? 2 : 1;
  // KS: the NWG consumer warpgroups take alternate stages of the same rows (combined through smem at the
  // end) instead of owning different rows
  constexpr int RTB = KS ? RT : RT * NWG;
  constexpr int BN = 64 * RTB;
  constexpr int CPSW = CPS * NH;
  constexpr int W_BYTES = RTB * CPSW * 8192;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int PITCH = BN + 4;  // S == 1 tile: floats per token row
  constexpr int TP = MT + 4;     // split tiles: [row][token], floats per row
  constexpr int NT = (NWG + 1) * 128;
  constexpr bool BPUSH = MT >= 64;  // large partials: stage in smem, one bulk copy per peer
  constexpr int RED_BYTES = (MT * PITCH > BN * TP ? MT * PITCH : BN * TP) * 4;
  constexpr int XCH_BYTES = KS ? (NWG - 1) * 128 * RT * (MT / 2) * 4 : 0;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES + XCH_BYTES ? STAGES * STAGE_BYTES : RED_BYTES + XCH_BYTES;
  // split-K: rank q owns rows [ceil(q BN / S), ceil((q + 1) BN / S)); peers push their part of that slice
  const int SLICE = (BN + S - 1) / S;
  const int SLOT = SLICE * TP * 4;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const uint32_t bar_recv = bar_empty + STAGES * 8;
  const uint32_t recv = (bar_recv + 16 + 127) & ~127u;
  unsigned long long* atom_slot = reinterpret_cast<unsigned long long*>(base_ptr + (bar_recv + 8 - base));
  float* recv_ptr = reinterpret_cast<float*>(base_ptr + (recv - base));
  float* red = reinterpret_cast<float*>(base_ptr);

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int kz = blockIdx.z;             // split-K index == cluster z
  const int rx = blockIdx.x % R;         // position in the multicast group
  const int tile0 = blockIdx.x * RTB;
  const int row0 = tile0 * 64;
  const int tok0 = blockIdx.y * MT;
  const int nst = KC / CPS;              // stages over the whole K
  const int st_begin = (int)(((long long)kz * nst) / S);
  const int nk = (int)(((long long)(kz + 1) * nst) / S) - st_begin;
  if (ATOM || FIN) S = 1;  // K is split S_k ways above; everything below runs as an unsplit tile
  const int bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (dbg && tid == 0) dbg[bid * 8 + 0] = gtimer();
  if (diag & 64) return;  // launch-latency probe

  if (tid == 0) {
    if (!(diag & 8)) {
      if (!WBULK) prefetch_tmap(&tmW);
      if (!XTHR) prefetch_tmap(&tmX);
    }
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, XTHR ? 129 : 1);
      mbar_init(bar_empty + 8 * s, (KS ? 1 : NWG) * R);
    }
    mbar_init(bar_recv, 1);
    if (S > 1) {
      const int q0 = (kz * BN + S - 1) / S, q1 = ((kz + 1) * BN + S - 1) / S;
      mbar_expect_tx(bar_recv, (uint32_t)((S - 1) * (q1 - q0) * (BPUSH ? TP : MT) * 4));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if ((diag & 16) && WBULK && R == 1) {
      const uint64_t pw = policy_evict_first();
      const int n0 = nk < STAGES ? nk : STAGES;
      for (int it = 0; it < n0; ++it) {
        const uint32_t fb = bar_full + 8 * it;
        mbar_expect_tx(fb, (diag & 1) ? W_BYTES : STAGE_BYTES);
        const int kc = (st_begin + it) * CPS;
#pragma unroll
        for (int t = 0; t < RTB; ++t)
          bulk_load(base + it * STAGE_BYTES + t * CPSW * 8192, wsw + ((size_t)(tile0 + t) * (KC * NH) + kc * NH) * 8192,
                    CPSW * 8192, fb, pw);
      }
      if (dbg) dbg[bid * 8 + 3] = gtimer();
    }
  }
  if (CLU && R > 1) {
    cluster_sync();
  } else {
    if (CLU && S > 1) {
      if (diag & 256) cluster_arrive();
      else cluster_arrive_relaxed();
    }
    __syncthreads();
  }

  if (wg == 0) {
    if (XTHR || tid == 0) {
      const uint64_t pw = policy_evict_first();
      const uint64_t px = policy_evict_last();
      const int xrows = MT / R;
      const uint16_t mask = (uint16_t)(((1u << R) - 1u) << (R * kz));
      const bool early = (diag & 16) && WBULK && R == 1;
      for (int it = 0; it < nk; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) {
          if (R > 1) mbar_wait_cluster(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
          else mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
        }
        const uint32_t fb = bar_full + 8 * s;
        const uint32_t sw = base + s * STAGE_BYTES;
        const int kc = (st_begin + it) * CPS;
        if (dbg && it == 0 && !early && tid == 0) dbg[bid * 8 + 3] = gtimer();
        if (tid == 0 && !(early && it < STAGES)) mbar_expect_tx(fb, ((diag & 1) || XTHR) ? W_BYTES : STAGE_BYTES);
        if (tid == 0) {
        if (early && it < STAGES) {
        } else if (WBULK && (diag & 32)) {
#pragma unroll
          for (int t = 0; t < RTB; ++t)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(sw + t * CPSW * 8192), "l"(wsw + ((size_t)(tile0 + t) * (KC * NH) + kc * NH) * 8192),
                            "r"(CPSW * 8192), "r"(fb) : "memory");
        } else if (WBULK) {
#pragma unroll
          for (int t = 0; t < RTB; ++t)
            bulk_load(sw + t * CPSW * 8192, wsw + ((size_t)(tile0 + t) * (KC * NH) + kc * NH) * 8192, CPSW * 8192,
                      fb, pw);
        } else {
          tma_load_4d(sw, &tmW, fb, 0, 0, kc * NH, tile0, pw);
        }
        if ((diag & 1) || XTHR) {
        } else if (R > 1) {
#pragma unroll
          for (int j = 0; j < CPS; ++j)
            tma_load_3d_mc(sw + W_BYTES + j * MT * 128 + rx * xrows * 128, &tmX, fb, 0, tok0 + rx * xrows, kc + j,
                           mask, px);
        } else {
          tma_load_3d(sw + W_BYTES, &tmX, fb, 0, tok0, kc, px);
        }
        }
        if (XTHR) {
          // x chunk j, token row, 16-byte piece c -> swizzled smem; rows past M are zero-filled
          const uint32_t sxs = sw + W_BYTES;
          for (int e = tid; e < CPS * MT * 8; e += 128) {
            const int j = e / (MT * 8), rem = e % (MT * 8), row = rem / 8, c16 = rem % 8;
            const int tok = tok0 + row;
            const __nv_bfloat16* src = xg + (size_t)(tok < M ? tok : 0) * (KC * 64) + (kc + j) * 64 + c16 * 8;
            const uint32_t dst = sxs + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
          }
          asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
        }
      }
    }
  } else {
    const int c = wg - 1;
    if (ATOM) {
      // ctr[0] counts arrivals, ctr[1] is a generation number. Each CTA's consumers note the generation, zero the
      // CTA's share of the FP32 output and arrive; the last arrival resets the count and bumps the generation,
      // so a CTA that sees a new generation knows every zero is visible. All CTAs are resident (checked at
      // launch). Done by the consumers while the producer already streams.
      const int ct = tid - 128, NC = NWG * 128;
      unsigned int* cnt = reinterpret_cast<unsigned int*>(ctr);
      if (ct == 0) {
        unsigned int g0;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(g0) : "l"(cnt + 1) : "memory");
        *atom_slot = g0;
      }
      const unsigned G = gridDim.x * gridDim.y * gridDim.z;
      const size_t total4 = (size_t)M * N / 4;
      const size_t per = (total4 + G - 1) / G;
      const size_t z0 = (size_t)bid * per, z1 = z0 + per < total4 ? z0 + per : total4;
      float4* o4 = reinterpret_cast<float4*>(out);
      for (size_t i = z0 + ct; i < z1; i += NC) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      named_bar(3, NC);
      if (ct == 0) {
        __threadfence();
        if (atomicAdd(cnt, 1u) == G - 1) {
          cnt[0] = 0;
          __threadfence();
          atomicAdd(cnt + 1, 1u);
        }
      }
    }

    // independent accumulator sets break the wgmma dependency chain for small token tiles
    constexpr int NACC = NACC_ > 0 ? NACC_ : (MT <= 32 ? 4 : (MT <= 64 ? 2 : 1));
    float acc[RT][MT / 2];
    float acc2[NACC > 1 ? NACC - 1 : 1][RT][MT / 2];
#pragma unroll
    for (int t = 0; t < RT; ++t)
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) {
        acc[t][i] = 0.f;
#pragma unroll
        for (int a = 0; a < NACC - 1; ++a) acc2[a][t][i] = 0.f;
      }
    const uint32_t grp0 = CLU ? cluster_rank() - rx : 0;
    int prev_s = -1;
    for (int it = KS ? c : 0; it < nk; it += KS ? NWG : 1) {
      const int s = it % STAGES;
      mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
      if (S > 1 && R == 1 && it == (KS ? c : 0)) cluster_wait();  // pairs with the arrive after init
      if (dbg && tid == 128 && it == 0) dbg[bid * 8 + 1] = gtimer();
      const uint32_t sw = base + s * STAGE_BYTES;
      const uint32_t sx = sw + W_BYTES;
      wgmma_fence();
      if (!(diag & 2))
#pragma unroll
      for (int j = 0; j < CPS; ++j) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t db = make_desc(sx + j * MT * 128 + kk * 32);
#pragma unroll
          for (int h = 0; h < NH; ++h)
#pragma unroll
            for (int t = 0; t < RT; ++t) {
              const uint64_t da = make_desc(sw + (((KS ? 0 : c * RT) + t) * CPSW + j * NH + h) * 8192 + kk * 32);
              const int a = ((j * 4 + kk) * NH + h) % NACC;
              if (a == 0) wgmma_bf16<MT>(acc[t], da, db);
              else wgmma_bf16<MT>(acc2[a > 0 ? a - 1 : 0][t], da, db);
            }
        }
      }
      wgmma_commit();
      if (KS || (diag & 128)) {
        // the other warpgroups keep the tensor pipe busy (or, for a tiny token tile, the MMA is cheap): hand
        // the stage back as soon as it is read
        wgmma_wait<0>();
        prev_s = s;
      } else {
        wgmma_wait<1>();
      }
      if (prev_s >= 0 && (tid & 127) == 0) {
        if (R > 1) {
          for (int q = 0; q < R; ++q) mbar_arrive_cluster(mapa(bar_empty + 8 * prev_s, grp0 + q));
        } else {
          mbar_arrive(bar_empty + 8 * prev_s);
        }
      }
      prev_s = s;
    }
    if (S > 1 && R == 1 && (KS ? c : 0) >= nk) cluster_wait();  // no stage at all: still pair the arrive
    wgmma_wait<0>();
#pragma unroll
    for (int t = 0; t < RT; ++t) {
      fence_regs(acc[t]);
#pragma unroll
      for (int a = 0; a < NACC - 1; ++a) {
        fence_regs(acc2[a][t]);
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) acc[t][i] += acc2[a][t][i];
      }
    }
    if (dbg && tid == 128) dbg[bid * 8 + 2] = gtimer();
    const int w = (tid & 127) / 32, l = tid & 31;
    named_bar(1, NWG * 128);  // every consumer warpgroup is done reading the stages
    const int rbase = KS ? 0 : c * RT;
    bool active = true;
    if (KS && NWG > 1) {
      float* xch = reinterpret_cast<float*>(base_ptr + RED_BYTES);
      if (c > 0) {
#pragma unroll
        for (int t = 0; t < RT; ++t)
#pragma unroll
          for (int i = 0; i < MT / 2; ++i) xch[(((c - 1) * RT + t) * (MT / 2) + i) * 128 + (tid & 127)] = acc[t][i];
      }
      named_bar(1, NWG * 128);
      if (c == 0) {
        for (int c2 = 1; c2 < NWG; ++c2)
#pragma unroll
          for (int t = 0; t < RT; ++t)
#pragma unroll
            for (int i = 0; i < MT / 2; ++i) acc[t][i] += xch[(((c2 - 1) * RT + t) * (MT / 2) + i) * 128 + (tid & 127)];
      } else {
        active = false;
      }
    }
    if (!active) {
    } else if (S == 1) {
#pragma unroll
      for (int t = 0; t < RT; ++t) {
        const int r = (rbase + t) * 64 + w * 16 + l / 4;
#pragma unroll
        for (int i = 0; i < MT / 8; ++i) {
          const int tk = i * 8 + (l % 4) * 2;
          red[tk * PITCH + r] = acc[t][4 * i + 0];
          red[(tk + 1) * PITCH + r] = acc[t][4 * i + 1];
          red[tk * PITCH + r + 8] = acc[t][4 * i + 2];
          red[(tk + 1) * PITCH + r + 8] = acc[t][4 * i + 3];
        }
      }
    } else if (BPUSH) {
      // whole partial -> red [row][token]; each peer's rows go out as one bulk copy
#pragma unroll
      for (int t = 0; t < RT; ++t) {
        const int r = (rbase + t) * 64 + w * 16 + l / 4;
#pragma unroll
        for (int i = 0; i < MT / 8; ++i) {
          const int tk = i * 8 + (l % 4) * 2;
          *reinterpret_cast<float2*>(red + r * TP + tk) = make_float2(acc[t][4 * i + 0], acc[t][4 * i + 1]);
          *reinterpret_cast<float2*>(red + (r + 8) * TP + tk) = make_float2(acc[t][4 * i + 2], acc[t][4 * i + 3]);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      constexpr int WRITERS = KS ? 128 : NWG * 128;
      named_bar(2, WRITERS);
      if (tid == 128) {
        if (dbg) dbg[bid * 8 + 4] = gtimer();
        const uint32_t col0 = cluster_rank() - R * kz;
        for (int q = 0; q < S; ++q) {
          if (q == kz) continue;
          const int q0 = (q * BN + S - 1) / S, q1 = ((q + 1) * BN + S - 1) / S;
          const int slot = kz < q ? kz : kz - 1;
          bulk_s2c(mapa(recv + slot * SLOT, col0 + R * q), base + q0 * TP * 4, (q1 - q0) * TP * 4,
                   mapa(bar_recv, col0 + R * q));
        }
      }
    } else {
      if (dbg && tid == 128) dbg[bid * 8 + 4] = gtimer();
      const uint32_t col0 = cluster_rank() - R * kz;  // rank of (rx, kz = 0)
#pragma unroll
      for (int t = 0; t < RT; ++t) {
#pragma unroll
        for (int h8 = 0; h8 < 2; ++h8) {
          const int r = (rbase + t) * 64 + w * 16 + l / 4 + 8 * h8;
          const int q = (r * S) / BN;  // owner
          if (q == kz) {
#pragma unroll
            for (int i = 0; i < MT / 8; ++i) {
              const int tk = i * 8 + (l % 4) * 2;
              *reinterpret_cast<float2*>(red + r * TP + tk) = make_float2(acc[t][4 * i + 2 * h8], acc[t][4 * i + 2 * h8 + 1]);
            }
          } else {
            const int q0 = (q * BN + S - 1) / S;
            const int slot = kz < q ? kz : kz - 1;
            const uint32_t dst = mapa(recv + slot * SLOT + (r - q0) * TP * 4, col0 + R * q);
            const uint32_t rbar = mapa(bar_recv, col0 + R * q);
#pragma unroll
            for (int i = 0; i < MT / 8; ++i) {
              const int tk = i * 8 + (l % 4) * 2;
              st_async_v2(dst + tk * 4, acc[t][4 * i + 2 * h8], acc[t][4 * i + 2 * h8 + 1], rbar);
            }
          }
        }
      }
    }
  }

  const int mvalid = min(MT, M - tok0);
  if (S == 1) {
    __syncthreads();
    if (ATOM) {
      if (tid == 0) {
        const unsigned int g0 = (unsigned int)*atom_slot;
        unsigned int g;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(reinterpret_cast<unsigned int*>(ctr) + 1) : "memory");
        } while (g == g0);
      }
      __syncthreads();
    }
    const int items = mvalid * (BN / 4);
    for (int i = tid; i < items; i += NT) {
      const int t = i / (BN / 4), r4 = (i % (BN / 4)) * 4;
      const float4 v = *reinterpret_cast<const float4*>(red + t * PITCH + r4);
      if (ATOM || FIN) {
        float* p = (FIN ? wsf : reinterpret_cast<float*>(out)) + (size_t)(tok0 + t) * N + row0 + r4;
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      } else if (!(diag & 4)) {
        store4<OUTF32>(out, (size_t)(tok0 + t) * N + row0 + r4, v);
      }
    }
    if (FIN) {
      // count in; the last of the tile's S_k CTAs reads the sums, writes BF16 and leaves zeros behind
      __threadfence();
      __syncthreads();
      volatile unsigned int* flag = reinterpret_cast<volatile unsigned int*>(atom_slot);
      if (tid == 0) {
        unsigned int* cnt = reinterpret_cast<unsigned int*>(ctr) + blockIdx.x + gridDim.x * blockIdx.y;
        const unsigned int old = atomicAdd(cnt, 1u);
        const unsigned int last = old == (unsigned int)(S_k - 1);
        if (last) *cnt = 0u;  // every arrival of this launch is in
        *flag = last;
      }
      __syncthreads();
      if (*flag) {
        __threadfence();
        for (int i = tid; i < items; i += NT) {
          const int t = i / (BN / 4), r4 = (i % (BN / 4)) * 4;
          float4* p = reinterpret_cast<float4*>(wsf + (size_t)(tok0 + t) * N + row0 + r4);
          const float4 v = __ldcg(p);
          __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
          store4<false>(out, (size_t)(tok0 + t) * N + row0 + r4, v);
        }
      }
    }
  } else {
    if (R == 1 && wg == 0) cluster_wait();
    __syncthreads();
    mbar_wait(bar_recv, 0);
    if (BPUSH && R == 1) cluster_arrive();  // our slice is in: peers' bulk copies have read their sources
    if (dbg && tid == 0) dbg[bid * 8 + 5] = gtimer();
    const int q0 = (kz * BN + S - 1) / S, q1 = ((kz + 1) * BN + S - 1) / S;
    const int rows = q1 - q0;
    const int tg = (mvalid + 3) / 4;
    const int items = rows * tg;
    for (int i = tid; i < items; i += NT) {
      const int rr = i % rows, t4 = (i / rows) * 4, r = q0 + rr;
      float4 v = *reinterpret_cast<const float4*>(red + r * TP + t4);
      for (int p = 0; p < S - 1; ++p) {
        const float4 u = *reinterpret_cast<const float4*>(recv_ptr + p * (SLOT / 4) + rr * TP + t4);
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      const size_t o = (size_t)(tok0 + t4) * N + row0 + r;
      if (diag & 4) continue;
      store1<OUTF32>(out, o, v.x);
      if (t4 + 1 < mvalid) store1<OUTF32>(out, o + N, v.y);
      if (t4 + 2 < mvalid) store1<OUTF32>(out, o + 2 * (size_t)N, v.z);
      if (t4 + 3 < mvalid) store1<OUTF32>(out, o + 3 * (size_t)N, v.w);
    }
  }
  if (dbg && tid == 0) dbg[bid * 8 + 6] = gtimer();
  if (BPUSH && S > 1 && R == 1) cluster_wait();  // keep our staged partial alive until every peer has it
  if (R > 1) cluster_sync();
  if (dbg && tid == 0) dbg[bid * 8 + 7] = gtimer();
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

static int encode(CUtensorMap* tm, const void* ptr, int rank, const long long* dims, const long long* strides_bytes,
                  const int* box) {
  cuuint64_t gd[5], gs[4];
  cuuint32_t bx[5], es[5];
  for (int i = 0; i < rank; ++i) { gd[i] = dims[i]; bx[i] = box[i]; es[i] = 1; }
  for (int i = 0; i < rank - 1; ++i) gs[i] = strides_bytes[i];
  CUresult r = get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, const_cast<void*>(ptr), gd, gs, bx, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return (int)r;
}

int sk_make_xmap(void* tm_out, const void* x, int M, int K, int rows, int cps) {
  long long xd[3] = {64, M, K / 64};
  long long xs[2] = {(long long)K * 2, 128};
  int xb[3] = {64, rows, cps};
  return encode((CUtensorMap*)tm_out, x, 3, xd, xs, xb);
}
int sk_make_map(void* tm_out, const void* ptr, int rank, const long long* dims, const long long* strides,
                const long long* box) {
  int b[5];
  for (int i = 0; i < rank; ++i) b[i] = (int)box[i];
  return encode((CUtensorMap*)tm_out, ptr, rank, dims, strides, b);
}

template <int MT, int NWG, int RT, int CPS, int STAGES, bool HILO, bool OUTF32, bool WBULK, bool KS, int NACC_, bool CLU, bool XTHR, bool ATOM, bool FIN>
static int launch_t(const CUtensorMap* tmWd, const CUtensorMap* tmXd, const void* wsw, const void* x, void* out, int M,
                    int N, int K, int R, int S, unsigned long long* ctr, float* wsf, unsigned long long* dbg, int query,
                    int diag, cudaStream_t st) {
  constexpr int NH = HILO ? 2 : 1;
  constexpr int RTB = KS ? RT : RT * NWG;
  constexpr int BN = 64 * RTB;
  constexpr int STAGE_BYTES = RTB * CPS * NH * 8192 + CPS * MT * 128;
  constexpr int PITCH = BN + 4, TP = MT + 4;
  constexpr int RED_BYTES = (MT * PITCH > BN * TP ? MT * PITCH : BN * TP) * 4;
  constexpr int XCH_BYTES = KS ? (NWG - 1) * 128 * RT * (MT / 2) * 4 : 0;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES + XCH_BYTES ? STAGES * STAGE_BYTES : RED_BYTES + XCH_BYTES;
  const int SLOT = ((BN + S - 1) / S) * TP * 4;
  const int Sr = (ATOM || FIN) ? 1 : S;
  const int smem = 1024 + MAIN_BYTES + STAGES * 16 + 16 + 128 + (Sr > 1 ? (Sr - 1) * SLOT : 0);
  auto kern = skinny_gemm<MT, NWG, RT, CPS, STAGES, HILO, OUTF32, WBULK, KS, NACC_, CLU, XTHR, ATOM, FIN>;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024) != cudaSuccess) return -1;
    if (CLU) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  if (smem > 227 * 1024) return -4;
  if (!CLU && R * ((ATOM || FIN) ? 1 : S) != 1) return -5;
  if (FIN && (OUTF32 || ATOM || CLU || R != 1 || ((ctr == nullptr || wsf == nullptr) && !query))) return -9;
  if (XTHR && R != 1) return -6;
  if (ATOM && (!OUTF32 || R != 1 || (ctr == nullptr && !query))) return -7;
  if ((K / 64) % CPS != 0 || N % BN != 0 || MT % R != 0 || (MT / R) % 8 != 0) return -3;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / BN, (M + MT - 1) / MT, S);
  cfg.blockDim = dim3((NWG + 1) * 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = R;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = (ATOM || FIN) ? 1 : S;
  cfg.attrs = attr;
  cfg.numAttrs = (R * Sr > 1) ? 1 : 0;
  int KC = K / 64;
  if (ATOM) {
    // the ticket barrier needs every CTA resident at once
    int per_sm = 0, dev = 0, nsm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NWG + 1) * 128, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    const long long G = (long long)cfg.gridDim.x * cfg.gridDim.y * cfg.gridDim.z;
    if (G > (long long)per_sm * nsm) return query ? 0 : -8;
    if (query) return 1 << 20;
  }
  if (FIN && query) return 1 << 20;  // no CTA waits for another: no residency condition
  if (query) {
    int nc = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
    return e == cudaSuccess ? nc : -1000 - (int)e;
  }
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tmWd, tmXd, (const uint8_t*)wsw, (const __nv_bfloat16*)x, out, M, N, KC, R, S, ctr, wsf, dbg, diag);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int sk_run(int cfg_id, const void* wmap, const void* wsw, const void* x, void* out, int M, int N, int K, int R,
           int S, unsigned long long* ctr, float* wsf, unsigned long long* dbg, int query, int diag, cudaStream_t st) {
  // wmap: device buffer of 2 tensor maps (W, X)
  const CUtensorMap* tmWd = (const CUtensorMap*)wmap;
  const CUtensorMap* tmXd = tmWd + 1;
  switch (cfg_id) {
    case 0: return launch_t<8, 1, 1, 4, 4, false, false, true, false, 0, true, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 1: return launch_t<8, 2, 1, 4, 4, false, false, true, true, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 2: return launch_t<8, 1, 1, 4, 4, false, false, true, false, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 3: return launch_t<8, 1, 1, 1, 4, true, true, true, false, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 4: return launch_t<16, 1, 1, 4, 4, false, false, true, false, 0, true, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 5: return launch_t<16, 2, 1, 4, 4, false, false, true, true, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 6: return launch_t<16, 1, 1, 4, 4, false, false, true, false, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 7: return launch_t<16, 1, 1, 1, 4, true, true, true, false, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 8: return launch_t<32, 1, 1, 4, 4, false, false, true, false, 0, true, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 9: return launch_t<32, 1, 1, 4, 4, false, false, true, false, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 10: return launch_t<32, 1, 1, 1, 8, true, true, true, false, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 11: return launch_t<32, 1, 1, 1, 4, true, true, true, false, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 12: return launch_t<64, 2, 1, 1, 6, true, true, true, true, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 13: return launch_t<128, 2, 1, 1, 6, true, true, true, true, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    case 14: return launch_t<128, 2, 1, 1, 4, true, true, true, true, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
    default: return -100;
  }
}

DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI void ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

DEVI uint64_t gtimer_m() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int MT, int RB, int CPS, int STAGES, int NW>
__global__ void __launch_bounds__(32 * (NW + 1))
mms_gemm(const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
         int M, int N, int KC, unsigned long long* dbg) {
  dbg = nullptr;  // timestamps compiled out (their branches cost 2-4 % on H200 even when null)
  constexpr int RT = RB / 16;                   // 16-row sub-tiles
  constexpr int NTT = MT / 8;                   // 8-token sub-tiles
  constexpr int W_BYTES = RB * CPS * 128;
  constexpr int XP = CPS * 128 + 16;            // x row pitch: one bulk copy per row, padded against conflicts
  constexpr int X_BYTES = MT * XP;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int STEPS = CPS * 4;                // k16 steps per stage
  constexpr int RP = MT + 1;                    // reduction pitch (floats per row)
  constexpr int RED_BYTES = NW * RB * RP * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, warp = tid / 32, l = tid & 31;
  const int row0 = blockIdx.x * RB;
  const int nk = KC / CPS;
  const int K = KC * 64;

  if (dbg && tid == 0) dbg[blockIdx.x * 8] = gtimer_m();
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, 1);
      mbar_init(bar_empty + 8 * s, NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp == NW) {
    // producer warp: lane 0 bulk-copies the weight stage, all lanes cp.async the M real x rows
    const uint64_t pw = policy_evict_first();
    const uint64_t px = policy_evict_last();
    const uint8_t* wbase = wsw + (size_t)blockIdx.x * KC * RB * 128;
    for (int it = 0; it < nk; ++it) {
      const int s = it % STAGES;
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sw = base + s * STAGE_BYTES;
      const int kc = it * CPS;
      if (dbg && l == 0 && it == 0) dbg[blockIdx.x * 8 + 3] = gtimer_m();
      if (l == 0) {
        mbar_expect_tx(fb, W_BYTES + M * CPS * 128);
        bulk_load(sw, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
      }
      __syncwarp();
      for (int row = l; row < M; row += 32)
        bulk_load(sw + W_BYTES + row * XP, xg + (size_t)row * K + kc * 64, CPS * 128, fb, px);
    }
  } else {
    float acc[RT][NTT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int t = 0; t < NTT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[r][t][i] = 0.f;
    // lane roles: A ldmatrix.x4 rows (l & 15), k half (l >> 4); B ldmatrix.x2 token (l & 7), k half ((l >> 3) & 1)
    const int arow = l & 15, ahalf = l >> 4;
    const int btok = l & 7, bhalf = (l >> 3) & 1;
    const bool tok_ok[2] = {true, true};
    (void)tok_ok;
    for (int it = 0; it < nk; ++it) {
      const int s = it % STAGES;
      mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
      if (dbg && it == 0 && tid == 0) dbg[blockIdx.x * 8 + 1] = gtimer_m();
      const uint32_t sw = base + s * STAGE_BYTES;
      const uint32_t sx = sw + W_BYTES;
#pragma unroll
      for (int st = warp; st < STEPS; st += NW) {
        const int j = st / 4, kk = st % 4;
        uint32_t b[NTT][2];
#pragma unroll
        for (int t = 0; t < NTT; ++t) {
          const int tok = t * 8 + btok;
          ldsm_x2(b[t], sx + tok * XP + j * 128 + (2 * kk + bhalf) * 16);
          if (t * 8 + l / 4 >= M) { b[t][0] = 0u; b[t][1] = 0u; }  // fragment token l / 4 past M
        }
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          uint32_t a[4];
          const int row = r * 16 + arow;
          ldsm_x4(a, sw + j * RB * 128 + row * 128 + (((2 * kk + ahalf) ^ (row & 7)) << 4));
#pragma unroll
          for (int t = 0; t < NTT; ++t) mma16816(acc[r][t], a, b[t]);
        }
      }
      __syncwarp();
      if (l == 0) mbar_arrive(bar_empty + 8 * s);
    }
    if (dbg && tid == 0) dbg[blockIdx.x * 8 + 2] = gtimer_m();
    // partial [warp][row][token] -> smem
    float* red = reinterpret_cast<float*>(base_ptr);
    asm volatile("bar.sync 1, %0;" :: "r"(32 * NW) : "memory");  // all stages consumed
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int t = 0; t < NTT; ++t) {
        const int rr = r * 16 + l / 4, tt = t * 8 + 2 * (l % 4);
        float* p = red + (warp * RB + rr) * RP + tt;
        p[0] = acc[r][t][0];
        p[1] = acc[r][t][1];
        p[8 * RP] = acc[r][t][2];
        p[8 * RP + 1] = acc[r][t][3];
      }
    asm volatile("bar.sync 1, %0;" :: "r"(32 * NW) : "memory");
    for (int i = tid; i < RB * M; i += 32 * NW) {
      const int rr = i % RB, tt = i / RB;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red[(w * RB + rr) * RP + tt];
      out[(size_t)tt * N + row0 + rr] = __float2bfloat16_rn(v);
    }
    if (dbg && tid == 0) dbg[blockIdx.x * 8 + 6] = gtimer_m();
  }
}

template <int MT, int RB, int CPS, int STAGES, int NW>
static int mms_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, cudaStream_t st,
                        unsigned long long* dbg) {
  constexpr int STAGE_BYTES = RB * CPS * 128 + MT * (CPS * 128 + 16);
  constexpr int RED_BYTES = NW * RB * (MT + 1) * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16;
  auto kern = mms_gemm<MT, RB, CPS, STAGES, NW>;
  static bool init = false;
  if (!init) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    init = true;
  }
  if (M > MT || N % RB != 0 || (K / 64) % CPS != 0) return -3;
  kern<<<N / RB, 32 * (NW + 1), SMEM, st>>>((const uint8_t*)wsw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, M, N,
                                           K / 64, dbg);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int mms_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, cudaStream_t st,
            unsigned long long* dbg) {
  switch (cfg_id) {
    case 0: return mms_launch_t<8, 32, 8, 3, 8>(wsw, x, out, M, N, K, st, dbg);
    case 1: return mms_launch_t<8, 64, 2, 6, 8>(wsw, x, out, M, N, K, st, dbg);
    case 2: return mms_launch_t<8, 16, 16, 3, 8>(wsw, x, out, M, N, K, st, dbg);
    default: return -100;
  }
}

template <> __device__ __forceinline__ void wgmma_bf16<96>(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<192>(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<256>(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "l"(da), "l"(db), "r"(1));
}

DEVI uint64_t gtimer_b() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void stmatrix_x4_trans(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEVI uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int MT, int NWG, int STAGES>
__global__ void __launch_bounds__((NWG + 1) * 128, 1)
big_gemm(const __grid_constant__ CUtensorMap tmX, const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out,
         float4* __restrict__ ws, unsigned int* __restrict__ ctr, int M, int N, int KC, int S, int E,
         unsigned long long* dbg) {
  dbg = nullptr;  // timestamps compiled out (their branches cost 2-4 % on H200 even when null)
  constexpr int BN = 64 * NWG;
  constexpr int W_BYTES = NWG * 8192;
  constexpr int X_BYTES = MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int OP = BN * 2 + 16;                   // output tile pitch (bytes per token row)
  constexpr int OUT_BYTES = MT * OP;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > OUT_BYTES ? STAGES * STAGE_BYTES : OUT_BYTES;
  constexpr int NJ = MT / 8;                        // 8-token chunks of the accumulator
  constexpr int NC = NWG * 128;
  // a partial streams back in NPC pieces of NJP chunks, each piece no larger than a stage
  constexpr int NJP = (NJ * NC * 16 <= STAGE_BYTES) ? NJ : ((NJ / 2) * NC * 16 <= STAGE_BYTES ? NJ / 2 : NJ / 4);
  constexpr int NPC = NJ / NJP;
  constexpr int PIECE = NJP * NC * 16;
  static_assert(PIECE <= STAGE_BYTES, "piece larger than a stage");

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int kz = (S - 1) - (int)blockIdx.z;   // helpers first in launch order, the owner (kz = 0) last
  const int tile0 = blockIdx.x * NWG;
  const int row0 = tile0 * 64;
  const int tok0 = blockIdx.y * MT;
  const int tl = blockIdx.x + gridDim.x * blockIdx.y;
  const int nk0 = S > 1 ? KC / S + E : KC;     // owner share; helpers split the rest evenly
  const int it0 = kz == 0 ? 0 : nk0 + ((kz - 1) * (KC - nk0)) / (S - 1);
  const int nk = kz == 0 ? nk0 : nk0 + (kz * (KC - nk0)) / (S - 1) - it0;
  const int npieces = kz == 0 ? (S - 1) * NPC : 0;
  // the x box holds min(M, MT) token rows (no out-of-bounds fill, which is slow); rows past it hold stale data
  // that only reaches accumulator columns of tokens that are never stored
  const int xrows = M < MT ? M : MT;

  if (tid == 0) {
    prefetch_tmap(&tmX);
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, 1);
      mbar_init(bar_empty + 8 * s, NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (dbg && tid == 0) dbg[bid * 8] = gtimer_b();

  if (wg == 0) {
    if (tid == 0) {
      // owner: take a ticket now; the S - 1 helpers' arrivals complete this launch's group of S
      unsigned int target = 0;
      if (npieces) target = (atomicAdd(ctr + tl, 1u) / S + 1) * S;
      // weights stream once unless several token tiles share them
      uint64_t pw;
      if (gridDim.y > 1) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
      else pw = policy_evict_first();
      const uint64_t px = policy_evict_last();
      for (int it = 0; it < nk + npieces; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
        const uint32_t fb = bar_full + 8 * s;
        const uint32_t sw = base + s * STAGE_BYTES;
        if (it < nk) {
          const int kc = it0 + it;
          mbar_expect_tx(fb, W_BYTES + xrows * 128);
#pragma unroll
          for (int t = 0; t < NWG; ++t)
            bulk_load(sw + t * 8192, wsw + ((size_t)(tile0 + t) * KC + kc) * 8192, 8192, fb, pw);
          tma_load_3d(sw + W_BYTES, &tmX, fb, 0, tok0, kc, px);
        } else {
          if (it == nk) {
            unsigned int v;
            do {
              asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + tl) : "memory");
            } while ((int)(v - target) < 0);
            asm volatile("fence.proxy.async.global;" ::: "memory");
            if (dbg) dbg[bid * 8 + 4] = gtimer_b();
          }
          const int pi = it - nk, p = 1 + pi / NPC, jp = pi % NPC;
          mbar_expect_tx(fb, PIECE);
          bulk_load(sw, ws + ((size_t)(tl * S + p) * NJ + jp * NJP) * NC, PIECE, fb, pw);
        }
      }
    }
    return;
  }

  const int c = wg - 1, ct = tid - 128;
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
  int prev_s = -1;
  for (int it = 0; it < nk; ++it) {
    const int s = it % STAGES;
    mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
    const uint32_t sw = base + s * STAGE_BYTES;
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      wgmma_bf16<MT>(acc, make_desc(sw + c * 8192 + kk * 32), make_desc(sw + W_BYTES + kk * 32));
    wgmma_commit();
    wgmma_wait<1>();
    if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
    prev_s = s;
  }
  wgmma_wait<0>();
  fence_regs(acc);
  if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
  if (dbg && ct == 0) dbg[bid * 8 + 1] = gtimer_b();

  if (kz > 0) {
    // helper: partial -> workspace, then count in
    float4* mine = ws + (size_t)(tl * S + kz) * NJ * NC + ct;
#pragma unroll
    for (int j = 0; j < NJ; ++j) mine[j * NC] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    if (dbg && ct == 0) dbg[bid * 8 + 5] = gtimer_b();
    named_bar(1, NC);
    if (ct == 0) {
      __threadfence();
      if (dbg) dbg[bid * 8 + 6] = gtimer_b();
      atomicAdd(ctr + tl, 1u);
      if (dbg) dbg[bid * 8 + 3] = gtimer_b();
    }
    return;
  }

  // owner: the helpers' partials arrive as extra ring iterations
  for (int it = nk; it < nk + npieces; ++it) {
    const int s = it % STAGES;
    mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
    const float4* src = reinterpret_cast<const float4*>(smem_raw + (base + s * STAGE_BYTES - smem_u32(smem_raw))) + ct;
    const int jp = (it - nk) % NPC;
#pragma unroll
    for (int q = 0; q < NPC; ++q)
      if (q == jp) {
#pragma unroll
        for (int jj = 0; jj < NJP; ++jj) {
          const float4 u = src[jj * NC];
          const int j = q * NJP + jj;
          acc[4 * j] += u.x; acc[4 * j + 1] += u.y; acc[4 * j + 2] += u.z; acc[4 * j + 3] += u.w;
        }
      }
    if ((tid & 127) == 0) mbar_arrive(bar_empty + 8 * s);
  }
  if (dbg && ct == 0) dbg[bid * 8 + 2] = gtimer_b();

  // bf16 tile [token][row] by stmatrix.trans, then coalesced 16-byte stores
  const int w = (tid & 127) / 32, l = tid & 31;
  named_bar(1, NC);  // every warpgroup is done reading the stages (the tile overlaps them)
  {
    const int q = l >> 3, i8 = l & 7;
#pragma unroll
    for (int j = 0; j < NJ; j += 2) {
      const uint32_t addr = base + (8 * (j + (q >> 1)) + i8) * OP + (c * 64 + w * 16 + 8 * (q & 1)) * 2;
      stmatrix_x4_trans(addr, pack_bf16(acc[4 * j], acc[4 * j + 1]), pack_bf16(acc[4 * j + 2], acc[4 * j + 3]),
                        pack_bf16(acc[4 * j + 4], acc[4 * j + 5]), pack_bf16(acc[4 * j + 6], acc[4 * j + 7]));
    }
  }
  named_bar(1, NC);
  if (dbg && ct == 0) dbg[bid * 8 + 5] = gtimer_b();
  const int nt = min(MT, M - tok0);
  constexpr int CPR = BN * 2 / 16;  // 16-byte pieces per token row
  const uint8_t* tile = smem_raw + (base - smem_u32(smem_raw));
#pragma unroll 8
  for (int i = ct; i < MT * CPR; i += NC) {
    const int t = i / CPR, c16 = i % CPR;
    if (t < nt) {
      const uint4 v = *reinterpret_cast<const uint4*>(tile + t * OP + c16 * 16);
      *reinterpret_cast<uint4*>(out + (size_t)(tok0 + t) * N + row0 + c16 * 8) = v;
    }
  }
  if (dbg && ct == 0) dbg[bid * 8 + 3] = gtimer_b();
}

static PFN_cuTensorMapEncodeTiled_v12000 big_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int MT, int NWG, int STAGES>
static int big_launch_t(const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
                        int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg) {
  constexpr int BN = 64 * NWG;
  constexpr int STAGE_BYTES = NWG * 8192 + MT * 128;
  constexpr int OUT_BYTES = MT * (BN * 2 + 16);
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > OUT_BYTES ? STAGES * STAGE_BYTES : OUT_BYTES;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16;
  auto kern = big_gemm<MT, NWG, STAGES>;
  static bool init = false;
  if (!init) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    init = true;
  }
  const int KC = K / 64;
  if (N % BN != 0 || K % 64 != 0 || S < 1 || S > 8) return -3;
  if (S > 1 && (E < 0 || KC / S + E >= KC || (KC - KC / S - E) / (S - 1) < 1)) return -4;
  dim3 grid(N / BN, (M + MT - 1) / MT, S);
  if (S > 1) {
    const long long G = (long long)grid.x * grid.y * grid.z;
    if (G * (MT / 2) * NWG * 128 * 4 > (long long)ws_bytes && !query) return -7;
    int per_sm = 0, dev = 0, nsm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NWG + 1) * 128, SMEM);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    if (G > (long long)per_sm * nsm) return query ? 0 : -8;  // owners wait on helpers: keep the grid resident
  }
  if (query) return 1;
  CUtensorMap tm;
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)KC};
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)(M < MT ? M : MT), 1}, es[3] = {1, 1, 1};
  CUresult cr = big_get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3((NWG + 1) * 128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tm, (const uint8_t*)wsw, (__nv_bfloat16*)out, (float4*)ws, ctr, M, N,
                                     KC, S, E, dbg);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

// Normal orientation for 129-256 tokens: CTA = CW * 64 tokens x 128 weight rows over all of K (no split), A = x
// (64 tokens per consumer warpgroup, TMA), B = two packed 64-row weight tiles (bulk copies), wgmma m64n128k16.
// Several token tiles re-read each weight tile through L2 (evict_normal). The last token tile, when partial, has
// its own tensor map (tmX1, rows from (gridDim.y - 1) * TM, box = the valid rows) so nothing is read out of
// bounds. Output: bf16 [token][row] tile per warpgroup by stmatrix, then 16-byte stores.
template <int CW, int STAGES>
__global__ void __launch_bounds__((CW + 1) * 128, 1)
norm_gemm(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmX1,
          const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out, int M, int N, int KC, int flags) {
  constexpr int TM = CW * 64;
  constexpr int W_BYTES = 2 * 8192;
  constexpr int X_BYTES = TM * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int OP = 128 * 2 + 16;                 // output tile pitch: 128 rows of bf16 + 16 bytes
  constexpr int OUT_BYTES = TM * OP;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > OUT_BYTES ? STAGES * STAGE_BYTES : OUT_BYTES;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, wg = tid / 128;
  // flags & 1: token tiles along grid x (the CTAs sharing a weight tile are adjacent in launch order)
  const int bxw = (flags & 1) ? blockIdx.y : blockIdx.x, byt = (flags & 1) ? blockIdx.x : blockIdx.y;
  const int ntt = (flags & 1) ? gridDim.x : gridDim.y;
  const int tile0 = bxw * 2;                       // first 64-row weight tile
  const int row0 = tile0 * 64;
  const bool last = byt == ntt - 1;
  const int tok0 = byt * TM;
  const int xrows = last ? M - tok0 : TM;
  const CUtensorMap* tx = last ? &tmX1 : &tmX;
  const int xtok = last ? 0 : tok0;
  if (tid == 0) {
    prefetch_tmap(tx);
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, 1);
      mbar_init(bar_empty + 8 * s, CW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    if (tid == 0) {
      uint64_t pw;
      if (flags & 2) pw = policy_evict_last();
      else if (ntt > 1) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
      else pw = policy_evict_first();
      const uint64_t px = policy_evict_last();
      for (int it = 0; it < KC; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
        const uint32_t fb = bar_full + 8 * s;
        const uint32_t sw = base + s * STAGE_BYTES;
        mbar_expect_tx(fb, W_BYTES + xrows * 128);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          if (flags & 4)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(sw + t * 8192), "l"(wsw + ((size_t)(tile0 + t) * KC + it) * 8192), "r"(8192), "r"(fb) : "memory");
          else
            bulk_load(sw + t * 8192, wsw + ((size_t)(tile0 + t) * KC + it) * 8192, 8192, fb, pw);
        }
        tma_load_3d(sw + W_BYTES, tx, fb, 0, xtok, it, px);
      }
    }
    return;
  }
  const int c = wg - 1;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  int prev_s = -1;
  for (int it = 0; it < KC; ++it) {
    const int s = it % STAGES;
    mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
    const uint32_t sw = base + s * STAGE_BYTES;
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      wgmma_bf16<128>(acc, make_desc(sw + W_BYTES + c * 64 * 128 + kk * 32), make_desc(sw + kk * 32));
    wgmma_commit();
    wgmma_wait<1>();
    if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
    prev_s = s;
  }
  wgmma_wait<0>();
  fence_regs(acc);
  // acc: D[token w*16 + l/4 (+8)][row 8j + 2(l%4) (+1)] -> bf16 tile [token][row] (this warpgroup's 64 tokens)
  const int w = (tid & 127) / 32, l = tid & 31;
  asm volatile("bar.sync 1, %0;" :: "r"(CW * 128) : "memory");  // all stages consumed (the tile overlaps them)
  const uint32_t tb = base + c * 64 * OP;
  {
    const int q = l >> 3, i8 = l & 7;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
      const uint32_t addr = tb + (w * 16 + 8 * (q & 1) + i8) * OP + (8 * (j + (q >> 1))) * 2;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(pack_bf16(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf16(acc[4 * j + 2], acc[4 * j + 3])),
                      "r"(pack_bf16(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf16(acc[4 * j + 6], acc[4 * j + 7]))
                   : "memory");
    }
  }
  asm volatile("bar.sync %0, 128;" :: "r"(2 + c) : "memory");
  const int nt = min(64, xrows - c * 64);
  const uint8_t* tile = smem_raw + (tb - smem_u32(smem_raw));
#pragma unroll 4
  for (int i = tid & 127; i < 64 * 16; i += 128) {
    const int t = i / 16, c16 = i % 16;
    if (t < nt) {
      const uint4 v = *reinterpret_cast<const uint4*>(tile + t * OP + c16 * 16);
      *reinterpret_cast<uint4*>(out + (size_t)(tok0 + c * 64 + t) * N + row0 + c16 * 8) = v;
    }
  }
}

template <int CW, int STAGES>
static int norm_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
                         int flags) {
  constexpr int TM = CW * 64;
  constexpr int STAGE_BYTES = 2 * 8192 + TM * 128;
  constexpr int OUT_BYTES = TM * (128 * 2 + 16);
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > OUT_BYTES ? STAGES * STAGE_BYTES : OUT_BYTES;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16;
  auto kern = norm_gemm<CW, STAGES>;
  static bool init = false;
  if (!init) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    init = true;
  }
  const int KC = K / 64;
  if (N % 128 != 0 || K % 64 != 0) return -3;
  dim3 grid(N / 128, (M + TM - 1) / TM, 1);
  const int ntt = grid.y;
  if (flags & 1) grid = dim3(ntt, N / 128, 1);
  if (query) return 1;
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t es[3] = {1, 1, 1};
  const int full = M / TM, rem = M - (ntt - 1) * TM;  // rows of the last token tile
  CUtensorMap tm, tm1;
  {
    cuuint64_t gd[3] = {64, (cuuint64_t)(full > 0 ? full * TM : M), (cuuint64_t)KC};
    cuuint32_t bx[3] = {64, (cuuint32_t)(full > 0 ? TM : M), 1};
    CUresult cr = big_get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  }
  {
    const __nv_bfloat16* xl = (const __nv_bfloat16*)x + (size_t)(ntt - 1) * TM * K;
    cuuint64_t gd[3] = {64, (cuuint64_t)rem, (cuuint64_t)KC};
    cuuint32_t bx[3] = {64, (cuuint32_t)rem, 1};
    CUresult cr = big_get_encode()(&tm1, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<__nv_bfloat16*>(xl), gd, gs, bx, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr != CUDA_SUCCESS) return 3000 + (int)cr;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3((CW + 1) * 128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tm, tm1, (const uint8_t*)wsw, (__nv_bfloat16*)out, M, N, KC, flags);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int norm_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
             int flags) {
  switch (cfg_id) {

    default: return -100;
  }
}

int big_run(int cfg_id, const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
            int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg) {
  switch (cfg_id) {
    case 0: return big_launch_t<64, 1, 12>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
    case 1: return big_launch_t<96, 1, 10>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
    case 2: return big_launch_t<128, 1, 8>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
    case 3: return big_launch_t<192, 1, 6>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
    case 4: return big_launch_t<256, 1, 5>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
    default: return -100;
  }
}

template <typename WT> struct WVec;
template <> struct WVec<__nv_bfloat16> {
  static constexpr int E = 8;  // elements per 16-byte load
  DEVI static void unpack(const uint4& v, float (&f)[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 t = __bfloat1622float2(p[i]);
      f[2 * i] = t.x; f[2 * i + 1] = t.y;
    }
  }
};
template <> struct WVec<float> {
  static constexpr int E = 4;
  DEVI static void unpack(const uint4& v, float (&f)[4]) {
    f[0] = __uint_as_float(v.x); f[1] = __uint_as_float(v.y); f[2] = __uint_as_float(v.z); f[3] = __uint_as_float(v.w);
  }
};

DEVI uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// K must be a multiple of NW * 32 * E; each lane owns KL = K / (NW * 32) consecutive-in-blocks elements of K:
// lane l of warp w reads 16-byte block (w * 32 + l) + j * NW * 32 for j < KL / E, so a warp's loads are 512 B runs.
template <typename WT, typename OT, int MTOK, int RPC, int NW, int BATCH>
__global__ void __launch_bounds__(NW * 32)
gemv_k(const WT* __restrict__ w, const __nv_bfloat16* __restrict__ x, OT* __restrict__ out, int M, int N, int K) {
  constexpr int E = WVec<WT>::E;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  const int row0 = blockIdx.x * RPC;
  const int NB = K / E;                 // 16-byte blocks per row
  const int JB = NB / (NW * 32);        // blocks per lane per row
  __shared__ float red[NW][RPC][MTOK];
  float acc[RPC][MTOK];
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
    for (int t = 0; t < MTOK; ++t) acc[r][t] = 0.f;
  const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)row0 * K);
  for (int j = 0; j < JB; ++j) {
    const int blk = (j * NW + warp) * 32 + lane;
    // x values for this block (E consecutive k), per token
    float xf[MTOK][E];
#pragma unroll
    for (int t = 0; t < MTOK; ++t) {
      if (t < M) {
        const __nv_bfloat16* xp = x + (size_t)t * K + blk * E;
        if (E == 8) {
          const uint4 xv = *reinterpret_cast<const uint4*>(xp);
          const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
          for (int i = 0; i < E / 2; ++i) { const float2 f = __bfloat1622float2(p[i]); xf[t][2 * i] = f.x; xf[t][2 * i + 1] = f.y; }
        } else {
          const uint2 xv = *reinterpret_cast<const uint2*>(xp);
          const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
          for (int i = 0; i < E / 2; ++i) { const float2 f = __bfloat1622float2(p[i]); xf[t][2 * i] = f.x; xf[t][2 * i + 1] = f.y; }
        }
      } else {
#pragma unroll
        for (int i = 0; i < E; ++i) xf[t][i] = 0.f;
      }
    }
#pragma unroll
    for (int rb = 0; rb < RPC; rb += BATCH) {
      uint4 v[BATCH];
#pragma unroll
      for (int b = 0; b < BATCH; ++b)
        if (rb + b < RPC) v[b] = ldg_stream(wv + (size_t)(rb + b) * NB + blk);
#pragma unroll
      for (int b = 0; b < BATCH; ++b)
        if (rb + b < RPC) {
          float f[E];
          WVec<WT>::unpack(v[b], f);
#pragma unroll
          for (int t = 0; t < MTOK; ++t)
#pragma unroll
            for (int i = 0; i < E; ++i) acc[rb + b][t] = fmaf(f[i], xf[t][i], acc[rb + b][t]);
        }
    }
  }
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
    for (int t = 0; t < MTOK; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[warp][r][t] = v;
    }
  __syncthreads();
  for (int i = tid; i < RPC * MTOK; i += NW * 32) {
    const int r = i % RPC, t = i / RPC;
    if (t >= M) continue;
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NW; ++q) v += red[q][r][t];
    if (sizeof(OT) == 4) reinterpret_cast<float*>(out)[(size_t)t * N + row0 + r] = v;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)t * N + row0 + r] = __float2bfloat16_rn(v);
  }
}

template <typename WT, typename OT, int MTOK, int RPC, int NW, int BATCH>
static int gemv_launch_t(const void* w, const void* x, void* out, int M, int N, int K, cudaStream_t st) {
  constexpr int E = 16 / sizeof(WT);
  if (M > MTOK || N % RPC != 0 || K % (NW * 32 * E) != 0) return -3;
  gemv_k<WT, OT, MTOK, RPC, NW, BATCH><<<N / RPC, NW * 32, 0, st>>>((const WT*)w, (const __nv_bfloat16*)x, (OT*)out, M, N, K);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}


// variant with compile-time K: every weight load of a lane issues before any FMA (JB x RPC 16-byte loads in flight)
template <typename WT, typename OT, int MTOK, int RPC, int NW, int KT>
__global__ void __launch_bounds__(NW * 32)
gemv2_k(const WT* __restrict__ w, const __nv_bfloat16* __restrict__ x, OT* __restrict__ out, int M, int N) {
  constexpr int E = WVec<WT>::E;
  constexpr int NB = KT / E;
  constexpr int JB = NB / (NW * 32);
  static_assert(JB * NW * 32 == NB, "K must split evenly over the lanes");
  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  const int row0 = blockIdx.x * RPC;
  __shared__ float red[NW][RPC][MTOK];
  const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)row0 * KT);
  uint4 v[JB][RPC];
#pragma unroll
  for (int j = 0; j < JB; ++j)
#pragma unroll
    for (int r = 0; r < RPC; ++r) v[j][r] = ldg_stream(wv + (size_t)r * NB + (j * NW + warp) * 32 + lane);
  float acc[RPC][MTOK];
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
    for (int t = 0; t < MTOK; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int j = 0; j < JB; ++j) {
    const int blk = (j * NW + warp) * 32 + lane;
#pragma unroll
    for (int t = 0; t < MTOK; ++t) {
      float xf[E];
      if (t < M) {
        const __nv_bfloat16* xp = x + (size_t)t * KT + blk * E;
        if (E == 8) {
          const uint4 xv = *reinterpret_cast<const uint4*>(xp);
          const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
          for (int i = 0; i < E / 2; ++i) { const float2 f = __bfloat1622float2(p[i]); xf[2 * i] = f.x; xf[2 * i + 1] = f.y; }
        } else {
          const uint2 xv = *reinterpret_cast<const uint2*>(xp);
          const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
          for (int i = 0; i < E / 2; ++i) { const float2 f = __bfloat1622float2(p[i]); xf[2 * i] = f.x; xf[2 * i + 1] = f.y; }
        }
      } else {
#pragma unroll
        for (int i = 0; i < E; ++i) xf[i] = 0.f;
      }
#pragma unroll
      for (int r = 0; r < RPC; ++r) {
        float f[E];
        WVec<WT>::unpack(v[j][r], f);
#pragma unroll
        for (int i = 0; i < E; ++i) acc[r][t] = fmaf(f[i], xf[i], acc[r][t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
    for (int t = 0; t < MTOK; ++t) {
      float s = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (lane == 0) red[warp][r][t] = s;
    }
  __syncthreads();
  for (int i = tid; i < RPC * MTOK; i += NW * 32) {
    const int r = i % RPC, t = i / RPC;
    if (t >= M) continue;
    float s = 0.f;
#pragma unroll
    for (int q = 0; q < NW; ++q) s += red[q][r][t];
    if (sizeof(OT) == 4) reinterpret_cast<float*>(out)[(size_t)t * N + row0 + r] = s;
    else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)t * N + row0 + r] = __float2bfloat16_rn(s);
  }
}

template <typename WT, typename OT, int MTOK, int RPC, int NW, int KT>
static int gemv2_launch_t(const void* w, const void* x, void* out, int M, int N, int K, cudaStream_t st) {
  if (M > MTOK || N % RPC != 0 || K != KT) return -3;
  gemv2_k<WT, OT, MTOK, RPC, NW, KT><<<N / RPC, NW * 32, 0, st>>>((const WT*)w, (const __nv_bfloat16*)x, (OT*)out, M, N);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int gemv_run(int cfg_id, const void* w, const void* x, void* out, int M, int N, int K, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return gemv2_launch_t<float, float, 1, 1, 16, 8192>(w, x, out, M, N, K, st);
    case 1: return gemv2_launch_t<__nv_bfloat16, __nv_bfloat16, 1, 4, 16, 4096>(w, x, out, M, N, K, st);
    default: return -100;
  }
}

DEVI void mma16816_d(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
DEVI uint4 ldg_nc16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// XSM: the CTA's x slice is first copied to shared memory (16-byte coalesced loads, rows padded by 16 bytes), and B
// fragments are read from there; otherwise straight from global memory.
template <bool HILO, int MTOK, int RT, int NW, int CH, int KT, bool XSM>
__global__ void __launch_bounds__(NW * 32)
dmma_k(const uint4* __restrict__ wf, const __nv_bfloat16* __restrict__ x, void* __restrict__ out, int M, int N, int S,
       unsigned int* __restrict__ ctr) {
  constexpr int NH = HILO ? 2 : 1;
  constexpr int NT = MTOK / 8;           // 8-token B tiles
  constexpr int STEPS = KT / 16;         // k16 steps over all K
  const int tid = threadIdx.x, warp = tid / 32, l = tid & 31;
  const int kz = blockIdx.y;
  const int g0 = blockIdx.x * RT;        // first 16-row tile
  const int sps = STEPS / S;             // steps of this split
  const int s0 = kz * sps;
  const int spw = sps / NW;              // steps per warp (launch checks divisibility)
  const int nch = spw / CH;
  __shared__ float red[NW][RT * 16][MTOK + 1];
  __shared__ unsigned int gen0;

  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[r][t][i] = 0.f;

  // lane's B rows: token (t * 8 + l / 4), k pair (l % 4) * 2 (+ 8)
  const int bt = l >> 2, bk = (l & 3) * 2;
  extern __shared__ __align__(16) uint8_t xs_raw[];
  const int XP = sps * 32 + 16;          // x row pitch in smem (bytes)
  auto load_chunk = [&](int c, uint4 (&a)[CH][RT][NH], uint32_t (&b)[CH][NT][2]) {
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      const int s = s0 + (c * CH + i) * NW + warp;
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < NH; ++h) a[i][r][h] = ldg_nc16(wf + (((size_t)(g0 + r) * STEPS + s) * NH + h) * 32 + l);
      if (XSM) continue;  // B fragments come from shared memory at use
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok = t * 8 + bt;
        if (tok < M) {
          const __nv_bfloat16* xp = x + (size_t)tok * KT + s * 16 + bk;
          b[i][t][0] = *reinterpret_cast<const uint32_t*>(xp);
          b[i][t][1] = *reinterpret_cast<const uint32_t*>(xp + 8);
        } else {
          b[i][t][0] = 0u; b[i][t][1] = 0u;
        }
      }
    }
  };
  // XSM: B fragments of chunk c from the smem x slice
  auto smem_b = [&](int c, uint32_t (&b)[CH][NT][2]) {
#pragma unroll
    for (int i = 0; i < CH; ++i) {
      const int sl = (c * CH + i) * NW + warp;  // step within the split
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const uint8_t* p = xs_raw + (t * 8 + bt) * XP + sl * 32 + bk * 2;
        b[i][t][0] = *reinterpret_cast<const uint32_t*>(p);
        b[i][t][1] = *reinterpret_cast<const uint32_t*>(p + 16);
      }
    }
  };
  uint4 a0[CH][RT][NH], a1[CH][RT][NH];
  uint32_t b0[CH][NT][2], b1[CH][NT][2];
  if (nch > 0) load_chunk(0, a0, b0);
  if (XSM) {
    // x[:, s0 * 16 : (s0 + sps) * 16] -> smem, tokens past M zero
    const int cpr = sps * 2;  // 16-byte pieces per row
    for (int i = tid; i < MTOK * cpr; i += NW * 32) {
      const int t = i / cpr, c = i % cpr;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (t < M) v = *reinterpret_cast<const uint4*>(x + (size_t)t * KT + s0 * 16 + c * 8);
      *reinterpret_cast<uint4*>(xs_raw + t * XP + c * 16) = v;
    }
    __syncthreads();
  }

  if (S > 1) {
    // zero this CTA's share of the FP32 output and count in (the loads above are in flight meanwhile)
    unsigned int* cnt = ctr;
    if (tid == 0) {
      unsigned int g;
      asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(cnt + 1) : "memory");
      gen0 = g;
    }
    const unsigned G = gridDim.x * gridDim.y;
    const int bid = blockIdx.x + gridDim.x * blockIdx.y;
    const size_t total = (size_t)M * N;
    const size_t per = (total + G - 1) / G;
    const size_t z0 = (size_t)bid * per, z1 = z0 + per < total ? z0 + per : total;
    for (size_t i = z0 + tid; i < z1; i += NW * 32) reinterpret_cast<float*>(out)[i] = 0.f;
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      if (atomicAdd(cnt, 1u) == G - 1) {
        cnt[0] = 0;
        __threadfence();
        atomicAdd(cnt + 1, 1u);
      }
    }
  }

  for (int c = 0; c < nch; c += 2) {
    if (c + 1 < nch) load_chunk(c + 1, a1, b1);
    if (XSM) smem_b(c, b0);
#pragma unroll
    for (int i = 0; i < CH; ++i)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int h = 0; h < NH; ++h) mma16816_d(acc[r][t], a0[i][r][h], b0[i][t][0], b0[i][t][1]);
    if (c + 1 >= nch) break;
    if (c + 2 < nch) load_chunk(c + 2, a0, b0);
    if (XSM) smem_b(c + 1, b1);
#pragma unroll
    for (int i = 0; i < CH; ++i)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int h = 0; h < NH; ++h) mma16816_d(acc[r][t], a1[i][r][h], b1[i][t][0], b1[i][t][1]);
  }

  // warp partials -> red [warp][row][token]
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int row = r * 16 + (l >> 2), tok = t * 8 + (l & 3) * 2;
      red[warp][row][tok] = acc[r][t][0];
      red[warp][row][tok + 1] = acc[r][t][1];
      red[warp][row + 8][tok] = acc[r][t][2];
      red[warp][row + 8][tok + 1] = acc[r][t][3];
    }
  __syncthreads();
  if (S > 1 && tid == 0) {
    unsigned int g;
    do {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(ctr + 1) : "memory");
    } while (g == gen0);
  }
  if (S > 1) __syncthreads();
  const int row0 = g0 * 16;
  for (int i = tid; i < RT * 16 * MTOK; i += NW * 32) {
    const int row = i % (RT * 16), tok = i / (RT * 16);
    if (tok >= M) continue;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) v += red[w][row][tok];
    const size_t o = (size_t)tok * N + row0 + row;
    if (S > 1) {
      asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(reinterpret_cast<float*>(out) + o), "f"(v) : "memory");
    } else if (HILO) {
      reinterpret_cast<float*>(out)[o] = v;
    } else {
      reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(v);
    }
  }
}

template <bool HILO, int MTOK, int RT, int NW, int CH, int KT, bool XSM>
static int dmma_launch_t(const void* wf, const void* x, void* out, int M, int N, int K, int S, unsigned int* ctr,
                         int query, cudaStream_t st) {
  auto kern = dmma_k<HILO, MTOK, RT, NW, CH, KT, XSM>;
  constexpr int STEPS = KT / 16;
  const int smem = XSM ? MTOK * ((STEPS / (S > 0 ? S : 1)) * 32 + 16) : 0;
  if (XSM) {
    static int set = 0;
    if (smem > set) {
      if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        cudaGetLastError();
        return -1;
      }
      set = smem;
    }
  }
  if (M > MTOK || K != KT || N % (16 * RT) != 0 || S < 1 || STEPS % S != 0 || (STEPS / S) % (NW * CH) != 0) return -3;
  if (S > 1 && !HILO) return -4;  // split K adds into an FP32 output
  dim3 grid(N / (16 * RT), S);
  if (S > 1) {
    int per_sm = 0, dev = 0, nsm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NW * 32, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    if ((long long)grid.x * grid.y > (long long)per_sm * nsm) return query ? 0 : -8;  // the barrier needs all resident
    if (!query && ctr == nullptr) return -7;
  }
  if (query) return 1;
  kern<<<grid, NW * 32, smem, st>>>((const uint4*)wf, (const __nv_bfloat16*)x, out, M, N, S, ctr);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int dmma_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, int S, unsigned int* ctr,
             int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return dmma_launch_t<true, 8, 1, 16, 2, 8192, false>(wf, x, out, M, N, K, S, ctr, query, st);
    default: return -100;
  }
}

DEVI uint64_t gtimer_s2() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void stmatrix_x4_trans_s2(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEVI uint32_t pack_bf16_s2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int MT, int DW, int DX, int R>
__global__ void __launch_bounds__(256, 1)
mcs_gemm(const __grid_constant__ CUtensorMap tmX, const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out,
         float4* __restrict__ ws, unsigned int* __restrict__ ctr, int M, int N, int KC, int S, int E,
         unsigned long long* dbg) {
  dbg = nullptr;  // timestamps compiled out (their branches cost 2-4 % on H200 even when null)
  constexpr int X_BYTES = MT * 128;
  constexpr int WRING = DW * 8192;
  constexpr int OP = 64 * 2 + 16;
  constexpr int OUT_BYTES = MT * OP;
  constexpr int RING = WRING + DX * X_BYTES;
  constexpr int MAIN_BYTES = RING > OUT_BYTES ? RING : OUT_BYTES;
  constexpr int NJ = MT / 8;
  constexpr int NC = 128;
  constexpr int NJP = (NJ * NC * 16 <= X_BYTES) ? NJ : ((NJ / 2) * NC * 16 <= X_BYTES ? NJ / 2 : NJ / 4);
  constexpr int NPC = NJ / NJP;
  constexpr int PIECE = NJP * NC * 16;
  static_assert(PIECE <= X_BYTES, "piece larger than an x slot");

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t xbase = base + WRING;
  const uint32_t fullW = base + MAIN_BYTES;
  const uint32_t emptyW = fullW + DW * 8;
  const uint32_t fullX = emptyW + DW * 8;
  const uint32_t emptyX = fullX + DX * 8;

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int kz = (S - 1) - (int)blockIdx.z;
  const int tile0 = blockIdx.x;
  const int row0 = tile0 * 64;
  const int tok0 = blockIdx.y * MT;
  const int tl = blockIdx.x + gridDim.x * blockIdx.y;
  const int nk0 = S > 1 ? KC / S + E : KC;
  const int it0 = kz == 0 ? 0 : nk0 + ((kz - 1) * (KC - nk0)) / (S - 1);
  const int nk = kz == 0 ? nk0 : nk0 + (kz * (KC - nk0)) / (S - 1) - it0;
  const int npieces = kz == 0 ? (S - 1) * NPC : 0;
  const int xrows = M < MT ? M : MT;
  const int rank = R > 1 ? (int)(blockIdx.x % R) : 0;

  if (tid == 0) {
    prefetch_tmap(&tmX);
    for (int s = 0; s < DW; ++s) {
      mbar_init(fullW + 8 * s, 1);
      mbar_init(emptyW + 8 * s, 1);
    }
    for (int s = 0; s < DX; ++s) {
      mbar_init(fullX + 8 * s, 1);
      mbar_init(emptyX + 8 * s, R);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (R > 1) {
    cluster_arrive_relaxed();
    cluster_wait();
  }
  const int bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (dbg && tid == 0) dbg[bid * 8] = gtimer_s2();

  if (wg == 0) {
    if (tid == 0) {
      // W producer
      uint64_t pw;
      if (gridDim.y > 1) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
      else pw = policy_evict_first();
      for (int it = 0; it < nk; ++it) {
        const int s = it % DW;
        if (it >= DW) mbar_wait(emptyW + 8 * s, ((it / DW) - 1) & 1);
        mbar_expect_tx(fullW + 8 * s, 8192);
        bulk_load(base + s * 8192, wsw + ((size_t)tile0 * KC + it0 + it) * 8192, 8192, fullW + 8 * s, pw);
      }
    } else if (tid == 32) {
      // x producer (multicast pieces), then the owner's partial pieces through the x ring
      unsigned int target = 0;
      if (npieces) target = (atomicAdd(ctr + tl, 1u) / S + 1) * S;
      const uint64_t px = policy_evict_last();
      const uint64_t pf = policy_evict_first();
      const int pr = xrows / R;
      const uint16_t mask = (uint16_t)((1u << R) - 1u);
      for (int it = 0; it < nk + npieces; ++it) {
        const int s = it % DX;
        if (it >= DX) mbar_wait(emptyX + 8 * s, ((it / DX) - 1) & 1);
        const uint32_t fb = fullX + 8 * s;
        const uint32_t sx = xbase + s * X_BYTES;
        if (it < nk) {
          const int kc = it0 + it;
          mbar_expect_tx(fb, xrows * 128);
          if (R > 1) tma_load_3d_mc(sx + rank * pr * 128, &tmX, fb, 0, tok0 + rank * pr, kc, mask, px);
          else tma_load_3d(sx, &tmX, fb, 0, tok0, kc, px);
        } else {
          if (it == nk) {
            if (dbg) dbg[bid * 8 + 6] = gtimer_s2();
            unsigned int v;
            do {
              asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + tl) : "memory");
            } while ((int)(v - target) < 0);
            asm volatile("fence.proxy.async.global;" ::: "memory");
            if (dbg) dbg[bid * 8 + 4] = gtimer_s2();
          }
          const int pi = it - nk, p = 1 + pi / NPC, jp = pi % NPC;
          mbar_expect_tx(fb, PIECE);
          bulk_load(sx, ws + ((size_t)(tl * S + p) * NJ + jp * NJP) * NC, PIECE, fb, pf);
        }
      }
    }
  } else {
    const int ct = tid - 128;
    float acc[MT / 2];
#pragma unroll
    for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
    int prev_w = -1, prev_x = -1;
    for (int it = 0; it < nk; ++it) {
      const int sw = it % DW, sx = it % DX;
      mbar_wait(fullW + 8 * sw, (it / DW) & 1);
      mbar_wait(fullX + 8 * sx, (it / DX) & 1);
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        wgmma_bf16<MT>(acc, make_desc(base + sw * 8192 + kk * 32), make_desc(xbase + sx * X_BYTES + kk * 32));
      wgmma_commit();
      wgmma_wait<1>();
      if (prev_w >= 0 && ct == 0) {
        mbar_arrive(emptyW + 8 * prev_w);
        if (R > 1) {
#pragma unroll
          for (int q = 0; q < R; ++q) mbar_arrive_cluster(mapa(emptyX + 8 * prev_x, q));
        } else {
          mbar_arrive(emptyX + 8 * prev_x);
        }
      }
      prev_w = sw; prev_x = sx;
    }
    wgmma_wait<0>();
    fence_regs(acc);
    if (prev_w >= 0 && ct == 0) {
      mbar_arrive(emptyW + 8 * prev_w);
      if (R > 1) {
#pragma unroll
        for (int q = 0; q < R; ++q) mbar_arrive_cluster(mapa(emptyX + 8 * prev_x, q));
      } else {
        mbar_arrive(emptyX + 8 * prev_x);
      }
    }
    if (dbg && ct == 0) dbg[bid * 8 + 1] = gtimer_s2();

    if (kz > 0) {
      float4* mine = ws + (size_t)(tl * S + kz) * NJ * NC + ct;
#pragma unroll
      for (int j = 0; j < NJ; ++j) mine[j * NC] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      named_bar(1, NC);
      if (ct == 0) {
        __threadfence();
        atomicAdd(ctr + tl, 1u);
        if (dbg) dbg[bid * 8 + 5] = gtimer_s2();
      }
    } else {
      for (int it = nk; it < nk + npieces; ++it) {
        const int s = it % DX;
        mbar_wait(fullX + 8 * s, (it / DX) & 1);
        const float4* src = reinterpret_cast<const float4*>(smem_raw + (xbase + s * X_BYTES - smem_u32(smem_raw))) + ct;
        const int jp = (it - nk) % NPC;
#pragma unroll
        for (int q = 0; q < NPC; ++q)
          if (q == jp) {
#pragma unroll
            for (int jj = 0; jj < NJP; ++jj) {
              const float4 u = src[jj * NC];
              const int j = q * NJP + jj;
              acc[4 * j] += u.x; acc[4 * j + 1] += u.y; acc[4 * j + 2] += u.z; acc[4 * j + 3] += u.w;
            }
          }
        if (ct == 0) {
          if (R > 1) {
#pragma unroll
            for (int q = 0; q < R; ++q) mbar_arrive_cluster(mapa(emptyX + 8 * s, q));
          } else {
            mbar_arrive(emptyX + 8 * s);
          }
        }
      }
      if (dbg && ct == 0) dbg[bid * 8 + 2] = gtimer_s2();
      const int w = ct / 32, l = tid & 31;
      named_bar(1, NC);
      {
        const int q = l >> 3, i8 = l & 7;
#pragma unroll
        for (int j = 0; j < NJ; j += 2) {
          const uint32_t addr = base + (8 * (j + (q >> 1)) + i8) * OP + (w * 16 + 8 * (q & 1)) * 2;
          stmatrix_x4_trans_s2(addr, pack_bf16_s2(acc[4 * j], acc[4 * j + 1]), pack_bf16_s2(acc[4 * j + 2], acc[4 * j + 3]),
                               pack_bf16_s2(acc[4 * j + 4], acc[4 * j + 5]), pack_bf16_s2(acc[4 * j + 6], acc[4 * j + 7]));
        }
      }
      named_bar(1, NC);
      const int nt = min(MT, M - tok0);
      const uint8_t* tile = smem_raw + (base - smem_u32(smem_raw));
#pragma unroll 8
      for (int i = ct; i < MT * 8; i += NC) {
        const int t = i / 8, c16 = i % 8;
        if (t < nt) {
          const uint4 v = *reinterpret_cast<const uint4*>(tile + t * OP + c16 * 16);
          *reinterpret_cast<uint4*>(out + (size_t)(tok0 + t) * N + row0 + c16 * 8) = v;
        }
      }
      if (dbg && ct == 0) dbg[bid * 8 + 3] = gtimer_s2();
    }
  }
  if (R > 1) {
    __syncwarp();
    cluster_arrive();
    cluster_wait();
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 mcs_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int MT, int DW, int DX, int R>
static int mcs_launch_t(const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
                        int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg) {
  constexpr int RING = DW * 8192 + DX * MT * 128;
  constexpr int OUT_BYTES = MT * (64 * 2 + 16);
  constexpr int MAIN_BYTES = RING > OUT_BYTES ? RING : OUT_BYTES;
  constexpr int SMEM = 1024 + MAIN_BYTES + (DW + DX) * 16;
  auto kern = mcs_gemm<MT, DW, DX, R>;
  static bool init = false;
  if (!init) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    if (R > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  const int KC = K / 64;
  if (N % (64 * R) != 0 || K % 64 != 0 || S < 1 || S > 8) return -3;
  if (S > 1 && (E < 0 || KC / S + E >= KC || (KC - KC / S - E) / (S - 1) < 1)) return -4;
  const int xrows = M < MT ? M : MT;
  if (R > 1 && xrows % (8 * R) != 0) return -5;
  dim3 grid(N / 64, (M + MT - 1) / MT, S);
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[1];
  cfg.gridDim = grid;
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  if (R > 1) {
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = R;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
  }
  if (S > 1) {
    const long long G = (long long)grid.x * grid.y * grid.z;
    if (G * MT * 64 * 4 > (long long)ws_bytes && !query) return -7;
    if (R > 1) {
      int ncl = 0;
      if (cudaOccupancyMaxActiveClusters(&ncl, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return query ? 0 : -9; }
      if ((long long)ncl * R < G) return query ? 0 : -8;
    } else {
      int per_sm = 0, dev = 0, nsm = 0;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 256, SMEM);
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
      if (G > (long long)per_sm * nsm) return query ? 0 : -8;
    }
  }
  if (query) return 1;
  CUtensorMap tm;
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)KC};
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)(xrows / R), 1}, es[3] = {1, 1, 1};
  CUresult cr = mcs_get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tm, (const uint8_t*)wsw, (__nv_bfloat16*)out, (float4*)ws, ctr, M, N,
                                     KC, S, E, dbg);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int mcs_run(int cfg_id, const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
            int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg) {
  switch (cfg_id) {
    case 0: return mcs_launch_t<128, 8, 8, 1>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
    case 1: return mcs_launch_t<192, 8, 6, 1>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
    default: return -100;
  }
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
int sk_make_map(void* tm_out, const void* ptr, int rank, const long long* dims, const long long* strides,
                const long long* box);
int sk_make_xmap(void* tm_out, const void* x, int M, int K, int rows, int cps);
torch::Tensor make_xmap(torch::Tensor x, int64_t rows, int64_t cps) {
  auto t = torch::empty({128}, torch::dtype(torch::kUInt8));
  int r = sk_make_xmap(t.data_ptr(), x.data_ptr(), (int)x.size(0), (int)x.size(1), (int)rows, (int)cps);
  TORCH_CHECK(r == 0, "x map failed: ", r);
  return t;
}
int sk_run(int cfg_id, const void* wmap, const void* wsw, const void* x, void* out, int M, int N, int K, int R,
           int S, unsigned long long* ctr, float* wsf, unsigned long long* dbg, int query, int diag, cudaStream_t st);

torch::Tensor make_wmap(torch::Tensor w, std::vector<int64_t> dims, std::vector<int64_t> strides,
                        std::vector<int64_t> box) {
  auto t = torch::empty({128}, torch::dtype(torch::kUInt8));
  std::vector<long long> d(dims.begin(), dims.end()), s(strides.begin(), strides.end()), b(box.begin(), box.end());
  int r = sk_make_map(t.data_ptr(), w.data_ptr(), (int)dims.size(), d.data(), s.data(), b.data());
  TORCH_CHECK(r == 0, "cuTensorMapEncodeTiled failed: ", r);
  return t;
}

void run(int64_t cfg_id, torch::Tensor wmap, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M,
         int64_t N, int64_t K, int64_t R, int64_t S, std::optional<torch::Tensor> ctr, std::optional<torch::Tensor> dbg,
         int64_t diag, std::optional<torch::Tensor> ws) {
  unsigned long long* d = dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr;
  unsigned long long* c = ctr.has_value() ? (unsigned long long*)ctr->data_ptr() : nullptr;
  float* w = ws.has_value() ? (float*)ws->data_ptr() : nullptr;
  int r = sk_run((int)cfg_id, wmap.data_ptr(), wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K,
                 (int)R, (int)S, c, w, d, 0, (int)diag, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(r == 0, "skinny gemm launch failed: ", r);
}
int64_t max_clusters(int64_t cfg_id, torch::Tensor wmap, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N,
                     int64_t K, int64_t R, int64_t S) {
  return sk_run((int)cfg_id, wmap.data_ptr(), nullptr, x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)R,
                (int)S, nullptr, nullptr, nullptr, 1, 0, at::cuda::getCurrentCUDAStream());
}

int mms_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, cudaStream_t st,
            unsigned long long* dbg);
void mrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
          std::optional<torch::Tensor> dbg) {
  int r = mms_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K,
                  at::cuda::getCurrentCUDAStream(), dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr);
  TORCH_CHECK(r == 0, "mms gemm launch failed: ", r);
}

int norm_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
             int flags);
int64_t nrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
             int64_t query, int64_t flags) {
  int r = norm_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)query,
                   at::cuda::getCurrentCUDAStream(), (int)flags);
  TORCH_CHECK(query || r == 0, "norm gemm launch failed: ", r);
  return r;
}
int big_run(int cfg_id, const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
            int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg);
int64_t brun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor ctr,
             int64_t M, int64_t N, int64_t K, int64_t S, int64_t E, int64_t query, std::optional<torch::Tensor> dbg) {
  unsigned long long* d = dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr;
  int r = big_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), ws.data_ptr(), (size_t)ws.numel() * ws.element_size(),
                  (unsigned int*)ctr.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)E, (int)query,
                  at::cuda::getCurrentCUDAStream(), d);
  TORCH_CHECK(query || r == 0, "big gemm launch failed: ", r);
  return r;
}


int gemv_run(int cfg_id, const void* w, const void* x, void* out, int M, int N, int K, cudaStream_t st);
void grun(int64_t cfg_id, torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K) {
  int r = gemv_run((int)cfg_id, w.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K,
                   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(r == 0, "gemv launch failed: ", r);
}

int dmma_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, int S, unsigned int* ctr,
             int query, cudaStream_t st);
int64_t drun(int64_t cfg_id, torch::Tensor wf, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
             int64_t S, std::optional<torch::Tensor> ctr, int64_t query) {
  int r = dmma_run((int)cfg_id, wf.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)S,
                   ctr.has_value() ? (unsigned int*)ctr->data_ptr() : nullptr, (int)query, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "dmma launch failed: ", r);
  return r;
}

int mcs_run(int cfg_id, const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
            int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg);
int64_t mcsrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor ctr,
               int64_t M, int64_t N, int64_t K, int64_t S, int64_t E, int64_t query, std::optional<torch::Tensor> dbg) {
  unsigned long long* d = dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr;
  int r = mcs_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), ws.data_ptr(),
                  (size_t)ws.numel() * ws.element_size(), (unsigned int*)ctr.data_ptr(), (int)M, (int)N, (int)K, (int)S,
                  (int)E, (int)query, at::cuda::getCurrentCUDAStream(), d);
  TORCH_CHECK(query || r == 0, "mcs gemm launch failed: ", r);
  return r;
}
"""

# CUTLASS 3.x SM90 GEMMs (the headers ship with flashinfer in this image), for the shapes where one beats both our
# kernels and cuBLAS on the H200; built separately so that a missing CUTLASS only drops those plan entries
CUTLASS_CU = r"""
#include <cuda_runtime.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/kernel_hardware_info.h"

using namespace cute;

// SWAP = false: D[m, n] = x[m, k] W[n, k]^T (A = x row-major, B = W "column-major", D row-major)
// SWAP = true:  D[n, m] = W[n, k] x[m, k]^T (A = W row-major, B = x "column-major", D column-major = out row-major)
template <int TM, int TN, int CM, int CN, bool COOP, bool STREAMK, bool SWAP, int TK = 64>
struct Cfg {
  using EA = cutlass::bfloat16_t;
  using LA = cutlass::layout::RowMajor;
  using LB = cutlass::layout::ColumnMajor;
  using LC = std::conditional_t<SWAP, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  using Tile = Shape<Int<TM>, Int<TN>, Int<TK>>;
  using Cluster = Shape<Int<CM>, Int<CN>, _1>;
  using KSched = std::conditional_t<COOP, cutlass::gemm::KernelTmaWarpSpecializedCooperative,
                                    cutlass::gemm::KernelTmaWarpSpecializedPingpong>;
  using ESched = std::conditional_t<COOP, cutlass::epilogue::TmaWarpSpecializedCooperative,
                                    cutlass::epilogue::TmaWarpSpecialized>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float,
      EA, LC, 8, EA, LC, 8, ESched>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EA, LB, 8, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
      KSched>::CollectiveOp;
  using Sched = std::conditional_t<STREAMK, cutlass::gemm::StreamKScheduler, cutlass::gemm::PersistentScheduler>;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, Sched>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

static int sm_count() {
  static int n = 0;
  if (!n) { int d; cudaGetDevice(&d); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d); }
  return n;
}

template <class C>
static int run_t(const void* x, const void* w, void* out, int M, int N, int K, void* ws, size_t ws_bytes, int query,
                 cudaStream_t st, bool swap) {
  using Gemm = typename C::Gemm;
  using K_ = typename C::Kernel;
  int PM = swap ? N : M, PN = swap ? M : N;
  const void* A = swap ? w : x;
  const void* B = swap ? x : w;
  auto sA = cutlass::make_cute_packed_stride(typename K_::StrideA{}, cute::make_shape(PM, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename K_::StrideB{}, cute::make_shape(PN, K, 1));
  auto sC = cutlass::make_cute_packed_stride(typename K_::StrideC{}, cute::make_shape(PM, PN, 1));
  auto sD = cutlass::make_cute_packed_stride(typename K_::StrideD{}, cute::make_shape(PM, PN, 1));
  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count();
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {PM, PN, K, 1},
                                {(const cutlass::bfloat16_t*)A, sA, (const cutlass::bfloat16_t*)B, sB},
                                {{1.f, 0.f}, (const cutlass::bfloat16_t*)out, sC, (cutlass::bfloat16_t*)out, sD}, hw};
  Gemm gemm;
  if (query) return (int)Gemm::get_workspace_size(args);
  if (gemm.can_implement(args) != cutlass::Status::kSuccess) return -2;
  if (Gemm::get_workspace_size(args) > ws_bytes) return -3;
  if (gemm.initialize(args, ws, st) != cutlass::Status::kSuccess) return -4;
  if (gemm.run(st) != cutlass::Status::kSuccess) return -5;
  return 0;
}

int cl_run(int id, const void* x, const void* w, void* out, int M, int N, int K, void* ws, size_t ws_bytes, int query,
           cudaStream_t st) {
  switch (id) {
    case 0: return run_t<Cfg<64, 128, 1, 1, false, false, false, 64>>(x, w, out, M, N, K, ws, ws_bytes, query, st, false);
    default: return -100;
  }
}
"""

CUTLASS_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
int cl_run(int id, const void* x, const void* w, void* out, int M, int N, int K, void* ws, size_t ws_bytes, int query,
           cudaStream_t st);
int64_t crun(int64_t id, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t query) {
  int r = cl_run((int)id, x.data_ptr(), w.data_ptr(), out.data_ptr(), (int)x.size(0), (int)w.size(0), (int)x.size(1),
                 ws.data_ptr(), (size_t)ws.numel(), (int)query, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cutlass gemm failed: ", r);
  return r;
}
"""

# swap kernel: (MT, NWG, RT, CPS, STAGES, HILO, OUTF32, WBULK, KS, NACC, CLU, XTHR, ATOM) -> template instance id
CONFIGS = {
    (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False): 0,
    (8, 2, 1, 4, 4, False, False, True, True, 0, False, True, False): 1,
    (8, 1, 1, 4, 4, False, False, True, False, 0, False, True, False): 2,
    (8, 1, 1, 1, 4, True, True, True, False, 0, False, True, True): 3,
    (16, 1, 1, 4, 4, False, False, True, False, 0, True, True, False): 4,
    (16, 2, 1, 4, 4, False, False, True, True, 0, False, True, False): 5,
    (16, 1, 1, 4, 4, False, False, True, False, 0, False, True, False): 6,
    (16, 1, 1, 1, 4, True, True, True, False, 0, False, True, True): 7,
    (32, 1, 1, 4, 4, False, False, True, False, 0, True, True, False): 8,
    (32, 1, 1, 4, 4, False, False, True, False, 0, False, True, False): 9,
    (32, 1, 1, 1, 8, True, True, True, False, 0, False, True, True): 10,
    (32, 1, 1, 1, 4, True, True, True, False, 0, False, True, True): 11,
    (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True): 12,
    (128, 2, 1, 1, 6, True, True, True, True, 0, False, True, True): 13,
    (128, 2, 1, 1, 4, True, True, True, True, 0, False, True, True): 14,
}
# mma.sync kernel: (MT, RB, CPS, STAGES, NW) -> template instance id
MCONFIGS = {
    (8, 32, 8, 3, 8): 0,
    (8, 64, 2, 6, 8): 1,
    (8, 16, 16, 3, 8): 2,
}
# big-tile kernel: (MT, NWG, STAGES) -> template instance id
BCONFIGS = {
    (64, 1, 12): 0,
    (96, 1, 10): 1,
    (128, 1, 8): 2,
    (192, 1, 6): 3,
    (256, 1, 5): 4,
}
# CUDA-core GEMV: (FP32_WEIGHTS, MTOK, ROWS_PER_CTA, WARPS, BATCH) -> template instance id
GCONFIGS = {
    (True, 1, 1, 16, 0, 8192): 0,
    (False, 1, 4, 16, 0, 4096): 1,
}
# direct-load mma.sync kernel: (HILO, MTOK, ROW_TILES, WARPS, CHUNK, K) -> template instance id
DCONFIGS = {
    (True, 8, 1, 16, 2, 8192): 0,
}
# CUTLASS: (TILE_M, TILE_N, CLUSTER_M, CLUSTER_N, COOPERATIVE, STREAMK, SWAP, TILE_K) -> instance id
UCONFIGS = {
    (64, 128, 1, 1, False, False, False, 64): 0,
}
# split-ring big-tile kernel (separate W / x stage rings, one producer thread each): (MT, DW, DX, R) -> instance id
SCONFIGS = {
    (128, 8, 8, 1): 0,
    (192, 8, 6, 1): 1,
}
# (layer, token bucket) -> alternatives in order of preference: ("swap", config, R, S), ("mms", config) or
# ("big", config, S, E); a missing entry means cuBLAS. prepare() keeps the first whose clusters (or resident
# grid) fit on the GPU.
PLAN = {
    ('qkv_gate', 1): [('mms', (8, 32, 8, 3, 8)), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 3), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2)],
    ('o', 1): [('mms', (8, 64, 2, 6, 8))],
    ('pooler', 1): [('mms', (8, 32, 8, 3, 8))],
    ('router', 1): [('gemv', (True, 1, 1, 16, 0, 8192))],
    ('unpooler', 1): [('gemv', (False, 1, 4, 16, 0, 4096))],
    ('qkv_gate', 8): [('mms', (8, 32, 8, 3, 8)), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 3), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2)],
    ('pooler', 8): [('swap', (8, 2, 1, 4, 4, False, False, True, True, 0, False, True, False), 1, 1), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('router', 8): [('dmma', (True, 8, 1, 16, 2, 8192), 8), ('swap', (8, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 64), ('swap', (8, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 32), ('swap', (8, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 16)],
    ('unpooler', 8): [('mms', (8, 16, 16, 3, 8)), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 4)],
    ('qkv_gate', 16): [('swap', (16, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 3), ('swap', (16, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2)],
    ('pooler', 16): [('swap', (16, 2, 1, 4, 4, False, False, True, True, 0, False, True, False), 1, 1), ('swap', (16, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('router', 16): [('swap', (16, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 64), ('swap', (16, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 32), ('swap', (16, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 16)],
    ('unpooler', 16): [('swap', (16, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('qkv_gate', 32): [('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 3), ('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2)],
    ('pooler', 32): [('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2), ('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('router', 32): [('swap', (32, 1, 1, 1, 8, True, True, True, False, 0, False, True, True), 1, 32), ('swap', (32, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 32), ('swap', (32, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 16)],
    ('unpooler', 32): [('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('router', 64): [('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('router', 128): [('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('router', 256): [('swap', (128, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (128, 2, 1, 1, 4, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('router', 96): [('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('router', 192): [('swap', (128, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (128, 2, 1, 1, 4, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('qkv_gate', 64): [('big', (64, 1, 12), 3, 4)],
    ('pooler', 64): [('big', (64, 1, 12), 2, 4)],
    ('qkv_gate', 96): [('big', (96, 1, 10), 3, 4)],
    ('qkv_gate', 128): [('mcs', (128, 8, 8, 1), 3, 4), ('big', (128, 1, 8), 3, 4)],
    ('qkv_gate', 192): [('mcs', (192, 8, 6, 1), 3, 4), ('big', (192, 1, 6), 3, 4)],
    ('pooler', 128): [('big', (128, 1, 8), 2, 2)],
    ('pooler', 192): [('big', (192, 1, 6), 2, 2)],
    ('pooler', 224): [('big', (256, 1, 5), 2, 2)],
    ('pooler', 256): [('cutlass', (64, 128, 1, 1, False, False, False, 64)), ('big', (256, 1, 5), 2, 2)],
    ('router', 224): [('swap', (128, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (128, 2, 1, 1, 4, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
}
BUCKETS = (1, 8, 16, 32, 64, 96, 128, 192, 224, 256)

_mod = None
_cut = None


# normal-orientation GEMM for the unpooler and o at 97-128 tokens (wf_unpo): CTA = 64 tokens x 128 weight rows over
# all of K, the two token tiles of a weight block adjacent in launch order so the second reads the weights from L2
# (evict_last); x by TMA, weights by bulk copies of the packed tiles, wgmma m64n128k16, 8 stages
NKK_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
                      uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

// K-major operand, 128B swizzle, 8-row atoms of 1024 B.
DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
// after fence.mbarrier_init the barrier itself needs no release (CUTLASS: cluster_arrive_relaxed)
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(1));
}

DEVI uint32_t nkk_pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int NM> struct NkkMaps { CUtensorMap m[NM]; };

// NM = 1: M is a multiple of the token tile (one tensor map); NM = 2: the last token tile has its own map
template <int CW, int BNT, int STAGES, int KS, int REL0, int NM>
__global__ void __launch_bounds__((CW * KS + 1) * 128, 1)
nkk_gemm(const __grid_constant__ NkkMaps<NM> maps, const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out,
         int M, int N, int KC, int flags) {
  constexpr int TM = CW * 64;
  constexpr int BN = BNT * 64;
  constexpr int NCW = CW * KS;
  constexpr int W_BYTES = BNT * 8192;
  constexpr int X_BYTES = TM * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int OP = BN * 2 + 16;
  constexpr int OUT_BYTES = TM * OP;
  constexpr int RED_BYTES = (KS - 1) * CW * 128 * (BN / 2) * 4;
  constexpr int RED_OFF = (OUT_BYTES + 1023) / 1024 * 1024;
  constexpr int NEED = RED_OFF + RED_BYTES;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > NEED ? STAGES * STAGE_BYTES : NEED;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, wg = tid / 128;
  const int byt = blockIdx.x, bxw = blockIdx.y;   // token tiles adjacent in launch order
  const int ntt = gridDim.x;
  const int tile0 = bxw * BNT;
  const int row0 = tile0 * 64;
  const bool last = byt == ntt - 1;
  const int tok0 = byt * TM;
  const int xrows = NM == 1 ? TM : (last ? M - tok0 : TM);
  const CUtensorMap* tx = (NM == 1 || !last) ? &maps.m[0] : &maps.m[NM - 1];
  const int xtok = (NM == 1 || !last) ? tok0 : 0;
  if (tid == 0) {
    prefetch_tmap(tx);
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, 1);
      mbar_init(bar_empty + 8 * s, CW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
    if (tid == 0) {
      uint64_t pw;
      if (flags & 2) pw = last ? policy_evict_first() : policy_evict_last();
      else if (flags & 1) pw = policy_evict_last();
      else if (ntt > 1) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
      else pw = policy_evict_first();
      uint64_t px;
      if (flags & 4) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(px));
      else px = policy_evict_last();
      const uint32_t txb = W_BYTES + xrows * 128;
      const uint8_t* wp = wsw + (size_t)tile0 * KC * 8192;
      for (int it = 0; it < KC; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
        const uint32_t fb = bar_full + 8 * s;
        const uint32_t sw = base + s * STAGE_BYTES;
        mbar_expect_tx(fb, txb);
        if constexpr (REL0 & 2) {
          bulk_load(sw, wp + (size_t)it * W_BYTES, W_BYTES, fb, pw);  // [N/BN][KC][BN][64] packing: one copy
        } else {
#pragma unroll
          for (int t = 0; t < BNT; ++t)
            bulk_load(sw + t * 8192, wp + ((size_t)t * KC + it) * 8192, 8192, fb, pw);
        }
        tma_load_3d(sw + W_BYTES, tx, fb, 0, xtok, it, px);
      }
    }
    return;
  }
  const int c = wg - 1;
  const int tg = c % CW, kp = c / CW;
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) acc[i] = 0.f;
  int prev_s = -1;
  for (int it = kp; it < KC; it += KS) {
    const int s = it % STAGES;
    mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
    const uint32_t sw = base + s * STAGE_BYTES;
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      wgmma_bf16<BN>(acc, make_desc(sw + W_BYTES + tg * 64 * 128 + kk * 32), make_desc(sw + kk * 32));
    wgmma_commit();
    if constexpr (KS > 1 || (REL0 & 1)) {
      wgmma_wait<0>();
      if ((tid & 127) == 0) mbar_arrive(bar_empty + 8 * s);
    } else {
      wgmma_wait<1>();
      if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
      prev_s = s;
    }
  }
  wgmma_wait<0>();
  fence_regs(acc);
  const int t128 = tid & 127;
  asm volatile("bar.sync 1, %0;" :: "r"(NCW * 128) : "memory");  // every stage consumed (the tiles below overlap them)
  if constexpr (KS > 1) {
    float4* red = reinterpret_cast<float4*>(smem_raw + (base + RED_OFF - smem_u32(smem_raw)));
    if (kp > 0) {
      float4* mine = red + (size_t)((kp - 1) * CW + tg) * (BN / 8) * 128 + t128;
#pragma unroll
      for (int j = 0; j < BN / 8; ++j)
        mine[j * 128] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      asm volatile("bar.arrive 2, %0;" :: "r"(NCW * 128) : "memory");
      return;
    }
    asm volatile("bar.sync 2, %0;" :: "r"(NCW * 128) : "memory");
#pragma unroll
    for (int q = 1; q < KS; ++q) {
      const float4* src = red + (size_t)((q - 1) * CW + tg) * (BN / 8) * 128 + t128;
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const float4 u = src[j * 128];
        acc[4 * j] += u.x; acc[4 * j + 1] += u.y; acc[4 * j + 2] += u.z; acc[4 * j + 3] += u.w;
      }
    }
  }
  // acc: D[token w*16 + l/4 (+8)][row 8j + 2(l%4) (+1)] -> bf16 tile [token][row] (this warpgroup's 64 tokens)
  const int w = t128 / 32, l = tid & 31;
  const uint32_t tb = base + tg * 64 * OP;
  {
    const int q = l >> 3, i8 = l & 7;
#pragma unroll
    for (int j = 0; j < BN / 8; j += 2) {
      const uint32_t addr = tb + (w * 16 + 8 * (q & 1) + i8) * OP + (8 * (j + (q >> 1))) * 2;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(nkk_pack_bf16(acc[4 * j], acc[4 * j + 1])), "r"(nkk_pack_bf16(acc[4 * j + 2], acc[4 * j + 3])),
                      "r"(nkk_pack_bf16(acc[4 * j + 4], acc[4 * j + 5])), "r"(nkk_pack_bf16(acc[4 * j + 6], acc[4 * j + 7]))
                   : "memory");
    }
  }
  asm volatile("bar.sync %0, 128;" :: "r"(3 + tg) : "memory");
  const int nt = min(64, xrows - tg * 64);
  const uint8_t* tile = smem_raw + (tb - smem_u32(smem_raw));
  constexpr int CPR = BN / 8;
#pragma unroll 4
  for (int i = t128; i < 64 * CPR; i += 128) {
    const int t = i / CPR, c16 = i % CPR;
    if (t < nt) {
      const uint4 v = *reinterpret_cast<const uint4*>(tile + t * OP + c16 * 16);
      *reinterpret_cast<uint4*>(out + (size_t)(tok0 + tg * 64 + t) * N + row0 + c16 * 8) = v;
    }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 nkk_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int CW, int BNT, int STAGES, int KS, int REL0, int NM>
static int nkk_launch_nm(const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
                        int flags) {
  constexpr int TM = CW * 64;
  constexpr int BN = BNT * 64;
  constexpr int STAGE_BYTES = BNT * 8192 + TM * 128;
  constexpr int OUT_BYTES = TM * (BN * 2 + 16);
  constexpr int RED_BYTES = (KS - 1) * CW * 128 * (BN / 2) * 4;
  constexpr int NEED = (OUT_BYTES + 1023) / 1024 * 1024 + RED_BYTES;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > NEED ? STAGES * STAGE_BYTES : NEED;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16;
  auto kern = nkk_gemm<CW, BNT, STAGES, KS, REL0, NM>;
  static bool init = false;
  if (!init) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    init = true;
  }
  const int KC = K / 64;
  if (N % BN != 0 || K % 64 != 0 || M < 1) return -3;
  const int ntt = (M + TM - 1) / TM;
  dim3 grid(ntt, N / BN, 1);
  if (query) return 1;
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t es[3] = {1, 1, 1};
  const int full = M / TM, rem = M - (ntt - 1) * TM;  // rows of the last token tile
  NkkMaps<NM> maps;
  {
    cuuint64_t gd[3] = {64, (cuuint64_t)(full > 0 ? full * TM : M), (cuuint64_t)KC};
    cuuint32_t bx[3] = {64, (cuuint32_t)(full > 0 ? TM : M), 1};
    CUresult cr = nkk_get_encode()(&maps.m[0], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  }
  if (NM > 1) {
    const __nv_bfloat16* xl = (const __nv_bfloat16*)x + (size_t)(ntt - 1) * TM * K;
    cuuint64_t gd[3] = {64, (cuuint64_t)rem, (cuuint64_t)KC};
    cuuint32_t bx[3] = {64, (cuuint32_t)rem, 1};
    CUresult cr = nkk_get_encode()(&maps.m[NM - 1], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<__nv_bfloat16*>(xl), gd, gs,
                                   bx, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr != CUDA_SUCCESS) return 3000 + (int)cr;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3((CW * KS + 1) * 128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, maps, (const uint8_t*)wsw, (__nv_bfloat16*)out, M, N, KC, flags);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

template <int CW, int BNT, int STAGES, int KS, int REL0>
static int nkk_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
                        int flags) {
  if (M % (CW * 64) == 0) return nkk_launch_nm<CW, BNT, STAGES, KS, REL0, 1>(wsw, x, out, M, N, K, query, st, flags);
  return nkk_launch_nm<CW, BNT, STAGES, KS, REL0, 2>(wsw, x, out, M, N, K, query, st, flags);
}

int nkk_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
            int flags) {
  switch (cfg_id) {
    case 0: return nkk_launch_t<1, 2, 8, 1, 0>(wsw, x, out, M, N, K, query, st, flags);
    case 1: return nkk_launch_t<1, 2, 8, 1, 2>(wsw, x, out, M, N, K, query, st, flags);
    default: return -100;
  }
}
"""

NKK_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int nkk_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
            int flags);
int64_t nkkrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
               int64_t query, int64_t flags) {
  int r = nkk_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)query,
                  at::cuda::getCurrentCUDAStream(), (int)flags);
  TORCH_CHECK(query || r == 0, "nkk gemm launch failed: ", r);
  return r;
}
"""
NKK_PLAN = {'unpooler': (0, (1, 2, 8, 1, 0), 2), 'o': (1, (1, 2, 8, 1, 2), 2)}  # layer -> (instance id, (CW, BNT, STAGES, KS, OPT), flags)
NKK_LO = 32
_nkk = None


def _build_nkk():
    global _nkk
    if _nkk is None:
        _nkk = load_inline(name="wf_unpo_nkk_a812ddf80d", cpp_sources=NKK_CPP, cuda_sources=NKK_CU, functions=["nkkrun"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--expt-relaxed-constexpr"])
    return _nkk
_DIAG = 0  # swap-kernel option bits (dev surveys)


def _build():
    global _mod
    if _mod is None:
        _mod = load_inline(name="muse_proj_e1ca07df2a", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["make_wmap", "make_xmap", "run", "max_clusters", "mrun", "brun", "grun", "drun", "mcsrun"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--expt-relaxed-constexpr"])
    return _mod


def _build_cutlass():
    global _cut
    if _cut is None and UCONFIGS:
        import importlib.util
        import os
        spec = importlib.util.find_spec("flashinfer")  # locate the bundled headers without importing the package
        root = os.path.join(os.path.dirname(spec.origin), "data", "cutlass")
        _cut = load_inline(name="muse_cutlass_bbb7716246", cpp_sources=CUTLASS_CPP, cuda_sources=CUTLASS_CU,
                           functions=["crun"], extra_include_paths=[root + "/include", root + "/tools/util/include"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--expt-relaxed-constexpr", "-DNDEBUG"])
    return _cut


# ---- flat kernel (non-cluster swap-AB GEMM, owner/helper split K through a sentinel-armed L2 workspace) ----
FLAT_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
                      uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

// K-major operand, 128B swizzle, 8-row atoms of 1024 B.
DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
// after fence.mbarrier_init the barrier itself needs no release (CUTLASS: cluster_arrive_relaxed)
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<8>(float (&d)[4], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<16>(float (&d)[8], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<32>(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "l"(da), "l"(db), "r"(1));
}

// L2 evict-first policy for the weight stream: the constant descriptor CUTLASS uses (cute TMA::CacheHintSm90), so no
// createpolicy instruction sits between the CTA sync and the first copy (FL_CREATEPOLICY: the instruction instead)
#ifdef FL_CREATEPOLICY
#define FL_POLICY_W() policy_evict_first()
#else
#define FL_POLICY_W() 0x12F0000000000000ull
#endif
DEVI uint64_t fl_gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI float4 fl_ld_relaxed_v4(const float* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI void fl_st_relaxed_v4(float* p, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI bool fl_pending(const float4& v) {
  return (__float_as_uint(v.x) == 0xFFFFFFFFu) | (__float_as_uint(v.y) == 0xFFFFFFFFu) |
         (__float_as_uint(v.z) == 0xFFFFFFFFu) | (__float_as_uint(v.w) == 0xFFFFFFFFu);
}

// MT tokens (one token tile, M <= MT), CPS 64-wide chunks per stage, STAGES ring slots, NACC independent accumulator
// sets, EARLY: thread 0 issues the first W copies before the CTA-wide sync. KC = K / 64 = 1 << LKC.
// FLAT (S == 0): 1D grid of G CTAs, CTA c takes Q + (c < R) units from c Q + min(c, R) (Q = U / G, R = U % G).
// REG (S >= 1): grid (N / 64, S), CTA (t, kz) = linear c = t S + kz, units as described above; no runtime division
// anywhere before the first load is issued (each costs ~0.1 us of dependent uniform-datapath work).
template <int MT, int CPS, int STAGES, int NACC, bool EARLY, int HB, bool POLLW, bool WAIT0>
__global__ void __launch_bounds__(256, 1)
flat_gemm(const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
          float* __restrict__ ws, int M, int N, int LKC, int S, int H, int Q, int R, unsigned long long* dbg) {
  dbg = nullptr;  // timestamps compiled out (their branches cost 2-4 % on H200 even when null)
  constexpr int W_BYTES = CPS * 8192;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;  // float4 fragment groups per thread
  // POLLW: producer warps 0-1 load x, warps 2-3 poll the helper partials from kernel start (their loads are not
  // queued behind this SM's own weight stream at the end); else all 4 warps load x and poll after the last load
  constexpr int XT = POLLW ? 64 : 128;
  constexpr int NPT = POLLW ? 64 : 128;
  constexpr int QP = 128 / NPT;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int ZB_OFF = ((STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;  // MT x 64 zero bf16 (x tile of the unused chunk slots)
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  int c, u0, u1;
  if (S == 0) {
    c = blockIdx.x;
    u0 = c * Q + min(c, R);
    u1 = u0 + Q + (c < R ? 1 : 0);
  } else {
    const int t = blockIdx.x, kz = blockIdx.y;
    c = t * S + kz;
    u0 = (t << LKC) + (kz == 0 ? 0 : KC - (S - kz) * H);
    u1 = (t << LKC) + KC - (S - 1 - kz) * H;
  }
  if (dbg && tid == 0) dbg[c * 8 + 0] = fl_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, XT + 1);  // XT x-loading threads (cp.async noinc) + the expect_tx arrival
      mbar_init(bar_empty + 8 * s, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (EARLY) {
      const uint64_t pw = FL_POLICY_W();
      int u = u0;
      for (int it = 0; it < STAGES && u < u1; ++it) {
        const int t = u >> LKC, kc = u & (KC - 1);
        const int n = min(min(CPS, KC - kc), u1 - u);
        const uint32_t fb = bar_full + 8 * it;
        mbar_expect_tx(fb, n * 8192);
        bulk_load(base + it * STAGE_BYTES, wsw + ((size_t)u << 13), n * 8192, fb, pw);
        u += n;
        (void)t;
      }
    }
  }
  __syncthreads();
  if (dbg && tid == 0) dbg[c * 8 + 5] = fl_gtimer();

  if (wg == 0) {
    // producer warpgroup: W bulk copies (thread 0) + x cp.async (all 128 threads). The packed W of unit u is the
    // 8 KB at u * 8192 (tile-major), so a stage is one contiguous copy.
    const uint64_t pw = FL_POLICY_W();
    int u = u0, kc = u0 & (KC - 1);
    int s = 0, ph = 0, it = 0;
    while (u < u1 && tid < XT) {
      const int n = min(min(CPS, KC - kc), u1 - u);
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sw = base + s * STAGE_BYTES;
      if (tid == 0 && !(EARLY && it < STAGES)) {
        if (dbg && it == 0) dbg[c * 8 + 3] = fl_gtimer();
        mbar_expect_tx(fb, n * 8192);
        bulk_load(sw, wsw + ((size_t)u << 13), n * 8192, fb, pw);
      }
      const uint32_t sxs = sw + W_BYTES;
      for (int e = tid; e < n * MT * 8; e += XT) {
        const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
        const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
        const uint32_t dst = sxs + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      u += n;
      kc += n;
      if (kc == KC) kc = 0;
      ++it;
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
    // the owned last tile's helper partials: poll, sum, re-arm
    const int tl = (u1 - 1) >> LKC;
    int nh = 0;
    if ((tl << LKC) >= u0) {
      if (S > 0) {
        nh = S - 1;
      } else {
        const int ue = (tl << LKC) + KC - 1, b = R * (Q + 1);
        nh = (ue < b ? ue / (Q + 1) : R + (ue - b) / Q) - c;
      }
    }
    if (nh > 0 && (!POLLW || tid >= 64)) {
      const int pt = POLLW ? tid - 64 : tid;
      float4 sum[QP][F4];
#pragma unroll
      for (int q = 0; q < QP; ++q)
#pragma unroll
        for (int i = 0; i < F4; ++i) sum[q][i] = make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
                                      __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
      for (int h0 = 1; h0 <= nh; h0 += HB) {
        // poll HB helper slots at once: every pass reloads all still-pending values together (one L2 round trip
        // per pass, not one per value)
        float4 v[HB][QP][F4];
        uint32_t need = 0;
#pragma unroll
        for (int hb = 0; hb < HB; ++hb)
          if (h0 + hb <= nh) need |= ((1u << (QP * F4)) - 1u) << (hb * QP * F4);
        bool first = true;
        while (need) {
          if (POLLW && !first) __nanosleep(256);
          first = false;
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int q = 0; q < QP; ++q)
#pragma unroll
              for (int i = 0; i < F4; ++i)
                if (need & (1u << ((hb * QP + q) * F4 + i)))
                  v[hb][q][i] = fl_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + q * NPT + pt) * 4);
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int q = 0; q < QP; ++q)
#pragma unroll
              for (int i = 0; i < F4; ++i) {
                const uint32_t bit = 1u << ((hb * QP + q) * F4 + i);
                if ((need & bit) && !fl_pending(v[hb][q][i])) {
                  need &= ~bit;
                  sum[q][i].x += v[hb][q][i].x; sum[q][i].y += v[hb][q][i].y;
                  sum[q][i].z += v[hb][q][i].z; sum[q][i].w += v[hb][q][i].w;
                  fl_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + q * NPT + pt) * 4, sent);
                }
              }
        }
      }
#pragma unroll
      for (int q = 0; q < QP; ++q)
#pragma unroll
        for (int i = 0; i < F4; ++i) psum[i * 128 + q * NPT + pt] = sum[q][i];
      if (dbg && pt == 0) dbg[c * 8 + 4] = fl_gtimer();
      named_bar(2, 128 + NPT);
    }
  } else {
    const int ct = tid - 128, w = ct >> 5, l = ct & 31;
    // the zero x tile (consumer-only: written and read by this warpgroup, while the first stage is in flight)
    for (int i = ct; i < MT * 8; i += 128) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 128);
    // helper count of the owned last tile (same as the producer's)
    int nh_last = 0;
    {
      const int tl = (u1 - 1) >> LKC;
      if ((tl << LKC) >= u0) {
        if (S > 0) {
          nh_last = S - 1;
        } else {
          const int ue = (tl << LKC) + KC - 1, b = R * (Q + 1);
          nh_last = (ue < b ? ue / (Q + 1) : R + (ue - b) / Q) - c;
        }
      }
    }
    float acc[NACC][MT / 2];
    int u = u0;
    int s = 0, ph = 0, it = 0;
    while (u < u1) {
      // one segment: the units of tile t in [u, send)
      const int t = u >> LKC;
      const int seg0 = u;
      const int send = min(u1, (t + 1) << LKC);
#pragma unroll
      for (int a = 0; a < NACC; ++a)
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
      int prev_s = -1;
      while (u < send) {
        const int n = min(CPS, send - u);
        mbar_wait(bar_full + 8 * s, ph);
        if (dbg && ct == 0 && it == 0) dbg[c * 8 + 1] = fl_gtimer();
        const uint32_t sw = base + s * STAGE_BYTES;
        const uint32_t sx = sw + W_BYTES;
        wgmma_fence();
        // a short stage (n < CPS chunks) multiplies chunk 0 of W by the zero x tile in the unused slots: no
        // divergent path around the wgmmas (ptxas would serialize them)
#pragma unroll
        for (int j = 0; j < CPS; ++j) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint64_t da = make_desc(sw + (j < n ? j : 0) * 8192 + kk * 32);
            const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
            wgmma_bf16<MT>(acc[(j * 4 + kk) % NACC], da, db);
          }
        }
        wgmma_commit();
        if (WAIT0) {
          // release the stage as soon as its wgmmas are done (all STAGES slots stay in flight)
          wgmma_wait<0>();
          if (ct == 0) mbar_arrive(bar_empty + 8 * s);
        } else {
          wgmma_wait<1>();
          if (prev_s >= 0 && ct == 0) mbar_arrive(bar_empty + 8 * prev_s);
          prev_s = s;
        }
        u += n;
        ++it;
        if (++s == STAGES) { s = 0; ph ^= 1; }
      }
      wgmma_wait<0>();
      if (prev_s >= 0 && ct == 0) mbar_arrive(bar_empty + 8 * prev_s);
#pragma unroll
      for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
      for (int a = 1; a < NACC; ++a)
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
      if (dbg && ct == 0) dbg[c * 8 + 2] = fl_gtimer();
      if ((seg0 & (KC - 1)) != 0) {
        // helper partial -> slot c (fragment order, 16-byte stores)
        float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
        for (int i = 0; i < F4; ++i)
          fl_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
      } else {
        if (u == u1 && nh_last > 0) {
          named_bar(2, 128 + NPT);  // the producer's sum of the helper partials is in psum
#pragma unroll
          for (int i = 0; i < F4; ++i) {
            const float4 p = psum[i * 128 + ct];
            acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
          }
        }
        // transpose through smem, coalesced BF16 stores
        const int r = w * 16 + l / 4;
#pragma unroll
        for (int i = 0; i < MT / 8; ++i) {
          const int tk = i * 8 + (l % 4) * 2;
          red[tk * PITCH + r] = acc[0][4 * i + 0];
          red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1];
          red[tk * PITCH + r + 8] = acc[0][4 * i + 2];
          red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3];
        }
        named_bar(1, 128);
        const int mvalid = M < MT ? M : MT;
        for (int i = ct; i < mvalid * 16; i += 128) {
          const int tt = i >> 4, r4 = (i & 15) * 4;
          const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
          __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
          uint2 pk;
          pk.x = *reinterpret_cast<uint32_t*>(&lo);
          pk.y = *reinterpret_cast<uint32_t*>(&hi);
          *reinterpret_cast<uint2*>(out + (size_t)tt * N + t * 64 + r4) = pk;
        }
        named_bar(1, 128);
      }
    }
    if (dbg && ct == 0) dbg[c * 8 + 6] = fl_gtimer();
  }
}

template <int MT, int CPS, int STAGES, int NACC, bool EARLY, int HB, bool POLLW, bool WAIT0>
static int flat_launch_t(const void* wsw, const void* x, void* out, float* ws, int M, int N, int K, int G, int S, int H,
                         unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = CPS * 8192 + CPS * MT * 128;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 + 1023) / 1024) * 1024 + MT * 128 + STAGES * 16;
  auto kern = flat_gemm<MT, CPS, STAGES, NACC, EARLY, HB, POLLW, WAIT0>;
  static int per_sm = -1;
  if (per_sm < 0) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    int dev = 0, nsm = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 256, SMEM);
    per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;  // K / 64 must be a power of two (shifts instead of divisions)
  const int NT = N / 64, U = NT * KC;
  int Q = 0, R = 0;
  dim3 grid;
  if (S > 0) {
    if (H < 1 || (S - 1) * H >= KC) return -4;
    G = NT * S;
    grid = dim3(NT, S);
  } else {
    if (G < 1 || G > U) return -5;
    Q = U / G;
    R = U % G;
    grid = dim3(G);
  }
  if ((long long)U * 2 >= (1ll << 31)) return -6;
  if (G > per_sm) return query ? 0 : -8;  // owners spin on helpers: the whole grid must be resident
  if (query) return G;
  kern<<<grid, 256, SMEM, st>>>((const uint8_t*)wsw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, ws, M, N, LKC, S, H,
                                Q, R, dbg);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

__global__ void fl_stamp_k(unsigned long long* d) { if (threadIdx.x == 0) d[0] = fl_gtimer(); }
void fl_stamp(unsigned long long* d, cudaStream_t st) { fl_stamp_k<<<1, 32, 0, st>>>(d); }

int flat_run(int cfg_id, const void* wsw, const void* x, void* out, float* ws, int M, int N, int K, int G, int S, int H,
             unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return flat_launch_t<8, 4, 6, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
    case 1: return flat_launch_t<16, 3, 6, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
    case 2: return flat_launch_t<16, 4, 5, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
    case 3: return flat_launch_t<16, 4, 4, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
    case 4: return flat_launch_t<32, 4, 4, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
    case 5: return flat_launch_t<8, 2, 10, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
    case 6: return flat_launch_t<16, 2, 10, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
    case 7: return flat_launch_t<32, 2, 8, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
    default: return -100;
  }
}
"""

FLAT_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int flat_run(int cfg_id, const void* wsw, const void* x, void* out, float* ws, int M, int N, int K, int G, int S, int H,
             unsigned long long* dbg, int query, cudaStream_t st);
int64_t frun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, int64_t M,
             int64_t N, int64_t K, int64_t G, int64_t S, int64_t H, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = flat_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(), (int)M, (int)N,
                   (int)K, (int)G, (int)S, (int)H, dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr,
                   (int)query, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "flat gemm launch failed: ", r);
  return r;
}
void fl_stamp(unsigned long long* d, cudaStream_t st);
void stamp(torch::Tensor d) { fl_stamp((unsigned long long*)d.data_ptr(), at::cuda::getCurrentCUDAStream()); }
"""

# (MT, CPS, STAGES, NACC, EARLY, HB, POLLW, WAIT0) -> instance id
FLAT_CONFIGS = {
    (8, 4, 6, 4, False, 4, False, False): 0,
    (16, 3, 6, 4, False, 4, False, False): 1,
    (16, 4, 5, 4, False, 4, False, False): 2,
    (16, 4, 4, 4, False, 4, False, False): 3,
    (32, 4, 4, 4, False, 4, False, False): 4,
    (8, 2, 10, 4, False, 4, False, False): 5,
    (16, 2, 10, 4, False, 4, False, False): 6,
    (32, 2, 8, 4, False, 4, False, False): 7,
}
# (layer, token bucket) -> (config, S, H): grid (N / 64, S); the tile owner takes K / 64 - (S - 1) H chunks, each
# helper H (helpers finish first, so their partials wait in L2 when the owner gets there)
FLAT_PLAN = {
    ('qkv_gate', 1): ((8, 4, 6, 4, False, 4, False, False), 2, 60),
    ('qkv_gate', 8): ((8, 4, 6, 4, False, 4, False, False), 2, 60),
    ('qkv_gate', 16): ((16, 3, 6, 4, False, 4, False, False), 2, 60),
    ('pooler', 16): ((16, 4, 5, 4, False, 4, False, False), 1, 1),
    ('unpooler', 16): ((16, 4, 4, 4, False, 4, False, False), 1, 1),
    ('unpooler', 32): ((32, 4, 4, 4, False, 4, False, False), 1, 1),
    ('o', 8): ((8, 2, 10, 4, False, 4, False, False), 1, 1),
    ('o', 16): ((16, 2, 10, 4, False, 4, False, False), 1, 1),
    ('o', 32): ((32, 2, 8, 4, False, 4, False, False), 1, 1),
}
_flat = None


def _build_flat():
    global _flat
    if _flat is None:
        _flat = load_inline(name="muse_flat_caf99d6813", cpp_sources=FLAT_CPP, cuda_sources=FLAT_CU,
                            functions=["frun"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                                                                   "-std=c++20", "--expt-relaxed-constexpr"])
    return _flat


def _prepare_flat(weights, state):
    """Builds the module, keeps the plan entries whose whole grid fits on this GPU at once (owners wait on helpers),
    and allocates the partial workspace with every word at the sentinel 0xFFFFFFFF (the kernels leave it so)."""
    state["flat"] = {}
    try:
        _build_flat()
    except Exception:  # no flat module: the base plan stays in charge
        return
    state["flat_ws"] = torch.full((264 * 64 * 32,), -1, dtype=torch.int32, device="cuda").view(torch.float32)
    for (layer, b), (c, s, h) in FLAT_PLAN.items():
        k = weights[layer].shape[1]
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        x = torch.empty((c[0], k), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
        if _flat.frun(FLAT_CONFIGS[c], state["packed"][layer], x, o, state["flat_ws"], c[0], n, k, 0, s, h, None, 1) > 0:
            state["flat"][(layer, b)] = (FLAT_CONFIGS[c], c[0], s, h)


def _tile_major(w):
    n, k = w.shape
    return w.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3).contiguous()  # [N/64][K/64][64][64]


def _swizzle128(t):
    """The TMA 128B swizzle, applied once to [.., 64 rows, 64] tiles: 16-byte chunk j of row r -> j ^ (r % 8)."""
    v = t.reshape(-1, 64, 8, 8)
    r = torch.arange(64, device=t.device).view(64, 1).expand(64, 8)
    j = torch.arange(8, device=t.device).view(1, 8).expand(64, 8)
    out = torch.empty_like(v)
    out[:, r, j ^ (r % 8)] = v[:, r, j]
    return out.reshape(t.shape).contiguous()


def _frag_pack(w):
    """W [N, K] -> mma.sync A-fragment order [N/16][K/16][(hi, lo)][32 lanes][8 bf16]; fp32 W -> bf16 hi + lo pair."""
    n, k = w.shape
    l = torch.arange(32, device=w.device)
    r0, kp = l // 4, (l % 4) * 2
    ri = torch.stack([r0, r0, r0 + 8, r0 + 8, r0, r0, r0 + 8, r0 + 8], 1)
    ki = torch.stack([kp, kp + 1, kp, kp + 1, kp + 8, kp + 9, kp + 8, kp + 9], 1)

    def frag(t):
        return t.view(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3)[:, :, ri, ki].contiguous()
    if w.dtype == torch.float32:
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        return torch.stack([frag(hi), frag(lo)], 2).contiguous()
    return frag(w.to(torch.bfloat16))


def _mms_pack(w, rb):
    """[N, K] -> [N/RB][K/64][RB][64], 128B swizzle per 8-row atom."""
    n, k = w.shape
    t = w.view(n // rb, rb, k // 64, 64).permute(0, 2, 1, 3).contiguous()
    return _swizzle128(t)


def _fits(c, r, s, m, n, k, maps):
    """True when every cluster (or, with atomics, every CTA) of the launch can be resident at once."""
    atom = len(c) > 12 and c[12]
    if r * s == 1 and not atom:
        return True
    rtb = c[2] * (1 if (len(c) > 8 and c[8]) else c[1])
    grid = (n // (64 * rtb)) * (-(-m // c[0])) * s
    x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((m, n), dtype=torch.float32 if c[6] else torch.bfloat16, device="cuda")
    have = _mod.max_clusters(CONFIGS[c], maps, x, out, m, n, k, r, s)
    return have >= (1 if atom else grid // (r * s))


def _fits_mcs(c, s, e, m, n, k, state):
    """True when the split-ring launch is valid here and its whole grid can be resident (owners wait on helpers)."""
    x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    return _mod.mcsrun(SCONFIGS[c], state["packed"]["qkv_gate"], x, out, state["ws"], state["bctr"], m, n, k, s, e, 1, None) == 1


def _fits_big(c, s, e, m, n, k, state):
    """True when the big-tile launch is valid here and (split K) its whole grid can be resident."""
    x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    return _mod.brun(BCONFIGS[c], state["packed"]["pooler"], x, out, state["ws"], state["bctr"], m, n, k, s, e, 1, None) == 1


def prepare(weights):
    _build()
    try:
        _build_nkk()
    except Exception:  # the nkk shapes fall back to cuBLAS
        pass
    try:
        _build_cutlass()
    except Exception:  # no CUTLASS here: its plan entries fall back to their alternatives
        pass
    state = {"dense": {}, "packed": {}}
    for name, w in weights.items():
        if name == "router":
            state["router_f32"] = w.contiguous()
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["router_hi_t"] = hi.t().contiguous()
            state["router_lo_t"] = lo.t().contiguous()
            n, k = w.shape
            t = torch.stack([_tile_major(hi), _tile_major(lo)], dim=2).reshape(n // 64, 2 * (k // 64), 64, 64)
            state["packed"][name] = _swizzle128(t)
        else:
            state["dense"][name] = w.contiguous()
            state["packed"][name] = _swizzle128(_tile_major(w))
    state["maps"] = torch.zeros(256, dtype=torch.uint8, device="cuda")  # tensor maps unused: bulk W, cp.async x
    state["ctr"] = torch.zeros(len(PLAN), dtype=torch.int64, device="cuda")  # per-plan (count, generation) pairs for the atomics split-K
    # big-tile split K: FP32 partials of the helpers (largest plan: 64 tiles x 2 splits x 64 KB) and per-plan,
    # per-tile arrival counters
    state["ws"] = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
    state["bctr"] = torch.zeros(1024, dtype=torch.int32, device="cuda")
    state["nsm"] = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    state["cws"] = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")  # CUTLASS workspace (unused by these)
    # swap-kernel FIN split K: an FP32 accumulation workspace and per-tile arrival counters, both left zeroed by
    # every launch (the last CTA of a tile clears its part), so all FIN plans share them
    state["fws"] = torch.zeros(64 * 8192, dtype=torch.float32, device="cuda")
    state["fctr"] = torch.zeros(2048, dtype=torch.int64, device="cuda")
    chosen = {}
    state["mpacked"] = {}
    state["dpacked"] = {}
    for i, ((layer, b), alts) in enumerate(PLAN.items()):
        k = weights[layer].shape[1]
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        def ok(a):
            if a[0] in ("mms", "gemv"):
                return True
            if a[0] == "cutlass":
                return _cut is not None
            if a[0] == "dmma":
                x = torch.empty((b, k), dtype=torch.bfloat16, device="cuda")
                o = torch.empty((b, n), dtype=torch.float32, device="cuda")
                return _mod.drun(DCONFIGS[a[1]], o, x, o, b, n, k, a[2], None, 1) == 1
            if a[0] == "big":
                return _fits_big(*a[1:], b, n, k, state)
            if a[0] == "mcs":
                return _fits_mcs(*a[1:], b, n, k, state)
            return _fits(*a[1:], b, n, k, state["maps"])
        a = next((a for a in alts if ok(a)), None)
        if a is not None and a[0] == "mms":
            rb = a[1][1]
            if (layer, rb) not in state["mpacked"]:
                state["mpacked"][(layer, rb)] = _mms_pack(weights[layer].contiguous(), rb)
        if a is not None and a[0] == "dmma":
            if layer not in state["dpacked"]:
                state["dpacked"][layer] = _frag_pack(weights[layer].contiguous())
            chosen[(layer, b)] = a + (torch.zeros(2, dtype=torch.int32, device="cuda"),)
        elif a is not None and a[0] in ("big", "mcs"):
            chosen[(layer, b)] = a + (torch.zeros(256, dtype=torch.int32, device="cuda"),)
        elif a is not None and a[0] == "swap" and len(a[1]) > 13 and a[1][13]:
            chosen[(layer, b)] = a + (state["fctr"],)
        else:
            chosen[(layer, b)] = None if a is None else a + (state["ctr"][i:i + 1],)
    state["plan"] = chosen
    state["nkk_w"] = {}
    if _nkk is not None:
        for layer, (_, c, _) in NKK_PLAN.items():
            p = state["packed"][layer]  # [N/64][K/64][64][64], 128B-swizzled tiles; OPT bit 1: [N/128][K/64][128][64]
            state["nkk_w"][layer] = p.view(p.shape[0] // c[1], c[1], p.shape[1], 64, 64).permute(
                0, 2, 1, 3, 4).contiguous() if c[4] & 2 else p
    _prepare_flat(weights, state)
    torch.cuda.synchronize()
    return state


def _bucket(m):
    for b in BUCKETS:
        if m <= b:
            return b
    return BUCKETS[-1]


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer, m, n, k = cfg["layer"], x.shape[0], cfg["n"], cfg["k"]
    if NKK_LO < m <= 128 and layer in state["nkk_w"] and x.is_contiguous() and x.data_ptr() % 16 == 0:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        cid, _, fl = NKK_PLAN[layer]
        _nkk.nkkrun(cid, state["nkk_w"][layer], x, out, m, n, k, 0, fl)
        return out
    fp = state["flat"].get((layer, _bucket(m))) if "flat" in state else None
    if fp is not None and m <= fp[1]:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _flat.frun(fp[0], state["packed"][layer], x, out, state["flat_ws"], m, n, k, 0, fp[2], fp[3], None, 0)
        return out
    if layer == "router" and m > BUCKETS[-1]:
        # beyond the tuned range: the BF16 hi + lo split with FP32 accumulation, as SGLang runs it
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    plan = state["plan"].get((layer, _bucket(m)))
    if plan is None:
        if layer == "router":
            acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
            return acc
        return F.linear(x, state["dense"][layer][:n])
    if plan[0] == "cutlass":
        if m > BUCKETS[-1]:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _cut.crun(UCONFIGS[plan[1]], x, state["dense"][layer][:n], out, state["cws"], 0)
        return out
    if plan[0] == "dmma":
        _, c, s, ctr = plan
        if m > c[1]:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.float32 if c[0] else torch.bfloat16, device=x.device)
        _mod.drun(DCONFIGS[c], state["dpacked"][layer], x, out, m, n, k, s, ctr, 0)
        return out
    if plan[0] == "gemv":
        c = plan[1]
        if m > c[1]:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.float32 if c[0] else torch.bfloat16, device=x.device)
        w = state["router_f32"] if layer == "router" else state["dense"][layer][:n]
        _mod.grun(GCONFIGS[c], w, x, out, m, n, k)
        return out
    if plan[0] == "big":
        _, c, s, e, ctr = plan
        # beyond the tuned range (more token tiles than the GPU holds at once): cuBLAS
        if (-(-m // c[0])) * (n // (64 * c[1])) * s > state["nsm"] or (-(-m // c[0])) * (n // (64 * c[1])) > 256:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _mod.brun(BCONFIGS[c], state["packed"][layer], x, out, state["ws"], ctr, m, n, k, s, e, 0, None)
        return out
    if plan[0] == "mcs":
        _, c, s, e, ctr = plan
        if (-(-m // c[0])) * (n // 64) * s > state["nsm"]:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _mod.mcsrun(SCONFIGS[c], state["packed"][layer], x, out, state["ws"], ctr, m, n, k, s, e, 0, None)
        return out
    if plan[0] == "mms":
        c = plan[1]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _mod.mrun(MCONFIGS[c], state["mpacked"][(layer, c[1])], x, out, m, n, k, None)
        return out
    _, c, r, s, ctr = plan
    out = torch.empty((m, n), dtype=torch.float32 if c[6] else torch.bfloat16, device=x.device)
    _mod.run(CONFIGS[c], state["maps"], state["packed"][layer], x, out, m, n, k, r, s, ctr, None, _DIAG, state["fws"])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Router at 2-256 tokens (FP32 weights as a BF16 hi + lo pair, FP32 accumulation, FP32 output), a second module:
#  - m <= 32, "rdl2": mma.sync m16n8k16 with W rows as A, pre-packed in A-fragment order (k permuted inside each 32-wide
#    block so a lane's two B fragments of a k16 step pair are 8 consecutive k of one token: one 16-byte x load). Every
#    load of a CTA (its 64 KB W slice, its x slice) issues at entry straight into registers. CTA = 16-32 rows over 1/S
#    of K; partials are added into the FP32 output with red.global.add.
#  - m = 33-256, "rsw": the swap-AB wgmma kernel's FP32-atomics split-K (as before), router-only copy.
# Both need the output zeroed before the first add. A gpu-scope fence on an SM that is streaming waits for that SM's
# outstanding loads, so a grid barrier run by the streaming CTAs completes only when their streams do. Instead, H helper
# CTAs (first in the grid, their SMs have nothing in flight) zero the output, fence and count in on a monotonic counter;
# each compute CTA takes a ticket at entry (relaxed atomic, weight 2^20 / grid, so ticket >> 20 is the launch index)
# and an extra control warp polls the helper count with relaxed loads while the CTA streams (then fence.acq_rel), so
# the epilogue waits only on a CTA barrier. Compute CTAs wait only on helpers, which are dispatched first: no
# residency assumption for correctness.
ROUTER_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
                      uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

// K-major operand, 128B swizzle, 8-row atoms of 1024 B.
DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
// after fence.mbarrier_init the barrier itself needs no release (CUTLASS: cluster_arrive_relaxed)
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<64>(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(1));
}

DEVI uint64_t rsw_timer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI unsigned long long rsw_ld_relaxed64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEVI unsigned long long rsw_atom_add64(unsigned long long* p, unsigned long long v) {
  unsigned long long o;
  asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory");
  return o;
}

// 1D grid: GC = GX * GY * S compute CTAs (bx = row block, by = token tile, kz = K split), then H helpers (ZM 5).
// ctr (uint64): [0] count, [1] generation (ZM 0); [2] tickets, [3] helper arrivals (ZM 5).
template <int MT, int NWG, bool KS, int STAGES, int ZM>
__global__ void __launch_bounds__((NWG + 1) * 128 + (ZM == 5 ? 32 : 0), 1)
rsw_k(const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, float* __restrict__ out, int M, int N,
      int KC, int S, int GX, int GY, int H, unsigned long long* __restrict__ ctr, unsigned long long* dbg) {
  dbg = nullptr;  // timestamps compiled out (their branches cost 2-4 % on H200 even when null)
  constexpr int NH = 2;
  constexpr int RTB = KS ? 1 : NWG;
  constexpr int BN = 64 * RTB;
  constexpr int CPSW = NH;
  constexpr int W_BYTES = RTB * CPSW * 8192;
  constexpr int X_BYTES = MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int PITCH = BN + 4;
  constexpr int NTC = (NWG + 1) * 128;               // producer + consumers
  constexpr int NT = NTC + (ZM == 5 ? 32 : 0);       // + control warp
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int XCH_BYTES = KS ? (NWG - 1) * 128 * (MT / 2) * 4 : 0;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES + XCH_BYTES ? STAGES * STAGE_BYTES : RED_BYTES + XCH_BYTES;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  unsigned long long* gslot = reinterpret_cast<unsigned long long*>(base_ptr + (bar_empty + STAGES * 8 - base));
  float* red = reinterpret_cast<float*>(base_ptr);

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int bid = (ZM == 5) ? (int)blockIdx.x - H : (int)blockIdx.x;  // ZM 5: the H helpers come first
  const int GC = GX * GY * S;
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 0] = rsw_timer();
  if (ZM == 5 && bid < 0) {
    // helper: zero a share of the output and count in
    const int hb = blockIdx.x;
    const int total4 = M * N / 4;
    float4* o4 = reinterpret_cast<float4*>(out);
    for (int i = hb * NT + tid; i < total4; i += H * NT) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 3) : "memory");
      if (dbg) dbg[blockIdx.x * 8 + 4] = rsw_timer();
    }
    return;
  }
  const int bx = bid % GX, by = (bid / GX) % GY, kz = bid / (GX * GY);
  const int tile0 = bx * RTB;
  const int row0 = tile0 * 64;
  const int tok0 = by * MT;
  const int st_begin = (int)(((long long)kz * KC) / S);
  const int nk = (int)(((long long)(kz + 1) * KC) / S) - st_begin;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, 129);
      mbar_init(bar_empty + 8 * s, KS ? 1 : NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (wg == 0) {
    const uint64_t pw = policy_evict_first();
    for (int it = 0; it < nk; ++it) {
      const int s = it % STAGES;
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sw = base + s * STAGE_BYTES;
      const int kc = st_begin + it;
      if (tid == 0) {
        if (dbg && it == 0) dbg[blockIdx.x * 8 + 3] = rsw_timer();
        mbar_expect_tx(fb, W_BYTES);
#pragma unroll
        for (int t = 0; t < RTB; ++t)
          bulk_load(sw + t * CPSW * 8192, wsw + ((size_t)(tile0 + t) * (KC * NH) + kc * NH) * 8192, CPSW * 8192, fb, pw);
      }
      const uint32_t sxs = sw + W_BYTES;
      for (int e = tid; e < MT * 8; e += 128) {
        const int row = e / 8, c16 = e % 8;
        const int tok = tok0 + row;
        const __nv_bfloat16* src = xg + (size_t)(tok < M ? tok : 0) * (KC * 64) + kc * 64 + c16 * 8;
        const uint32_t dst = sxs + row * 128 + ((c16 ^ (row & 7)) << 4);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
    }
  } else if (wg <= NWG) {
    const int c = wg - 1;
    if (ZM == 0) {
      const int ct = tid - 128, NC = NWG * 128;
      unsigned int* cnt = reinterpret_cast<unsigned int*>(ctr);
      if (ct == 0) {
        unsigned int g0;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(g0) : "l"(cnt + 2) : "memory");
        *gslot = g0;
      }
      const unsigned G = GC;
      const size_t total4 = (size_t)M * N / 4;
      const size_t per = (total4 + G - 1) / G;
      const size_t z0 = (size_t)bid * per, z1 = z0 + per < total4 ? z0 + per : total4;
      float4* o4 = reinterpret_cast<float4*>(out);
      for (size_t i = z0 + ct; i < z1; i += NC) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      named_bar(3, NC);
      if (ct == 0) {
        __threadfence();
        if (dbg) dbg[blockIdx.x * 8 + 4] = rsw_timer();
        if (atomicAdd(cnt, 1u) == G - 1) {
          cnt[0] = 0;
          __threadfence();
          atomicAdd(cnt + 2, 1u);
        }
      }
    }
    constexpr int NACC = MT <= 32 ? 4 : (MT <= 64 ? 2 : 1);
    float acc[MT / 2];
    float acc2[NACC > 1 ? NACC - 1 : 1][MT / 2];
#pragma unroll
    for (int i = 0; i < MT / 2; ++i) {
      acc[i] = 0.f;
#pragma unroll
      for (int a = 0; a < NACC - 1; ++a) acc2[a][i] = 0.f;
    }
    int prev_s = -1;
    for (int it = KS ? c : 0; it < nk; it += KS ? NWG : 1) {
      const int s = it % STAGES;
      mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
      if (dbg && tid == 128 && it == 0) dbg[blockIdx.x * 8 + 1] = rsw_timer();
      const uint32_t sw = base + s * STAGE_BYTES;
      const uint32_t sx = sw + W_BYTES;
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t db = make_desc(sx + kk * 32);
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint64_t da = make_desc(sw + ((KS ? 0 : c) * CPSW + h) * 8192 + kk * 32);
          const int a = (kk * NH + h) % NACC;
          if (a == 0) wgmma_bf16<MT>(acc, da, db);
          else wgmma_bf16<MT>(acc2[a > 0 ? a - 1 : 0], da, db);
        }
      }
      wgmma_commit();
      if (KS) {
        wgmma_wait<0>();
        prev_s = s;
      } else {
        wgmma_wait<1>();
      }
      if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
      prev_s = s;
    }
    wgmma_wait<0>();
    fence_regs(acc);
#pragma unroll
    for (int a = 0; a < NACC - 1; ++a) {
      fence_regs(acc2[a]);
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) acc[i] += acc2[a][i];
    }
    if (dbg && tid == 128) dbg[blockIdx.x * 8 + 2] = rsw_timer();
    const int w = (tid & 127) / 32, l = tid & 31;
    named_bar(1, NWG * 128);  // every consumer warpgroup is done reading the stages
    const int rbase = KS ? 0 : c;
    bool active = true;
    if (KS && NWG > 1) {
      float* xch = reinterpret_cast<float*>(base_ptr + RED_BYTES);
      if (c > 0) {
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) xch[((c - 1) * (MT / 2) + i) * 128 + (tid & 127)] = acc[i];
      }
      named_bar(1, NWG * 128);
      if (c == 0) {
        for (int c2 = 1; c2 < NWG; ++c2)
#pragma unroll
          for (int i = 0; i < MT / 2; ++i) acc[i] += xch[((c2 - 1) * (MT / 2) + i) * 128 + (tid & 127)];
      } else {
        active = false;
      }
    }
    if (active) {
      const int r = rbase * 64 + w * 16 + l / 4;
#pragma unroll
      for (int i = 0; i < MT / 8; ++i) {
        const int tk = i * 8 + (l % 4) * 2;
        red[tk * PITCH + r] = acc[4 * i + 0];
        red[(tk + 1) * PITCH + r] = acc[4 * i + 1];
        red[tk * PITCH + r + 8] = acc[4 * i + 2];
        red[(tk + 1) * PITCH + r + 8] = acc[4 * i + 3];
      }
    }
  } else if (ZM == 5) {
    // control warp: ticket now, then wait (relaxed polls, no fence on this streaming SM) for this launch's helpers
    if ((tid & 31) == 0) {
      // tickets weigh 2^20 / GC (GC a power of two, checked at launch), so a launch adds 2^20 whatever its grid and
      // t >> 20 is this launch's index even when one counter serves several grid sizes
      const unsigned long long t = rsw_atom_add64(ctr + 2, (1ull << 20) / (unsigned long long)GC);
      const unsigned long long target = ((t >> 20) + 1) * (unsigned long long)H;
      unsigned long long h;
      do { h = rsw_ld_relaxed64(ctr + 3); } while (h < target);
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      if (dbg) dbg[blockIdx.x * 8 + 5] = rsw_timer();
    }
    __syncwarp();
  }

  const int mvalid = min(MT, M - tok0);
  __syncthreads();
  if (ZM == 0) {
    if (tid == 0) {
      const unsigned int g0 = (unsigned int)*gslot;
      unsigned int g;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(reinterpret_cast<unsigned int*>(ctr) + 2) : "memory");
      } while (g == g0);
      if (dbg) dbg[blockIdx.x * 8 + 5] = rsw_timer();
    }
    __syncthreads();
  }
  const int items = mvalid * (BN / 4);
  for (int i = tid; i < items; i += NT) {
    const int t = i / (BN / 4), r4 = (i % (BN / 4)) * 4;
    const float4 v = *reinterpret_cast<const float4*>(red + t * PITCH + r4);
    float* p = out + (size_t)(tok0 + t) * N + row0 + r4;
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
  }
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 6] = rsw_timer();
}

__global__ void rsw_stamp_k(unsigned long long* d) { if (threadIdx.x == 0) d[0] = rsw_timer(); }
void rsw_stamp(unsigned long long* d, cudaStream_t st) { rsw_stamp_k<<<1, 32, 0, st>>>(d); }

template <int MT, int NWG, bool KS, int STAGES, int ZM>
static int rsw_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H,
                        unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int RTB = KS ? 1 : NWG;
  constexpr int BN = 64 * RTB;
  constexpr int STAGE_BYTES = RTB * 2 * 8192 + MT * 128;
  constexpr int PITCH = BN + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int XCH_BYTES = KS ? (NWG - 1) * 128 * (MT / 2) * 4 : 0;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES + XCH_BYTES ? STAGES * STAGE_BYTES : RED_BYTES + XCH_BYTES;
  constexpr int NT = (NWG + 1) * 128 + (ZM == 5 ? 32 : 0);
  const int smem = 1024 + MAIN_BYTES + STAGES * 16 + 64;
  auto kern = rsw_k<MT, NWG, KS, STAGES, ZM>;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024) != cudaSuccess) return -1;
    init = true;
  }
  if (smem > 227 * 1024) return -4;
  if ((K / 64) % S != 0 && false) return -3;
  if (N % BN != 0 || K % 64 != 0) return -3;
  if (ZM != 5) H = 0;
  if (ZM == 5 && H < 1) return -5;
  if (ZM == 5 && ((N / BN) * ((M + MT - 1) / MT) * S & ((N / BN) * ((M + MT - 1) / MT) * S - 1)) != 0) return -6;
  const int GX = N / BN, GY = (M + MT - 1) / MT;
  const long long GC = (long long)GX * GY * S;
  int per_sm = 0, dev = 0, nsm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NT, smem);
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  // ZM 0: every CTA waits for every other (all resident); ZM 5: compute CTAs wait only for the helpers, dispatched
  // first, so residency only decides speed
  if (ZM != 5 && GC > (long long)per_sm * nsm) return query ? 0 : -8;
  if (ZM == 5 && GC + H > (long long)per_sm * nsm) return query ? 0 : -9;
  if (!query && ctr == nullptr) return -7;
  if (query) return 1;
  kern<<<(unsigned)(GC + H), NT, smem, st>>>((const uint8_t*)wsw, (const __nv_bfloat16*)x, (float*)out, M, N, K / 64, S,
                                             GX, GY, H, ctr, dbg);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int rsw_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H,
            unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return rsw_launch_t<64, 2, true, 6, 5>(wsw, x, out, M, N, K, S, H, ctr, dbg, query, st);
    case 1: return rsw_launch_t<128, 2, true, 6, 5>(wsw, x, out, M, N, K, S, H, ctr, dbg, query, st);
    default: return -100;
  }
}

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>


DEVI void r2_mma(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
DEVI uint4 r2_ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint4 r2_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint64_t r2_timer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI unsigned long long r2_ld_relaxed64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEVI unsigned long long r2_atom_add64(unsigned long long* p, unsigned long long v) {
  unsigned long long o;
  asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory");
  return o;
}

// wf: [16 tiles][512 steps][2 (hi, lo)][32 lanes] uint4. 1D grid: GC = (16 / RT) * S compute CTAs, then (ZM 5) H
// helpers. block (RT * WPT + 1) * 32: warps 0..NW-1 compute, warp NW controls.
// ctr (uint64): [0] count, [1] generation (ZM 0); [2] tickets, [3] helper arrivals (ZM 5); [4] tickets (ZM 6).
template <int MTOK, int RT, int WPT, int S, int ZM>
__global__ void __launch_bounds__((RT * WPT + 1) * 32, 1)
rdl2_k(const uint4* __restrict__ wf, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int M,
       unsigned long long* __restrict__ ctr, unsigned long long* __restrict__ dbg, int H) {
  dbg = nullptr;  // timestamps compiled out (their branches cost 2-4 % on H200 even when null)
  constexpr int NT = MTOK / 8;
  constexpr int NW = RT * WPT;
  constexpr int STEPS = 512;
  constexpr int SPS = STEPS / S;
  constexpr int SPW = SPS / WPT;
  static_assert(SPW * WPT * S == STEPS && SPW % 2 == 0, "steps must split evenly into pairs");
  constexpr int KT = 8192, N = 256, TILES = 16 / RT, GC = TILES * S;
  static_assert((GC & (GC - 1)) == 0, "ticket weights need a power-of-two grid");
  const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31;
  const int bid = (ZM == 5) ? (int)blockIdx.x - H : (int)blockIdx.x;  // ZM 5: the H helpers come first
  __shared__ float red[NW][16][MTOK + 1];
  __shared__ volatile int ready_s;
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 0] = r2_timer();
  if (ZM == 5 && bid < 0) {
    // helper: zero a share of the output, publish
    const int hb = blockIdx.x;
    const int total4 = M * (N / 4);
    float4* o4 = reinterpret_cast<float4*>(out);
    for (int i = hb * blockDim.x + tid; i < total4; i += H * blockDim.x) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      if (dbg) dbg[blockIdx.x * 8 + 4] = r2_timer();
      asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 3) : "memory");
    }
    return;
  }
  const int tile_blk = bid % TILES, kz = bid / TILES;
  if (warp < NW) {
    const int rt = warp / WPT, wk = warp % WPT;
    const int tile = tile_blk * RT + rt;
    const int s0 = kz * SPS + wk * SPW;
    uint4 a[SPW][2];
    uint4 b[SPW / 2][NT];
    const uint4* wp = wf + ((size_t)tile * STEPS + s0) * 64 + l;
#pragma unroll
    for (int i = 0; i < SPW; ++i) {
      a[i][0] = r2_ldw(wp + i * 64);
      a[i][1] = r2_ldw(wp + i * 64 + 32);
    }
    const int q = l & 3, tr = l >> 2;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = t * 8 + tr;
#pragma unroll
      for (int p = 0; p < SPW / 2; ++p)
        b[p][t] = tok < M ? r2_ldx(x + (size_t)tok * KT + (s0 + 2 * p) * 16 + q * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    float acc[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
#pragma unroll
    for (int i = 0; i < SPW; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          const uint4& bv = b[i / 2][t];
          r2_mma(acc[t], a[i][h], (i & 1) ? bv.z : bv.x, (i & 1) ? bv.w : bv.y);
        }
    if (dbg && l == 0 && warp == 0) dbg[blockIdx.x * 8 + 1] = r2_timer();
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int row = l >> 2, tok = t * 8 + (l & 3) * 2;
      red[warp][row][tok] = acc[t][0];
      red[warp][row][tok + 1] = acc[t][1];
      red[warp][row + 8][tok] = acc[t][2];
      red[warp][row + 8][tok + 1] = acc[t][3];
    }
  } else if (S > 1 && ZM != 7) {
    // control warp
    if (ZM == 0 || ZM == 6) {
      unsigned long long g0 = 0;
      if (ZM == 0 && l == 0) g0 = r2_ld_relaxed64(ctr + 1);
      const int total4 = M * (N / 4);
      const int per = (total4 + GC - 1) / GC;
      const int z0 = bid * per, z1 = min(z0 + per, total4);
      float4* o4 = reinterpret_cast<float4*>(out);
      for (int i = z0 + l; i < z1; i += 32) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      __syncwarp();
      if (l == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        if (dbg) dbg[blockIdx.x * 8 + 4] = r2_timer();
        if (ZM == 0) {
          const unsigned long long old = r2_atom_add64(ctr, 1ull);
          if (old == GC - 1) {
            ctr[0] = 0;
            asm volatile("red.release.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 1) : "memory");
          }
          if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
          unsigned long long g;
          do { g = r2_ld_relaxed64(ctr + 1); } while (g == g0);
        } else {
          const unsigned long long t = r2_atom_add64(ctr + 4, 1ull);
          if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
          const unsigned long long target = (t / GC + 1) * GC;
          unsigned long long c;
          do { c = r2_ld_relaxed64(ctr + 4); } while (c < target);
        }
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        if (dbg) dbg[blockIdx.x * 8 + 6] = r2_timer();
      }
    } else if (ZM == 5) {
      if (l == 0) {
        // tickets weigh 2^20 / GC: a launch adds 2^20 whatever its grid, t >> 20 is its index
        const unsigned long long t = r2_atom_add64(ctr + 2, (1ull << 20) / GC);
        if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
        const unsigned long long target = ((t >> 20) + 1) * (unsigned long long)H;
        unsigned long long c;
        do { c = r2_ld_relaxed64(ctr + 3); } while (c < target);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        if (dbg) dbg[blockIdx.x * 8 + 6] = r2_timer();
      }
    }
    __syncwarp();
  }
  __syncthreads();
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 2] = r2_timer();
  const int row0 = tile_blk * RT * 16;
  for (int i = tid; i < RT * 16 * MTOK; i += (NW + 1) * 32) {
    const int row = i % (RT * 16), tok = i / (RT * 16);
    if (tok >= M) continue;
    const int rt = row / 16, r = row % 16;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WPT; ++w) v += red[rt * WPT + w][r][tok];
    float* p = out + (size_t)tok * N + row0 + row;
    if (S > 1) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
    else *p = v;
  }
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 3] = r2_timer();
}

__global__ void rdl2_stamp_k(unsigned long long* d) { if (threadIdx.x == 0) d[0] = r2_timer(); }
void rdl2_stamp(unsigned long long* d, cudaStream_t st) { rdl2_stamp_k<<<1, 32, 0, st>>>(d); }

template <int MTOK, int RT, int WPT, int S, int ZM>
static int rdl2_launch_t(const void* wf, const void* x, void* out, int M, int N, int K, unsigned long long* ctr,
                         unsigned long long* dbg, int H, int query, cudaStream_t st) {
  auto kern = rdl2_k<MTOK, RT, WPT, S, ZM>;
  constexpr int NTH = (RT * WPT + 1) * 32;
  constexpr int GC = (16 / RT) * S;
  if (M > MTOK || M < 1 || K != 8192 || N != 256) return -3;
  if (ZM != 5) H = 0;
  if (ZM == 5 && H < 1) return -4;
  // one CTA per SM (helpers must land on SMs without a compute CTA): pad with dynamic smem
  const int smem = ZM == 5 ? 120 * 1024 : 0;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -1;
    init = true;
  }
  if (S > 1 && ZM != 7) {
    int per_sm = 0, dev = 0, nsm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NTH, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    // ZM 0 / 6: every CTA waits for every other (all resident); ZM 5: compute CTAs wait only for the helpers, which
    // are dispatched first, so residency is a speed matter (helpers on SMs of their own), not a correctness one
    if (ZM != 5 && (long long)GC > (long long)per_sm * nsm) return query ? 0 : -8;
    if (ZM == 5 && (long long)GC + H > (long long)per_sm * nsm) return query ? 0 : -9;
    if (!query && ctr == nullptr) return -7;
  }
  if (query) return 1;
  kern<<<GC + H, NTH, smem, st>>>((const uint4*)wf, (const __nv_bfloat16*)x, (float*)out, M, ctr, dbg, H);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int rdl2_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, unsigned long long* ctr,
             unsigned long long* dbg, int H, int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return rdl2_launch_t<8, 1, 16, 8, 5>(wf, x, out, M, N, K, ctr, dbg, H, query, st);
    case 1: return rdl2_launch_t<16, 1, 8, 8, 5>(wf, x, out, M, N, K, ctr, dbg, H, query, st);
    case 2: return rdl2_launch_t<32, 2, 4, 16, 5>(wf, x, out, M, N, K, ctr, dbg, H, query, st);
    default: return -100;
  }
}
"""

ROUTER_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int rdl2_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, unsigned long long* ctr,
             unsigned long long* dbg, int H, int query, cudaStream_t st);
void rdl2_stamp(unsigned long long* d, cudaStream_t st);
void r2stamp(torch::Tensor d) { rdl2_stamp((unsigned long long*)d.data_ptr(), at::cuda::getCurrentCUDAStream()); }
int64_t r2run(int64_t cfg_id, torch::Tensor wf, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
              std::optional<torch::Tensor> ctr, std::optional<torch::Tensor> dbg, int64_t H, int64_t query) {
  int r = rdl2_run((int)cfg_id, wf.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K,
                   ctr.has_value() ? (unsigned long long*)ctr->data_ptr() : nullptr,
                   dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)H, (int)query,
                   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "rdl2 launch failed: ", r);
  return r;
}

int rsw_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H,
            unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st);
void rsw_stamp(unsigned long long* d, cudaStream_t st);
void rsstamp(torch::Tensor d) { rsw_stamp((unsigned long long*)d.data_ptr(), at::cuda::getCurrentCUDAStream()); }
int64_t rsrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
              int64_t S, int64_t H, std::optional<torch::Tensor> ctr, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = rsw_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)H,
                  ctr.has_value() ? (unsigned long long*)ctr->data_ptr() : nullptr,
                  dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
                  at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "rsw launch failed: ", r);
  return r;
}
"""

ROUTER_RDL = {8: (8, 1, 16, 8, 5), 16: (16, 1, 8, 8, 5), 32: (32, 2, 4, 16, 5)}
ROUTER_RSW = {64: ((64, 2, True, 6, 5), 16), 128: ((64, 2, True, 6, 5), 16), 256: ((128, 2, True, 6, 5), 16)}
ROUTER_RIDS = {(8, 1, 16, 8, 5): 0, (16, 1, 8, 8, 5): 1, (32, 2, 4, 16, 5): 2}
ROUTER_SIDS = {(64, 2, True, 6, 5): 0, (128, 2, True, 6, 5): 1}
ROUTER_H = 4
_rmod = None


def _build_router():
    global _rmod
    if _rmod is None:
        _rmod = load_inline(name="muse_router_552b6a8fd9", cpp_sources=ROUTER_CPP, cuda_sources=ROUTER_CU,
                            functions=["r2run", "rsrun"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                               "--expt-relaxed-constexpr"])
    return _rmod


def _router_pack_rdl(w):
    """FP32 W [256, 8192] -> bf16 hi + lo in A-fragment order [N/16][K/16][2][32 lanes][8], k permuted inside each
    32-wide block: for step parity p, logical k j (q = (j % 8) // 2, e = j % 2, h = j // 8) is physical 8 q + 4 p + 2 h + e."""
    n, k = w.shape
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    j = torch.arange(16)
    phys = torch.stack([8 * ((j % 8) // 2) + 4 * p + 2 * (j // 8) + j % 2 for p in (0, 1)])
    perm = torch.cat([phys[0], phys[1]])
    idx = (torch.arange(k // 32).view(-1, 1) * 32 + perm.view(1, 32)).reshape(-1).to(w.device)
    l = torch.arange(32, device=w.device)
    r0, kp = l // 4, (l % 4) * 2
    ri = torch.stack([r0, r0, r0 + 8, r0 + 8, r0, r0, r0 + 8, r0 + 8], 1)
    ki = torch.stack([kp, kp + 1, kp, kp + 1, kp + 8, kp + 9, kp + 8, kp + 9], 1)

    def frag(t):
        t = t[:, idx]
        return t.view(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3)[:, :, ri, ki].contiguous()
    return torch.stack([frag(hi), frag(lo)], 2).contiguous()


_prepare_base = prepare
_kernel_fn_base = kernel_fn


def prepare(weights):
    state = _prepare_base(weights)
    state["rc"] = None
    try:
        mod = _build_router()
    except Exception as e:  # no second module: the router keeps the paths above
        print("router module unavailable:", repr(e)[:300])
        return state
    w = weights["router"].contiguous()
    rc = {"wf": _router_pack_rdl(w), "wsw": state["packed"]["router"], "plan": {}}
    for b, c in ROUTER_RDL.items():
        x = torch.zeros((b, 8192), dtype=torch.bfloat16, device="cuda")
        o = torch.zeros((b, 256), dtype=torch.float32, device="cuda")
        if mod.r2run(ROUTER_RIDS[c], rc["wf"], x, o, b, 256, 8192, None, None, ROUTER_H, 1) == 1:
            rc["plan"][b] = ("r", ROUTER_RIDS[c], 0, torch.zeros(8, dtype=torch.int64, device="cuda"))
    for b, (c, s) in ROUTER_RSW.items():
        x = torch.zeros((b, 8192), dtype=torch.bfloat16, device="cuda")
        o = torch.zeros((b, 256), dtype=torch.float32, device="cuda")
        if mod.rsrun(ROUTER_SIDS[c], rc["wsw"], x, o, b, 256, 8192, s, ROUTER_H, None, None, 1) == 1:
            rc["plan"][b] = ("s", ROUTER_SIDS[c], s, torch.zeros(8, dtype=torch.int64, device="cuda"))
    state["rc"] = rc
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    rc = state.get("rc")
    x = data["x"]
    m = x.shape[0]
    if rc is not None and data["config"]["layer"] == "router" and 2 <= m <= 256:
        b = next(b for b in (8, 16, 32, 64, 128, 256) if m <= b)
        p = rc["plan"].get(b)
        if p is not None:
            out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
            if p[0] == "r":
                _rmod.r2run(p[1], rc["wf"], x, out, m, 256, 8192, p[3], None, ROUTER_H, 0)
            else:
                _rmod.rsrun(p[1], rc["wsw"], x, out, m, 256, 8192, p[2], ROUTER_H, p[3], None, 0)
            return out
    return _kernel_fn_base(data, state)



# ---------------------------------------------------------------------------------------------------------------------
# C12b: the BF16 layers' weights stored losslessly in 12 bits per weight, for the skinny shapes, which stream them.
# Row n gets a base exponent B_n = max(17, max_k e(W[n, k])); a weight with exponent e >= B_n - 15 is kept as its
# sign + 7-bit mantissa + e' = e - B_n + 15 (a byte plane: e' & 1 | mantissa; a 4-bit plane: sign, e' >> 1), which
# decodes in registers (PRMT + shift + LOP3 per bf16x2) to the BF16 value w' = w * 2^(143 - B_n): the same products,
# scaled by an exact power of two, which the epilogue undoes on the FP32 sums (x 2^(B_n - 143)). Weights below the 16
# binades (zeros, tiny values: ~1e-4 of them) are listed in their 16-row x 64-k block's trailer with w' (still an exact
# BF16 number), which the thread holding them writes into its decoded fragment (cmms: adds as two extra mmas, x * (-2)
# for the placeholder 2.0 and x * w'). The trailer holds 3 escapes (16 bytes, the fast build); a layer with a fuller
# block is packed with 7-entry (32-byte) trailers and served by a second build of the same kernels (C12_TRE 7),
# compiled only then. prepare() decodes every packed layer back to BF16 with the kernels' own decode and compares it
# bit for bit with the given weights; a layer whose round trip differs, or that the format cannot hold (|w| >= 2^16,
# inf / nan, more than 7 escapes in a block), keeps its BF16 path. Kernels (dev/c12b_src.py):
#   - cflat: wf_smallm's flat kernel (64-row tiles, split K with the sentinel L2 reduction) with the wgmma A operand
#     decoded from the packed stage into registers (RS), one or two consumer warpgroups (taking turns);
#   - cmms: no split K, a CTA streams RB rows over all of K (mma.sync, 8-16 consumer warps).
#   x comes by cp.async (128 producer threads, rows past M zero-filled) or, where that measured faster (XT), by TMA:
#   a per-call tensor map over x, one copy per 64-k chunk of the M real rows (the rows past M zeroed once).
C12_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
                      uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

// K-major operand, 128B swizzle, 8-row atoms of 1024 B.
DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
// after fence.mbarrier_init the barrier itself needs no release (CUTLASS: cluster_arrive_relaxed)
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

#include <cudaTypedefs.h>
// trailer capacity: 3 escapes per block (16-byte trailer, the fast path) or 7 (32-byte trailer, for layers whose blocks
// overflow 3; a separate build of the same kernels)
#ifndef C12_TRE
#define C12_TRE 3
#endif
#define C12_BLK (1536 + (C12_TRE > 3 ? 32 : 16))
#ifndef C12_DBG
#define C12_DBG 0  // 1: keep the globaltimer stamps (dev timelines)
#endif
static PFN_cuTensorMapEncodeTiled_v12000 cf_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
// x [M][K] as [K / 64][M][64] BF16, 128B swizzle, box {64, M, 1}: one copy puts a 64-k chunk of the M real rows at
// rows 0..M-1 of a slot's [MT][64] x tile (the rows past M stay zero)
static int cf_xmap(CUtensorMap* tm, const void* x, int M, int K) {
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)}, gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)M, 1}, es[3] = {1, 1, 1};
  return (int)cf_get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t db);

template <> __device__ __forceinline__ void wgmma_rs<8>(float (&d)[4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

DEVI uint64_t cf_gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI float4 cf_ld_relaxed_v4(const float* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI void cf_st_relaxed_v4(float* p, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI bool cf_pending(const float4& v) {
  return (__float_as_uint(v.x) == 0xFFFFFFFFu) | (__float_as_uint(v.y) == 0xFFFFFFFFu) |
         (__float_as_uint(v.z) == 0xFFFFFFFFu) | (__float_as_uint(v.w) == 0xFFFFFFFFu);
}
DEVI uint4 cf_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

// C12b decode of one k16 step of a lane's A fragment (8 weights): m0, m1 = its byte-plane words, e = its exponent word
DEVI uint32_t c12_pair(uint32_t m, uint32_t sel, uint32_t er) { return __byte_perm(m, 0x40404040u, sel) | (er & 0x87008700u); }
DEVI void c12_step(uint32_t (&a)[4], uint32_t m0, uint32_t m1, uint32_t e) {
  a[0] = c12_pair(m0, 0x4140, e);
  a[1] = c12_pair(m0, 0x4342, e << 4);
  a[2] = c12_pair(m1, 0x4140, e << 8);
  a[3] = c12_pair(m1, 0x4342, __funnelshift_l(e, e, 12));
}
// escape entry v = w' bits << 16 | lane << 5 | k16 step << 3 | pair << 1 | half: the lane holding it overwrites the half
DEVI void c12_patch(uint32_t (&a)[4][4], uint32_t v, int l) {
  // branch-free (predicated selects): the lane test would otherwise be a divergent branch
  const uint32_t idx = (((v >> 5) & 31u) == (uint32_t)l) ? ((v >> 1) & 15u) : 16u, sh = (v & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), val = (v >> 16) << sh;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      a[kk][j] = idx == (uint32_t)(kk * 4 + j) ? (a[kk][j] & keep) | val : a[kk][j];
}
// a lane's 4 k16 steps of one 16-row block at shared address blk, without the escapes (the trailer is returned)
DEVI uint4 c12_block_raw(uint32_t (&a)[4][4], uint32_t blk, int l) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
  const uint4 tr = cf_lds128(blk + 1536);
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  return tr;
}
// a lane's 4 k16 steps of one 16-row block at shared address blk; valid: the block holds packed data (a short stage's
// unused slots decode to finite values from any bytes, but their trailers must not be applied: garbage could be a NaN)
DEVI void c12_block(uint32_t (&a)[4][4], uint32_t blk, int l, bool valid = true) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
#ifdef CF_NOPATCH
  const uint4 tr = make_uint4(0u, 0u, 0u, 0u);
#else
  const uint4 tr = cf_lds128(blk + 1536);
#endif
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  if (__any_sync(0xFFFFFFFFu, valid && tr.x != 0u)) {  // warp-uniform (all lanes read the same trailer), rare
    c12_patch(a, tr.y, l);
    if (tr.x > 1) c12_patch(a, tr.z, l);
    if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
    if (tr.x > 3) {
      const uint4 t2 = cf_lds128(blk + 1552);
      c12_patch(a, t2.x, l);
      if (tr.x > 4) c12_patch(a, t2.y, l);
      if (tr.x > 5) c12_patch(a, t2.z, l);
      if (tr.x > 6) c12_patch(a, t2.w, l);
    }
#endif
  }
}

// prepare-time check: decode a packed layer back to BF16 [N][K] with the kernels' own decode
__global__ void c12_decode_k(const uint8_t* __restrict__ cw, const float* __restrict__ scl, __nv_bfloat16* __restrict__ out,
                             int KC, int RB) {
  const int u = blockIdx.x, t = u / KC, kc = u % KC;  // u: (row block, chunk)
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const uint8_t* blk = cw + ((size_t)u * (RB / 16) + w) * C12_BLK;
  uint32_t a[4][4];
  {
    const uint4 ml = *reinterpret_cast<const uint4*>(blk + l * 16), mh = *reinterpret_cast<const uint4*>(blk + 512 + l * 16),
                ev = *reinterpret_cast<const uint4*>(blk + 1024 + l * 16), tr = *reinterpret_cast<const uint4*>(blk + 1536);
    c12_step(a[0], ml.x, ml.y, ev.x);
    c12_step(a[1], ml.z, ml.w, ev.y);
    c12_step(a[2], mh.x, mh.y, ev.z);
    c12_step(a[3], mh.z, mh.w, ev.w);
    if (tr.x) {
      c12_patch(a, tr.y, l);
      if (tr.x > 1) c12_patch(a, tr.z, l);
      if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
      const uint4 t2 = *reinterpret_cast<const uint4*>(blk + 1552);
      if (tr.x > 3) c12_patch(a, t2.x, l);
      if (tr.x > 4) c12_patch(a, t2.y, l);
      if (tr.x > 5) c12_patch(a, t2.z, l);
      if (tr.x > 6) c12_patch(a, t2.w, l);
#endif
    }
  }
  const int K = KC * 64;
  const int r0 = t * RB + w * 16 + l / 4;
  const float s0 = scl[r0], s1 = scl[r0 + 8];
  for (int kk = 0; kk < 4; ++kk) {
    const int k0 = kc * 64 + kk * 16 + (l % 4) * 2;
    for (int j = 0; j < 4; ++j) {
      const int r = r0 + (j & 1) * 8, k = k0 + (j >> 1) * 8;
      const float sc = (j & 1) ? s1 : s0;
      __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&a[kk][j]);
      out[(size_t)r * K + k] = __float2bfloat16_rn(__bfloat162float(v.x) * sc);
      out[(size_t)r * K + k + 1] = __float2bfloat16_rn(__bfloat162float(v.y) * sc);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// cflat: wf_smallm's flat kernel (64-row tiles, REG split K: grid (N / 64, S), the owner kz = 0 takes units
// [0, KC - (S - 1) H) of tile t, helper kz takes [KC - (S - kz) H, KC - (S - kz - 1) H) and leaves its FP32 partial in
// a sentinel-armed L2 slot that the owner's producer polls) with the wgmma A operand decoded from the packed stage into
// registers (RS). NCW consumer warpgroups take the stages in turn (slot s belongs to consumer s % NCW, so no consumer
// can wait two phases ahead on a slot). Stage = [x: CPS x [MT][64] BF16, 128B-swizzled][W: CPS units x 4 blocks].
// XT: x by TMA (one copy per 64-k chunk of the M real rows; the consumers zero the rows past M once) instead of cp.async
// by the 128 producer threads (rows past M zero-filled).
template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
__global__ void __launch_bounds__(128 * (1 + NCW), 1)
cflat_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
           float* __restrict__ ws, const float* __restrict__ scl, int M, int N, int LKC, int S, int H,
           unsigned long long* dbg, const __grid_constant__ CUtensorMap tmx) {
#if !C12_DBG
  dbg = nullptr;  // timestamps compiled out: their branches cost 2-4 % on H200 even with a null pointer
#endif
  static_assert(STAGES % NCW == 0, "STAGES must be a multiple of NCW");
  constexpr int UB = 4 * C12_BLK;  // packed bytes per unit (64 rows x 64 k)
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;  // x tiles first: 1024-aligned
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;  // float4 fragment groups per thread
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int CMB_OFF = STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES;  // second consumer's accumulators
  constexpr int ZB_OFF = ((CMB_OFF + (NCW > 1 ? PSUM_BYTES : 0) + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;  // MT x 64 zero bf16 (x tile of the unused chunk slots)
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  const int t = blockIdx.x, kz = blockIdx.y;
  const int c = t * S + kz;
  const int u0 = (t << LKC) + (kz == 0 ? 0 : KC - (S - kz) * H);
  const int u1 = (t << LKC) + KC - (S - 1 - kz) * H;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      // XT: the expect_tx arrival only; else also the 128 x-loading threads (cp.async noinc)
      mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
      mbar_init(bar_empty + 8 * s, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#ifdef CF_EARLY
    // the first stages' copies before the CTA-wide sync (the other threads' prologue overlaps their latency)
    {
      int u = u0, kc = u0 & (KC - 1);
      for (int it = 0; it < STAGES && u < u1; ++it) {
        const int n = min(min(CPS, KC - kc), u1 - u);
        const uint32_t fb = bar_full + 8 * it, sx = base + it * STAGE_BYTES;
        if constexpr (XT) {
          mbar_expect_tx(fb, n * (UB + M * 128));
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
          for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, n * UB);
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
        }
        u += n;
        kc += n;
        if (kc == KC) kc = 0;
      }
    }
#endif
  }
  __syncthreads();

  if (wg == 0) {
    const uint64_t pw = 0x12F0000000000000ull;  // L2 evict-first (cute TMA::CacheHintSm90)
    int u = u0, kc = u0 & (KC - 1);
    int s = 0, ph = 0, it = 0;
    while (u < u1) {
      const int n = min(min(CPS, KC - kc), u1 - u);
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sx = base + s * STAGE_BYTES;
#ifdef CF_EARLY
      if (tid == 0 && it >= STAGES) {
#else
      if (tid == 0) {
#endif
        if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
        if constexpr (XT) {
          // x: one TMA copy per 64-k chunk of the M real rows (L2 evict-last: every tile reads it)
          mbar_expect_tx(fb, n * (UB + M * 128));
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
          for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, n * UB);
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
        }
      }
      if constexpr (!XT) {
        for (int e = tid; e < n * MT * 8; e += 128) {
          const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
          const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
          const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      }
      u += n;
      kc += n;
      if (kc == KC) kc = 0;
      ++it;
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
    if (kz == 0 && S > 1) {
      // owner: the helper partials (poll, sum, re-arm) into psum
      const int nh = S - 1;
      float4 sum[F4];
#pragma unroll
      for (int i = 0; i < F4; ++i) sum[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
                                      __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
      for (int h0 = 1; h0 <= nh; h0 += HB) {
        float4 v[HB][F4];
        uint32_t need = 0;
#pragma unroll
        for (int hb = 0; hb < HB; ++hb)
          if (h0 + hb <= nh) need |= ((1u << F4) - 1u) << (hb * F4);
        while (need) {
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i)
              if (need & (1u << (hb * F4 + i)))
                v[hb][i] = cf_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4);
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i) {
              const uint32_t bit = 1u << (hb * F4 + i);
              if ((need & bit) && !cf_pending(v[hb][i])) {
                need &= ~bit;
                sum[i].x += v[hb][i].x; sum[i].y += v[hb][i].y; sum[i].z += v[hb][i].z; sum[i].w += v[hb][i].w;
                cf_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4, sent);
              }
            }
        }
      }
#pragma unroll
      for (int i = 0; i < F4; ++i) psum[i * 128 + tid] = sum[i];
      if (dbg && tid == 0) dbg[c * 8 + 4] = cf_gtimer();
      named_bar(2, 256);
    }
  } else {
    const int cw_id = wg - 1;
    const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
    const int r = w * 16 + l / 4;
    float s0 = 0.f, s1 = 0.f;
    if (cw_id == 0 && kz == 0) { s0 = scl[t * 64 + r]; s1 = scl[t * 64 + r + 8]; }  // row scales, early
    for (int i = tid - 128; i < MT * 8; i += 128 * NCW) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (XT) {
      // the x rows past M of every slot: zero once (the producer's copies hold only the M real rows)
      for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 128 * NCW) {
        const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
        const int ss = sj / CPS, j = sj - ss * CPS;
        *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 128 * NCW);
    float acc[NACC][MT / 2];
#pragma unroll
    for (int a = 0; a < NACC; ++a)
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
    const int nit = (u1 - u0 + CPS - 1) / CPS;
    for (int it = cw_id; it < nit; it += NCW) {
      const int s = it % STAGES, ph = (it / STAGES) & 1;
      const int n = min(CPS, u1 - u0 - it * CPS);
      mbar_wait(bar_full + 8 * s, ph);
      if (dbg && tid == 128 && it == 0) dbg[c * 8 + 1] = cf_gtimer();
      const uint32_t sx = base + s * STAGE_BYTES;
      const uint32_t sw = sx + X_BYTES;
      // a short stage (n < CPS units) decodes whatever the unused slots hold (any bytes decode to finite values) and
      // multiplies it by the zero x tile: no divergent path around the wgmmas
#pragma unroll
      for (int j = 0; j < CPS; ++j) {
        uint32_t a[4][4];
        c12_block(a, sw + j * UB + w * C12_BLK, l, j < n);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
          wgmma_rs<MT>(acc[(j * 4 + kk) % NACC], a[kk], db);
        }
      }
      wgmma_commit();
      wgmma_wait<0>();
      if (ct == 0) mbar_arrive(bar_empty + 8 * s);
    }
#pragma unroll
    for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
    for (int a = 1; a < NACC; ++a)
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
    if (NCW > 1) {
      float4* cmb = reinterpret_cast<float4*>(base_ptr + CMB_OFF);
      if (cw_id == 1) {
#pragma unroll
        for (int i = 0; i < F4; ++i) cmb[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
      }
      named_bar(4, 256);
      if (cw_id == 0) {
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          const float4 p = cmb[i * 128 + ct];
          acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
        }
      }
    }
    if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
    if (cw_id != 0) {
    } else if (kz != 0) {
      // helper partial -> slot c (fragment order, 16-byte stores)
      float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
      for (int i = 0; i < F4; ++i)
        cf_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
    } else {
      if (S > 1) {
        named_bar(2, 256);  // psum: the helper partials
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          const float4 p = psum[i * 128 + ct];
          acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
        }
      }
      // row scales, transpose through smem, coalesced BF16 stores
#pragma unroll
      for (int i = 0; i < MT / 8; ++i) {
        const int tk = i * 8 + (l % 4) * 2;
        red[tk * PITCH + r] = acc[0][4 * i + 0] * s0;
        red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1] * s0;
        red[tk * PITCH + r + 8] = acc[0][4 * i + 2] * s1;
        red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3] * s1;
      }
      named_bar(5, 128);
      const int mvalid = M < MT ? M : MT;
      for (int i = ct; i < mvalid * 16; i += 128) {
        const int tt = i >> 4, r4 = (i & 15) * 4;
        const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
        __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
        uint2 pk;
        pk.x = *reinterpret_cast<uint32_t*>(&lo);
        pk.y = *reinterpret_cast<uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(out + (size_t)tt * N + t * 64 + r4) = pk;
      }
    }
    if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
  }
}

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
static int cflat_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
                          int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 * (NCW > 1 ? 2 : 1) + 1023) / 1024) * 1024 +
                       MT * 128 + STAGES * 16;
  auto kern = cflat_gemm<MT, CPS, STAGES, NACC, HB, NCW, XT>;
  static int per_sm = -1;
  if (per_sm < 0) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    int dev = 0, nsm = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 128 * (1 + NCW), SMEM);
    per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;
  if (S < 1 || (S - 1) * H >= KC || (S > 1 && H < 1)) return -4;
  const int G = (N / 64) * S;
  if (G > per_sm) return query ? 0 : -8;  // owners spin on helpers: the whole grid must be resident
  if (query) return G;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<dim3(N / 64, S), 128 * (1 + NCW), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out,
                                                       ws, scl, M, N, LKC, S, H, dbg, tmx);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

// ---------------------------------------------------------------------------------------------------------------------
// cmms: no split K. CTA = RB rows over all of K (grid N / RB); the producer warpgroup bulk-copies the packed stage
// (CPS chunks of RB / 16 blocks) and the x tiles (cp.async by 128 threads, or TMA: XT); NW consumer warps each take BPW
// (chunk, 16-row block) pairs of every stage, always the same 16-row block (warp % RT): decode, ldmatrix B per k16
// step, mma.sync m16n8k16 per token tile. Warp partials meet in smem at the end, where the row scales are applied.
DEVI void cm_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DEVI void cm_mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int MT, int RB, int CPS, int STAGES, int NW, bool XT>
__global__ void __launch_bounds__(32 * (NW + 4), 1)
cmms_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
          const float* __restrict__ scl, int M, int N, int KC, unsigned long long* dbg,
          const __grid_constant__ CUtensorMap tmx) {
#if !C12_DBG
  dbg = nullptr;  // timestamps compiled out: their branches cost 2-4 % on H200 even with a null pointer
#endif
  constexpr int RT = RB / 16;
  constexpr int NTT = MT / 8;
  constexpr int X_BYTES = CPS * MT * 128;  // [chunk][token][64 k], 16-byte chunks XOR-swizzled by token & 7
  constexpr int W_BYTES = CPS * RT * C12_BLK;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int NB = CPS * RT;
  constexpr int NT = 32 * (NW + 4);
  static_assert(NW % RT == 0 && NB % NW == 0, "warps must split the stage's blocks evenly, one row block each");
  constexpr int BPW = NB / NW;
  constexpr int JS = NW / RT;  // chunk stride between a warp's blocks
  constexpr int RP = MT + 1;
  constexpr int RED_BYTES = NW * 16 * RP * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SCS_OFF = (MAIN_BYTES + 15) / 16 * 16;  // row scales (RB)
  constexpr int BAR_OFF = (SCS_OFF + RB * 4 + 15) / 16 * 16;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  float* scs = reinterpret_cast<float*>(base_ptr + SCS_OFF);
  const int tid = threadIdx.x, warp = tid / 32, l = tid & 31;
  const int rb = blockIdx.x, row0 = rb * RB;
  const int nk = KC / CPS;
  const int K = KC * 64;

  if (dbg && tid == 0) dbg[rb * 8] = cf_gtimer();
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
      mbar_init(bar_empty + 8 * s, NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp >= NW) {
    // producer warpgroup: thread 0 bulk-copies the weight stage (and x, XT); else all 128 threads cp.async x
    const int pt = tid - 32 * NW;
    const uint64_t pw = 0x12F0000000000000ull;
    const uint8_t* wbase = cw + (size_t)rb * KC * RT * C12_BLK;
    const float sc = (pt < RB) ? scl[row0 + pt] : 0.f;  // stored after the loop: its latency hides behind the stream
    for (int it = 0; it < nk; ++it) {
      const int s = it % STAGES;
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sx = base + s * STAGE_BYTES;
      const int kc = it * CPS;
      if (pt == 0) {
        if (dbg && it == 0) dbg[rb * 8 + 3] = cf_gtimer();
        if constexpr (XT) {
          mbar_expect_tx(fb, W_BYTES + CPS * M * 128);
          bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
          for (int j = 0; j < CPS; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, W_BYTES);
          bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
        }
      }
      if constexpr (!XT) {
        for (int e = pt; e < CPS * MT * 8; e += 128) {
          const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
          const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
          const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      }
    }
    if (pt < RB) scs[pt] = sc;
    named_bar(1, NT);  // consumers: stages done
    named_bar(2, NT);  // consumers: partials in smem; producer: row scales in smem
  } else {
    float acc[NTT][4];
#pragma unroll
    for (int t = 0; t < NTT; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
    const int rt = warp % RT, jw = warp / RT;
    const int btok = l & 7, bhalf = (l >> 3) & 1;
    if constexpr (XT) {
      for (int i = tid; i < STAGES * CPS * (MT - M) * 8; i += 32 * NW) {
        const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
        const int ss = sj / CPS, j = sj - ss * CPS;
        *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
      named_bar(3, 32 * NW);
    }
    for (int it = 0; it < nk; ++it) {
      const int s = it % STAGES;
      mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
      if (dbg && it == 0 && tid == 0) dbg[rb * 8 + 1] = cf_gtimer();
      const uint32_t sx = base + s * STAGE_BYTES;
      const uint32_t sw = sx + X_BYTES;
#pragma unroll
      for (int i = 0; i < BPW; ++i) {
        const int j = jw + i * JS;
        // B fragments first: the (rarely taken) escape patch below is a scheduling barrier
        uint32_t b[4][NTT][2];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int t = 0; t < NTT; ++t)
            cm_ldsm_x2(b[kk][t], sx + j * MT * 128 + (t * 8 + btok) * 128 + (((2 * kk + bhalf) ^ btok) << 4));
        uint32_t a[4][4];
#if C12_TRE > 3
        const uint32_t blk = sw + (j * RT + rt) * C12_BLK;
        const uint4 tr = c12_block_raw(a, blk, l);
#else
        const uint4 tr = c12_block_raw(a, sw + (j * RT + rt) * C12_BLK, l);
#endif
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int t = 0; t < NTT; ++t) cm_mma(acc[t], a[kk], b[kk][t]);
        // escapes (warp-uniform, rare), off the critical path: the main mmas used the placeholder 2.0, so add
        // x * (-2) and x * w' with fragments that are zero except at the escape (both products exact)
        if (__any_sync(0xFFFFFFFFu, tr.x != 0u)) {
#if C12_TRE > 3
          const uint4 t2 = cf_lds128(blk + 1552);
          for (int q = 0; q < (int)tr.x && q < C12_TRE; ++q) {
            const uint32_t v = q == 0 ? tr.y : q == 1 ? tr.z : q == 2 ? tr.w : q == 3 ? t2.x : q == 4 ? t2.y : q == 5 ? t2.z : t2.w;
#else
          for (int q = 0; q < (int)tr.x; ++q) {
            const uint32_t v = q == 0 ? tr.y : (q == 1 ? tr.z : tr.w);
#endif
            const bool mine = ((v >> 5) & 31u) == (uint32_t)l;
            const uint32_t kq = (v >> 3) & 3u, jq = (v >> 1) & 3u, sh = (v & 1u) * 16u;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              if (kq != (uint32_t)kk) continue;  // warp-uniform
              uint32_t an[4], ap[4];
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) {
                const bool hit = mine && jq == (uint32_t)jj;
                an[jj] = hit ? (0xC000u << sh) : 0u;           // -2.0
                ap[jj] = hit ? ((v >> 16) << sh) : 0u;         // w'
              }
#pragma unroll
              for (int t = 0; t < NTT; ++t) {
                cm_mma(acc[t], an, b[kk][t]);
                cm_mma(acc[t], ap, b[kk][t]);
              }
            }
          }
        }
      }
      __syncwarp();
      if (l == 0) mbar_arrive(bar_empty + 8 * s);
    }
    if (dbg && tid == 0) dbg[rb * 8 + 2] = cf_gtimer();
    float* red = reinterpret_cast<float*>(base_ptr);
    named_bar(1, NT);  // all stages consumed (the partials overwrite them)
#pragma unroll
    for (int t = 0; t < NTT; ++t) {
      const int rr = l / 4, tt = t * 8 + 2 * (l % 4);
      float* p = red + (warp * 16 + rr) * RP + tt;
      p[0] = acc[t][0];
      p[1] = acc[t][1];
      p[8 * RP] = acc[t][2];
      p[8 * RP + 1] = acc[t][3];
    }
    named_bar(2, NT);
  }
  // all threads: sum the warp partials of each (row, token), row scale, BF16 store
  {
    const float* red = reinterpret_cast<const float*>(base_ptr);
    for (int i = tid; i < RB * M; i += NT) {
      const int rr = i % RB, tt = i / RB, r16 = rr & 15, rtt = rr >> 4;
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < JS; ++q) v += red[((q * RT + rtt) * 16 + r16) * RP + tt];
      out[(size_t)tt * N + row0 + rr] = __float2bfloat16_rn(v * scs[rr]);
    }
  }
  if (dbg && tid == 0) dbg[rb * 8 + 6] = cf_gtimer();
}

template <int MT, int RB, int CPS, int STAGES, int NW, bool XT>
static int cmms_launch_t(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
                         unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int RT = RB / 16;
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * RT * C12_BLK + 1023) / 1024 * 1024;
  constexpr int RED_BYTES = NW * 16 * (MT + 1) * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SMEM = 1024 + ((MAIN_BYTES + 15) / 16 * 16 + RB * 4 + 15) / 16 * 16 + STAGES * 16;
  auto kern = cmms_gemm<MT, RB, CPS, STAGES, NW, XT>;
  static bool init = false;
  if (!init) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    init = true;
  }
  if (M < 1 || M > MT || N % RB != 0 || K % 64 != 0 || (K / 64) % CPS != 0) return -3;
  if (query) return N / RB;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<N / RB, 32 * (NW + 4), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, scl, M, N,
                                           K / 64, dbg, tmx);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

void c12_decode(const void* cw, const float* scl, void* out, int N, int K, int RB, cudaStream_t st) {
  const int KC = K / 64;
  c12_decode_k<<<(N / RB) * KC, 2 * RB, 0, st>>>((const uint8_t*)cw, scl, (__nv_bfloat16*)out, KC, RB);
}
int cflat_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
              int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return cflat_launch_t<8, 4, 4, 4, 4, 2, false>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
    case 1: return cflat_launch_t<8, 4, 4, 4, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
    case 2: return cflat_launch_t<16, 4, 4, 4, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
    case 3: return cflat_launch_t<32, 2, 8, 2, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
    case 4: return cflat_launch_t<32, 4, 4, 2, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
    case 5: return cflat_launch_t<16, 2, 8, 4, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
    default: return -100;
  }
}
int cmms_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
             unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return cmms_launch_t<8, 32, 4, 6, 8, false>(cw, x, out, scl, M, N, K, dbg, query, st);
    case 1: return cmms_launch_t<16, 32, 8, 3, 16, true>(cw, x, out, scl, M, N, K, dbg, query, st);
    case 2: return cmms_launch_t<16, 32, 4, 6, 8, true>(cw, x, out, scl, M, N, K, dbg, query, st);
    default: return -100;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// cbig: 128-row tiles for the wide token counts (wgmma m64nMTk16 RS, MT = 64 / 128). Two consumer warpgroups decode
// rows 0-63 and 64-127 of every stage (the halves are units of 64-row tiles 2T and 2T + 1 of the packed layout, one
// bulk copy each); x by TMA. Grid (N / 128, S): CTA (T, kz) takes chunks [kz KC / S, (kz + 1) KC / S). Split-K
// partials meet by reduce-scatter: slice z = consumer warps [z 8 / S, (z + 1) 8 / S) (16 rows each); every CTA writes
// the slices it does not own to its sentinel-armed L2 slot, then all 384 threads poll, sum and re-arm the S - 1 peers'
// copies of its own slice, which its slice warps scale and store.
template <int MT, int CPS, int STAGES>
__global__ void __launch_bounds__(384, 1)
cbig_gemm(const uint8_t* __restrict__ cw, __nv_bfloat16* __restrict__ out, float* __restrict__ ws,
          const float* __restrict__ scl, int M, int N, int KC, int S, unsigned long long* dbg,
          const __grid_constant__ CUtensorMap tmx) {
  constexpr int UB = 4 * C12_BLK;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = 2 * CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int F4 = MT / 8;          // float4 accumulator groups per thread
  constexpr int RP = 17;              // transpose pitch (floats per token row of a warp's 16 rows)
  constexpr int ZB_OFF = STAGES * STAGE_BYTES;
  constexpr int BAR_OFF = ZB_OFF + MT * 128;
  static_assert(MT * 68 * 4 + 8 * F4 * 32 * 16 <= STAGES * STAGE_BYTES, "epilogue buffers reuse the stages");
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, wg = tid >> 7;
  const int T = blockIdx.x, kz = blockIdx.y, c = T * S + kz;
  const int k0 = (kz * KC) / S, k1 = ((kz + 1) * KC) / S;
  const int nit = (k1 - k0 + CPS - 1) / CPS;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, 1);
      mbar_init(bar_empty + 8 * s, 2);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
  const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
  const int gw = wg >= 1 ? (wg - 1) * 4 + w : -1;  // consumer warp: rows gw * 16 .. + 15 of the tile
  float s0 = 0.f, s1 = 0.f;
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pw = 0x12F0000000000000ull;
      for (int it = 0; it < nit; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
        const uint32_t fb = bar_full + 8 * s;
        const uint32_t sx = base + s * STAGE_BYTES;
        const int kc = k0 + it * CPS, n = min(CPS, k1 - kc);
        if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
        mbar_expect_tx(fb, n * (2 * UB + M * 128));
        bulk_load(sx + X_BYTES, cw + ((size_t)(2 * T) * KC + kc) * UB, n * UB, fb, pw);
        bulk_load(sx + X_BYTES + CPS * UB, cw + ((size_t)(2 * T + 1) * KC + kc) * UB, n * UB, fb, pw);
        for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
      }
    }
  } else {
    const int h = wg - 1;
    const int r = gw * 16 + l / 4;
    s0 = scl[T * 128 + r];
    s1 = scl[T * 128 + r + 8];
    for (int i = tid - 128; i < MT * 8; i += 256) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 256) {
      const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
      const int ss = sj / CPS, j = sj - ss * CPS;
      *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 256);
    // software pipeline: unit 0 of stage it + 1 is decoded (into the other register set) while stage it's wgmmas run
    auto wsrc = [&](int it) { return base + (it % STAGES) * STAGE_BYTES + X_BYTES + h * CPS * UB + w * C12_BLK; };
    auto nof = [&](int it) { return min(CPS, k1 - k0 - it * CPS); };
    auto body = [&](int it, uint32_t (&ac)[4][4], uint32_t (&anx)[4][4]) {
      const int s = it % STAGES, n = nof(it);
      const uint32_t sx = base + s * STAGE_BYTES;
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, ac[kk], make_desc(sx + kk * 32));
#pragma unroll
      for (int j = 1; j < CPS; ++j) {
        uint32_t a[4][4];
        c12_block(a, wsrc(it) + j * UB, l, j < n);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, a[kk], make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32));
      }
      wgmma_commit();
      if (it + 1 < nit) {
        mbar_wait(bar_full + 8 * ((it + 1) % STAGES), ((it + 1) / STAGES) & 1);
        c12_block(anx, wsrc(it + 1), l, true);
      }
      wgmma_wait<0>();
      if (ct == 0) mbar_arrive(bar_empty + 8 * s);
    };
    uint32_t ae[4][4], ao[4][4];
    mbar_wait(bar_full, 0);
    if (dbg && tid == 128) dbg[c * 8 + 1] = cf_gtimer();
    c12_block(ae, wsrc(0), l, true);
    for (int it = 0; it < nit; it += 2) {
      body(it, ae, ao);
      if (it + 1 < nit) body(it + 1, ao, ae);
    }
    fence_regs(acc);
    if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
  }
  const int spw = 8 / S;                       // warps per slice
  const bool mine = gw >= 0 && gw / spw == kz;  // this warp's rows are this CTA's slice
  __syncthreads();  // all stages consumed: the epilogue buffers reuse them
  if (dbg && tid == 128) dbg[c * 8 + 4] = cf_gtimer();
  float4* part = reinterpret_cast<float4*>(base_ptr);                    // [8 warps][F4][32]: my partials
  float* red = reinterpret_cast<float*>(base_ptr + 8 * F4 * 32 * 16);    // [8 warps][MT tokens][RP]
  if (gw >= 0 && S > 1) {
#pragma unroll
    for (int i = 0; i < F4; ++i) part[(gw * F4 + i) * 32 + l] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
  }
  if (S > 1) {
    // the S CTAs of the tile form one cluster: each keeps its partials in its own shared memory, and the slice
    // warps sum their peers' copies of their rows over DSMEM
    cluster_sync();
    if (dbg && tid == 128) dbg[c * 8 + 5] = cf_gtimer();
    if (mine) {
      const uint32_t mine_addr = smem_u32(part + gw * F4 * 32 + l);
      for (int zz = 0; zz < S; ++zz) {
        if (zz == kz) continue;
        const uint32_t pa = mapa(mine_addr, (uint32_t)zz);
        float4 v[F4];
#pragma unroll
        for (int i = 0; i < F4; ++i) v[i] = ld_dsmem_v4(pa + i * 32 * 16);
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          acc[4 * i] += v[i].x; acc[4 * i + 1] += v[i].y; acc[4 * i + 2] += v[i].z; acc[4 * i + 3] += v[i].w;
        }
      }
    }
    cluster_sync();  // no CTA leaves while a peer may still read its shared memory
    if (dbg && tid == 128) dbg[c * 8 + 7] = cf_gtimer();
  }
  // epilogue: scaled BF16 pairs (row g, row g + 8) of my slice's warps into the CTA tile ot [token][68 words] (word
  // gw * 8 + g of a token row; the pitch spreads the 4 token pairs a warp writes over the banks), then every thread
  // stores 4-row (8-byte) pieces of token rows: a warp writes 256 / S contiguous bytes per token
  uint32_t* ot = reinterpret_cast<uint32_t*>(red);
  if (mine) {
    const int g = l / 4, q2 = (l % 4) * 2;
#pragma unroll
    for (int i = 0; i < F4; ++i) {
      const int tk = i * 8 + q2;
      __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[4 * i] * s0, acc[4 * i + 2] * s1);
      __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[4 * i + 1] * s0, acc[4 * i + 3] * s1);
      ot[tk * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v0);
      ot[(tk + 1) * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v1);
    }
  }
  __syncthreads();
  {
    const int lpt = 32 / S;  // 4-row pieces per token in my slice
    for (int it = tid; it < M * lpt; it += 384) {
      const int tk = it / lpt, li = it - tk * lpt;
      const int rr4 = kz * lpt + li;  // 4-row group within the tile
      const int gwq = rr4 >> 2, sub = rr4 & 3;
      const uint4 v = *reinterpret_cast<const uint4*>(ot + tk * 68 + gwq * 8 + (sub & 1) * 4);
      const uint32_t sel = (sub >> 1) ? 0x7632u : 0x5410u;  // the hi or lo halves (rows + 8 or rows)
      uint2 pk;
      pk.x = __byte_perm(v.x, v.y, sel);
      pk.y = __byte_perm(v.z, v.w, sel);
      *reinterpret_cast<uint2*>(out + (size_t)tk * N + T * 128 + rr4 * 4) = pk;
    }
  }
  if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
}

template <int MT, int CPS, int STAGES>
static int cbig_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
                         int S, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + 2 * CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + STAGES * STAGE_BYTES + MT * 128 + STAGES * 16;
  auto kern = cbig_gemm<MT, CPS, STAGES>;
  static int per_sm = -1;
  if (per_sm < 0) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    int dev = 0, nsm = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 384, SMEM);
    per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 128 != 0 || K % 64 != 0) return -3;
  if (S < 1 || S > 8 || 8 % S != 0 || (K / 64) < S) return -4;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (!query && cf_xmap(&tmx, x, M, K) != 0) return -9;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 128, S);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;  // the S CTAs of a tile: one cluster (DSMEM reduce-scatter)
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  if (query) {
    if (S == 1) return N / 128;
    int nc = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
    if (e != cudaSuccess) { cudaGetLastError(); return 0; }
    return nc > 0 ? N / 128 * S : 0;
  }
  (void)per_sm;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)cw, (__nv_bfloat16*)out, ws, scl, M, N, K / 64, S, dbg, tmx);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}
int cbig_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
             int S, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {

    default: return -100;
  }
}
"""
C12_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int cflat_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
              int S, int H, unsigned long long* dbg, int query, cudaStream_t st);
int cmms_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
             unsigned long long* dbg, int query, cudaStream_t st);
void c12_decode(const void* cw, const float* scl, void* out, int N, int K, int RB, cudaStream_t st);
int64_t cfrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
              int64_t M, int64_t N, int64_t K, int64_t S, int64_t H, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cflat_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
                    (const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)H,
                    dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
                    at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cflat gemm launch failed: ", r);
  return r;
}
int64_t cmrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor scl, int64_t M,
              int64_t N, int64_t K, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cmms_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (const float*)scl.data_ptr(), (int)M,
                   (int)N, (int)K, dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
                   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cmms gemm launch failed: ", r);
  return r;
}
int cbig_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
             int S, unsigned long long* dbg, int query, cudaStream_t st);
int64_t cbrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
              int64_t M, int64_t N, int64_t K, int64_t S, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cbig_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
                   (const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)S,
                   dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
                   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cbig gemm launch failed: ", r);
  return r;
}
void c12dec(torch::Tensor cw, torch::Tensor scl, torch::Tensor out, int64_t N, int64_t K, int64_t RB) {
  c12_decode(cw.data_ptr(), (const float*)scl.data_ptr(), out.data_ptr(), (int)N, (int)K, (int)RB,
             at::cuda::getCurrentCUDAStream());
}
"""
C12_CF = {(8, 4, 4, 4, 4, 2, 0): 0, (8, 4, 4, 4, 4, 2, 1): 1, (16, 4, 4, 4, 4, 2, 1): 2, (32, 2, 8, 2, 4, 2, 1): 3, (32, 4, 4, 2, 4, 2, 1): 4, (16, 2, 8, 4, 4, 2, 1): 5}
C12_CM = {(8, 32, 4, 6, 8, 0): 0, (16, 32, 8, 3, 16, 1): 1, (16, 32, 4, 6, 8, 1): 2}
C12_PLAN = {('qkv_gate', 1): ('cf', (8, 4, 4, 4, 4, 2, 0), 3, 42), ('qkv_gate', 8): ('cf', (8, 4, 4, 4, 4, 2, 1), 3, 42), ('qkv_gate', 16): ('cf', (16, 4, 4, 4, 4, 2, 1), 3, 42), ('qkv_gate', 32): ('cf', (32, 4, 4, 2, 4, 2, 1), 3, 42), ('pooler', 1): ('cm', (8, 32, 4, 6, 8, 0)), ('pooler', 8): ('cm', (8, 32, 4, 6, 8, 0)), ('pooler', 16): ('cm', (16, 32, 4, 6, 8, 1)), ('pooler', 32): ('cf', (32, 4, 4, 2, 4, 2, 1), 2, 60), ('unpooler', 16): ('cf', (16, 2, 8, 4, 4, 2, 1), 1, 1), ('unpooler', 32): ('cf', (32, 4, 4, 2, 4, 2, 1), 1, 1), ('o', 16): ('cf', (16, 2, 8, 4, 4, 2, 1), 1, 1), ('o', 32): ('cf', (32, 2, 8, 2, 4, 2, 1), 1, 1)}
_C12_INFO_POS = ((15, 10, 9, 8), (31, 26, 25, 24))
_c12 = None
_c12t7 = None
_C12_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr"]


def _build_c12():
    global _c12
    if _c12 is None:
        _c12 = load_inline(name="muse_c12_ec40e4ec92", cpp_sources=C12_CPP, cuda_sources=C12_CU,
                           functions=["cfrun", "cmrun", "c12dec"], extra_cuda_cflags=_C12_FLAGS)
    return _c12


def _build_c12t7():
    """The same kernels for 7-entry trailers (only built when a layer needs it)."""
    global _c12t7
    if _c12t7 is None:
        _c12t7 = load_inline(name="muse_c12t7_ec40e4ec92", cpp_sources=C12_CPP,
                             cuda_sources="#define C12_TRE 7\n" + C12_CU, functions=["cfrun", "cmrun", "c12dec"],
                             extra_cuda_cflags=_C12_FLAGS)
    return _c12t7


def _c12_pack(w, rb=64, tre=3):
    """w: [N, K] BF16 (N % rb == 0, K % 64 == 0, rb in 16, 32, 64). Returns dict(cw uint8 [N / 16 * K / 64 * 1552],
    scl f32 [N] (2^(B_n - 143)), rb, nesc, tre) or None when the format does not apply (|w| >= 2^16, inf / nan, a block
    with more than tre escapes: 3 for the 16-byte trailer, 7 for the 32-byte one, which needs the C12_TRE 7 build)."""
    import torch
    n, k = w.shape
    assert n % rb == 0 and k % 64 == 0 and k <= 65536 and rb in (16, 32, 64)
    rt = rb // 16
    w = w.contiguous()
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    s = bits >> 15
    e = (bits >> 7) & 0xFF
    m = bits & 0x7F
    B = e.amax(dim=1).clamp(min=17)
    if int(B.max()) > 142:
        return None
    ep = e - B[:, None] + 15
    esc = ep < 0
    ep = torch.where(esc, torch.zeros_like(ep), ep)
    low = torch.where(esc, torch.zeros_like(m), ((ep & 1) << 7) | m)
    s = torch.where(esc, torch.zeros_like(s), s)
    nt, kc = n // rb, k // 64
    # [t, w, half, g, kc, khi, klo, khalf, q, p]
    shp = (nt, rt, 2, 8, kc, 2, 2, 2, 4, 2)
    # byte plane: [t, kc, w, khi, g, q, klo, khalf, half, p]
    lowv = low.view(shp).permute(0, 4, 1, 5, 3, 8, 6, 7, 2, 9).contiguous().to(torch.uint8).view(nt, kc, rt, 1024)
    # exponent words: [t, kc, w, g, q, kk = (khi, klo), j = (khalf, half), p]
    sv = s.view(shp).permute(0, 4, 1, 3, 8, 5, 6, 7, 2, 9).reshape(nt, kc, rt, 8, 4, 4, 4, 2).to(torch.int64)
    ev = ep.view(shp).permute(0, 4, 1, 3, 8, 5, 6, 7, 2, 9).reshape(nt, kc, rt, 8, 4, 4, 4, 2).to(torch.int64)
    word = torch.zeros(sv.shape[:6], dtype=torch.int64, device=w.device)
    for j in range(4):
        for p in range(2):
            ps, p3, p2, p1 = _C12_INFO_POS[p]
            info = (sv[..., j, p] << ps) | (((ev[..., j, p] >> 3) & 1) << p3) | (((ev[..., j, p] >> 2) & 1) << p2) \
                | (((ev[..., j, p] >> 1) & 1) << p1)
            r = 4 * j  # rotate right by 4 j: the kernel rotates back left
            info = ((info >> r) | (info << (32 - r))) & 0xFFFFFFFF if r else info
            word |= info
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32).view(nt, kc, rt, 512 // 4)
    eb = word.contiguous().view(torch.uint8).view(nt, kc, rt, 512)
    # escapes -> per-block trailers [count, 3 entries]: entry = w' (BF16 bits) << 16 | lane << 5 | kk << 3 | j << 1 | p
    idx = esc.nonzero()
    rows, cols = idx[:, 0], idx[:, 1]
    nb = nt * kc * rt
    tw = 4 if tre <= 3 else 8  # trailer words: count + entries
    trailer = torch.zeros((nb, tw), dtype=torch.int64, device=w.device)
    if rows.numel():
        wv = (w[rows, cols].float() * ((143 - B[rows]).to(torch.int32) + 127 << 23).view(torch.float32)).to(torch.bfloat16)
        if not torch.equal(wv.float(), w[rows, cols].float() * ((143 - B[rows]).to(torch.int32) + 127 << 23).view(torch.float32)):
            return None
        vbits = wv.view(torch.int16).to(torch.int64) & 0xFFFF
        blk = ((rows // rb) * kc + cols // 64) * rt + (rows % rb) // 16
        r16, k64 = rows % 16, cols % 64
        g, half = r16 % 8, r16 // 8
        kk, k16 = k64 // 16, k64 % 16
        khalf, q, p = k16 // 8, (k16 % 8) // 2, k16 % 2
        code = (g * 4 + q) << 5 | kk << 3 | (khalf * 2 + half) << 1 | p
        entry = vbits << 16 | code
        order = torch.argsort(blk, stable=True)
        blk, entry = blk[order], entry[order]
        cnt = torch.bincount(blk, minlength=nb)
        if int(cnt.max()) > tre:
            return None
        start = torch.zeros(nb, dtype=torch.int64, device=w.device)
        start[1:] = cnt.cumsum(0)[:-1]
        slot = torch.arange(blk.numel(), device=w.device) - start[blk]
        trailer[:, 0] = cnt
        trailer[blk, 1 + slot] = entry
    trailer = torch.where(trailer >= 2 ** 31, trailer - 2 ** 32, trailer).to(torch.int32).view(nt, kc, rt, tw)
    tb = trailer.contiguous().view(torch.uint8).view(nt, kc, rt, 4 * tw)
    cw = torch.cat([lowv, eb, tb], dim=3).reshape(-1).contiguous()
    scl = ((B - 16).to(torch.int32) << 23).view(torch.float32).contiguous()
    return {"cw": cw, "scl": scl, "rb": rb, "nesc": int(idx.shape[0]), "tre": tre}



def _c12_pack_checked(w, rb, decode, build7):
    """Pack with 3-entry trailers, else 7-entry ones; check the round trip with the matching build's own decode.
    decode(mod, pk, back) fills back; build7() returns the 7-entry build. Returns (pk, mod) or (None, None)."""
    for tre in (3, 7):
        pk = _c12_pack(w, rb, tre)
        if pk is None:
            continue
        try:
            mod = _build_c12() if tre == 3 else build7()
        except Exception as e:
            print("C12 build for", tre, "escapes unavailable:", repr(e)[:300])
            return None, None
        back = torch.empty_like(w)
        decode(mod, pk, back)
        if torch.equal(back.view(torch.int16), w.view(torch.int16)):
            return pk, mod
        return None, None
    return None, None


_prepare_c12_base = prepare
_kernel_fn_c12_base = kernel_fn


def prepare(weights):
    state = _prepare_c12_base(weights)
    state["c12"] = {}
    try:
        _build_c12()
    except Exception as e:  # no C12 module: every shape keeps its BF16 path
        print("C12 module unavailable:", repr(e)[:300])
        return state
    state["c12_ws"] = torch.full((264 * 64 * 32,), -1, dtype=torch.int32, device="cuda").view(torch.float32)
    packs = {}
    for (layer, b), p in C12_PLAN.items():
        rb = 64 if p[0] == "cf" else p[1][1]
        if (layer, rb) not in packs:  # one packed copy per (layer, row block); ~0.76 B per BF16 weight byte
            w = weights[layer].contiguous()
            packs[(layer, rb)] = _c12_pack_checked(
                w, rb, lambda mod, pk, back: mod.c12dec(pk["cw"], pk["scl"], back, w.shape[0], w.shape[1], rb),
                _build_c12t7)
        pk, mod = packs[(layer, rb)]
        if pk is None:
            continue
        k = weights[layer].shape[1]
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        mt = p[1][0]
        x = torch.zeros((mt, k), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((mt, n), dtype=torch.bfloat16, device="cuda")
        if p[0] == "cf":
            ok = mod.cfrun(C12_CF[p[1]], pk["cw"], x, o, state["c12_ws"], pk["scl"], mt, n, k, p[2], p[3], None, 1) > 0
        else:
            ok = mod.cmrun(C12_CM[p[1]], pk["cw"], x, o, pk["scl"], mt, n, k, None, 1) > 0
        if ok:
            state["c12"][(layer, b)] = (p, pk, mod)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    m = x.shape[0]
    c12 = state.get("c12")
    if c12 and m <= 32 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        e = c12.get((cfg["layer"], 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))))
        if e is not None:
            (p, pk, mod), n, k = e, cfg["n"], cfg["k"]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            if p[0] == "cf":
                mod.cfrun(C12_CF[p[1]], pk["cw"], x, out, state["c12_ws"], pk["scl"], m, n, k, p[2], p[3], None, 0)
            else:
                mod.cmrun(C12_CM[p[1]], pk["cw"], x, out, pk["scl"], m, n, k, None, 0)
            return out
    return _kernel_fn_c12_base(data, state)


# ---------------------------------------------------------------------------------------------------------------------
# cdl: C12b direct-load kernel for a few tokens (dev/cdl_src.py). Same lossless 12-bit format, packed with 16-row
# blocks ([N / 16][K / 64]) of W with k permuted inside every 64-k chunk so that one 16-byte x load per lane feeds the B
# fragments of two k16 steps. No shared-memory staging and no pipeline: every weight load of a warp (RTW row blocks x
# CW chunks, 3 x 16 B + a trailer word per lane and block) and its x fragments issue at kernel entry straight into
# registers, then decode, the rare escape patch, mma.sync m16n8k16. Warp partials meet in smem; with S > 1 the S CTAs
# along K form a cluster and push their partial rows to the owning rank with st.async onto its mbarrier (a .relaxed
# early cluster arrive: .release would stall each warp until its loads land). prepare() decodes the packed copy back
# with the kernel's own load + decode path (cddec) and requires bit equality with W[:, perm] (else the shape keeps its
# previous path); a layer needing 7-entry trailers uses the C12_TRE 7 build of the kernel.
CDL_CU = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
// trailer capacity (as in c12b_src.py): 3 escapes per block (16-byte trailer) or 7 (32-byte trailer, separate build)
#ifndef C12_TRE
#define C12_TRE 3
#endif
#define C12_BLK (1536 + (C12_TRE > 3 ? 32 : 16))
#define CD_TWM (C12_TRE > 3 ? 7 : 3)  // lane l holds trailer word l & CD_TWM
#ifndef C12_DBG
#define C12_DBG 0  // 1: keep the globaltimer stamps (dev timelines)
#endif
#define DEVI __device__ __forceinline__
#ifndef CD_XFIRST
#define CD_XFIRST 0
#endif
#ifndef CD_BULK
#define CD_BULK 0
#endif
#ifndef CD_NCH
#define CD_NCH 1
#endif
#ifndef CD_MODE
#define CD_MODE 0
#endif

DEVI uint4 cd_ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint32_t cd_ldw32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEVI uint4 cd_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint32_t cd_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint4 cd_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}

// C12b decode (identical to c12b_src.py's c12_pair / c12_step / c12_patch)
DEVI uint32_t cd_pair(uint32_t m, uint32_t sel, uint32_t er) { return __byte_perm(m, 0x40404040u, sel) | (er & 0x87008700u); }
DEVI void cd_step(uint32_t (&a)[4], uint32_t m0, uint32_t m1, uint32_t e) {
  a[0] = cd_pair(m0, 0x4140, e);
  a[1] = cd_pair(m0, 0x4342, e << 4);
  a[2] = cd_pair(m1, 0x4140, e << 8);
  a[3] = cd_pair(m1, 0x4342, __funnelshift_l(e, e, 12));
}
DEVI void cd_patch(uint32_t (&a)[4][4], uint32_t v, int l) {
  const uint32_t idx = (((v >> 5) & 31u) == (uint32_t)l) ? ((v >> 1) & 15u) : 16u, sh = (v & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), val = (v >> 16) << sh;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      a[kk][j] = idx == (uint32_t)(kk * 4 + j) ? (a[kk][j] & keep) | val : a[kk][j];
}
// a lane's 4 k16 steps of one block from its three 16-byte words and its trailer word (lane l holds word l & 3)
DEVI void cd_block(uint32_t (&a)[4][4], const uint4& ml, const uint4& mh, const uint4& ev, uint32_t tw, int l) {
  cd_step(a[0], ml.x, ml.y, ev.x);
  cd_step(a[1], ml.z, ml.w, ev.y);
  cd_step(a[2], mh.x, mh.y, ev.z);
  cd_step(a[3], mh.z, mh.w, ev.w);
  if (__any_sync(0xFFFFFFFFu, ((l & CD_TWM) == 0) && tw != 0u)) {  // warp-uniform, rare
    const uint32_t cnt = __shfl_sync(0xFFFFFFFFu, tw, 0), e0 = __shfl_sync(0xFFFFFFFFu, tw, 1),
                   e1 = __shfl_sync(0xFFFFFFFFu, tw, 2), e2 = __shfl_sync(0xFFFFFFFFu, tw, 3);
    cd_patch(a, e0, l);
    if (cnt > 1) cd_patch(a, e1, l);
    if (cnt > 2) cd_patch(a, e2, l);
#if C12_TRE > 3
    if (cnt > 3) {
      const uint32_t e3 = __shfl_sync(0xFFFFFFFFu, tw, 4), e4 = __shfl_sync(0xFFFFFFFFu, tw, 5),
                     e5 = __shfl_sync(0xFFFFFFFFu, tw, 6), e6 = __shfl_sync(0xFFFFFFFFu, tw, 7);
      cd_patch(a, e3, l);
      if (cnt > 4) cd_patch(a, e4, l);
      if (cnt > 5) cd_patch(a, e5, l);
      if (cnt > 6) cd_patch(a, e6, l);
    }
#endif
  }
}
DEVI void cd_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void cd_cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI void cd_cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cd_cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI uint32_t cd_mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI void cd_st_cluster(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }

// grid: (N / (16 RT)) * S CTAs, blockIdx.x = row group * S + kz (clusters of S along x: rank = kz)
template <int MT, int RT, int RTW, int CW, int NW, int S, int PUSH, int XS>
__global__ void __launch_bounds__(NW * 32, 1)
cdl_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
         const float* __restrict__ scl, int M, int N, int KC, unsigned long long* dbg) {
#if !C12_DBG
  dbg = nullptr;  // timestamps compiled out: their branches cost 2-4 % on H200 even with a null pointer
#endif
  constexpr int NT = MT / 8;
  constexpr int RG = RT / RTW;  // row groups per CTA
  constexpr int WK = NW / RG;   // warps along K
  static_assert(RG * RTW == RT && RG * WK == NW, "warps must tile the CTA");
  constexpr int ROWS = RT * 16;
  constexpr int RPO = ROWS / S;  // rows each cluster rank finishes
  static_assert(RPO * S == ROWS, "rows must split over the cluster");
  constexpr int NTH = NW * 32;
  constexpr bool CL = S > 1 && !(CD_MODE & 32);  // cluster reduction (mode 3: none, timing only)
  constexpr int FR = CL ? RPO : ROWS;  // rows of the final pass
  static_assert(NTH % FR == 0, "final pass: a thread keeps one row");
  constexpr int P = MT + 1;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  // CD_BULK: each warp's weight blocks land in smem by one bulk copy per row block (lane 0 issues them at entry, in
  // warp order, onto the warp's own mbarrier), so the warps' data arrive in order and the decode overlaps the stream
  constexpr int WB = CD_BULK ? NW * RTW * CW * C12_BLK : 0;
  // XS: the CTA's x slice [CPC chunks][MT tokens][64 k] in smem (cp.async at entry, rows past M zero; 16-byte unit u of
  // token tok at u ^ 4 (tok & 1): a quarter warp's LDS.128 of two tokens x 4 units hits 32 distinct banks)
  constexpr int CPCc = (NW / (RT / RTW)) * CW;
  constexpr int XB = XS ? CPCc * MT * 128 : 0;
  float* smem = reinterpret_cast<float*>(smem_raw + WB + XB);
  float* red = smem;                       // [NW][RTW * 16][P]
  float* recv = smem + NW * RTW * 16 * P;  // [S][RPO][MT]
  const uint32_t bar = (cd_smem_u32(recv + S * RPO * MT) + 7u) & ~7u;  // PUSH: the peers' partials landed
  const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31;
  const uint32_t wsm = cd_smem_u32(smem_raw) + warp * (RTW * CW * C12_BLK);
  const uint32_t xsm = cd_smem_u32(smem_raw) + WB;
  const uint32_t wbar = bar + 8 + warp * 8;
  const int kz = S > 1 ? (int)(blockIdx.x % S) : 0;
  const int rgrp = blockIdx.x / S;
  const int K = KC * 64, CPC = KC / S;
  const int rg = warp % RG, kw = warp / RG;
  const int rb0 = rgrp * RT + rg * RTW;
  if (dbg && tid == 0) {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    dbg[blockIdx.x * 80] = t; dbg[blockIdx.x * 80 + 3] = sm;
  }
  // final pass: thread -> (output slot o = tok * ROWS + row, part q of the WK warp partials); NP lanes share a slot
  constexpr int OUTS = ROWS * MT;
  constexpr int NP = NTH >= OUTS ? (NTH / OUTS > 32 ? 32 : NTH / OUTS) : 1;
  static_assert(NP == 1 || (OUTS * NP) % NTH == 0 || NTH % (OUTS * NP) == 0, "final pass tiling");
  static_assert((NP & (NP - 1)) == 0 && WK % NP == 0, "parts: a power of two dividing WK");
  static_assert(CL || (NTH / NP) % ROWS == 0, "final pass: a thread keeps one row");
  const int frow = CL ? tid % FR : (tid / NP) % ROWS;
#if CD_MODE & 8
  const float sc = 1.0f;
#else
  const float sc = scl[rgrp * ROWS + (CL ? kz * RPO : 0) + frow];
#endif
  if constexpr (CL && PUSH) {
    // before any load: these fences / arrives do not wait for the loads
    if (tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"((S - 1) * RPO * M * 4) : "memory");
    }
  }
  // every load up front
  uint4 wm[CW][RTW][3];
  uint32_t wt[CW][RTW];
  uint4 xb[CW][2][NT];
  auto load_w = [&]() {
#if CD_BULK
  if (l == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(wbar));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(wbar), "r"(RTW * CW * C12_BLK) : "memory");
#pragma unroll
    for (int r = 0; r < RTW; ++r)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(wsm + r * CW * C12_BLK), "l"(cw + ((size_t)(rb0 + r) * KC + kz * CPC + kw * CW) * C12_BLK),
                      "r"(CW * C12_BLK), "r"(wbar) : "memory");
  }
  __syncwarp();
  return;
#endif
#pragma unroll
  for (int j = 0; j < CW; ++j) {
    const int c = kz * CPC + (CD_BULK ? kw * CW + j : j * WK + kw);
#pragma unroll
    for (int r = 0; r < RTW; ++r) {
      const uint8_t* b = cw + ((size_t)(rb0 + r) * KC + c) * C12_BLK;
      wm[j][r][0] = cd_ldw(b + l * 16);
      wm[j][r][1] = cd_ldw(b + 512 + l * 16);
      wm[j][r][2] = cd_ldw(b + 1024 + l * 16);
#if CD_MODE & 4
      wt[j][r] = 0u;
#else
      wt[j][r] = cd_ldw32(b + 1536 + (l & CD_TWM) * 4);
#endif
    }
  }
  };
  auto load_x = [&]() {
  if constexpr (XS) {
    for (int e = tid; e < CPCc * MT * 8; e += NTH) {
      const int jc = e / (MT * 8), rem = e % (MT * 8), tok = rem >> 3, u = rem & 7;
      const __nv_bfloat16* src = xg + (size_t)(tok < M ? tok : 0) * K + (kz * CPCc + jc) * 64 + u * 8;
      const uint32_t dst = xsm + (jc * MT + tok) * 128 + ((u ^ ((tok & 1) << 2)) << 4);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    return;
  }
#pragma unroll
  for (int j = 0; j < CW; ++j) {
    const int c = kz * CPC + (CD_BULK ? kw * CW + j : j * WK + kw);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = t * 8 + (l >> 2);
#pragma unroll
      for (int p = 0; p < 2; ++p)
#if CD_MODE & 1
        xb[j][p][t] = make_uint4(0x3f803f80u + l, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u + tok);
#else
        xb[j][p][t] = tok < M ? cd_ldx(xg + (size_t)tok * K + c * 64 + p * 32 + (l & 3) * 8) : make_uint4(0u, 0u, 0u, 0u);
#endif
    }
  }
  };
#if CD_XFIRST
  load_x();
  load_w();
#else
  load_w();
  load_x();
#endif
  // relaxed (a release arrive would hold the warp until its loads land); PUSH: the barrier init is ordered by
  // fence.mbarrier_init before it (CUTLASS's fence_barrier_init + cluster_arrive_relaxed)
  if constexpr (CL) cd_cluster_arrive_relaxed();  // every peer has started before any DSMEM store (waited below)
  if constexpr (XS) {
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
  }
  // NCH independent accumulator chains per (row block, token tile): k16 step kk feeds chain kk % NCH
  constexpr int NCH = CD_NCH;
  float acc[RTW][NT][4];
  float acc_c[RTW][NT][NCH][4];
#pragma unroll
  for (int r = 0; r < RTW; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int h = 0; h < NCH; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc_c[r][t][h][i] = 0.f;
#pragma unroll
  for (int j = 0; j < CW; ++j) {
    if constexpr (XS) {
      const int jc = CD_BULK ? kw * CW + j : j * WK + kw;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok = t * 8 + (l >> 2);
#pragma unroll
        for (int p = 0; p < 2; ++p)
          xb[j][p][t] = cd_lds128(xsm + (jc * MT + tok) * 128 + (((p * 4 + (l & 3)) ^ ((tok & 1) << 2)) << 4));
      }
    }
#pragma unroll
    for (int r = 0; r < RTW; ++r) {
#if CD_MODE & 2
      acc_c[r][0][0][0] += __uint_as_float((wm[j][r][0].x ^ wm[j][r][1].y ^ wm[j][r][2].z ^ wt[j][r] ^ xb[j][0][0].x ^ xb[j][1][0].w) & 0x3fffffffu);
      continue;
#endif
      uint32_t a[4][4];
#if CD_BULK
      if (j == 0 && r == 0)
        asm volatile("{\n.reg .pred P1;\nCBW:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n@P1 bra CBD;\n"
                     "bra CBW;\nCBD:\n}\n" :: "r"(wbar) : "memory");
      {
        const uint32_t blk = wsm + (r * CW + j) * C12_BLK;
        uint32_t tw;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(tw) : "r"(blk + 1536 + (l & CD_TWM) * 4));
        cd_block(a, cd_lds128(blk + l * 16), cd_lds128(blk + 512 + l * 16), cd_lds128(blk + 1024 + l * 16), tw, l);
      }
#else
      cd_block(a, wm[j][r][0], wm[j][r][1], wm[j][r][2], wt[j][r], l);
#endif
      if (dbg && j == 0 && r == 0 && l == 0) {
        unsigned long long tt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tt) :: "memory");
        atomicMin(dbg + blockIdx.x * 80 + 1, tt + (unsigned long long)(a[0][0] & 0u));
        dbg[blockIdx.x * 80 + 8 + warp] = tt + (unsigned long long)(a[0][0] & 0u);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          const uint4& bv = xb[j][kk >> 1][t];
          cd_mma(acc_c[r][t][kk % NCH], a[kk], (kk & 1) ? bv.z : bv.x, (kk & 1) ? bv.w : bv.y);
        }
    }
  }
#pragma unroll
  for (int r = 0; r < RTW; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float v = acc_c[r][t][0][i];
#pragma unroll
        for (int h = 1; h < NCH; ++h) v += acc_c[r][t][h][i];
        acc[r][t][i] = v;
      }
  if (dbg && l == 0) {
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    atomicMax(dbg + blockIdx.x * 80 + 2, t);
    dbg[blockIdx.x * 80 + 44 + warp] = t;
  }
#if CD_MODE & 16
  if (l < 4) out[(size_t)(blockIdx.x * NW + warp) * 4 + l] = __float2bfloat16_rn(acc[0][0][l] * sc);
  return;
#endif
  // warp partials -> smem
#pragma unroll
  for (int r = 0; r < RTW; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int row = r * 16 + (l >> 2), tok = t * 8 + (l & 3) * 2;
      float* p = red + (warp * RTW * 16 + row) * P + tok;
      p[0] = acc[r][t][0];
      p[1] = acc[r][t][1];
      p[8 * P] = acc[r][t][2];
      p[8 * P + 1] = acc[r][t][3];
    }
  __syncthreads();
  if constexpr (CL) cd_cluster_wait();
  const uint32_t rbase = cd_smem_u32(recv);
  for (int i0 = 0; i0 < OUTS * NP; i0 += NTH) {
    const int i = i0 + tid;
    const int o = i / NP, q = i % NP;
    const int row = o % ROWS, tok = o / ROWS;
    const int rgi = row / (RTW * 16), rr = row % (RTW * 16);
    float v = 0.f;
    if (i < OUTS * NP) {
#pragma unroll
      for (int w = q; w < WK; w += NP) v += red[((w * RG + rgi) * RTW * 16 + rr) * P + tok];
    }
#pragma unroll
    for (int d = NP / 2; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    if (i < OUTS * NP && q == 0 && tok < M) {
      if constexpr (!CL) out[(size_t)tok * N + rgrp * ROWS + row] = __float2bfloat16_rn(v * sc);
      else {
        const int owner = row / RPO, slot = (kz * RPO + row % RPO) * MT + tok;
        if (!PUSH) cd_st_cluster(cd_mapa(rbase + slot * 4, owner), v);
        else if (owner == kz) recv[slot] = v;
        else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                          :: "r"(cd_mapa(rbase + slot * 4, owner)), "f"(v), "r"(cd_mapa(bar, owner)) : "memory");
      }
    }
  }
  if (dbg && tid == 0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); dbg[blockIdx.x * 80 + 4] = t; }
  if constexpr (CL) {
    if constexpr (PUSH) {
      __syncthreads();  // own rows' partials
      asm volatile("{\n.reg .pred P1;\nCDW:\n"
                   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n"
                   "@P1 bra CDD;\nbra CDW;\nCDD:\n}\n" :: "r"(bar) : "memory");
    } else {
      cd_cluster_arrive();
      cd_cluster_wait();
    }
    if (dbg && tid == 0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); dbg[blockIdx.x * 80 + 5] = t; }
    for (int tok = tid / FR; tok < M; tok += NTH / FR) {
      float v = 0.f;
#pragma unroll
      for (int s = 0; s < S; ++s) v += recv[(s * RPO + frow) * MT + tok];
      out[(size_t)tok * N + rgrp * ROWS + kz * RPO + frow] = __float2bfloat16_rn(v * sc);
    }
  }
  if (dbg) {
    __syncthreads();
    if (tid == 0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); dbg[blockIdx.x * 80 + 6] = t; }
  }
}

template <int MT, int RT, int RTW, int CW, int NW, int S, int PUSH, int XS>
static int cdl_launch_t(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, int pad,
                        int query, cudaStream_t st, unsigned long long* dbg) {
  constexpr int ROWS = RT * 16;
  constexpr int SMEM = (XS ? (NW / (RT / RTW)) * CW * MT * 128 : 0) + (CD_BULK ? NW * RTW * CW * C12_BLK : 0) + (NW * RTW * 16 * (MT + 1) + S * (ROWS / S) * MT) * 4 + 16 + NW * 8 + 8;
  auto kern = cdl_gemm<MT, RT, RTW, CW, NW, S, PUSH, XS>;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    init = true;
  }
  const int KC = K / 64;
  if (M < 1 || M > MT || N % ROWS != 0 || K % 64 != 0 || KC % S != 0 || (KC / S) != (NW / (RT / RTW)) * CW) return -3;
  const int smem = SMEM > pad ? SMEM : pad;
  if (smem > 200 * 1024) return -5;
  if (query) return (N / ROWS) * S;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.gridDim = dim3((N / ROWS) * S, 1, 1);
  cfg.blockDim = dim3(NW * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = (S > 1 && !(CD_MODE & 32)) ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, scl,
                                     M, N, KC, dbg);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

// prepare-time check: decode a packed (row block 16) layer back to BF16 [N][K] (k in the packed, permuted order) with
// the kernel's own loads and decode; one warp per block
__global__ void cdl_decode_k(const uint8_t* __restrict__ cw, const float* __restrict__ scl, __nv_bfloat16* __restrict__ out,
                             int KC, int NB) {
  const int u = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (u >= NB) return;
  const int rb = u / KC, c = u % KC;
  const uint8_t* b = cw + (size_t)u * C12_BLK;
  const uint4 ml = cd_ldw(b + l * 16), mh = cd_ldw(b + 512 + l * 16), ev = cd_ldw(b + 1024 + l * 16);
  const uint32_t tw = cd_ldw32(b + 1536 + (l & CD_TWM) * 4);
  uint32_t a[4][4];
  cd_block(a, ml, mh, ev, tw, l);
  const int K = KC * 64, r0 = rb * 16 + l / 4;
  const float s0 = scl[r0], s1 = scl[r0 + 8];
  for (int kk = 0; kk < 4; ++kk) {
    const int k0 = c * 64 + kk * 16 + (l % 4) * 2;
    for (int j = 0; j < 4; ++j) {
      const int r = r0 + (j & 1) * 8, k = k0 + (j >> 1) * 8;
      const float s = (j & 1) ? s1 : s0;
      __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&a[kk][j]);
      out[(size_t)r * K + k] = __float2bfloat16_rn(__bfloat162float(v.x) * s);
      out[(size_t)r * K + k + 1] = __float2bfloat16_rn(__bfloat162float(v.y) * s);
    }
  }
}
void cdl_decode(const void* cw, const float* scl, void* out, int N, int K, cudaStream_t st) {
  const int KC = K / 64, NB = (N / 16) * KC;
  cdl_decode_k<<<(NB + 3) / 4, 128, 0, st>>>((const uint8_t*)cw, scl, (__nv_bfloat16*)out, KC, NB);
}

int cdl_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, int pad,
            int query, cudaStream_t st, unsigned long long* dbg) {
  switch (cfg_id) {
    case 0: return cdl_launch_t<8, 1, 1, 2, 8, 1, 0, 0>(cw, x, out, scl, M, N, K, pad, query, st, dbg);
    case 1: return cdl_launch_t<8, 1, 1, 2, 16, 2, 1, 0>(cw, x, out, scl, M, N, K, pad, query, st, dbg);
    case 2: return cdl_launch_t<8, 1, 1, 4, 4, 1, 0, 0>(cw, x, out, scl, M, N, K, pad, query, st, dbg);
    default: return -100;
  }
}
"""
CDL_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
int cdl_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, int pad,
            int query, cudaStream_t st, unsigned long long* dbg);
void cdl_decode(const void* cw, const float* scl, void* out, int N, int K, cudaStream_t st);
int64_t cdrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor scl, int64_t M,
              int64_t N, int64_t K, int64_t pad, int64_t query, std::optional<torch::Tensor> dbg) {
  int r = cdl_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (const float*)scl.data_ptr(), (int)M, (int)N,
                  (int)K, (int)pad, (int)query, at::cuda::getCurrentCUDAStream(),
                  dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr);
  TORCH_CHECK(query || r == 0, "cdl launch failed: ", r);
  return r;
}
void cddec(torch::Tensor cw, torch::Tensor scl, torch::Tensor out, int64_t N, int64_t K) {
  cdl_decode(cw.data_ptr(), (const float*)scl.data_ptr(), out.data_ptr(), (int)N, (int)K, at::cuda::getCurrentCUDAStream());
}
"""
CDL_CFG = {(8, 1, 1, 2, 8, 1): 0, (8, 1, 1, 2, 16, 2, 1): 1, (8, 1, 1, 4, 4, 1): 2}
CDL_PLAN = {('unpooler', 8): (8, 1, 1, 2, 16, 2, 1), ('o', 1): (8, 1, 1, 2, 8, 1), ('o', 8): (8, 1, 1, 2, 8, 1)}
_cdl = None
_cdlt7 = None


def _build_cdl():
    global _cdl
    if _cdl is None:
        _cdl = load_inline(name="muse_cdl_2e4ef6bb12", cpp_sources=CDL_CPP, cuda_sources=CDL_CU,
                           functions=["cdrun", "cddec"], extra_cuda_cflags=_C12_FLAGS)
    return _cdl


def _build_cdlt7():
    global _cdlt7
    if _cdlt7 is None:
        _cdlt7 = load_inline(name="muse_cdlt7_2e4ef6bb12", cpp_sources=CDL_CPP,
                             cuda_sources="#define C12_TRE 7\n" + CDL_CU, functions=["cdrun", "cddec"],
                             extra_cuda_cflags=_C12_FLAGS)
    return _cdlt7


def _cdl_perm(k):
    """k' -> k inside every 64-k chunk: k' = kk * 16 + h * 8 + q * 2 + e reads x at (kk // 2) * 32 + q * 8 + (kk % 2) * 4
    + h * 2 + e, so lane q's B registers of k16 steps 2p, 2p + 1 are the 8 consecutive x[tok][p * 32 + q * 8 ..]."""
    kp = torch.arange(64)
    kk, hh, q, e = kp // 16, (kp // 8) % 2, (kp // 2) % 4, kp % 2
    p64 = (kk // 2) * 32 + q * 8 + (kk % 2) * 4 + hh * 2 + e
    return (torch.arange(k // 64)[:, None] * 64 + p64[None, :]).reshape(-1)


def _cdl_bucket(m):
    return 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))


_prepare_cdl_base = prepare
_kernel_fn_cdl_base = kernel_fn


def prepare(weights):
    state = _prepare_cdl_base(weights)
    state["cdl"] = {}
    try:
        _build_cdl()
    except Exception as e:  # no cdl module: these shapes keep their previous paths
        print("cdl module unavailable:", repr(e)[:300])
        return state
    packs = {}
    for (layer, b), c in CDL_PLAN.items():
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        k = weights[layer].shape[1]
        if (layer, n) not in packs:
            wp = weights[layer][:n][:, _cdl_perm(k).to(weights[layer].device)].contiguous()
            pk, mod = None, None
            for tre in (3, 7):
                pk = _c12_pack(wp, 16, tre)
                if pk is None:
                    continue
                try:
                    mod = _build_cdl() if tre == 3 else _build_cdlt7()
                except Exception as e:
                    print("cdl build for", tre, "escapes unavailable:", repr(e)[:300])
                    pk = None
                    break
                back = torch.empty_like(wp)
                mod.cddec(pk["cw"], pk["scl"], back, n, k)
                if not torch.equal(back.view(torch.int16), wp.view(torch.int16)):
                    pk = None
                break
            packs[(layer, n)] = (pk, mod)
        pk, mod = packs[(layer, n)]
        if pk is None:
            continue
        x = torch.zeros((c[0], k), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
        if mod.cdrun(CDL_CFG[c], pk["cw"], x, o, pk["scl"], c[0], n, k, 0, 1, None) <= 0:
            continue
        try:  # one real launch (cluster scheduling, results) before the shape is routed here
            x.normal_()
            mod.cdrun(CDL_CFG[c], pk["cw"], x, o, pk["scl"], c[0], n, k, 0, 0, None)
            r = x.float() @ weights[layer][:n].float().T
            ok = bool(((o.float() - r).norm() <= 1e-2 * r.norm()).item())
        except Exception as e:
            print("cdl trial launch failed:", repr(e)[:300])
            ok = False
        if ok:
            state["cdl"][(layer, b)] = (c, pk, mod)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    m = x.shape[0]
    cd = state.get("cdl")
    if cd and m <= 32 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        e = cd.get((cfg["layer"], _cdl_bucket(m)))
        if e is not None and m <= e[0][0]:
            (c, pk, mod), n, k = e, cfg["n"], cfg["k"]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            mod.cdrun(CDL_CFG[c], pk["cw"], x, out, pk["scl"], m, n, k, 0, 0, None)
            return out
    return _kernel_fn_cdl_base(data, state)



# ---------------------------------------------------------------------------------------------------------------------
# nsw (dev/wf3_m128/nsw_src.py): qkv_gate and pooler at 97-128 tokens. out^T = W x^T for the whole token tile: CTA = 64
# weight rows x 128 tokens (wgmma m64n128k16, W = A from the packed tiles by bulk copies, x = B by a TMA box of the M
# real rows) over 1/SK of K; the SK CTAs of a weight tile form a cluster (SK, 1, 1) and meet in a reduce-scatter:
# each pushes the token pairs other ranks own from registers into the owner's receive buffer (st.async onto its
# mbarrier, armed before the start-up cluster barrier), adds what it receives and stores its own tokens (stmatrix.trans
# into a [token][64 rows] tile, 16-byte row pieces). No workspace, no counters: replay-safe, a cluster depends only on
# itself. prepare() keeps a layer only if all its clusters fit on the GPU at once and a trial launch matches.
NSW_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
                      uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

// K-major operand, 128B swizzle, 8-row atoms of 1024 B.
DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
// after fence.mbarrier_init the barrier itself needs no release (CUTLASS: cluster_arrive_relaxed)
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(1));
}

DEVI uint32_t nsw_pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
DEVI void nsw_st_async_v4(uint32_t addr, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEVI float4 nsw_lds128(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
DEVI void nsw_sts128(uint32_t a, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DEVI uint64_t nsw_gt() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void nsw_stm_trans(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

template <int MT, int STAGES, int SK, int KS>
struct NswCfg {
  static constexpr int X_BYTES = MT * 128, W_BYTES = 8192, STAGE_BYTES = W_BYTES + X_BYTES;
  static constexpr int NJ = MT / 8, JP = NJ / 2;     // accumulator token groups (8 tokens) and pairs
  static constexpr int num() {
    int m = 0;
    for (int r = 0; r < SK; ++r)
      if (((r + 1) * JP) / SK - (r * JP) / SK > m) m = ((r + 1) * JP) / SK - (r * JP) / SK;
    return m;
  }
  static constexpr int NUM = num();
  static constexpr int RECV_BYTES = SK > 1 ? (SK - 1) * NUM * 128 * 32 : 0;
  static constexpr int XCH_BYTES = KS > 1 ? 128 * NJ * 16 : 0;
  static constexpr int OP = 64 * 2 + 16;
  static constexpr int TILE_OFF = (XCH_BYTES + 1023) / 1024 * 1024;
  static constexpr int OUT_END = TILE_OFF + MT * OP;
  static constexpr int RING = STAGES * STAGE_BYTES;
  static constexpr int MAIN_BYTES = (RING > OUT_END ? RING : OUT_END + 1023) / 1024 * 1024;
  static constexpr int SMEM = 1024 + MAIN_BYTES + RECV_BYTES + STAGES * 16 + 16;
};

template <int MT, int STAGES, int SK, int KS>
__global__ void __launch_bounds__((KS + 1) * 128, 1)
nsw_gemm(const __grid_constant__ CUtensorMap tmX, const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out,
         int M, int N, int KC, int flags, unsigned long long* __restrict__ dbg) {
  using C = NswCfg<MT, STAGES, SK, KS>;
  constexpr int W_BYTES = C::W_BYTES, STAGE_BYTES = C::STAGE_BYTES, NJ = C::NJ, JP = C::JP, NUM = C::NUM, OP = C::OP;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t recv = base + C::MAIN_BYTES;
  const uint32_t bar_full = recv + C::RECV_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const uint32_t bar_recv = bar_empty + STAGES * 8;
  const int tid = threadIdx.x, wg = tid / 128;
  const int kz = SK > 1 ? (int)(blockIdx.x % SK) : 0;
  const int tile0 = blockIdx.y;
  const int row0 = tile0 * 64;
  const int xrows = M < MT ? M : MT;
  const int kc0 = (kz * KC) / SK, nkc = ((kz + 1) * KC) / SK - kc0;
  const bool stamp = dbg != nullptr && tid == 128;
  const size_t cta = (size_t)blockIdx.y * gridDim.x + blockIdx.x;
  if (stamp) dbg[cta * 4] = nsw_gt();
  if (tid == 0) {
    prefetch_tmap(&tmX);
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, 1);
      mbar_init(bar_empty + 8 * s, 1);
    }
    if (SK > 1) mbar_init(bar_recv, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (SK > 1) {
    if (tid == 0)
      mbar_expect_tx(bar_recv, (uint32_t)((SK - 1) * (((kz + 1) * JP) / SK - (kz * JP) / SK) * 128 * 32));
    cluster_arrive_relaxed();
  }
  if (wg == 0) {
    if (tid == 0) {
      uint64_t pw, px;
      if (flags & 1) pw = policy_evict_last();
      else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
      if (flags & 4) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(px));
      else px = policy_evict_last();
      const uint32_t wtx = (flags & 8) ? 0 : W_BYTES, xtx = (flags & 16) ? 0 : xrows * 128;
      const uint8_t* wp = wsw + (size_t)tile0 * KC * 8192;
      for (int it = 0; it < nkc; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
        const uint32_t fb = bar_full + 8 * s;
        const uint32_t sw = base + s * STAGE_BYTES;
        const int kc = kc0 + it;
        mbar_expect_tx(fb, wtx + xtx);
        if (wtx) bulk_load(sw, wp + (size_t)kc * 8192, 8192, fb, pw);
        if (xtx) tma_load_3d(sw + W_BYTES, &tmX, fb, 0, 0, kc, px);
      }
    }
    return;
  }
  const int c = wg - 1;
  const int t = tid & 127;
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
  int prev_s = -1;
  for (int it = c; it < nkc; it += KS) {
    const int s = it % STAGES;
    mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
    const uint32_t sw = base + s * STAGE_BYTES;
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      wgmma_bf16<MT>(acc, make_desc(sw + kk * 32), make_desc(sw + W_BYTES + kk * 32));
    wgmma_commit();
    wgmma_wait<1>();
    if (prev_s >= 0 && t == 0) mbar_arrive(bar_empty + 8 * prev_s);
    prev_s = s;
  }
  wgmma_wait<0>();
  fence_regs(acc);
  if (stamp) dbg[cta * 4 + 1] = nsw_gt();
  // KS = 2: token pair jp is finished by warpgroup jp % 2 (KS = 1: all by warpgroup 0). The other warpgroup hands
  // over its partial of those pairs through shared memory (the ring is free once both are done with it).
  if constexpr (KS > 1) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int jp = 0; jp < JP; ++jp) {
      if ((jp & 1) != c) {
        const uint32_t a = base + (uint32_t)(((jp * 2) * 128 + t) * 16);
        nsw_sts128(a, acc[8 * jp], acc[8 * jp + 1], acc[8 * jp + 2], acc[8 * jp + 3]);
        nsw_sts128(a + 128 * 16, acc[8 * jp + 4], acc[8 * jp + 5], acc[8 * jp + 6], acc[8 * jp + 7]);
      }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int jp = 0; jp < JP; ++jp) {
      if ((jp & 1) == c) {
        const uint32_t a = base + (uint32_t)(((jp * 2) * 128 + t) * 16);
        const float4 u = nsw_lds128(a), v = nsw_lds128(a + 128 * 16);
        acc[8 * jp] += u.x; acc[8 * jp + 1] += u.y; acc[8 * jp + 2] += u.z; acc[8 * jp + 3] += u.w;
        acc[8 * jp + 4] += v.x; acc[8 * jp + 5] += v.y; acc[8 * jp + 6] += v.z; acc[8 * jp + 7] += v.w;
      }
    }
  }
  const int plo = (kz * JP) / SK, phi = ((kz + 1) * JP) / SK;  // owned token pairs (16 tokens each)
  if constexpr (SK > 1) {
    cluster_wait();
#pragma unroll
    for (int jp = 0; jp < JP; ++jp) {
      int d = 0;
#pragma unroll
      for (int r = 1; r < SK; ++r)
        if (jp >= (r * JP) / SK) d = r;
      if (d != kz && (KS == 1 || (jp & 1) == c)) {
        const int q = (kz - d + SK) % SK - 1;
        const uint32_t off = (uint32_t)((((q * NUM + (jp - (d * JP) / SK)) * 2) * 128 + t) * 16);
        const uint32_t rb = mapa(bar_recv, d);
        nsw_st_async_v4(mapa(recv + off, d), acc[8 * jp], acc[8 * jp + 1], acc[8 * jp + 2], acc[8 * jp + 3], rb);
        nsw_st_async_v4(mapa(recv + off + 128 * 16, d), acc[8 * jp + 4], acc[8 * jp + 5], acc[8 * jp + 6],
                        acc[8 * jp + 7], rb);
      }
    }
    mbar_wait_cluster(bar_recv, 0);
    if (stamp) dbg[cta * 4 + 2] = nsw_gt();
#pragma unroll
    for (int q = 0; q < SK - 1; ++q) {
#pragma unroll
      for (int jp = 0; jp < JP; ++jp) {
        if (jp >= plo && jp < phi && (KS == 1 || (jp & 1) == c)) {
          const uint32_t off = (uint32_t)((((q * NUM + (jp - plo)) * 2) * 128 + t) * 16);
          const float4 a = nsw_lds128(recv + off), b = nsw_lds128(recv + off + 128 * 16);
          acc[8 * jp] += a.x; acc[8 * jp + 1] += a.y; acc[8 * jp + 2] += a.z; acc[8 * jp + 3] += a.w;
          acc[8 * jp + 4] += b.x; acc[8 * jp + 5] += b.y; acc[8 * jp + 6] += b.z; acc[8 * jp + 7] += b.w;
        }
      }
    }
  }
  // this warpgroup's finished pairs: transposed into [token][64 rows] bf16 rows of the tile, then 16-byte pieces
  const uint32_t tb = base + C::TILE_OFF;
  const int w = t / 32, l = tid & 31;
  {
    const int q = l >> 3, i8 = l & 7;
#pragma unroll
    for (int jp = 0; jp < JP; ++jp) {
      if (jp >= plo && jp < phi && (KS == 1 || (jp & 1) == c)) {
        const int j = 2 * jp;
        const uint32_t addr = tb + (8 * (j - 2 * plo + (q >> 1)) + i8) * OP + (w * 16 + 8 * (q & 1)) * 2;
        nsw_stm_trans(addr, nsw_pack_bf16(acc[4 * j], acc[4 * j + 1]), nsw_pack_bf16(acc[4 * j + 2], acc[4 * j + 3]),
                      nsw_pack_bf16(acc[4 * j + 4], acc[4 * j + 5]), nsw_pack_bf16(acc[4 * j + 6], acc[4 * j + 7]));
      }
    }
  }
  asm volatile("bar.sync %0, 128;" :: "r"(3 + c) : "memory");
  const uint8_t* tile = smem_raw + (tb - smem_u32(smem_raw));
#pragma unroll
  for (int jp = 0; jp < JP; ++jp) {
    if (jp >= plo && jp < phi && (KS == 1 || (jp & 1) == c)) {
      const int tlo = 16 * jp, nt = min(16, M - tlo);  // 16 token rows of 128 B: 128 pieces, one per thread
      const int tr = t >> 3, c16 = t & 7;
      if (tr < nt) {
        const uint4 v = *reinterpret_cast<const uint4*>(tile + (tlo - 16 * plo + tr) * OP + c16 * 16);
        *reinterpret_cast<uint4*>(out + (size_t)(tlo + tr) * N + row0 + c16 * 8) = v;
      }
    }
  }
  if (stamp) dbg[cta * 4 + 3] = nsw_gt();
}

static PFN_cuTensorMapEncodeTiled_v12000 nsw_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

// query: 1 = check only (returns the number of clusters that fit at once, or 1 without clusters; <= 0: no)
template <int MT, int STAGES, int SK, int KS>
static int nsw_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
                        int flags, unsigned long long* dbg) {
  using C = NswCfg<MT, STAGES, SK, KS>;
  constexpr int SMEM = C::SMEM;
  auto kern = nsw_gemm<MT, STAGES, SK, KS>;
  static bool init = false;
  if (!init) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    init = true;
  }
  const int KC = K / 64;
  if (N % 64 != 0 || K % 64 != 0 || M < 1 || M > MT || KC < SK * KS) return -3;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(SK, N / 64, 1);
  cfg.blockDim = dim3((KS + 1) * 128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = SK;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  if (SK > 1) {
    cfg.attrs = at;
    cfg.numAttrs = 1;
  }
  if (query) {
    if (SK == 1) return 1;
    int ncl = 0;
    if (cudaOccupancyMaxActiveClusters(&ncl, kern, &cfg) != cudaSuccess) {
      cudaGetLastError();
      return -4;
    }
    return ncl;
  }
  CUtensorMap tm;
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)KC};
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)M, 1}, es[3] = {1, 1, 1};
  CUresult cr = nsw_get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tm, (const uint8_t*)wsw, (__nv_bfloat16*)out, M, N, KC, flags, dbg);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int nsw_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
            int flags, unsigned long long* dbg) {
  switch (cfg_id) {
    case 0: return nsw_launch_t<128, 8, 2, 1>(wsw, x, out, M, N, K, query, st, flags, dbg);
    case 1: return nsw_launch_t<128, 8, 3, 1>(wsw, x, out, M, N, K, query, st, flags, dbg);
    default: return -100;
  }
}
"""
NSW_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int nsw_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
            int flags, unsigned long long* dbg);
int64_t nswrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
               int64_t query, int64_t flags, c10::optional<torch::Tensor> dbg) {
  unsigned long long* d = dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr;
  int r = nsw_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)query,
                  at::cuda::getCurrentCUDAStream(), (int)flags, d);
  TORCH_CHECK(query || r == 0, "nsw gemm launch failed: ", r);
  return r;
}
"""
NSW_CFG = {(128, 8, 2, 1): 0, (128, 8, 3, 1): 1}
NSW_PLAN = {'qkv_gate': ((128, 8, 3, 1), 0), 'pooler': ((128, 8, 2, 1), 0)}
NSW_LO = 96
_nsw = None


def _build_nsw():
    global _nsw
    if _nsw is None:
        _nsw = load_inline(name="muse_nsw_6ecaf2e645", cpp_sources=NSW_CPP, cuda_sources=NSW_CU, functions=["nswrun"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--expt-relaxed-constexpr"])
    return _nsw


_prepare_nsw_base = prepare
_kernel_fn_nsw_base = kernel_fn


def prepare(weights):
    state = _prepare_nsw_base(weights)
    state["nsw"] = {}
    try:
        mod = _build_nsw()
    except Exception as e:  # no nsw module: these shapes keep their previous paths
        print("nsw module unavailable:", repr(e)[:300])
        return state
    for layer, (c, fl) in NSW_PLAN.items():
        n, k = weights[layer].shape
        p = state["packed"][layer]  # [N/64][K/64][64][64], 128B-swizzled tiles
        x = torch.zeros((c[0], k), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
        try:
            q = mod.nswrun(NSW_CFG[c], p, x, o, c[0], n, k, 1, fl, None)
            if q <= 0 or (c[2] > 1 and q < n // 64):  # every cluster resident at once, or not at all
                continue
            x.normal_()
            mod.nswrun(NSW_CFG[c], p, x, o, c[0], n, k, 0, fl, None)
            r = x.float() @ weights[layer].float().T
            ok = bool(((o.float() - r).norm() <= 1e-2 * r.norm()).item())
        except Exception as e:
            print("nsw trial launch failed:", repr(e)[:300])
            ok = False
        if ok:
            state["nsw"][layer] = (c, fl)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    m = x.shape[0]
    e = state.get("nsw", {}).get(cfg["layer"]) if NSW_LO < m <= 128 else None
    if e is not None and m <= e[0][0] and x.is_contiguous() and x.data_ptr() % 16 == 0:
        (c, fl), layer, n, k = e, cfg["layer"], cfg["n"], cfg["k"]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _nsw.nswrun(NSW_CFG[c], state["packed"][layer], x, out, m, n, k, 0, fl, None)
        return out
    return _kernel_fn_nsw_base(data, state)



# ---------------------------------------------------------------------------------------------------------------------
# cfsk (dev/wf3_qkvsk/cfsk_src.py): the C12b cflat kernel above (same packed copy, decode, stage layout, consumers,
# sentinel-armed L2 split-K slots and epilogue) with a work-centric K partition, for qkv_gate at m <= 32. The
# U = (N / 64) (K / 64) units (64 W rows x 64 k, tile-major) are cut into G contiguous ranges from a host-computed table
# passed as a kernel parameter (no device read before the first copy). A range covers at most two 64-row tiles: an
# optional first segment inside a tile (a helper partial, FP32, stored into L2 slot c) and an optional segment from a
# tile's first unit on (that tile's owner: its producer warpgroup polls the helper slots c + 1 .. c + nh, sums them and
# re-arms the sentinel; its consumer 0 adds them, scales the rows and stores BF16). The two consumer warpgroups' sums of
# a helper segment meet in shared memory (the consumer of its last stage stores the slot). Plans: m <= 16 stream-K over
# G = 132 CTAs (all SMs, 34-38 units each instead of the REG split's 42 / 44 on 108 CTAs), owner-ending ranges 3 units
# longer than the others (their helpers publish before the owner finishes), boundaries on even units (no half-empty
# 2-unit stage), 2-unit stages x 6; m = 17..32: the REG split (S = 3) with H = 40. No debug stamps are compiled in
# (the stamp branches in the stage loop cost 2-4 %). prepare() routes a shape here only after a query and one real
# launch checked against an FP32 product; a layer packed with 7-entry trailers uses a C12_TRE 7 build.
CFSK_CU = r"""#define SK_DBG_ON 0

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
                      uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

// K-major operand, 128B swizzle, 8-row atoms of 1024 B.
DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
// after fence.mbarrier_init the barrier itself needs no release (CUTLASS: cluster_arrive_relaxed)
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

#include <cudaTypedefs.h>
// trailer capacity: 3 escapes per block (16-byte trailer, the fast path) or 7 (32-byte trailer, for layers whose blocks
// overflow 3; a separate build of the same kernels)
#ifndef C12_TRE
#define C12_TRE 3
#endif
#define C12_BLK (1536 + (C12_TRE > 3 ? 32 : 16))
#ifndef C12_DBG
#define C12_DBG 0  // 1: keep the globaltimer stamps (dev timelines)
#endif
static PFN_cuTensorMapEncodeTiled_v12000 cf_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
// x [M][K] as [K / 64][M][64] BF16, 128B swizzle, box {64, M, 1}: one copy puts a 64-k chunk of the M real rows at
// rows 0..M-1 of a slot's [MT][64] x tile (the rows past M stay zero)
static int cf_xmap(CUtensorMap* tm, const void* x, int M, int K) {
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)}, gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)M, 1}, es[3] = {1, 1, 1};
  return (int)cf_get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t db);

template <> __device__ __forceinline__ void wgmma_rs<8>(float (&d)[4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

DEVI uint64_t cf_gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI float4 cf_ld_relaxed_v4(const float* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI void cf_st_relaxed_v4(float* p, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI bool cf_pending(const float4& v) {
  return (__float_as_uint(v.x) == 0xFFFFFFFFu) | (__float_as_uint(v.y) == 0xFFFFFFFFu) |
         (__float_as_uint(v.z) == 0xFFFFFFFFu) | (__float_as_uint(v.w) == 0xFFFFFFFFu);
}
DEVI uint4 cf_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

// C12b decode of one k16 step of a lane's A fragment (8 weights): m0, m1 = its byte-plane words, e = its exponent word
DEVI uint32_t c12_pair(uint32_t m, uint32_t sel, uint32_t er) { return __byte_perm(m, 0x40404040u, sel) | (er & 0x87008700u); }
DEVI void c12_step(uint32_t (&a)[4], uint32_t m0, uint32_t m1, uint32_t e) {
  a[0] = c12_pair(m0, 0x4140, e);
  a[1] = c12_pair(m0, 0x4342, e << 4);
  a[2] = c12_pair(m1, 0x4140, e << 8);
  a[3] = c12_pair(m1, 0x4342, __funnelshift_l(e, e, 12));
}
// escape entry v = w' bits << 16 | lane << 5 | k16 step << 3 | pair << 1 | half: the lane holding it overwrites the half
DEVI void c12_patch(uint32_t (&a)[4][4], uint32_t v, int l) {
  // branch-free (predicated selects): the lane test would otherwise be a divergent branch
  const uint32_t idx = (((v >> 5) & 31u) == (uint32_t)l) ? ((v >> 1) & 15u) : 16u, sh = (v & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), val = (v >> 16) << sh;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      a[kk][j] = idx == (uint32_t)(kk * 4 + j) ? (a[kk][j] & keep) | val : a[kk][j];
}
// a lane's 4 k16 steps of one 16-row block at shared address blk, without the escapes (the trailer is returned)
DEVI uint4 c12_block_raw(uint32_t (&a)[4][4], uint32_t blk, int l) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
  const uint4 tr = cf_lds128(blk + 1536);
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  return tr;
}
// a lane's 4 k16 steps of one 16-row block at shared address blk; valid: the block holds packed data (a short stage's
// unused slots decode to finite values from any bytes, but their trailers must not be applied: garbage could be a NaN)
DEVI void c12_block(uint32_t (&a)[4][4], uint32_t blk, int l, bool valid = true) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
#ifdef CF_NOPATCH
  const uint4 tr = make_uint4(0u, 0u, 0u, 0u);
#else
  const uint4 tr = cf_lds128(blk + 1536);
#endif
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  if (__any_sync(0xFFFFFFFFu, valid && tr.x != 0u)) {  // warp-uniform (all lanes read the same trailer), rare
    c12_patch(a, tr.y, l);
    if (tr.x > 1) c12_patch(a, tr.z, l);
    if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
    if (tr.x > 3) {
      const uint4 t2 = cf_lds128(blk + 1552);
      c12_patch(a, t2.x, l);
      if (tr.x > 4) c12_patch(a, t2.y, l);
      if (tr.x > 5) c12_patch(a, t2.z, l);
      if (tr.x > 6) c12_patch(a, t2.w, l);
    }
#endif
  }
}

// prepare-time check: decode a packed layer back to BF16 [N][K] with the kernels' own decode
__global__ void c12_decode_k(const uint8_t* __restrict__ cw, const float* __restrict__ scl, __nv_bfloat16* __restrict__ out,
                             int KC, int RB) {
  const int u = blockIdx.x, t = u / KC, kc = u % KC;  // u: (row block, chunk)
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const uint8_t* blk = cw + ((size_t)u * (RB / 16) + w) * C12_BLK;
  uint32_t a[4][4];
  {
    const uint4 ml = *reinterpret_cast<const uint4*>(blk + l * 16), mh = *reinterpret_cast<const uint4*>(blk + 512 + l * 16),
                ev = *reinterpret_cast<const uint4*>(blk + 1024 + l * 16), tr = *reinterpret_cast<const uint4*>(blk + 1536);
    c12_step(a[0], ml.x, ml.y, ev.x);
    c12_step(a[1], ml.z, ml.w, ev.y);
    c12_step(a[2], mh.x, mh.y, ev.z);
    c12_step(a[3], mh.z, mh.w, ev.w);
    if (tr.x) {
      c12_patch(a, tr.y, l);
      if (tr.x > 1) c12_patch(a, tr.z, l);
      if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
      const uint4 t2 = *reinterpret_cast<const uint4*>(blk + 1552);
      if (tr.x > 3) c12_patch(a, t2.x, l);
      if (tr.x > 4) c12_patch(a, t2.y, l);
      if (tr.x > 5) c12_patch(a, t2.z, l);
      if (tr.x > 6) c12_patch(a, t2.w, l);
#endif
    }
  }
  const int K = KC * 64;
  const int r0 = t * RB + w * 16 + l / 4;
  const float s0 = scl[r0], s1 = scl[r0 + 8];
  for (int kk = 0; kk < 4; ++kk) {
    const int k0 = kc * 64 + kk * 16 + (l % 4) * 2;
    for (int j = 0; j < 4; ++j) {
      const int r = r0 + (j & 1) * 8, k = k0 + (j >> 1) * 8;
      const float sc = (j & 1) ? s1 : s0;
      __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&a[kk][j]);
      out[(size_t)r * K + k] = __float2bfloat16_rn(__bfloat162float(v.x) * sc);
      out[(size_t)r * K + k + 1] = __float2bfloat16_rn(__bfloat162float(v.y) * sc);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// cflat: wf_smallm's flat kernel (64-row tiles, REG split K: grid (N / 64, S), the owner kz = 0 takes units
// [0, KC - (S - 1) H) of tile t, helper kz takes [KC - (S - kz) H, KC - (S - kz - 1) H) and leaves its FP32 partial in
// a sentinel-armed L2 slot that the owner's producer polls) with the wgmma A operand decoded from the packed stage into
// registers (RS). NCW consumer warpgroups take the stages in turn (slot s belongs to consumer s % NCW, so no consumer
// can wait two phases ahead on a slot). Stage = [x: CPS x [MT][64] BF16, 128B-swizzled][W: CPS units x 4 blocks].
// XT: x by TMA (one copy per 64-k chunk of the M real rows; the consumers zero the rows past M once) instead of cp.async
// by the 128 producer threads (rows past M zero-filled).
template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
__global__ void __launch_bounds__(128 * (1 + NCW), 1)
cflat_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
           float* __restrict__ ws, const float* __restrict__ scl, int M, int N, int LKC, int S, int H,
           unsigned long long* dbg, const __grid_constant__ CUtensorMap tmx) {
#if !C12_DBG
  dbg = nullptr;  // timestamps compiled out: their branches cost 2-4 % on H200 even with a null pointer
#endif
  static_assert(STAGES % NCW == 0, "STAGES must be a multiple of NCW");
  constexpr int UB = 4 * C12_BLK;  // packed bytes per unit (64 rows x 64 k)
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;  // x tiles first: 1024-aligned
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;  // float4 fragment groups per thread
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int CMB_OFF = STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES;  // second consumer's accumulators
  constexpr int ZB_OFF = ((CMB_OFF + (NCW > 1 ? PSUM_BYTES : 0) + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;  // MT x 64 zero bf16 (x tile of the unused chunk slots)
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  const int t = blockIdx.x, kz = blockIdx.y;
  const int c = t * S + kz;
  const int u0 = (t << LKC) + (kz == 0 ? 0 : KC - (S - kz) * H);
  const int u1 = (t << LKC) + KC - (S - 1 - kz) * H;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      // XT: the expect_tx arrival only; else also the 128 x-loading threads (cp.async noinc)
      mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
      mbar_init(bar_empty + 8 * s, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#ifdef CF_EARLY
    // the first stages' copies before the CTA-wide sync (the other threads' prologue overlaps their latency)
    {
      int u = u0, kc = u0 & (KC - 1);
      for (int it = 0; it < STAGES && u < u1; ++it) {
        const int n = min(min(CPS, KC - kc), u1 - u);
        const uint32_t fb = bar_full + 8 * it, sx = base + it * STAGE_BYTES;
        if constexpr (XT) {
          mbar_expect_tx(fb, n * (UB + M * 128));
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
          for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, n * UB);
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
        }
        u += n;
        kc += n;
        if (kc == KC) kc = 0;
      }
    }
#endif
  }
  __syncthreads();

  if (wg == 0) {
    const uint64_t pw = 0x12F0000000000000ull;  // L2 evict-first (cute TMA::CacheHintSm90)
    int u = u0, kc = u0 & (KC - 1);
    int s = 0, ph = 0, it = 0;
    while (u < u1) {
      const int n = min(min(CPS, KC - kc), u1 - u);
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sx = base + s * STAGE_BYTES;
#ifdef CF_EARLY
      if (tid == 0 && it >= STAGES) {
#else
      if (tid == 0) {
#endif
        if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
        if constexpr (XT) {
          // x: one TMA copy per 64-k chunk of the M real rows (L2 evict-last: every tile reads it)
          mbar_expect_tx(fb, n * (UB + M * 128));
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
          for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, n * UB);
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
        }
      }
      if constexpr (!XT) {
        for (int e = tid; e < n * MT * 8; e += 128) {
          const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
          const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
          const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      }
      u += n;
      kc += n;
      if (kc == KC) kc = 0;
      ++it;
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
    if (kz == 0 && S > 1) {
      // owner: the helper partials (poll, sum, re-arm) into psum
      const int nh = S - 1;
      float4 sum[F4];
#pragma unroll
      for (int i = 0; i < F4; ++i) sum[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
                                      __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
      for (int h0 = 1; h0 <= nh; h0 += HB) {
        float4 v[HB][F4];
        uint32_t need = 0;
#pragma unroll
        for (int hb = 0; hb < HB; ++hb)
          if (h0 + hb <= nh) need |= ((1u << F4) - 1u) << (hb * F4);
        while (need) {
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i)
              if (need & (1u << (hb * F4 + i)))
                v[hb][i] = cf_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4);
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i) {
              const uint32_t bit = 1u << (hb * F4 + i);
              if ((need & bit) && !cf_pending(v[hb][i])) {
                need &= ~bit;
                sum[i].x += v[hb][i].x; sum[i].y += v[hb][i].y; sum[i].z += v[hb][i].z; sum[i].w += v[hb][i].w;
                cf_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4, sent);
              }
            }
        }
      }
#pragma unroll
      for (int i = 0; i < F4; ++i) psum[i * 128 + tid] = sum[i];
      if (dbg && tid == 0) dbg[c * 8 + 4] = cf_gtimer();
      named_bar(2, 256);
    }
  } else {
    const int cw_id = wg - 1;
    const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
    const int r = w * 16 + l / 4;
    float s0 = 0.f, s1 = 0.f;
    if (cw_id == 0 && kz == 0) { s0 = scl[t * 64 + r]; s1 = scl[t * 64 + r + 8]; }  // row scales, early
    for (int i = tid - 128; i < MT * 8; i += 128 * NCW) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (XT) {
      // the x rows past M of every slot: zero once (the producer's copies hold only the M real rows)
      for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 128 * NCW) {
        const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
        const int ss = sj / CPS, j = sj - ss * CPS;
        *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 128 * NCW);
    float acc[NACC][MT / 2];
#pragma unroll
    for (int a = 0; a < NACC; ++a)
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
    const int nit = (u1 - u0 + CPS - 1) / CPS;
    for (int it = cw_id; it < nit; it += NCW) {
      const int s = it % STAGES, ph = (it / STAGES) & 1;
      const int n = min(CPS, u1 - u0 - it * CPS);
      mbar_wait(bar_full + 8 * s, ph);
      if (dbg && tid == 128 && it == 0) dbg[c * 8 + 1] = cf_gtimer();
      const uint32_t sx = base + s * STAGE_BYTES;
      const uint32_t sw = sx + X_BYTES;
      // a short stage (n < CPS units) decodes whatever the unused slots hold (any bytes decode to finite values) and
      // multiplies it by the zero x tile: no divergent path around the wgmmas
#pragma unroll
      for (int j = 0; j < CPS; ++j) {
        uint32_t a[4][4];
        c12_block(a, sw + j * UB + w * C12_BLK, l, j < n);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
          wgmma_rs<MT>(acc[(j * 4 + kk) % NACC], a[kk], db);
        }
      }
      wgmma_commit();
      wgmma_wait<0>();
      if (ct == 0) mbar_arrive(bar_empty + 8 * s);
    }
#pragma unroll
    for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
    for (int a = 1; a < NACC; ++a)
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
    if (NCW > 1) {
      float4* cmb = reinterpret_cast<float4*>(base_ptr + CMB_OFF);
      if (cw_id == 1) {
#pragma unroll
        for (int i = 0; i < F4; ++i) cmb[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
      }
      named_bar(4, 256);
      if (cw_id == 0) {
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          const float4 p = cmb[i * 128 + ct];
          acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
        }
      }
    }
    if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
    if (cw_id != 0) {
    } else if (kz != 0) {
      // helper partial -> slot c (fragment order, 16-byte stores)
      float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
      for (int i = 0; i < F4; ++i)
        cf_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
    } else {
      if (S > 1) {
        named_bar(2, 256);  // psum: the helper partials
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          const float4 p = psum[i * 128 + ct];
          acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
        }
      }
      // row scales, transpose through smem, coalesced BF16 stores
#pragma unroll
      for (int i = 0; i < MT / 8; ++i) {
        const int tk = i * 8 + (l % 4) * 2;
        red[tk * PITCH + r] = acc[0][4 * i + 0] * s0;
        red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1] * s0;
        red[tk * PITCH + r + 8] = acc[0][4 * i + 2] * s1;
        red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3] * s1;
      }
      named_bar(5, 128);
      const int mvalid = M < MT ? M : MT;
      for (int i = ct; i < mvalid * 16; i += 128) {
        const int tt = i >> 4, r4 = (i & 15) * 4;
        const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
        __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
        uint2 pk;
        pk.x = *reinterpret_cast<uint32_t*>(&lo);
        pk.y = *reinterpret_cast<uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(out + (size_t)tt * N + t * 64 + r4) = pk;
      }
    }
    if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
  }
}

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
static int cflat_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
                          int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 * (NCW > 1 ? 2 : 1) + 1023) / 1024) * 1024 +
                       MT * 128 + STAGES * 16;
  auto kern = cflat_gemm<MT, CPS, STAGES, NACC, HB, NCW, XT>;
  static int per_sm = -1;
  if (per_sm < 0) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    int dev = 0, nsm = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 128 * (1 + NCW), SMEM);
    per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;
  if (S < 1 || (S - 1) * H >= KC || (S > 1 && H < 1)) return -4;
  const int G = (N / 64) * S;
  if (G > per_sm) return query ? 0 : -8;  // owners spin on helpers: the whole grid must be resident
  if (query) return G;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<dim3(N / 64, S), 128 * (1 + NCW), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out,
                                                       ws, scl, M, N, LKC, S, H, dbg, tmx);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

// ---------------------------------------------------------------------------------------------------------------------
// cmms: no split K. CTA = RB rows over all of K (grid N / RB); the producer warpgroup bulk-copies the packed stage
// (CPS chunks of RB / 16 blocks) and the x tiles (cp.async by 128 threads, or TMA: XT); NW consumer warps each take BPW
// (chunk, 16-row block) pairs of every stage, always the same 16-row block (warp % RT): decode, ldmatrix B per k16
// step, mma.sync m16n8k16 per token tile. Warp partials meet in smem at the end, where the row scales are applied.
DEVI void cm_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DEVI void cm_mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int MT, int RB, int CPS, int STAGES, int NW, bool XT>
__global__ void __launch_bounds__(32 * (NW + 4), 1)
cmms_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
          const float* __restrict__ scl, int M, int N, int KC, unsigned long long* dbg,
          const __grid_constant__ CUtensorMap tmx) {
#if !C12_DBG
  dbg = nullptr;  // timestamps compiled out: their branches cost 2-4 % on H200 even with a null pointer
#endif
  constexpr int RT = RB / 16;
  constexpr int NTT = MT / 8;
  constexpr int X_BYTES = CPS * MT * 128;  // [chunk][token][64 k], 16-byte chunks XOR-swizzled by token & 7
  constexpr int W_BYTES = CPS * RT * C12_BLK;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int NB = CPS * RT;
  constexpr int NT = 32 * (NW + 4);
  static_assert(NW % RT == 0 && NB % NW == 0, "warps must split the stage's blocks evenly, one row block each");
  constexpr int BPW = NB / NW;
  constexpr int JS = NW / RT;  // chunk stride between a warp's blocks
  constexpr int RP = MT + 1;
  constexpr int RED_BYTES = NW * 16 * RP * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SCS_OFF = (MAIN_BYTES + 15) / 16 * 16;  // row scales (RB)
  constexpr int BAR_OFF = (SCS_OFF + RB * 4 + 15) / 16 * 16;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  float* scs = reinterpret_cast<float*>(base_ptr + SCS_OFF);
  const int tid = threadIdx.x, warp = tid / 32, l = tid & 31;
  const int rb = blockIdx.x, row0 = rb * RB;
  const int nk = KC / CPS;
  const int K = KC * 64;

  if (dbg && tid == 0) dbg[rb * 8] = cf_gtimer();
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
      mbar_init(bar_empty + 8 * s, NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp >= NW) {
    // producer warpgroup: thread 0 bulk-copies the weight stage (and x, XT); else all 128 threads cp.async x
    const int pt = tid - 32 * NW;
    const uint64_t pw = 0x12F0000000000000ull;
    const uint8_t* wbase = cw + (size_t)rb * KC * RT * C12_BLK;
    const float sc = (pt < RB) ? scl[row0 + pt] : 0.f;  // stored after the loop: its latency hides behind the stream
    for (int it = 0; it < nk; ++it) {
      const int s = it % STAGES;
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sx = base + s * STAGE_BYTES;
      const int kc = it * CPS;
      if (pt == 0) {
        if (dbg && it == 0) dbg[rb * 8 + 3] = cf_gtimer();
        if constexpr (XT) {
          mbar_expect_tx(fb, W_BYTES + CPS * M * 128);
          bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
          for (int j = 0; j < CPS; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, W_BYTES);
          bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
        }
      }
      if constexpr (!XT) {
        for (int e = pt; e < CPS * MT * 8; e += 128) {
          const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
          const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
          const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      }
    }
    if (pt < RB) scs[pt] = sc;
    named_bar(1, NT);  // consumers: stages done
    named_bar(2, NT);  // consumers: partials in smem; producer: row scales in smem
  } else {
    float acc[NTT][4];
#pragma unroll
    for (int t = 0; t < NTT; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
    const int rt = warp % RT, jw = warp / RT;
    const int btok = l & 7, bhalf = (l >> 3) & 1;
    if constexpr (XT) {
      for (int i = tid; i < STAGES * CPS * (MT - M) * 8; i += 32 * NW) {
        const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
        const int ss = sj / CPS, j = sj - ss * CPS;
        *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
      named_bar(3, 32 * NW);
    }
    for (int it = 0; it < nk; ++it) {
      const int s = it % STAGES;
      mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
      if (dbg && it == 0 && tid == 0) dbg[rb * 8 + 1] = cf_gtimer();
      const uint32_t sx = base + s * STAGE_BYTES;
      const uint32_t sw = sx + X_BYTES;
#pragma unroll
      for (int i = 0; i < BPW; ++i) {
        const int j = jw + i * JS;
        // B fragments first: the (rarely taken) escape patch below is a scheduling barrier
        uint32_t b[4][NTT][2];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int t = 0; t < NTT; ++t)
            cm_ldsm_x2(b[kk][t], sx + j * MT * 128 + (t * 8 + btok) * 128 + (((2 * kk + bhalf) ^ btok) << 4));
        uint32_t a[4][4];
#if C12_TRE > 3
        const uint32_t blk = sw + (j * RT + rt) * C12_BLK;
        const uint4 tr = c12_block_raw(a, blk, l);
#else
        const uint4 tr = c12_block_raw(a, sw + (j * RT + rt) * C12_BLK, l);
#endif
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int t = 0; t < NTT; ++t) cm_mma(acc[t], a[kk], b[kk][t]);
        // escapes (warp-uniform, rare), off the critical path: the main mmas used the placeholder 2.0, so add
        // x * (-2) and x * w' with fragments that are zero except at the escape (both products exact)
        if (__any_sync(0xFFFFFFFFu, tr.x != 0u)) {
#if C12_TRE > 3
          const uint4 t2 = cf_lds128(blk + 1552);
          for (int q = 0; q < (int)tr.x && q < C12_TRE; ++q) {
            const uint32_t v = q == 0 ? tr.y : q == 1 ? tr.z : q == 2 ? tr.w : q == 3 ? t2.x : q == 4 ? t2.y : q == 5 ? t2.z : t2.w;
#else
          for (int q = 0; q < (int)tr.x; ++q) {
            const uint32_t v = q == 0 ? tr.y : (q == 1 ? tr.z : tr.w);
#endif
            const bool mine = ((v >> 5) & 31u) == (uint32_t)l;
            const uint32_t kq = (v >> 3) & 3u, jq = (v >> 1) & 3u, sh = (v & 1u) * 16u;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              if (kq != (uint32_t)kk) continue;  // warp-uniform
              uint32_t an[4], ap[4];
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) {
                const bool hit = mine && jq == (uint32_t)jj;
                an[jj] = hit ? (0xC000u << sh) : 0u;           // -2.0
                ap[jj] = hit ? ((v >> 16) << sh) : 0u;         // w'
              }
#pragma unroll
              for (int t = 0; t < NTT; ++t) {
                cm_mma(acc[t], an, b[kk][t]);
                cm_mma(acc[t], ap, b[kk][t]);
              }
            }
          }
        }
      }
      __syncwarp();
      if (l == 0) mbar_arrive(bar_empty + 8 * s);
    }
    if (dbg && tid == 0) dbg[rb * 8 + 2] = cf_gtimer();
    float* red = reinterpret_cast<float*>(base_ptr);
    named_bar(1, NT);  // all stages consumed (the partials overwrite them)
#pragma unroll
    for (int t = 0; t < NTT; ++t) {
      const int rr = l / 4, tt = t * 8 + 2 * (l % 4);
      float* p = red + (warp * 16 + rr) * RP + tt;
      p[0] = acc[t][0];
      p[1] = acc[t][1];
      p[8 * RP] = acc[t][2];
      p[8 * RP + 1] = acc[t][3];
    }
    named_bar(2, NT);
  }
  // all threads: sum the warp partials of each (row, token), row scale, BF16 store
  {
    const float* red = reinterpret_cast<const float*>(base_ptr);
    for (int i = tid; i < RB * M; i += NT) {
      const int rr = i % RB, tt = i / RB, r16 = rr & 15, rtt = rr >> 4;
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < JS; ++q) v += red[((q * RT + rtt) * 16 + r16) * RP + tt];
      out[(size_t)tt * N + row0 + rr] = __float2bfloat16_rn(v * scs[rr]);
    }
  }
  if (dbg && tid == 0) dbg[rb * 8 + 6] = cf_gtimer();
}

template <int MT, int RB, int CPS, int STAGES, int NW, bool XT>
static int cmms_launch_t(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
                         unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int RT = RB / 16;
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * RT * C12_BLK + 1023) / 1024 * 1024;
  constexpr int RED_BYTES = NW * 16 * (MT + 1) * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SMEM = 1024 + ((MAIN_BYTES + 15) / 16 * 16 + RB * 4 + 15) / 16 * 16 + STAGES * 16;
  auto kern = cmms_gemm<MT, RB, CPS, STAGES, NW, XT>;
  static bool init = false;
  if (!init) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    init = true;
  }
  if (M < 1 || M > MT || N % RB != 0 || K % 64 != 0 || (K / 64) % CPS != 0) return -3;
  if (query) return N / RB;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<N / RB, 32 * (NW + 4), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, scl, M, N,
                                           K / 64, dbg, tmx);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

void c12_decode(const void* cw, const float* scl, void* out, int N, int K, int RB, cudaStream_t st) {
  const int KC = K / 64;
  c12_decode_k<<<(N / RB) * KC, 2 * RB, 0, st>>>((const uint8_t*)cw, scl, (__nv_bfloat16*)out, KC, RB);
}
int cflat_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
              int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {

    default: return -100;
  }
}
int cmms_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
             unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {

    default: return -100;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// cbig: 128-row tiles for the wide token counts (wgmma m64nMTk16 RS, MT = 64 / 128). Two consumer warpgroups decode
// rows 0-63 and 64-127 of every stage (the halves are units of 64-row tiles 2T and 2T + 1 of the packed layout, one
// bulk copy each); x by TMA. Grid (N / 128, S): CTA (T, kz) takes chunks [kz KC / S, (kz + 1) KC / S). Split-K
// partials meet by reduce-scatter: slice z = consumer warps [z 8 / S, (z + 1) 8 / S) (16 rows each); every CTA writes
// the slices it does not own to its sentinel-armed L2 slot, then all 384 threads poll, sum and re-arm the S - 1 peers'
// copies of its own slice, which its slice warps scale and store.
template <int MT, int CPS, int STAGES>
__global__ void __launch_bounds__(384, 1)
cbig_gemm(const uint8_t* __restrict__ cw, __nv_bfloat16* __restrict__ out, float* __restrict__ ws,
          const float* __restrict__ scl, int M, int N, int KC, int S, unsigned long long* dbg,
          const __grid_constant__ CUtensorMap tmx) {
  constexpr int UB = 4 * C12_BLK;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = 2 * CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int F4 = MT / 8;          // float4 accumulator groups per thread
  constexpr int RP = 17;              // transpose pitch (floats per token row of a warp's 16 rows)
  constexpr int ZB_OFF = STAGES * STAGE_BYTES;
  constexpr int BAR_OFF = ZB_OFF + MT * 128;
  static_assert(MT * 68 * 4 + 8 * F4 * 32 * 16 <= STAGES * STAGE_BYTES, "epilogue buffers reuse the stages");
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, wg = tid >> 7;
  const int T = blockIdx.x, kz = blockIdx.y, c = T * S + kz;
  const int k0 = (kz * KC) / S, k1 = ((kz + 1) * KC) / S;
  const int nit = (k1 - k0 + CPS - 1) / CPS;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, 1);
      mbar_init(bar_empty + 8 * s, 2);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
  const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
  const int gw = wg >= 1 ? (wg - 1) * 4 + w : -1;  // consumer warp: rows gw * 16 .. + 15 of the tile
  float s0 = 0.f, s1 = 0.f;
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pw = 0x12F0000000000000ull;
      for (int it = 0; it < nit; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
        const uint32_t fb = bar_full + 8 * s;
        const uint32_t sx = base + s * STAGE_BYTES;
        const int kc = k0 + it * CPS, n = min(CPS, k1 - kc);
        if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
        mbar_expect_tx(fb, n * (2 * UB + M * 128));
        bulk_load(sx + X_BYTES, cw + ((size_t)(2 * T) * KC + kc) * UB, n * UB, fb, pw);
        bulk_load(sx + X_BYTES + CPS * UB, cw + ((size_t)(2 * T + 1) * KC + kc) * UB, n * UB, fb, pw);
        for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
      }
    }
  } else {
    const int h = wg - 1;
    const int r = gw * 16 + l / 4;
    s0 = scl[T * 128 + r];
    s1 = scl[T * 128 + r + 8];
    for (int i = tid - 128; i < MT * 8; i += 256) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 256) {
      const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
      const int ss = sj / CPS, j = sj - ss * CPS;
      *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 256);
    // software pipeline: unit 0 of stage it + 1 is decoded (into the other register set) while stage it's wgmmas run
    auto wsrc = [&](int it) { return base + (it % STAGES) * STAGE_BYTES + X_BYTES + h * CPS * UB + w * C12_BLK; };
    auto nof = [&](int it) { return min(CPS, k1 - k0 - it * CPS); };
    auto body = [&](int it, uint32_t (&ac)[4][4], uint32_t (&anx)[4][4]) {
      const int s = it % STAGES, n = nof(it);
      const uint32_t sx = base + s * STAGE_BYTES;
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, ac[kk], make_desc(sx + kk * 32));
#pragma unroll
      for (int j = 1; j < CPS; ++j) {
        uint32_t a[4][4];
        c12_block(a, wsrc(it) + j * UB, l, j < n);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, a[kk], make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32));
      }
      wgmma_commit();
      if (it + 1 < nit) {
        mbar_wait(bar_full + 8 * ((it + 1) % STAGES), ((it + 1) / STAGES) & 1);
        c12_block(anx, wsrc(it + 1), l, true);
      }
      wgmma_wait<0>();
      if (ct == 0) mbar_arrive(bar_empty + 8 * s);
    };
    uint32_t ae[4][4], ao[4][4];
    mbar_wait(bar_full, 0);
    if (dbg && tid == 128) dbg[c * 8 + 1] = cf_gtimer();
    c12_block(ae, wsrc(0), l, true);
    for (int it = 0; it < nit; it += 2) {
      body(it, ae, ao);
      if (it + 1 < nit) body(it + 1, ao, ae);
    }
    fence_regs(acc);
    if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
  }
  const int spw = 8 / S;                       // warps per slice
  const bool mine = gw >= 0 && gw / spw == kz;  // this warp's rows are this CTA's slice
  __syncthreads();  // all stages consumed: the epilogue buffers reuse them
  if (dbg && tid == 128) dbg[c * 8 + 4] = cf_gtimer();
  float4* part = reinterpret_cast<float4*>(base_ptr);                    // [8 warps][F4][32]: my partials
  float* red = reinterpret_cast<float*>(base_ptr + 8 * F4 * 32 * 16);    // [8 warps][MT tokens][RP]
  if (gw >= 0 && S > 1) {
#pragma unroll
    for (int i = 0; i < F4; ++i) part[(gw * F4 + i) * 32 + l] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
  }
  if (S > 1) {
    // the S CTAs of the tile form one cluster: each keeps its partials in its own shared memory, and the slice
    // warps sum their peers' copies of their rows over DSMEM
    cluster_sync();
    if (dbg && tid == 128) dbg[c * 8 + 5] = cf_gtimer();
    if (mine) {
      const uint32_t mine_addr = smem_u32(part + gw * F4 * 32 + l);
      for (int zz = 0; zz < S; ++zz) {
        if (zz == kz) continue;
        const uint32_t pa = mapa(mine_addr, (uint32_t)zz);
        float4 v[F4];
#pragma unroll
        for (int i = 0; i < F4; ++i) v[i] = ld_dsmem_v4(pa + i * 32 * 16);
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          acc[4 * i] += v[i].x; acc[4 * i + 1] += v[i].y; acc[4 * i + 2] += v[i].z; acc[4 * i + 3] += v[i].w;
        }
      }
    }
    cluster_sync();  // no CTA leaves while a peer may still read its shared memory
    if (dbg && tid == 128) dbg[c * 8 + 7] = cf_gtimer();
  }
  // epilogue: scaled BF16 pairs (row g, row g + 8) of my slice's warps into the CTA tile ot [token][68 words] (word
  // gw * 8 + g of a token row; the pitch spreads the 4 token pairs a warp writes over the banks), then every thread
  // stores 4-row (8-byte) pieces of token rows: a warp writes 256 / S contiguous bytes per token
  uint32_t* ot = reinterpret_cast<uint32_t*>(red);
  if (mine) {
    const int g = l / 4, q2 = (l % 4) * 2;
#pragma unroll
    for (int i = 0; i < F4; ++i) {
      const int tk = i * 8 + q2;
      __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[4 * i] * s0, acc[4 * i + 2] * s1);
      __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[4 * i + 1] * s0, acc[4 * i + 3] * s1);
      ot[tk * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v0);
      ot[(tk + 1) * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v1);
    }
  }
  __syncthreads();
  {
    const int lpt = 32 / S;  // 4-row pieces per token in my slice
    for (int it = tid; it < M * lpt; it += 384) {
      const int tk = it / lpt, li = it - tk * lpt;
      const int rr4 = kz * lpt + li;  // 4-row group within the tile
      const int gwq = rr4 >> 2, sub = rr4 & 3;
      const uint4 v = *reinterpret_cast<const uint4*>(ot + tk * 68 + gwq * 8 + (sub & 1) * 4);
      const uint32_t sel = (sub >> 1) ? 0x7632u : 0x5410u;  // the hi or lo halves (rows + 8 or rows)
      uint2 pk;
      pk.x = __byte_perm(v.x, v.y, sel);
      pk.y = __byte_perm(v.z, v.w, sel);
      *reinterpret_cast<uint2*>(out + (size_t)tk * N + T * 128 + rr4 * 4) = pk;
    }
  }
  if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
}

template <int MT, int CPS, int STAGES>
static int cbig_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
                         int S, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + 2 * CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + STAGES * STAGE_BYTES + MT * 128 + STAGES * 16;
  auto kern = cbig_gemm<MT, CPS, STAGES>;
  static int per_sm = -1;
  if (per_sm < 0) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    int dev = 0, nsm = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 384, SMEM);
    per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 128 != 0 || K % 64 != 0) return -3;
  if (S < 1 || S > 8 || 8 % S != 0 || (K / 64) < S) return -4;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (!query && cf_xmap(&tmx, x, M, K) != 0) return -9;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 128, S);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;  // the S CTAs of a tile: one cluster (DSMEM reduce-scatter)
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  if (query) {
    if (S == 1) return N / 128;
    int nc = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
    if (e != cudaSuccess) { cudaGetLastError(); return 0; }
    return nc > 0 ? N / 128 * S : 0;
  }
  (void)per_sm;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)cw, (__nv_bfloat16*)out, ws, scl, M, N, K / 64, S, dbg, tmx);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}
int cbig_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
             int S, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {

    default: return -100;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// cfsk: stream-K partition (see the module docstring). e[c] = b_c | nh_c << 16 (nh_c: helpers of the tile c owns), e[G] = U.
#ifndef SK_MAXG
#define SK_MAXG 136
#endif
#ifndef PNS
#define PNS 128
#endif
#ifndef SK_DBG_ON
#define SK_DBG_ON 1
#endif
struct SkPart { uint32_t e[SK_MAXG + 1]; };
DEVI void sk_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

// POLL: 0 every producer thread polls its words of all helper slots from its last issue on; 1: the same with a
// __nanosleep(PNS) between rounds; 2: first the slots' first words only (one load per warp and slot: the helpers are
// still running), then the full poll; 3: the full poll from the time the own consumers released the last-but-one stage
template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT, int POLL, int MINB>
__global__ void __launch_bounds__(128 * (1 + NCW), MINB)
cfsk_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
          float* __restrict__ ws, const float* __restrict__ scl, int M, int N, int LKC, unsigned long long* dbg,
          const __grid_constant__ CUtensorMap tmx, const __grid_constant__ SkPart part) {
  static_assert(STAGES % NCW == 0, "STAGES must be a multiple of NCW");
  static_assert(NCW == 1 || NCW == 2, "one or two consumer warpgroups");
  constexpr int UB = 4 * C12_BLK;  // packed bytes per unit (64 rows x 64 k)
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int CMB_OFF = STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES;   // consumer 1's owner-segment accumulators
  constexpr int CMBH_OFF = CMB_OFF + (NCW > 1 ? PSUM_BYTES : 0);           // the helper segment's other consumer copy
  constexpr int ZB_OFF = ((CMBH_OFF + (NCW > 1 ? PSUM_BYTES : 0) + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  const int c = blockIdx.x;
  const uint32_t e0 = part.e[c], e1 = part.e[c + 1];
  const int u0 = (int)(e0 & 0xFFFFu), u1 = (int)(e1 & 0xFFFFu), nh = (int)(e0 >> 16);
  const int kcA = u0 & (KC - 1), tA = u0 >> LKC;
  const int endA = min(u1, (tA + 1) << LKC);
  const int lenH = kcA ? endA - u0 : 0;                 // helper segment (first), when u0 is inside a tile
  const bool hasO = (kcA == 0) || (u1 > endA);          // owner segment (last)
  const int tO = kcA == 0 ? tA : tA + 1;
  const int nH = (lenH + CPS - 1) / CPS;
  const int lenO = u1 - u0 - lenH;
  const int nit = nH + (lenO + CPS - 1) / CPS;
  if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 0] = cf_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
      mbar_init(bar_empty + 8 * s, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (wg == 0) {
    const uint64_t pw = 0x12F0000000000000ull;
    int u = u0, kc = kcA;
    int s = 0, ph = 0, it = 0;
    while (u < u1) {
      const int n = min(min(CPS, KC - kc), u1 - u);
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sx = base + s * STAGE_BYTES;
      if (tid == 0) {
        if (SK_DBG_ON && dbg && it == 0) dbg[c * 16 + 3] = cf_gtimer();
        if constexpr (XT) {
          mbar_expect_tx(fb, n * (UB + M * 128));
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
          for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, n * UB);
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
        }
      }
      if constexpr (!XT) {
        for (int e = tid; e < n * MT * 8; e += 128) {
          const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
          const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
          const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      }
      u += n;
      kc += n;
      if (kc == KC) kc = 0;
      ++it;
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
    if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 7] = cf_gtimer();
    if (hasO && nh > 0) {
      // owner: the helper partials of tile tO (slots c + 1 .. c + nh): poll, sum, re-arm
      if constexpr (POLL == 2) {
        for (int h = 1; h <= nh; ++h) {
          const float* p = ws + (size_t)(c + h) * (64 * MT);
          while (cf_pending(cf_ld_relaxed_v4(p))) __nanosleep(64);
        }
      }
      if constexpr (POLL == 3) {
        if (nit >= 2) {
          const int q = nit - 2;
          mbar_wait(bar_empty + 8 * (q % STAGES), (q / STAGES) & 1);
        }
      }
      float4 sum[F4];
#pragma unroll
      for (int i = 0; i < F4; ++i) sum[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 13] = cf_gtimer();
      int rounds = 0;
      bool got = false;
      const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
                                      __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
      for (int h0 = 1; h0 <= nh; h0 += HB) {
        float4 v[HB][F4];
        uint32_t need = 0;
#pragma unroll
        for (int hb = 0; hb < HB; ++hb)
          if (h0 + hb <= nh) need |= ((1u << F4) - 1u) << (hb * F4);
        bool first = true;
        while (need) {
          if (POLL == 1 && !first) __nanosleep(PNS);
          first = false;
          if (SK_DBG_ON) ++rounds;
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i)
              if (need & (1u << (hb * F4 + i)))
                v[hb][i] = cf_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4);
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i) {
              const uint32_t bit = 1u << (hb * F4 + i);
              if ((need & bit) && !cf_pending(v[hb][i])) {
                need &= ~bit;
                sum[i].x += v[hb][i].x; sum[i].y += v[hb][i].y; sum[i].z += v[hb][i].z; sum[i].w += v[hb][i].w;
                cf_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4, sent);
                if (SK_DBG_ON && dbg && tid == 0 && !got) { got = true; dbg[c * 16 + 8] = cf_gtimer(); }
              }
            }
        }
      }
      if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 9] = rounds;
      (void)got;
#pragma unroll
      for (int i = 0; i < F4; ++i) psum[i * 128 + tid] = sum[i];
      if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 4] = cf_gtimer();
      named_bar(2, 256);
    }
  } else {
    const int cw_id = wg - 1;
    const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
    const int r = w * 16 + l / 4;
    float s0 = 0.f, s1 = 0.f;
    if (cw_id == 0 && hasO) { s0 = scl[tO * 64 + r]; s1 = scl[tO * 64 + r + 8]; }
    for (int i = tid - 128; i < MT * 8; i += 128 * NCW) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (XT) {
      for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 128 * NCW) {
        const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
        const int ss = sj / CPS, j = sj - ss * CPS;
        *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 128 * NCW);
    float acc[NACC][MT / 2];
#pragma unroll
    for (int a = 0; a < NACC; ++a)
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
    // the helper segment's partial: both consumers' sums -> L2 slot c (the consumer of its last stage stores it)
    auto flush_h = [&]() {
#pragma unroll
      for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
      for (int a = 1; a < NACC; ++a)
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
      const int pub = (nH - 1) % NCW;
      if (SK_DBG_ON && dbg && ct == 0 && cw_id == pub) dbg[c * 16 + 10] = cf_gtimer();
      if (NCW > 1 && nH >= 2) {
        float4* cmbh = reinterpret_cast<float4*>(base_ptr + CMBH_OFF);
        if (cw_id != pub) {
#pragma unroll
          for (int i = 0; i < F4; ++i) cmbh[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
          sk_bar_arrive(3, 256);
        } else {
          named_bar(3, 256);
#pragma unroll
          for (int i = 0; i < F4; ++i) {
            const float4 p = cmbh[i * 128 + ct];
            acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
          }
        }
      }
      if (cw_id == pub) {
        float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
        for (int i = 0; i < F4; ++i)
          cf_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
        if (SK_DBG_ON && dbg && ct == 0) dbg[c * 16 + 5] = cf_gtimer();
      }
#pragma unroll
      for (int a = 0; a < NACC; ++a)
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
    };
    bool flushed = nH == 0;
    for (int it = cw_id; it < nit; it += NCW) {
      if (!flushed && it >= nH) { flush_h(); flushed = true; }
      const int s = it % STAGES, ph = (it / STAGES) & 1;
      const int n = it < nH ? min(CPS, lenH - it * CPS) : min(CPS, lenO - (it - nH) * CPS);
      mbar_wait(bar_full + 8 * s, ph);
      if (SK_DBG_ON && dbg && tid == 128 && it == 0) dbg[c * 16 + 1] = cf_gtimer();
      const uint32_t sx = base + s * STAGE_BYTES;
      const uint32_t sw = sx + X_BYTES;
#pragma unroll
      for (int j = 0; j < CPS; ++j) {
        uint32_t a[4][4];
        c12_block(a, sw + j * UB + w * C12_BLK, l, j < n);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
          wgmma_rs<MT>(acc[(j * 4 + kk) % NACC], a[kk], db);
        }
      }
      wgmma_commit();
      wgmma_wait<0>();
      if (ct == 0) mbar_arrive(bar_empty + 8 * s);
    }
    if (!flushed) flush_h();
    if (SK_DBG_ON && dbg && ct == 0 && cw_id == ((nit - 1) % NCW)) dbg[c * 16 + 2] = cf_gtimer();
    if (hasO) {
#pragma unroll
      for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
      for (int a = 1; a < NACC; ++a)
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
      if (NCW > 1) {
        float4* cmb = reinterpret_cast<float4*>(base_ptr + CMB_OFF);
        if (cw_id == 1) {
#pragma unroll
          for (int i = 0; i < F4; ++i) cmb[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
        }
        named_bar(4, 256);
        if (SK_DBG_ON && dbg && tid == 128) dbg[c * 16 + 11] = cf_gtimer();
        if (cw_id == 0) {
#pragma unroll
          for (int i = 0; i < F4; ++i) {
            const float4 p = cmb[i * 128 + ct];
            acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
          }
        }
      }
      if (cw_id == 0) {
        if (nh > 0) {
          named_bar(2, 256);
          if (SK_DBG_ON && dbg && tid == 128) dbg[c * 16 + 12] = cf_gtimer();
#pragma unroll
          for (int i = 0; i < F4; ++i) {
            const float4 p = psum[i * 128 + ct];
            acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
          }
        }
#pragma unroll
        for (int i = 0; i < MT / 8; ++i) {
          const int tk = i * 8 + (l % 4) * 2;
          red[tk * PITCH + r] = acc[0][4 * i + 0] * s0;
          red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1] * s0;
          red[tk * PITCH + r + 8] = acc[0][4 * i + 2] * s1;
          red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3] * s1;
        }
        named_bar(5, 128);
        const int mvalid = M < MT ? M : MT;
        for (int i = ct; i < mvalid * 16; i += 128) {
          const int tt = i >> 4, r4 = (i & 15) * 4;
          const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
          __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
          uint2 pk;
          pk.x = *reinterpret_cast<uint32_t*>(&lo);
          pk.y = *reinterpret_cast<uint32_t*>(&hi);
          *reinterpret_cast<uint2*>(out + (size_t)tt * N + tO * 64 + r4) = pk;
        }
      }
    }
    if (SK_DBG_ON && dbg && tid == 128) dbg[c * 16 + 6] = cf_gtimer();
  }
}

// host: the partition table for (NT tiles, KC chunks per tile, G ranges, delta / 100), cached
#include <map>
#include <tuple>
#include <vector>
#include <cmath>
// gr: boundaries on multiples of gr units (gr = CPS: no partly filled stage)
static int sk_partition(int NT, int KC, int G, int d100, SkPart* p, int gr = 1) {
  const int U = NT * KC;
  if (G < 1 || G > SK_MAXG || U >= 65536 || G * gr > U || gr < 1 || KC % gr != 0) return -1;
  std::vector<int> b(G + 1);
  const double d = d100 / 100.0;
  auto walk = [&](double L) {
    double x = 0.0;
    b[0] = 0;
    for (int c = 0; c < G; ++c) {
      const int bc = b[c];
      const int nxt = (bc / KC + 1) * KC;
      const bool own = (bc % KC == 0) || ((long long)llround((x + L) / gr) * gr > nxt);
      x += own ? L + d : L;
      b[c + 1] = (int)llround(x / gr) * gr;
    }
    return x;
  };
  double lo = 0.0, hi = (double)KC + 1.0;
  for (int i = 0; i < 200; ++i) {
    const double mid = 0.5 * (lo + hi);
    if (walk(mid) < U - 0.25) lo = mid; else hi = mid;
  }
  walk(hi);
  b[G] = U;
  for (int c = 1; c < G; ++c) b[c] = std::min(b[c], U - (G - c) * gr);
  for (int c = 0; c < G; ++c) {
    const int len = b[c + 1] - b[c];
    if (len < 1 || len > KC) return -2;
  }
  for (int c = 0; c < G; ++c) {
    const int u0 = b[c], u1 = b[c + 1];
    int tO = -1;
    if (u0 % KC == 0) tO = u0 / KC;
    else if ((u1 - 1) / KC > u0 / KC) tO = u0 / KC + 1;
    int nh = 0;
    if (tO >= 0) {
      const int ue = (tO + 1) * KC - 1;
      int j = c;
      while (j + 1 < G && b[j + 1] <= ue) ++j;
      nh = j - c;
    }
    p->e[c] = (uint32_t)u0 | ((uint32_t)nh << 16);
  }
  p->e[G] = (uint32_t)U;
  return 0;
}
// REG split (the installed cflat's): tile t = CTAs t S .. t S + S - 1, owner [0, KC - (S - 1) H), helper kz
// [KC - (S - kz) H, KC - (S - kz - 1) H)
static int sk_partition_reg(int NT, int KC, int S, int H, SkPart* p) {
  const int G = NT * S;
  if (S < 1 || G > SK_MAXG || NT * KC >= 65536 || (S - 1) * H >= KC || (S > 1 && H < 1)) return -1;
  for (int t = 0; t < NT; ++t)
    for (int kz = 0; kz < S; ++kz) {
      const int u0 = t * KC + (kz == 0 ? 0 : KC - (S - kz) * H);
      p->e[t * S + kz] = (uint32_t)u0 | ((uint32_t)(kz == 0 ? S - 1 : 0) << 16);
    }
  p->e[G] = (uint32_t)(NT * KC);
  return 0;
}
// mode 0: stream-K (a = G, b = 100 delta); 1: REG (a = S, b = H); g >= 2: stream-K on multiples of g units
static int sk_grid(int mode, int NT, int a) { return mode == 1 ? NT * a : a; }
static int sk_make(int NT, int KC, int mode, int a, int b, SkPart* p) {
  return mode == 1 ? sk_partition_reg(NT, KC, a, b, p) : sk_partition(NT, KC, a, b, p, mode >= 2 ? mode : 1);
}
static const SkPart* sk_get_part(int NT, int KC, int mode, int a, int b) {
  static std::map<std::tuple<int, int, int, int, int>, SkPart> cache;
  auto key = std::make_tuple(NT, KC, mode, a, b);
  auto f = cache.find(key);
  if (f != cache.end()) return &f->second;
  SkPart p;
  memset(&p, 0, sizeof(p));
  if (sk_make(NT, KC, mode, a, b, &p) != 0) return nullptr;
  return &(cache[key] = p);
}

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT, int POLL, int MINB>
static int cfsk_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
                         int mode, int a, int b, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 * (NCW > 1 ? 3 : 1) + 1023) / 1024) * 1024 +
                       MT * 128 + STAGES * 16;
  auto kern = cfsk_gemm<MT, CPS, STAGES, NACC, HB, NCW, XT, POLL, MINB>;
  static int per_sm = -1;
  if (per_sm < 0) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    int dev = 0, nsm = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 128 * (1 + NCW), SMEM);
    per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;
  const int G = sk_grid(mode, N / 64, a);
  if (G < 1 || G > per_sm) return query ? 0 : -8;  // owners spin on helpers: the whole grid must be resident
  const SkPart* part = sk_get_part(N / 64, KC, mode, a, b);
  if (!part) return query ? 0 : -4;
  if (query) return G;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<G, 128 * (1 + NCW), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, ws, scl, M, N,
                                         LKC, dbg, tmx, *part);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}
int cfsk_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
             int mode, int a, int b, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return cfsk_launch_t<8, 2, 6, 4, 4, 2, true, 0, 1>(cw, x, out, ws, scl, M, N, K, mode, a, b, dbg, query, st);
    case 1: return cfsk_launch_t<16, 2, 6, 4, 4, 2, true, 0, 1>(cw, x, out, ws, scl, M, N, K, mode, a, b, dbg, query, st);
    case 2: return cfsk_launch_t<32, 4, 4, 2, 4, 2, true, 0, 1>(cw, x, out, ws, scl, M, N, K, mode, a, b, dbg, query, st);
    default: return -100;
  }
}
// the partition table, for tests: e[0..G]
int sk_table(int NT, int KC, int mode, int a, int b, int* outp) {
  SkPart p;
  memset(&p, 0, sizeof(p));
  const int r = sk_make(NT, KC, mode, a, b, &p);
  if (r) return r;
  for (int i = 0; i <= sk_grid(mode, NT, a); ++i) outp[i] = (int)p.e[i];
  return 0;
}
"""
CFSK_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int cflat_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
              int S, int H, unsigned long long* dbg, int query, cudaStream_t st);
int cmms_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
             unsigned long long* dbg, int query, cudaStream_t st);
void c12_decode(const void* cw, const float* scl, void* out, int N, int K, int RB, cudaStream_t st);
int64_t cfrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
              int64_t M, int64_t N, int64_t K, int64_t S, int64_t H, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cflat_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
                    (const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)H,
                    dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
                    at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cflat gemm launch failed: ", r);
  return r;
}
int64_t cmrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor scl, int64_t M,
              int64_t N, int64_t K, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cmms_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (const float*)scl.data_ptr(), (int)M,
                   (int)N, (int)K, dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
                   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cmms gemm launch failed: ", r);
  return r;
}
int cbig_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
             int S, unsigned long long* dbg, int query, cudaStream_t st);
int64_t cbrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
              int64_t M, int64_t N, int64_t K, int64_t S, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cbig_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
                   (const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)S,
                   dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
                   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cbig gemm launch failed: ", r);
  return r;
}
void c12dec(torch::Tensor cw, torch::Tensor scl, torch::Tensor out, int64_t N, int64_t K, int64_t RB) {
  c12_decode(cw.data_ptr(), (const float*)scl.data_ptr(), out.data_ptr(), (int)N, (int)K, (int)RB,
             at::cuda::getCurrentCUDAStream());
}

int cfsk_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
             int mode, int a, int b, unsigned long long* dbg, int query, cudaStream_t st);
int sk_table(int NT, int KC, int mode, int a, int b, int* outp);
// mode 0: stream-K, a = G, b = 100 delta; mode 1: REG split, a = S, b = H
int64_t skrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
              int64_t M, int64_t N, int64_t K, int64_t mode, int64_t a, int64_t b, std::optional<torch::Tensor> dbg,
              int64_t query) {
  int r = cfsk_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
                   (const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)mode, (int)a, (int)b,
                   dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
                   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cfsk gemm launch failed: ", r);
  return r;
}
std::vector<int64_t> sktable(int64_t NT, int64_t KC, int64_t mode, int64_t a, int64_t b) {
  std::vector<int> t((mode == 1 ? NT * a : a) + 1);
  int r = sk_table((int)NT, (int)KC, (int)mode, (int)a, (int)b, t.data());
  if (r) return {};
  return std::vector<int64_t>(t.begin(), t.end());
}
"""
CFSK_CFG = {(8, 2, 6, 4, 4, 2, 1, 0): 0, (16, 2, 6, 4, 4, 2, 1, 0): 1, (32, 4, 4, 2, 4, 2, 1, 0): 2}
CFSK_PLAN = {('qkv_gate', 1): ((8, 2, 6, 4, 4, 2, 1, 0), 2, 132, 300), ('qkv_gate', 8): ((8, 2, 6, 4, 4, 2, 1, 0), 2, 132, 300), ('qkv_gate', 16): ((16, 2, 6, 4, 4, 2, 1, 0), 2, 132, 300), ('qkv_gate', 32): ((32, 4, 4, 2, 4, 2, 1, 0), 1, 3, 40)}
_CFSK_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr"]
_cfsk = None
_cfsk7 = None


def _build_cfsk():
    global _cfsk
    if _cfsk is None and CFSK_PLAN:
        _cfsk = load_inline(name="muse_cfsk_e336b3f19b", cpp_sources=CFSK_CPP, cuda_sources=CFSK_CU,
                            functions=["skrun"], extra_cuda_cflags=_CFSK_FLAGS)
    return _cfsk


def _build_cfsk7():
    global _cfsk7
    if _cfsk7 is None:
        _cfsk7 = load_inline(name="muse_cfsk7_e336b3f19b", cpp_sources=CFSK_CPP,
                             cuda_sources="#define C12_TRE 7\n" + CFSK_CU, functions=["skrun"],
                             extra_cuda_cflags=_CFSK_FLAGS)
    return _cfsk7


_prepare_cfsk_base = prepare
_kernel_fn_cfsk_base = kernel_fn


def prepare(weights):
    state = _prepare_cfsk_base(weights)
    state["cfsk"] = {}
    for (layer, b), (c, mode, a, bb) in CFSK_PLAN.items():
        e = state.get("c12", {}).get((layer, b))
        if e is None or e[0][0] != "cf" or "c12_ws" not in state:  # needs the C12 overlay's row-block-64 copy
            continue
        pk = e[1]
        try:
            mod = _build_cfsk() if pk.get("tre", 3) == 3 else _build_cfsk7()
        except Exception as ex:  # this shape keeps the C12 overlay's kernel
            print("cfsk module unavailable:", repr(ex)[:300])
            continue
        n, k = weights[layer].shape
        x0 = torch.zeros((c[0], k), dtype=torch.bfloat16, device="cuda")
        o0 = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
        if mod.skrun(CFSK_CFG[c], pk["cw"], x0, o0, state["c12_ws"], pk["scl"], c[0], n, k, mode, a, bb, None, 1) <= 0:
            continue  # the grid does not fit co-resident (owners spin on helpers) or the partition does not apply
        try:  # one real launch before the shape is routed here
            x0.normal_()
            mod.skrun(CFSK_CFG[c], pk["cw"], x0, o0, state["c12_ws"], pk["scl"], c[0], n, k, mode, a, bb, None, 0)
            r = x0.float() @ weights[layer].float().T
            ok = bool(((o0.float() - r).norm() <= 1e-2 * r.norm()).item())
        except Exception as ex:
            print("cfsk trial launch failed:", repr(ex)[:300])
            ok = False
        if ok:
            state["cfsk"][(layer, b)] = (c, mode, a, bb, pk, mod)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    m = x.shape[0]
    skp = state.get("cfsk")
    if skp and m <= 32 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        e = skp.get((cfg["layer"], 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))))
        if e is not None and m <= e[0][0]:
            (c, mode, a, bb, pk, mod), n, k = e, cfg["n"], cfg["k"]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            mod.skrun(CFSK_CFG[c], pk["cw"], x, out, state["c12_ws"], pk["scl"], m, n, k, mode, a, bb, None, 0)
            return out
    return _kernel_fn_cfsk_base(data, state)


# ---------------------------------------------------------------------------------------------------------------------
# Router at 33-256 tokens, "r3" (dev/wf3_router/r3_src.py), a separate module: the swap-AB wgmma split-K kernel of the
# rsw path above, with (1) x by one TMA tensor copy per stage (a per-call tensor map over x viewed as [K/64][M][64],
# 128B swizzle, rows past M zero-filled) instead of 128 threads of cp.async, (2) one consumer warpgroup on every stage
# (no cross-warpgroup partial exchange), (3) a division-free prologue (shifts and multiply-highs: the runtime integer
# divisions cost ~0.4 us of dependent ALU latency before the first load issue), the first stages issued before the CTA
# barrier, W evict_last, and (4) uneven K-split pairs (7 / 9 of 16 chunks), so half the CTAs finish early and their
# FP32 red.adds overlap the others' stream. Partials still go through smem into red.global.add.v4.f32 on the output,
# zeroed by H helper CTAs (the ticket now counts CTAs: one counter pair per grid size, launch index = ticket / GC).
R3_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
                      uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

// K-major operand, 128B swizzle, 8-row atoms of 1024 B.
DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
// after fence.mbarrier_init the barrier itself needs no release (CUTLASS: cluster_arrive_relaxed)
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

static PFN_cuTensorMapEncodeTiled_v12000 r3_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
// x [M][K] as [K / 64][M][64] BF16, 128B swizzle, box {64, MT, 1}
static int r3_xmap(CUtensorMap* tm, const void* x, int M, int K, int MT) {
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)}, gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)MT, 1}, es[3] = {1, 1, 1};
  return (int)r3_get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <> __device__ __forceinline__ void wgmma_bf16<64>(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(1));
}

DEVI uint64_t r3_timer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI unsigned long long r3_ld_relaxed64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEVI unsigned long long r3_atom_add64(unsigned long long* p, unsigned long long v) {
  unsigned long long o;
  asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory");
  return o;
}
DEVI float4 r3_lds4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}

// 1D grid: H helpers, then GC = GX * GY * S compute CTAs. Compute CTA bid: q = bid % CL (cluster rank), g = bid / CL,
// bx = g % GX (row block), by = (g / GX) % GY (token tile), kz = (g / (GX GY)) CL + q (K split).
// ctr (uint64, this grid size's pair): [0] tickets, [1] helper arrivals.
// dbg[8 b + j]: 0 entry, 1 first full stage (consumer), 2 mainloop end, 3 first issue, 4 partial in smem,
//               5 helpers seen, 6 reduction issued, 7 cluster barrier passed
template <int MT, int NWG, int CM, int STAGES, bool XT, int CL>
__global__ void __launch_bounds__((NWG + 1) * 128 + 32, 1)
r3_k(const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, float* __restrict__ out, int M, int N,
     int KC, int S, int GX, int GY, int gxs, unsigned gym, unsigned smag, int H, unsigned long long* __restrict__ ctr,
     unsigned long long* dbg, int fl, const __grid_constant__ CUtensorMap tmx) {
  dbg = nullptr;  // timestamps compiled out (their branches cost 2-4 % on H200 even when null)
  // GX = 2^gxs, gym = ceil(2^32 / GY) (0 for GY = 1), smag = ceil(2^32 / S) (0 for S = 1): the CTA's coordinates
  // and K range come from shifts and multiply-highs (runtime divisions cost ~0.3-0.5 us of dependent ALU latency
  // before the first load issue)
  // fl bit 0: no DSMEM pass (every CTA red.adds its whole tile); bit 2: the producer issues its first stages before
  // the CTA barrier; bit 4: W evict_last; bit 5: x evict_first; bit 6: bulk reduce per token row; fl >> 8: uneven
  // K splits
  constexpr int NH = 2;
  constexpr int W_BYTES = NH * 8192;
  constexpr int X_BYTES = MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int MTC = CM == 1 ? MT / NWG : MT;   // tokens per consumer
  constexpr int NBUF = CM == 1 ? 1 : NWG;        // partial buffers (CM 0: one per consumer)
  constexpr int PITCH = 64 + 4;
  constexpr int NTC = (NWG + 1) * 128;
  constexpr int NT = NTC + 32;
  constexpr int BUF_FLOATS = MT * PITCH;
  constexpr int RED_BYTES = NBUF * BUF_FLOATS * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  static_assert(MTC % 8 == 0 && MTC >= 8 && MTC <= 256, "tokens per consumer");

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  float* red = reinterpret_cast<float*>(base_ptr);

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int bid = (int)blockIdx.x - H;
  const int GC = GX * GY * S;
  if (dbg && tid == 0) {
    dbg[blockIdx.x * 8 + 0] = r3_timer();
    if (!(CL > 1 && !(fl & 1))) {
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      dbg[blockIdx.x * 8 + 7] = smid + 1;
    }
  }
  if (bid < 0) {
    // helper: zero a share of the output and count in
    const int hb = blockIdx.x;
    const int total4 = M * N / 4;
    float4* o4 = reinterpret_cast<float4*>(out);
    for (int i = hb * NT + tid; i < total4; i += H * NT) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 1) : "memory");
      if (dbg) dbg[blockIdx.x * 8 + 4] = r3_timer();
    }
    return;
  }
  const bool dsm = CL > 1 && !(fl & 1);           // DSMEM pass
  static_assert((CL & (CL - 1)) == 0, "CL a power of two");
  // fl & 2 (CL = 2, with fl & 1): the cluster pair are row blocks 2i, 2i + 1 of one (token tile, K split) (the
  // CL = 1 order), i.e. CTAs that read the same x tiles
  const bool pbx = CL == 2 && (fl & 2);
  // fl & 8 (CL > 1): cluster launches fill a GPC with consecutive clusters; spread consecutive work over 8 groups
  // instead (cluster c takes work cluster (c % 8) (NC / 8) + c / 8), like the non-cluster launch order does
  int wbid = bid;
  if (CL > 1 && (fl & 8)) {
    const int nc8 = (GC / CL) >> 3, c = bid / CL;
    wbid = ((c & 7) * nc8 + (c >> 3)) * CL + (bid & (CL - 1));
  }
  const int q = wbid & (CL - 1);
  const int g = pbx ? wbid : wbid / CL;
  int bx, by, kzh;
  if (CL == 1 && (fl & 2)) {
    // order O1: token tile fastest (the CTAs that read the same W tiles adjacent), then row block, then K split
    const int t1 = gym ? (int)__umulhi((unsigned)g, gym) : g;   // g / GY
    by = g - t1 * GY;
    bx = t1 & (GX - 1);
    kzh = t1 >> gxs;
  } else if (CL == 1 && (fl & 8)) {
    // order O2: row block fastest, then K split, then token tile
    const unsigned t2 = (unsigned)g >> gxs;
    by = smag ? (int)__umulhi(t2, smag) : (int)t2;   // t2 / S
    kzh = (int)t2 - by * S;
    bx = g & (GX - 1);
  } else {
    // order O0: row block fastest (the CTAs that read the same x tiles adjacent), then token tile, then K split
    bx = g & (GX - 1);
    const unsigned tq = (unsigned)g >> gxs;
    kzh = gym ? (int)__umulhi(tq, gym) : (int)tq;   // tq / GY
    by = (int)tq - kzh * GY;
  }
  const int kz = pbx ? kzh : kzh * CL + q;
  const int row0 = bx * 64;
  const int tok0 = by * MT;
  // split z covers chunks [z KC / S, (z + 1) KC / S). fl >> 8 = D > 0: uneven splits: of each pair of splits
  // (2j, 2j + 1) with P chunks, the even one takes (P - D) / 2 and the odd one the rest, so half the CTAs finish
  // early and their red.adds overlap the others' stream
  const int dd = fl >> 8;
  int st_begin, nk;
  {
    const int z0 = dd ? (kz & ~1) : kz, z1 = dd ? z0 + 2 : kz + 1;
    const int p0 = smag ? (int)__umulhi((unsigned)(z0 * KC), smag) : z0 * KC;
    const int p1 = smag ? (int)__umulhi((unsigned)(z1 * KC), smag) : z1 * KC;
    if (dd == 0) {
      st_begin = p0;
      nk = p1 - p0;
    } else {
      const int e = (p1 - p0 - dd) >> 1;
      st_begin = (kz & 1) ? p0 + e : p0;
      nk = (kz & 1) ? p1 - p0 - e : e;
    }
  }

  if (tid == 0) {
    if (XT) prefetch_tmap(&tmx);
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, XT ? 1 : 129);
      mbar_init(bar_empty + 8 * s, CM == 1 ? NWG : 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // fl & 128: the consumers red.add straight from their fragments (a 4 x 4 shuffle transpose per n8 block gives
  // each lane 4 consecutive rows of one token): no smem staging, no CTA barrier, only a named barrier with the
  // control warp (helpers seen)
  const bool direct = XT && NBUF == 1 && CL == 1 && H > 0 && (fl & 128);
  int it_early = 0;
  if (XT && (fl & 4) && tid == 0) {
    const uint64_t pw = (fl & 16) ? policy_evict_last() : policy_evict_first();
    const uint64_t px = (fl & 32) ? policy_evict_first() : policy_evict_last();
    it_early = nk < STAGES ? nk : STAGES;
    for (int it = 0; it < it_early; ++it) {
      const uint32_t fb = bar_full + 8 * it;
      const uint32_t sw = base + it * STAGE_BYTES;
      if (dbg && it == 0) dbg[blockIdx.x * 8 + 3] = r3_timer();
      mbar_expect_tx(fb, W_BYTES + X_BYTES);
      bulk_load(sw, wsw + ((size_t)bx * (KC * NH) + (st_begin + it) * NH) * 8192, W_BYTES, fb, pw);
      tma_load_3d(sw + W_BYTES, &tmx, fb, 0, tok0, st_begin + it, px);
    }
  }
  __syncthreads();

  if (wg == 0) {
    if (XT) {
      if (tid == 0) {
        const uint64_t pw = (fl & 16) ? policy_evict_last() : policy_evict_first();
        const uint64_t px = (fl & 32) ? policy_evict_first() : policy_evict_last();
        for (int it = it_early; it < nk; ++it) {
          const int s = it % STAGES;
          if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
          const uint32_t fb = bar_full + 8 * s;
          const uint32_t sw = base + s * STAGE_BYTES;
          const int kc = st_begin + it;
          if (dbg && it == 0) dbg[blockIdx.x * 8 + 3] = r3_timer();
          mbar_expect_tx(fb, W_BYTES + X_BYTES);
          bulk_load(sw, wsw + ((size_t)bx * (KC * NH) + kc * NH) * 8192, W_BYTES, fb, pw);
          tma_load_3d(sw + W_BYTES, &tmx, fb, 0, tok0, kc, px);
        }
      }
      if (direct) return;
    } else {
      const uint64_t pw = policy_evict_first();
      for (int it = 0; it < nk; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
        const uint32_t fb = bar_full + 8 * s;
        const uint32_t sw = base + s * STAGE_BYTES;
        const int kc = st_begin + it;
        if (tid == 0) {
          if (dbg && it == 0) dbg[blockIdx.x * 8 + 3] = r3_timer();
          mbar_expect_tx(fb, W_BYTES);
          bulk_load(sw, wsw + ((size_t)bx * (KC * NH) + kc * NH) * 8192, W_BYTES, fb, pw);
        }
        const uint32_t sxs = sw + W_BYTES;
        for (int e = tid; e < MT * 8; e += 128) {
          const int row = e / 8, c16 = e % 8;
          const int tok = tok0 + row;
          const __nv_bfloat16* src = xg + (size_t)(tok < M ? tok : 0) * (KC * 64) + kc * 64 + c16 * 8;
          const uint32_t dst = sxs + row * 128 + ((c16 ^ (row & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      }
    }
  } else if (wg <= NWG) {
    const int c = wg - 1;
    constexpr int NACC = MTC <= 32 ? 4 : (MTC <= 64 ? 2 : 1);
    float acc[MTC / 2];
    float acc2[NACC > 1 ? NACC - 1 : 1][MTC / 2];
#pragma unroll
    for (int i = 0; i < MTC / 2; ++i) {
      acc[i] = 0.f;
#pragma unroll
      for (int a = 0; a < NACC - 1; ++a) acc2[a][i] = 0.f;
    }
    int prev_s = -1;
    const int it0 = CM == 0 ? c : 0;
    constexpr int ITD = CM == 0 ? NWG : 1;
    constexpr bool SOLO = (CM == 0 && NWG > 1);   // a consumer alone on its stage: release right after wait<0>
    for (int it = it0; it < nk; it += ITD) {
      const int s = it % STAGES;
      mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
      if (dbg && tid == 128 && it == it0) dbg[blockIdx.x * 8 + 1] = r3_timer();
      const uint32_t sw = base + s * STAGE_BYTES;
      const uint32_t sx = sw + W_BYTES + (CM == 1 ? c * MTC * 128 : 0);
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t db = make_desc(sx + kk * 32);
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const uint64_t da = make_desc(sw + h * 8192 + kk * 32);
          const int a = (kk * NH + h) % NACC;
          if (a == 0) wgmma_bf16<MTC>(acc, da, db);
          else wgmma_bf16<MTC>(acc2[a > 0 ? a - 1 : 0], da, db);
        }
      }
      wgmma_commit();
      if (SOLO) {
        wgmma_wait<0>();
        if ((tid & 127) == 0) mbar_arrive(bar_empty + 8 * s);
      } else {
        wgmma_wait<1>();
        if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
        prev_s = s;
      }
    }
    wgmma_wait<0>();
    fence_regs(acc);
#pragma unroll
    for (int a = 0; a < NACC - 1; ++a) {
      fence_regs(acc2[a]);
#pragma unroll
      for (int i = 0; i < MTC / 2; ++i) acc[i] += acc2[a][i];
    }
    if (dbg && tid == 128) dbg[blockIdx.x * 8 + 2] = r3_timer();
    const int w = (tid & 127) / 32, l = tid & 31;
    if (direct) {
      named_bar(2, NWG * 128 + 32);  // the control warp has seen this launch's helpers
      const int mvalid = min(MT, M - tok0);
      const int j = (l >> 2) & 3, b = l & 3, cq = l >> 4;
      const bool o1 = (j & 1) != 0, o2 = (j & 2) != 0;
      const int tb = CM == 1 ? c * MTC : 0;
      const int rr = w * 16 + cq * 4 + (j >> 1) * 8;
#pragma unroll
      for (int i = 0; i < MTC / 8; ++i) {
        float x0 = acc[4 * i + 0], x1 = acc[4 * i + 1], x2 = acc[4 * i + 2], x3 = acc[4 * i + 3];
        float sa = o1 ? x0 : x1, sb = o1 ? x2 : x3;
        sa = __shfl_xor_sync(0xffffffffu, sa, 4);
        sb = __shfl_xor_sync(0xffffffffu, sb, 4);
        if (o1) { x0 = sa; x2 = sb; } else { x1 = sa; x3 = sb; }
        sa = o2 ? x0 : x2;
        sb = o2 ? x1 : x3;
        sa = __shfl_xor_sync(0xffffffffu, sa, 8);
        sb = __shfl_xor_sync(0xffffffffu, sb, 8);
        if (o2) { x0 = sa; x1 = sb; } else { x2 = sa; x3 = sb; }
        const int tk = tb + i * 8 + b * 2 + (j & 1);
        if (tk < mvalid) {
          float* p = out + (size_t)(tok0 + tk) * N + row0 + rr;
          asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                       :: "l"(p), "f"(x0), "f"(x1), "f"(x2), "f"(x3) : "memory");
        }
      }
      if (dbg && tid == 128) dbg[blockIdx.x * 8 + 6] = r3_timer();
      return;
    }
    if (NWG > 1) named_bar(1, NWG * 128);  // every consumer is done reading the stages
    const int r = w * 16 + l / 4;
    if (CL > 1 && NBUF > 1) {
      // fold the other consumers' partials into consumer 0's registers (one buffer left for the DSMEM pass)
      if (c > 0) {
        float* rb = red + (c - 1) * BUF_FLOATS;
#pragma unroll
        for (int i = 0; i < MTC / 2; ++i) rb[i * 128 + (tid & 127)] = acc[i];
      }
      named_bar(1, NWG * 128);
      if (c == 0) {
#pragma unroll
        for (int c2 = 1; c2 < NWG; ++c2)
#pragma unroll
          for (int i = 0; i < MTC / 2; ++i) acc[i] += red[(c2 - 1) * BUF_FLOATS + i * 128 + (tid & 127)];
        // the final buffer (index NBUF - 1) is past the exchange slots: no barrier needed
      }
      if (c == 0) {
        float* rb = red + (NBUF - 1) * BUF_FLOATS;  // past the exchange slots
#pragma unroll
        for (int i = 0; i < MTC / 8; ++i) {
          const int tk = i * 8 + (l % 4) * 2;
          rb[tk * PITCH + r] = acc[4 * i + 0];
          rb[(tk + 1) * PITCH + r] = acc[4 * i + 1];
          rb[tk * PITCH + r + 8] = acc[4 * i + 2];
          rb[(tk + 1) * PITCH + r + 8] = acc[4 * i + 3];
        }
      }
    } else {
      float* rb = red + (CM == 0 ? c : 0) * BUF_FLOATS;
      const int tb = CM == 1 ? c * MTC : 0;
#pragma unroll
      for (int i = 0; i < MTC / 8; ++i) {
        const int tk = tb + i * 8 + (l % 4) * 2;
        rb[tk * PITCH + r] = acc[4 * i + 0];
        rb[(tk + 1) * PITCH + r] = acc[4 * i + 1];
        rb[tk * PITCH + r + 8] = acc[4 * i + 2];
        rb[(tk + 1) * PITCH + r + 8] = acc[4 * i + 3];
      }
    }
  } else if (H > 0) {
    // control warp: ticket now, then wait (relaxed polls, no fence on this streaming SM) for this launch's helpers.
    // Every launch on this counter pair has GC compute CTAs: t / GC is this launch's index.
    if ((tid & 31) == 0) {
      const unsigned long long t = r3_atom_add64(ctr, 1ull);
      const unsigned long long target = (t / (unsigned long long)GC + 1) * (unsigned long long)H;
      unsigned long long h;
      do { h = r3_ld_relaxed64(ctr + 1); } while (h < target);
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      if (dbg) dbg[blockIdx.x * 8 + 5] = r3_timer();
    }
    __syncwarp();
    if (direct) {
      named_bar(2, NWG * 128 + 32);
      return;
    }
  }

  const int mvalid = min(MT, M - tok0);
  const bool bulk = NBUF == 1 && CL == 1 && H > 0 && (fl & 64);   // one bulk reduce per token row
  if (bulk) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // partials visible to the async proxy
  __syncthreads();
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 4] = r3_timer();
  if (bulk) {
    if (tid < mvalid) {
      asm volatile("fence.proxy.async.global;" ::: "memory");  // the helpers' zeros (acquired above) before the async adds
      const uint32_t src = smem_u32(red + tid * PITCH);
      float* p = out + (size_t)(tok0 + tid) * N + row0;
      asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;" :: "l"(p), "r"(src) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    if (dbg && tid == 0) dbg[blockIdx.x * 8 + 6] = r3_timer();
    return;
  }
  constexpr int RB0 = (CL > 1 && NBUF > 1) ? NBUF - 1 : 0;   // the buffer the DSMEM pass reads
  if (dsm) {
    cluster_sync();
    if (dbg && tid == 0) dbg[blockIdx.x * 8 + 7] = r3_timer();
  }
  const int items = mvalid * 16;
  int i0 = 0, i1 = items;
  if (dsm) {
    const int per = (items + CL - 1) / CL;
    i0 = q * per;
    i1 = min(items, i0 + per);
  }
  const uint32_t red_s = smem_u32(red);
  for (int i = i0 + tid; i < i1; i += NT) {
    const int t = i >> 4, r4 = (i & 15) * 4;
    const uint32_t off = (uint32_t)(t * PITCH + r4) * 4u;
    float4 v;
    if (dsm) {
      v = r3_lds4(red_s + RB0 * BUF_FLOATS * 4 + off);
#pragma unroll
      for (int p = 1; p < CL; ++p) {
        const float4 u = ld_dsmem_v4(mapa(red_s + RB0 * BUF_FLOATS * 4 + off, (uint32_t)((q + p) % CL)));
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
    } else if (CL > 1) {
      v = r3_lds4(red_s + RB0 * BUF_FLOATS * 4 + off);
    } else {
      v = r3_lds4(red_s + off);
#pragma unroll
      for (int b = 1; b < NBUF; ++b) {
        const float4 u = r3_lds4(red_s + b * BUF_FLOATS * 4 + off);
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
    }
    float* p = out + (size_t)(tok0 + t) * N + row0 + r4;
    if (H > 0)
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    else
      *reinterpret_cast<float4*>(p) = v;
  }
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 6] = r3_timer();
  if (dsm) cluster_sync();  // peers may still be reading this CTA's buffer
}

__global__ void r3_stamp_k(unsigned long long* d) { if (threadIdx.x == 0) d[0] = r3_timer(); }
void r3_stamp(unsigned long long* d, cudaStream_t st) { r3_stamp_k<<<1, 32, 0, st>>>(d); }

template <int MT, int NWG, int CM, int STAGES, bool XT, int CL>
static int r3_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H, int fl,
                       unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = 2 * 8192 + MT * 128;
  constexpr int NBUF = CM == 1 ? 1 : NWG;
  constexpr int RED_BYTES = NBUF * MT * 68 * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int NT = (NWG + 1) * 128 + 32;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16 + 64;
  auto kern = r3_k<MT, NWG, CM, STAGES, XT, CL>;
  static int state = 0;  // 0 untried, 1 ok, -1 failed
  if (SMEM > 227 * 1024) return -4;
  if (state == 0) {
    state = -1;
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
    if (CL > 8 && cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) { cudaGetLastError(); return -2; }
    state = 1;
  }
  if (state < 0) return -1;
  if (N % 64 != 0 || K % 64 != 0 || M < 1) return -3;
  if (S < 1 || S % CL != 0 || (K / 64) < S) return -5;
  if ((fl & 1) && H == 0) return -10;                   // full-tile adds need the zeroed output
  if ((fl & 2) && CL > 1 && (CL != 2 || !(fl & 1))) return -11;
  if ((fl >> 8) > 0 && (S % 2 != 0 || (fl >> 8) >= 2 * (K / 64) / S - 1)) return -13;
  const int GX = N / 64, GY = (M + MT - 1) / MT;
  if ((GX & (GX - 1)) != 0) return -14;
  int gxs = 0;
  while ((1 << gxs) < GX) ++gxs;
  const unsigned gym = GY == 1 ? 0u : (unsigned)((0x100000000ull + GY - 1) / GY);
  const unsigned smag = S == 1 ? 0u : (unsigned)((0x100000000ull + S - 1) / S);
  const long long GC = (long long)GX * GY * S;
  if ((fl & 8) && CL > 1 && (GC / CL) % 8 != 0) return -11;
  if (H > 0) {
    if (GY > 15) return -6;
    if (H % CL != 0) return -7;
    if (!query && ctr == nullptr) return -8;
  } else if (CL != S) {
    return -9;  // plain stores need the whole K inside one cluster
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(GC + H));
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = CL > 1 ? 1 : 0;
  if (query) {
    // all CTAs resident at once (speed; correctness needs only the helpers, which come first)
    int dev = 0, nsm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    // query 2: how many CTAs fit at once
    if (CL == 1) {
      int per_sm = 0;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NT, SMEM);
      if (query == 2) return per_sm * nsm;
      return (long long)per_sm * nsm >= GC + H ? 1 : 0;
    }
    int nc = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
    if (e != cudaSuccess) { cudaGetLastError(); return 0; }
    if (query == 2) return nc * CL;
    return (long long)nc * CL >= GC + H ? 1 : 0;
  }
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && r3_xmap(&tmx, x, M, K, MT) != 0) return -20;
  // ctr: 32 uint64; launches with GY token tiles use the pair [2 GY, 2 GY + 1] (tickets, helper arrivals), so every
  // pair serves one grid size GC and a ticket's launch index is t / GC
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wsw, (const __nv_bfloat16*)x, (float*)out, M, N, K / 64,
                                     S, GX, GY, gxs, gym, smag, H, H > 0 ? ctr + 2 * GY : nullptr, dbg, fl, tmx);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int r3_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H, int fl,
           unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return r3_launch_t<64, 1, 0, 8, true, 1>(wsw, x, out, M, N, K, S, H, fl, ctr, dbg, query, st);
    case 1: return r3_launch_t<128, 1, 0, 5, true, 1>(wsw, x, out, M, N, K, S, H, fl, ctr, dbg, query, st);
    default: return -100;
  }
}
"""
R3_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int r3_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H, int fl,
           unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st);
void r3_stamp(unsigned long long* d, cudaStream_t st);
void r3stamp(torch::Tensor d) { r3_stamp((unsigned long long*)d.data_ptr(), at::cuda::getCurrentCUDAStream()); }
int64_t r3run(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
              int64_t S, int64_t H, int64_t fl, std::optional<torch::Tensor> ctr, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = r3_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)H, (int)fl,
                 ctr.has_value() ? (unsigned long long*)ctr->data_ptr() : nullptr,
                 dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
                 at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "r3 launch failed: ", r);
  return r;
}
"""
R3_IDS = {(64, 1, 0, 8, True, 1): 0, (128, 1, 0, 5, True, 1): 1}
R3_PLAN = {64: ((64, 1, 0, 8, True, 1), 24, 20), 128: ((64, 1, 0, 8, True, 1), 16, 532), 256: ((128, 1, 0, 5, True, 1), 16, 532)}
R3_H = 4
_r3mod = None


def _build_r3():
    global _r3mod
    if _r3mod is None:
        _r3mod = load_inline(name="muse_r3_f4d2e94b54", cpp_sources=R3_CPP, cuda_sources=R3_CU, functions=["r3run"],
                             extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                                "--expt-relaxed-constexpr"])
    return _r3mod


_prepare_r3_base = prepare
_kernel_fn_r3_base = kernel_fn


def prepare(weights):
    state = _prepare_r3_base(weights)
    state["r3"] = None
    try:
        mod = _build_r3()
    except Exception as e:  # no r3 module: the router keeps the paths above
        print("r3 router module unavailable:", repr(e)[:300])
        return state
    wsw = state["packed"]["router"]  # bf16 hi/lo tile pairs, the layout rsw reads
    plan = {}
    for b, (c, s, fl) in R3_PLAN.items():
        x = torch.zeros((b, 8192), dtype=torch.bfloat16, device="cuda")
        o = torch.zeros((b, 256), dtype=torch.float32, device="cuda")
        if mod.r3run(R3_IDS[c], wsw, x, o, b, 256, 8192, s, R3_H, fl, None, None, 1) == 1:
            plan[b] = (R3_IDS[c], s, fl, torch.zeros(32, dtype=torch.int64, device="cuda"))
    state["r3"] = {"wsw": wsw, "plan": plan}
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    r3 = state.get("r3")
    x = data["x"]
    m = x.shape[0]
    if (r3 is not None and data["config"]["layer"] == "router" and 33 <= m <= 256 and x.is_contiguous()
            and x.data_ptr() % 16 == 0):
        p = r3["plan"].get(64 if m <= 64 else (128 if m <= 128 else 256))
        if p is not None:
            out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
            _r3mod.r3run(p[0], r3["wsw"], x, out, m, 256, 8192, p[1], R3_H, p[2], p[3], None, 0)
            return out
    return _kernel_fn_r3_base(data, state)


# ---------------------------------------------------------------------------------------------------------------------
# The eight extension modules are independent: compile them concurrently (each is one nvcc process) before the prepare
# steps above run, which then find them built. A module that fails to build here is retried (and, where optional,
# skipped) by those steps. (The 7-escape builds are compiled later, only if a layer needs them.)
_prepare_seq = prepare


def prepare(weights):
    import concurrent.futures
    builders = [_build_cfsk, _build, _build_cutlass, _build_flat, _build_nkk, _build_router, _build_c12, _build_cdl, _build_nsw, _build_r3]
    with concurrent.futures.ThreadPoolExecutor(len(builders)) as ex:
        for f in [ex.submit(b) for b in builders]:
            try:
                f.result()
            except Exception:
                pass
    return _prepare_seq(weights)



# ---------------------------------------------------------------------------------------------------------------------
# lt: cuBLASLt with an explicit tile per (layer, token count) for qkv_gate and pooler at 193-256 tokens
# (dev/wf3_m256/lt_overlay.py). cuBLASLt's heuristic picks 96x64 (2x4 clusters, 96 CTAs) for qkv_gate at 256 tokens and
# 128x64 for the pooler; on H200 80x64 tiles (116 CTAs) run qkv_gate m=241-256 in ~18.2 vs ~19.3 us, and 64x128 /
# 128x64 / 128x56 tiles run the pooler at 193-256 tokens in 23.5-25.9 vs 26.6-28.5 us (CUTLASS pingpong / big kernel),
# measured as paired graph replays with a cold L2. prepare() takes the heuristic's top algorithm for each (layer, m)
# in LT_TABLE, overrides its tile id (cluster AUTO, split-K 1), checks it (cublasLtMatmulAlgoCheck, workspace <= 4 MB,
# one trial call against F.linear) and kernel_fn sends exactly those shapes to cublasLtMatmul on the original BF16
# weights; anything that fails keeps its previous path.
LT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <vector>

namespace {
struct LtPlan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatmulAlgo_t algo;
  size_t ws;
};
cublasLtHandle_t g_lt = nullptr;
std::vector<LtPlan> g_plans;
}

// out[M, N] (row-major) = x[M, K] W[N, K]^T, i.e. column-major D[N x M] = W^T(op T) x: returns a plan id, or < 0
int64_t ltmake(int64_t M, int64_t N, int64_t K, int64_t tile, int64_t pref_ws, int64_t max_ws) {
  if (!g_lt && cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) return -1;
  LtPlan p;
  if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return -2;
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = (uint64_t)pref_ws;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  cublasLtMatmulHeuristicResult_t res;
  memset(&res, 0, sizeof(res));
  int got = 0;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &res, &got);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS || got < 1) return -3;
  p.algo = res.algo;
  uint32_t t = (uint32_t)tile, cl = 0, sk = 1, rs = CUBLASLT_REDUCTION_SCHEME_NONE;
  cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
  cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
  cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
  cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rs, sizeof(rs));
  cublasLtMatmulHeuristicResult_t chk;
  memset(&chk, 0, sizeof(chk));
  if (cublasLtMatmulAlgoCheck(g_lt, p.op, p.a, p.b, p.c, p.c, &p.algo, &chk) != CUBLAS_STATUS_SUCCESS) return -4;
  if (chk.workspaceSize > (size_t)max_ws) return -5;
  p.ws = chk.workspaceSize;
  g_plans.push_back(p);
  return (int64_t)g_plans.size() - 1;
}

void ltrun(int64_t pid, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws) {
  const LtPlan& p = g_plans[pid];
  const float alpha = 1.f, beta = 0.f;
  cublasStatus_t st = cublasLtMatmul(g_lt, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
                                     out.data_ptr(), p.c, &p.algo, ws.data_ptr(), (size_t)ws.numel(),
                                     at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", (int)st);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ltmake", &ltmake);
  m.def("ltrun", &ltrun);
}
"""
LT_TABLE = {('pooler', 193): 398, ('pooler', 194): 398, ('pooler', 195): 398, ('pooler', 196): 398, ('pooler', 197): 398, ('pooler', 198): 398, ('pooler', 199): 398, ('pooler', 200): 398, ('pooler', 201): 398, ('pooler', 202): 398, ('pooler', 203): 398, ('pooler', 204): 398, ('pooler', 205): 398, ('pooler', 206): 398, ('pooler', 207): 398, ('pooler', 208): 398, ('pooler', 209): 398, ('pooler', 210): 398, ('pooler', 211): 398, ('pooler', 212): 398, ('pooler', 213): 398, ('pooler', 214): 398, ('pooler', 215): 398, ('pooler', 216): 398, ('pooler', 217): 398, ('pooler', 218): 398, ('pooler', 219): 398, ('pooler', 220): 398, ('pooler', 221): 398, ('pooler', 222): 398, ('pooler', 223): 398, ('pooler', 224): 321, ('pooler', 225): 18, ('pooler', 226): 18, ('pooler', 227): 18, ('pooler', 228): 18, ('pooler', 229): 18, ('pooler', 230): 18, ('pooler', 231): 18, ('pooler', 232): 18, ('pooler', 233): 18, ('pooler', 234): 18, ('pooler', 235): 18, ('pooler', 236): 18, ('pooler', 237): 18, ('pooler', 238): 18, ('pooler', 239): 18, ('pooler', 240): 322, ('pooler', 241): 18, ('pooler', 242): 18, ('pooler', 243): 18, ('pooler', 244): 18, ('pooler', 245): 18, ('pooler', 246): 18, ('pooler', 247): 18, ('pooler', 248): 17, ('pooler', 249): 18, ('pooler', 250): 18, ('pooler', 251): 18, ('pooler', 252): 18, ('pooler', 253): 18, ('pooler', 254): 18, ('pooler', 255): 18, ('pooler', 256): 17, ('qkv_gate', 193): 320, ('qkv_gate', 194): 320, ('qkv_gate', 195): 320, ('qkv_gate', 196): 320, ('qkv_gate', 197): 320, ('qkv_gate', 198): 320, ('qkv_gate', 199): 320, ('qkv_gate', 200): 320, ('qkv_gate', 208): 320, ('qkv_gate', 241): 134, ('qkv_gate', 242): 134, ('qkv_gate', 243): 134, ('qkv_gate', 244): 134, ('qkv_gate', 245): 134, ('qkv_gate', 246): 134, ('qkv_gate', 247): 134, ('qkv_gate', 248): 134, ('qkv_gate', 249): 134, ('qkv_gate', 250): 134, ('qkv_gate', 251): 134, ('qkv_gate', 252): 134, ('qkv_gate', 253): 134, ('qkv_gate', 254): 134, ('qkv_gate', 255): 134, ('qkv_gate', 256): 134}
_lt = None


def _build_lt():
    global _lt
    if _lt is None:
        _lt = load_inline(name="muse_lt_611aa4955b", cpp_sources=LT_CPP, extra_ldflags=["-lcublasLt"], with_cuda=True)
    return _lt


_prepare_lt_base = prepare
_kernel_fn_lt_base = kernel_fn


def prepare(weights):
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        fut = ex.submit(_build_lt)  # compiles while the other modules build and the weights pack
        state = _prepare_lt_base(weights)
        try:
            fut.result()
        except Exception as e:
            print("lt module unavailable:", repr(e)[:300])
    state["lt"] = {}
    if _lt is None:
        return state
    state["lt_ws"] = torch.empty(4 << 20, dtype=torch.uint8, device="cuda")
    for (layer, m), tile in LT_TABLE.items():
        if layer not in state["dense"]:
            continue
        w = state["dense"][layer]
        n, k = w.shape
        pid = _lt.ltmake(m, n, k, tile, 64 << 20, state["lt_ws"].numel())
        if pid < 0:
            continue
        try:  # one trial call against cuBLAS before the shape is routed here
            x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
            o = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            _lt.ltrun(pid, w, x, o, state["lt_ws"])
            r = F.linear(x, w).float()
            ok = bool(((o.float() - r).norm() <= 5e-3 * r.norm()).item())
        except Exception as e:
            print("lt trial failed:", repr(e)[:300])
            ok = False
        if ok:
            state["lt"][(layer, m)] = pid
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    lt = state.get("lt")
    if lt:
        pid = lt.get((cfg["layer"], x.shape[0]))
        if pid is not None and x.is_contiguous() and x.data_ptr() % 16 == 0:
            out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.bfloat16, device=x.device)
            _lt.ltrun(pid, state["dense"][cfg["layer"]], x, out, state["lt_ws"])
            return out
    return _kernel_fn_lt_base(data, state)



# ---------------------------------------------------------------------------------------------------------------------
# a2 (proj_a2, m <= 32): direct-load C12b kernels (dev/a2/dl2_src.py, dev/a2/dlq_src.py). One wave, no cluster, no smem
# staging: each warp loads its C12b blocks (1536 B + trailer) with plain LDG straight into registers through a ring of
# D blocks in flight, re-issuing a block's slot as soon as it is consumed; decode (cdl's PRMT / LOP3 decode + escape
# patch), mma.sync m16n8k16 (weight rows = M, tokens = N) with 2-4 independent accumulator chains; the warps along K
# meet in one small smem exchange. x is loaded as full 128-byte lines (warp-load = 4 tokens x 128 B) and moved into the
# B-fragment layout with shuffles: the fragment pattern itself (8 token rows x 64 B per warp-load) doubles the L2
# requests on the x lines every CTA shares (+0.6-1 us at m=8, K=4096).
#   - "dl2": CTA = ROWS rows over all of K, every output written once. Block formats: FMT 0 = 8 rows x 128 k (CTA of 8
#     rows: the sliced unpooler on 128 SMs), FMT 1 = 16 rows x 64 k.
#   - "dlq" (qkv_gate, N = 2304 = 144 row blocks): 128 CTAs; CTA c owns row block c over all of K plus piece c % 8 (1024
#     k) of row block 128 + c / 8. Pieces go first; the CTA's last warp to finish its piece (smem ticket) stores the
#     piece sum into a sentinel-armed L2 slot, which the owner (c % 8 == 0) prefetches late in its own stream, adds,
#     re-arms and stores: no stream-K tail. Needs the 128 CTAs co-resident (checked).
#   - "rdl3": v44's rdl2 router kernel (split K with FP32 red.adds into the output, zeroed by helper CTAs) with options;
#     routed for the router at 2-32 tokens as 32-row x 512-k CTAs (RT 2, WPT 4, S 16) whose epilogue adds 4 consecutive
#     rows per red.global.add.v4.f32 (4x fewer atomics): +2-7 % over rdl2 (randomized-order H200 sweeps)
#   - "cmms": v44's cmms (32-row CTAs over all of K, TMA x) for the pooler at 17-32 tokens, in a trimmed copy of the C12
#     module: no split K beats the 2-way cflat split there (~5 %: no owner waiting for its helper's partial).
#   - "cfskc": qkv_gate at 17-32 tokens, cfsk's REG split (36 tiles x 3 consecutive CTAs, owner first) launched as clusters
#     of 3: helpers push their partials with st.async into the owner's smem (one mbarrier) instead of an L2 slot the
#     owner polls, so the split can be balanced (H 42 vs 40): ~8 % (a cluster of 3 costs ~0-0.2 us at 108 CTAs on H200).
#   - "s": v44's cfsk (stream-K, same module and pack) with a larger owner delta for qkv_gate at 13-16 tokens (400 vs
#     300: owners take less of the stream, so they wait less for their helpers; +1.2 % at m=16, neutral at m=12, -0.9 %
#     at m=9 in a 360-rep randomized-order A/B, hence the lower bound).
# prepare() packs with a per-row base exponent (lossless; escapes in per-block trailers, 3 entries, else the C12_TRE 7
# build), decodes the packed copy with the kernel's own loads + decode and requires bit equality, then runs one trial
# launch against the reference.
A2_CU = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef C12_TRE
#define C12_TRE 3
#endif
#define C12_BLK (1536 + (C12_TRE > 3 ? 32 : 16))
#define DL_TWM (C12_TRE > 3 ? 7 : 3)
#define DEVI __device__ __forceinline__

DEVI unsigned long long dl_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
DEVI uint4 dl_ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint32_t dl_ldw32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEVI uint4 dl_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint32_t dl_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint4 dl_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
DEVI float dl_ldf(const float* p) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
DEVI uint32_t dl_pair(uint32_t m, uint32_t sel, uint32_t er) { return __byte_perm(m, 0x40404040u, sel) | (er & 0x87008700u); }
DEVI void dl_step(uint32_t (&a)[4], uint32_t m0, uint32_t m1, uint32_t e) {
  a[0] = dl_pair(m0, 0x4140, e);
  a[1] = dl_pair(m0, 0x4342, e << 4);
  a[2] = dl_pair(m1, 0x4140, e << 8);
  a[3] = dl_pair(m1, 0x4342, __funnelshift_l(e, e, 12));
}
DEVI void dl_patch(uint32_t (&a)[4][4], uint32_t v, int l) {
  const uint32_t idx = (((v >> 5) & 31u) == (uint32_t)l) ? ((v >> 1) & 15u) : 16u, sh = (v & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), val = (v >> 16) << sh;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      a[kk][j] = idx == (uint32_t)(kk * 4 + j) ? (a[kk][j] & keep) | val : a[kk][j];
}
DEVI void dl_block(uint32_t (&a)[4][4], const uint4& ml, const uint4& mh, const uint4& ev, uint32_t tw, int l) {
  dl_step(a[0], ml.x, ml.y, ev.x);
  dl_step(a[1], ml.z, ml.w, ev.y);
  dl_step(a[2], mh.x, mh.y, ev.z);
  dl_step(a[3], mh.z, mh.w, ev.w);
  if (__any_sync(0xFFFFFFFFu, ((l & DL_TWM) == 0) && tw != 0u)) {  // warp-uniform, rare
    const uint32_t cnt = __shfl_sync(0xFFFFFFFFu, tw, 0), e0 = __shfl_sync(0xFFFFFFFFu, tw, 1),
                   e1 = __shfl_sync(0xFFFFFFFFu, tw, 2), e2 = __shfl_sync(0xFFFFFFFFu, tw, 3);
    dl_patch(a, e0, l);
    if (cnt > 1) dl_patch(a, e1, l);
    if (cnt > 2) dl_patch(a, e2, l);
#if C12_TRE > 3
    if (cnt > 3) {
      const uint32_t e3 = __shfl_sync(0xFFFFFFFFu, tw, 4), e4 = __shfl_sync(0xFFFFFFFFu, tw, 5),
                     e5 = __shfl_sync(0xFFFFFFFFu, tw, 6), e6 = __shfl_sync(0xFFFFFFFFu, tw, 7);
      dl_patch(a, e3, l);
      if (cnt > 4) dl_patch(a, e4, l);
      if (cnt > 5) dl_patch(a, e5, l);
      if (cnt > 6) dl_patch(a, e6, l);
    }
#endif
  }
}
DEVI void dl_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int MT, int ROWS, int FMT, int RTW, int CW, int NW, int KT, int D, int OPT>
__global__ void __launch_bounds__(NW * 32, 1)
dl2_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
         const float* __restrict__ scl, int M, int N, unsigned long long* __restrict__ dbg) {
  constexpr int NT = MT / 8;
  constexpr int RBH = FMT ? 16 : 8, KB = FMT ? 64 : 128;
  constexpr int RB = ROWS / RBH, KBN = KT / KB;
  constexpr int RG = RB / RTW, WK = NW / RG;
  static_assert(RG * RTW == RB && RG * WK == NW && WK * CW == KBN, "warps must tile the CTA");
  static_assert(D >= 1 && D <= CW, "ring depth");
  constexpr int XG = KB / 32;
  constexpr int NTH = NW * 32;
  constexpr int WR = RTW * RBH;
  constexpr int P = MT + 1;
  constexpr int OUTS = ROWS * MT;
  constexpr int NP0 = NTH >= OUTS ? NTH / OUTS : 1;
  constexpr int NP = NP0 > WK ? WK : (NP0 > 32 ? 32 : NP0);
  static_assert((NP & (NP - 1)) == 0 && WK % NP == 0, "parts: a power of two dividing WK");
  static_assert((NTH / NP) % ROWS == 0, "final pass: a thread keeps one row");
  __shared__ float red[NW * WR * P];
  extern __shared__ __align__(128) uint8_t xs_raw[];
  const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31;
  const int rg = warp % RG, kw = warp / RG;
  const int rbg0 = blockIdx.x * RB + rg * RTW;
  unsigned long long* wd = dbg + ((size_t)blockIdx.x * NW + warp) * 16;
  if ((OPT & 4) && l == 0) wd[0] = dl_gt();
  const uint32_t xsm = dl_smem_u32(xs_raw);
  if constexpr ((OPT & 8) != 0) {
    // x [MT][KT] -> smem, rows past M zero-filled; consecutive threads take consecutive 16-byte pieces of a row
    constexpr int PPR = KT / 8;  // pieces per row
#pragma unroll 4
    for (int p = tid; p < MT * PPR; p += NTH) {
      const int tok = p / PPR, c = p % PPR;
      const uint32_t dst = xsm + tok * (KT * 2) + (c >> 3) * 128 + (((c & 7) ^ ((tok & 1) << 2)) << 4);
      const __nv_bfloat16* src = xg + (size_t)(tok < M ? tok : 0) * KT + c * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  uint4 wm[D][RTW][3];
  uint32_t wt[D][RTW];
  uint4 xb[D][XG][NT];
  auto kblk = [&](int j) {
    const int kb = j * WK + kw;
    return (OPT & 2) ? (kb + (int)blockIdx.x) % KBN : kb;
  };
  auto load_w = [&](int j) {
    const int kb = kblk(j), sl = j % D;
#pragma unroll
    for (int r = 0; r < RTW; ++r) {
      const uint8_t* b = cw + ((size_t)(rbg0 + r) * KBN + kb) * C12_BLK;
      wm[sl][r][0] = dl_ldw(b + l * 16);
      wm[sl][r][1] = dl_ldw(b + 512 + l * 16);
      wm[sl][r][2] = dl_ldw(b + 1024 + l * 16);
      wt[sl][r] = dl_ldw32(b + 1536 + (l & DL_TWM) * 4);
    }
  };
  auto load_x = [&](int j) {
    if constexpr ((OPT & 8) != 0) return;
    const int kb = kblk(j), sl = j % D;
    if constexpr ((OPT & 512) != 0) {  // CUDA-core m = 1: all lanes take token 0's chunk at their quad position
      static_assert(FMT == 0 && NT == 1, "FMA path: B8 blocks, one token");
#pragma unroll
      for (int g = 0; g < XG; ++g) xb[sl][g][0] = dl_ldx(xg + kb * KB + g * 32 + (l & 3) * 8);
      return;
    }
    if constexpr ((OPT & 16) != 0) {
      // raw lines: xb[sl][2 seg + h][t] = token t * 8 + 4 h + l / 8, bytes [seg * 128 + (l & 7) * 16, +16) of the block
#pragma unroll
      for (int sg = 0; sg < XG / 2; ++sg)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok = t * 8 + 4 * h + (l >> 3);
            xb[sl][2 * sg + h][t] = tok < M ? dl_ldx(xg + (size_t)tok * KT + kb * KB + sg * 64 + (l & 7) * 8) : make_uint4(0u, 0u, 0u, 0u);
          }
      return;
    }
#pragma unroll
    for (int g = 0; g < XG; ++g)
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok = t * 8 + (l >> 2);
        xb[sl][g][t] = tok < M ? dl_ldx(xg + (size_t)tok * KT + kb * KB + g * 32 + (l & 3) * 8) : make_uint4(0u, 0u, 0u, 0u);
      }
  };
  auto load = [&](int j) {
    if (OPT & 1) { load_x(j); load_w(j); } else { load_w(j); load_x(j); }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j);
  if constexpr ((OPT & 8) != 0) {
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
  }
  if ((OPT & 4) && l == 0) wd[1] = dl_gt();
  const int frow = (tid / NP) % ROWS;
  const float sc = dl_ldf(scl + blockIdx.x * ROWS + frow);
  constexpr int NCH = (OPT & 64) ? 4 : ((OPT & 32) ? 2 : 1);
  float acc[RTW][NT][4];
  float acs[RTW][NT][NCH][4];
#pragma unroll
  for (int r = 0; r < RTW; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int h = 0; h < NCH; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acs[r][t][h][i] = 0.f;
#pragma unroll
  for (int j = 0; j < CW; ++j) {
    const int sl = j % D;
    if constexpr ((OPT & 8) != 0) {
      const int kb = kblk(j);
#pragma unroll
      for (int g = 0; g < XG; ++g)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok = t * 8 + (l >> 2), c = (kb * KB + g * 32) / 8 + (l & 3);
          xb[sl][g][t] = dl_lds128(xsm + tok * (KT * 2) + (c >> 3) * 128 + (((c & 7) ^ ((tok & 1) << 2)) << 4));
        }
    }
    if constexpr ((OPT & 16) != 0) {
      // lines -> fragments: dest lane (n = l / 4, q = l % 4), group 2 seg + gl holds chunk 4 gl + q of token n, which
      // sits in half h = n / 4 at lane ((n & 3) << 3) | (gl << 2) | q. Swap B's quads into A's other half first.
      const int rd0 = (((l >> 2) & 3) << 3) | ((l >> 4) << 2) | (l & 3), rd1 = rd0 ^ 4;
      const bool hi = (l & 4) != 0;
#pragma unroll
      for (int sg = 0; sg < XG / 2; ++sg)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          uint32_t* A = reinterpret_cast<uint32_t*>(&xb[sl][2 * sg][t]);
          uint32_t* B = reinterpret_cast<uint32_t*>(&xb[sl][2 * sg + 1][t]);
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t bx = __shfl_xor_sync(0xFFFFFFFFu, B[w], 4);
            const uint32_t y0 = hi ? bx : A[w], y1 = hi ? A[w] : bx;
            A[w] = __shfl_sync(0xFFFFFFFFu, y0, rd0);
            B[w] = __shfl_sync(0xFFFFFFFFu, y1, rd1);
          }
        }
    }
    if (OPT & 4) {  // block j's data present (a data-dependent branch, then the stamp)
      if (__any_sync(0xFFFFFFFFu, (wm[sl][0][0].x ^ wm[sl][RTW - 1][2].w ^ xb[sl][0][0].x ^ xb[sl][XG - 1][NT - 1].w) == 0x9E3779B9u)) wd[15] = 1;
      if (l == 0 && j < 11) wd[4 + j] = dl_gt();
    }
#pragma unroll
    for (int r = 0; r < RTW; ++r) {
      uint32_t a[4][4];
      dl_block(a, wm[sl][r][0], wm[sl][r][1], wm[sl][r][2], wt[sl][r], l);
      if ((OPT & 128) && r == RTW - 1 && j + D < CW) load_w(j + D);  // the W slot is free once decoded
      if constexpr ((OPT & 512) != 0) {
        // fp32 FMA: register (kk, j) = W[row l / 4][32 kk + 8 q + 2 j + {0, 1}], x word j of chunk kk
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xb[sl][kk][0]);
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            float& c = acs[r][0][(kk * 4 + jj) % NCH][0];
            c = fmaf(__uint_as_float(a[kk][jj] << 16), __uint_as_float(xw[jj] << 16), c);
            c = fmaf(__uint_as_float(a[kk][jj] & 0xFFFF0000u), __uint_as_float(xw[jj] & 0xFFFF0000u), c);
          }
        }
        continue;
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          if constexpr (FMT == 1) {
            const uint4& bv = xb[sl][kk >> 1][t];
            dl_mma(acs[r][t][(j * 4 + kk) % NCH], a[kk][0], a[kk][1], a[kk][2], a[kk][3], (kk & 1) ? bv.z : bv.x,
                   (kk & 1) ? bv.w : bv.y);
          } else {
            const uint4& bv = xb[sl][kk][t];
            dl_mma(acs[r][t][(j * 8 + 2 * kk) % NCH], a[kk][0], 0u, a[kk][1], 0u, bv.x, bv.y);
            dl_mma(acs[r][t][(j * 8 + 2 * kk + 1) % NCH], a[kk][2], 0u, a[kk][3], 0u, bv.z, bv.w);
          }
        }
    }
    if (j + D < CW) {
      if (OPT & 128) load_x(j + D);
      else load(j + D);
    }
  }
#pragma unroll
  for (int r = 0; r < RTW; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float v = acs[r][t][0][i];
#pragma unroll
        for (int h = 1; h < NCH; ++h) v += acs[r][t][h][i];
        acc[r][t][i] = v;
      }
  if constexpr ((OPT & 512) != 0) {  // quad lanes hold k slices of the same row: sum them (lane q = 0 keeps the row)
#pragma unroll
    for (int r = 0; r < RTW; ++r) {
      float v = acc[r][0][0];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      acc[r][0][0] = v;
    }
  }
  if (OPT & 4) {
    if (__any_sync(0xFFFFFFFFu, acc[0][0][0] == 1.2345f)) wd[3] = 1;
    if (l == 0) wd[2] = dl_gt();
  }
#pragma unroll
  for (int r = 0; r < RTW; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int row = r * RBH + (l >> 2), tok = t * 8 + (l & 3) * 2;
      float* p = red + (warp * WR + row) * P + tok;
      p[0] = acc[r][t][0];
      p[1] = acc[r][t][1];
      if constexpr (FMT == 1) {
        p[8 * P] = acc[r][t][2];
        p[8 * P + 1] = acc[r][t][3];
      }
    }
  __syncthreads();
  for (int i0 = 0; i0 < OUTS * NP; i0 += NTH) {
    const int i = i0 + tid;
    const int o = i / NP, q = i % NP;
    const int row = o % ROWS, tok = o / ROWS;
    const int rgi = row / WR, rr = row % WR;
    float v = 0.f;
    if (i < OUTS * NP) {
#pragma unroll
      for (int w = q; w < WK; w += NP) v += red[((w * RG + rgi) * WR + rr) * P + tok];
    }
#pragma unroll
    for (int d = NP / 2; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    if (i < OUTS * NP && q == 0 && tok < M) out[(size_t)tok * N + blockIdx.x * ROWS + row] = __float2bfloat16_rn(v * sc);
  }
  if ((OPT & 4) && l == 0) wd[3] = dl_gt();
}

template <int MT, int ROWS, int FMT, int RTW, int CW, int NW, int KT, int D, int OPT>
static int dl2_launch_t(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, int query,
                        cudaStream_t st, unsigned long long* dbg) {
  auto kern = dl2_gemm<MT, ROWS, FMT, RTW, CW, NW, KT, D, OPT>;
  constexpr int XSB = (OPT & 8) ? MT * KT * 2 : 0;
  static bool init = false;
  if (!init) {
    // static (red) + dynamic smem above 48 KB needs the opt-in even when the dynamic part alone is below it
    if (XSB > 0 && cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, XSB) != cudaSuccess) return -1;
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    init = true;
  }
  if (M < 1 || M > MT || K != KT || N % ROWS != 0) return -3;
  if ((OPT & 4) && dbg == nullptr) return -4;
  if (query) return N / ROWS;
  kern<<<N / ROWS, NW * 32, XSB, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, scl, M, N, dbg);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

__global__ void dl_image_k(const uint8_t* __restrict__ cw, uint32_t* __restrict__ img, int NB) {
  const int u = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (u >= NB) return;
  const uint8_t* b = cw + (size_t)u * C12_BLK;
  const uint4 ml = dl_ldw(b + l * 16), mh = dl_ldw(b + 512 + l * 16), ev = dl_ldw(b + 1024 + l * 16);
  const uint32_t tw = dl_ldw32(b + 1536 + (l & DL_TWM) * 4);
  uint32_t a[4][4];
  dl_block(a, ml, mh, ev, tw, l);
  for (int kk = 0; kk < 4; ++kk)
    for (int j = 0; j < 4; ++j) img[((size_t)u * 32 + l) * 16 + kk * 4 + j] = a[kk][j];
}
void dl_image(const void* cw, void* img, int NB, cudaStream_t st) {
  dl_image_k<<<(NB + 3) / 4, 128, 0, st>>>((const uint8_t*)cw, (uint32_t*)img, NB);
}

int dl_run(int cfg, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, int query,
           cudaStream_t st, unsigned long long* dbg) {
  switch (cfg) {
    case 0: return dl2_launch_t<8, 8, 0, 1, 2, 16, 4096, 2, 48>(cw, x, out, scl, M, N, K, query, st, dbg);
    case 1: return dl2_launch_t<8, 64, 1, 1, 4, 16, 1024, 3, 211>(cw, x, out, scl, M, N, K, query, st, dbg);
    default: return -100;
  }
}

#ifndef DQ_DIAG
#define DQ_DIAG 0  // dev only: 1 no x loads, 2 no trailer loads, 4 no mma (xor the decoded words), 8 no decode (mma on raw
                   // words), 12: neither (xor the raw words), 16 blocks at a 1536 B stride, 32 owners skip the helper
                   // words, 64 no piece publish (ticket / sum / store skipped)
#endif
DEVI uint32_t dq_ld_relaxed(const float* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEVI void dq_st_relaxed(float* p, uint32_t v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }

template <int MT, int NW, int D, int OPT>
__global__ void __launch_bounds__(NW * 32, 1)
dlq_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
         const float* __restrict__ scl, float* __restrict__ ws, int M, unsigned long long* __restrict__ dbg,
         const uint4* __restrict__ trl) {
  constexpr int KT = 8192, KB = 64, KBN = KT / KB, N = 2304;
  constexpr int NT = MT / 8, XG = 2;
  // piece units per warp (NW = 32: warps 0..15 take one piece unit, the others none), main units per warp
  // NW > 16: warps 0..15 take one piece unit each; main units round-robin, the last round partial when NW does not
  // divide KBN (MU = ceil): a warp's unit u is "valid" when it exists
  constexpr int PU = NW <= 16 ? 16 / NW : 1, MU = (KBN + NW - 1) / NW, U = PU + MU;
  static_assert((NW > 16 || PU * NW == 16) && D >= 1 && D <= U, "warps must tile the units");
  constexpr int NTH = NW * 32, P = MT + 1;
  constexpr int NCH = (OPT & 64) ? 4 : ((OPT & 32) ? 2 : 1);
  __shared__ float red[NW * 16 * P];     // main partials [warp][row][tok]
  __shared__ float pred[NW * 16 * P];    // piece partials
  __shared__ float psum[16 * MT];        // the CTA's piece sum (owner) [row][tok]
  __shared__ int pticket;
  const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31;
  const int c = blockIdx.x, own = (c & 7) == 0;
  const int rbm = c, rbe = 128 + (c >> 3), kp0 = (c & 7) * 16;
  unsigned long long* wd = dbg + ((size_t)c * NW + warp) * ((OPT & 16384) ? 16 : 8);
  if ((OPT & 2) && l == 0) wd[0] = dl_gt();
  if (tid == 0) pticket = 0;
  // OPT 131072: the CTA barrier that publishes pticket at entry, before any load: placed after the loads, ptxas hoists unit
  // 0's decode above it, so every warp's first re-issue waits for the CTA's slowest unit-0 arrival
  if constexpr ((OPT & 131072) != 0) __syncthreads();
  uint4 wm[D][3];
  uint32_t wt[D];
  uint4 xb[D][XG][NT];
  // unit u of this warp: u < PU: piece unit (rbe, kp0 + u * NW + warp); else main (rbm, (u - PU) * NW + warp)
  auto rb_of = [&](int u) { return u < PU ? rbe : rbm; };
  // OPT 32768: main k blocks rotated by 16 (c % 8) so the CTAs do not all read the same x lines at the same time
  const int krot = (OPT & 32768) ? 16 * (c & 7) : 0;
  auto kb_of = [&](int u) { return u < PU ? kp0 + u * NW + warp : ((u - PU) * NW + warp + krot) % KBN; };
  const bool nopiece = NW > 16 && warp >= 16;  // no piece unit: unit 0 is skipped
  // compile-time for every unit but the partial last round (u is a constant in the unrolled loops)
  auto valid = [&](int u) {
    if (u < PU) return NW <= 16 || !nopiece;
    if (u - PU < KBN / NW) return true;
    return (u - PU) * NW + warp < KBN;
  };
  constexpr bool C12C = (OPT & 8192) != 0;
  static_assert(!(OPT & 524288) || !(OPT & (512 | 1024 | 2048 | 4096 | 8192)), "main_order: only the plain load path");
  constexpr int TRW = (C12_BLK - 1536) / 16;  // 16-byte words per trailer (1 or 2)
  uint4 tq[TRW];
  if constexpr (C12C) {
    static_assert(U <= 32, "one lane per unit");
    const int uu = l < U ? l : 0;
#pragma unroll
    for (int q = 0; q < TRW; ++q)
      tq[q] = (l < U && valid(uu)) ? dl_ldw(trl + ((size_t)rb_of(uu) * KBN + kb_of(uu)) * TRW + q)
                                               : make_uint4(0u, 0u, 0u, 0u);
  }
  // OPT 524288: the main region (row blocks 0..127) stored [kb / 16][rb][kb % 16] (split_main_order), so at any time
  // the 128 CTAs stream one contiguous window instead of 128 separate ones; the extra row blocks keep [rb][kb]
  auto blk_of = [&](int u) -> size_t {
    const int rb = rb_of(u), kb = kb_of(u);
    if ((OPT & 524288) && rb < 128) return ((size_t)(kb >> 4) * 128 + rb) * 16 + (kb & 15);
    return (size_t)rb * KBN + kb;
  };
  auto load_w = [&](int u) {
    const int sl = u % D;
    const uint8_t* b = cw + blk_of(u) * (C12C || (DQ_DIAG & 16) ? 1536 : C12_BLK);
    wm[sl][0] = dl_ldw(b + l * 16);
    wm[sl][1] = dl_ldw(b + 512 + l * 16);
    wm[sl][2] = dl_ldw(b + 1024 + l * 16);
    if constexpr (!C12C) wt[sl] = (DQ_DIAG & 2) ? 0u : dl_ldw32(b + 1536 + (l & DL_TWM) * 4);
  };
  auto load_x = [&](int u) {
    const int sl = u % D, kb = kb_of(u);
    if constexpr ((OPT & 16) != 0) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok = t * 8 + 4 * h + (l >> 3);
          xb[sl][h][t] = (DQ_DIAG & 1) ? make_uint4(0x3f803f80u + l, 0x3f803f80u + u, 0x3f803f80u, 0x3f803f80u + h)
                        : tok < M ? dl_ldx(xg + (size_t)tok * KT + kb * KB + (l & 7) * 8) : make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
#pragma unroll
      for (int g = 0; g < XG; ++g)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok = t * 8 + (l >> 2);
          xb[sl][g][t] = tok < M ? dl_ldx(xg + (size_t)tok * KT + kb * KB + g * 32 + (l & 3) * 8) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
  };
  // OPT 1048576 (m = 1 only): token 0's 128 bytes of x per unit are one 32-bit word per lane, all U of them loaded at
  // entry (U registers) instead of riding the W ring; per unit 8 shuffles build lanes 0..3's B fragments (others 0)
  constexpr bool X1 = (OPT & 1048576) != 0;
  static_assert(!X1 || (MT == 8 && (OPT & (16 | 1)) == 0), "X1: MT 8, its own x path");
  uint32_t xw[X1 ? U : 1];
  auto load = [&](int u) {
    if (!valid(u)) return;
    if constexpr (X1) { load_w(u); return; }
    if (OPT & 1) { load_x(u); load_w(u); } else { load_w(u); load_x(u); }
  };
  if constexpr (X1) {
#pragma unroll
    for (int u = 0; u < U; ++u)
      xw[u] = valid(u) ? dl_ldw32(xg + kb_of(u) * KB + 2 * l) : 0u;
  }
  if constexpr ((OPT & 512) != 0) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (u < PU && nopiece) continue;
      if (l < (C12_BLK + 127) / 128) {
        const uint8_t* b = cw + ((size_t)rb_of(u) * KBN + kb_of(u)) * C12_BLK + l * 128;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(b));
      }
    }
  }
  if constexpr ((OPT & 1024) != 0) {
    if (l < U && !(l < PU && nopiece)) {
      const uint8_t* b = cw + ((size_t)rb_of(l) * KBN + kb_of(l)) * C12_BLK;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(b), "r"((uint32_t)C12_BLK) : "memory");
    }
  }
  constexpr int PD = (OPT & 4096) ? 4 : ((OPT & 2048) ? 2 : 0);
  auto pref = [&](int u) {
    if (u < U && valid(u) && l < (C12_BLK + 127) / 128) {
      const uint8_t* b = cw + ((size_t)rb_of(u) * KBN + kb_of(u)) * C12_BLK + l * 128;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(b));
    }
  };
#pragma unroll
  for (int u = 0; u < D; ++u) load(u);
#pragma unroll
  for (int u = D; u < D + PD; ++u) pref(u);
  if constexpr ((OPT & 131072) == 0) __syncthreads();  // pticket initialised (the loads are in flight)
  // scales: final-pass rows (main: frow; extra: frow), loaded at entry
  constexpr int OUTS = 16 * MT;
  static_assert(NTH >= OUTS, "one output per thread in the final passes");
  const int frow = tid % 16, ftok = tid / 16;
  const float scm = dl_ldf(scl + rbm * 16 + frow);
  const float sce = own ? dl_ldf(scl + rbe * 16 + frow) : 0.f;
  float acs[NT][NCH][4];
  auto zero = [&]() {
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int h = 0; h < NCH; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) acs[t][h][i] = 0.f;
  };
  auto dump = [&](float* dst) {  // chains -> smem partial [warp][row][tok]
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = acs[t][0][i];
#pragma unroll
        for (int h = 1; h < NCH; ++h) v[i] += acs[t][h][i];
      }
      const int row = l >> 2, tok = t * 8 + (l & 3) * 2;
      float* p = dst + (warp * 16 + row) * P + tok;
      p[0] = v[0]; p[1] = v[1]; p[8 * P] = v[2]; p[8 * P + 1] = v[3];
    }
  };
  zero();
  uint32_t hr[7];
  float* p0 = ws + (size_t)c * (16 * MT) + frow * MT + ftok;
#pragma unroll
  for (int h = 0; h < 7; ++h) hr[h] = 0xFFFFFFFFu;
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int sl = u % D;
    const bool skip = !valid(u);
    if (PD > 0) pref(u + D + PD);
    if ((OPT & 256) && u == (U >= 4 ? U - 3 : U - 1) && own && tid < OUTS) {
#pragma unroll
      for (int h = 0; h < 7; ++h) hr[h] = dq_ld_relaxed(p0 + (h + 1) * (16 * MT));
    }
    if (!skip) {
    if (OPT & 16384) {  // dev: unit u's W and x present (a data-dependent branch, then the stamp)
      if (__any_sync(0xFFFFFFFFu, (wm[sl][0].x ^ wm[sl][2].w ^ xb[sl][0][0].x ^ xb[sl][XG - 1][NT - 1].w) == 0x9E3779B9u)) wd[15] = 1;
      if (l == 0 && u < 11) wd[4 + u] = dl_gt();
    }
    auto shuffle_x = [&]() {
      if constexpr ((OPT & 16) != 0) {
        const int rd0 = (((l >> 2) & 3) << 3) | ((l >> 4) << 2) | (l & 3), rd1 = rd0 ^ 4;
        const bool hi = (l & 4) != 0;
  #pragma unroll
        for (int t = 0; t < NT; ++t) {
          uint32_t* A = reinterpret_cast<uint32_t*>(&xb[sl][0][t]);
          uint32_t* B = reinterpret_cast<uint32_t*>(&xb[sl][1][t]);
  #pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t bx = __shfl_xor_sync(0xFFFFFFFFu, B[w], 4);
            const uint32_t y0 = hi ? bx : A[w], y1 = hi ? A[w] : bx;
            A[w] = __shfl_sync(0xFFFFFFFFu, y0, rd0);
            B[w] = __shfl_sync(0xFFFFFFFFu, y1, rd1);
          }
        }
      }
    };
    if constexpr (X1) {
      // lane q < 4 needs words 16 g + 4 q + {0..3} of the unit (k = 32 g + 8 q + {0..7}); lanes 4..31 hold token 1..7: 0
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        uint32_t v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __shfl_sync(0xFFFFFFFFu, xw[u], 16 * g + 4 * (l & 3) + j);
        xb[sl][g][0] = l < 4 ? make_uint4(v[0], v[1], v[2], v[3]) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if constexpr ((OPT & 262144) == 0) shuffle_x();
    uint32_t a[4][4];
    if (DQ_DIAG & 8) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 q4 = wm[sl][kk % 3];
        a[kk][0] = q4.x ^ wt[sl]; a[kk][1] = q4.y; a[kk][2] = q4.z; a[kk][3] = q4.w & 0x3f7f3f7fu;
      }
    } else if constexpr (C12C) {
      // the trailer of unit u sits in lane u: its count by one shuffle, the entries only when there are escapes
      dl_step(a[0], wm[sl][0].x, wm[sl][0].y, wm[sl][2].x);
      dl_step(a[1], wm[sl][0].z, wm[sl][0].w, wm[sl][2].y);
      dl_step(a[2], wm[sl][1].x, wm[sl][1].y, wm[sl][2].z);
      dl_step(a[3], wm[sl][1].z, wm[sl][1].w, wm[sl][2].w);
      const uint32_t cnt = __shfl_sync(0xFFFFFFFFu, tq[0].x, u);
      if (cnt != 0u) {  // warp-uniform, rare
        dl_patch(a, __shfl_sync(0xFFFFFFFFu, tq[0].y, u), l);
        if (cnt > 1) dl_patch(a, __shfl_sync(0xFFFFFFFFu, tq[0].z, u), l);
        if (cnt > 2) dl_patch(a, __shfl_sync(0xFFFFFFFFu, tq[0].w, u), l);
#if C12_TRE > 3
        if (cnt > 3) dl_patch(a, __shfl_sync(0xFFFFFFFFu, tq[TRW - 1].x, u), l);
        if (cnt > 4) dl_patch(a, __shfl_sync(0xFFFFFFFFu, tq[TRW - 1].y, u), l);
        if (cnt > 5) dl_patch(a, __shfl_sync(0xFFFFFFFFu, tq[TRW - 1].z, u), l);
        if (cnt > 6) dl_patch(a, __shfl_sync(0xFFFFFFFFu, tq[TRW - 1].w, u), l);
#endif
      }
    } else
    dl_block(a, wm[sl][0], wm[sl][1], wm[sl][2], wt[sl], l);
    if ((OPT & 128) && u + D < U) load_w(u + D);  // the W slot is free once decoded
    if constexpr ((OPT & 262144) != 0) shuffle_x();  // x into fragments only after the W slot is re-issued
    if (DQ_DIAG & 4) {
      uint32_t hh = 0;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) hh ^= a[kk][0] ^ a[kk][1] ^ a[kk][2] ^ a[kk][3];
#pragma unroll
      for (int t = 0; t < NT; ++t) hh ^= xb[sl][0][t].x ^ xb[sl][1][t].w ^ xb[sl][0][t].z ^ xb[sl][1][t].y;
      acs[0][0][0] += __uint_as_float(hh & 0x3f7fffffu);
    } else
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const uint4& bv = xb[sl][kk >> 1][t];
        dl_mma(acs[t][(u * 4 + kk) % NCH], a[kk][0], a[kk][1], a[kk][2], a[kk][3], (kk & 1) ? bv.z : bv.x,
               (kk & 1) ? bv.w : bv.y);
      }
    if (u + D < U) {
      if (OPT & 128) load_x(u + D);
      else load(u + D);
    }
    } else if (u + D < U) {
      load(u + D);
    }
    if (u == PU - 1 && !(DQ_DIAG & 64)) {
      // piece done: warp partial -> smem; the CTA's last warp sums and publishes
      dump(pred);
      zero();
      __threadfence_block();
      __syncwarp();
      int tk = 0;
      if (l == 0) tk = atomicAdd(&pticket, 1);
      tk = __shfl_sync(0xFFFFFFFFu, tk, 0);
      if (tk == NW - 1) {
        __threadfence_block();
        if constexpr ((OPT & 65536) != 0) {
          // all of this lane's partial loads in flight at once (plain LDS after the fence; same summation order)
          asm volatile("" ::: "memory");
          constexpr int OL = OUTS / 32;
          float v[OL];
#pragma unroll
          for (int j = 0; j < OL; ++j) v[j] = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w)
#pragma unroll
            for (int j = 0; j < OL; ++j) {
              const int i = l + 32 * j, row = i % 16, tok = i / 16;
              v[j] += pred[(w * 16 + row) * P + tok];
            }
#pragma unroll
          for (int j = 0; j < OL; ++j) {
            const int i = l + 32 * j, row = i % 16, tok = i / 16;
            if (own) psum[row * MT + tok] = v[j];
            else dq_st_relaxed(ws + (size_t)c * (16 * MT) + row * MT + tok, __float_as_uint(v[j]));
          }
        } else {
        for (int i = l; i < OUTS; i += 32) {
          const int row = i % 16, tok = i / 16;
          float v = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) v += *(volatile float*)&pred[(w * 16 + row) * P + tok];
          if (own) psum[row * MT + tok] = v;
          else dq_st_relaxed(ws + (size_t)c * (16 * MT) + row * MT + tok, __float_as_uint(v));
        }
        }
      }
      if ((OPT & 2) && l == 0) wd[1] = dl_gt();
    }
  }
  if ((OPT & 2) && l == 0) wd[2] = dl_gt();
  dump(red);
  __syncthreads();
  if (tid < OUTS && ftok < M) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) v += red[(w * 16 + frow) * P + ftok];
    out[(size_t)ftok * N + rbm * 16 + frow] = __float2bfloat16_rn(v * scm);
  }
  if (own && tid < OUTS && !(DQ_DIAG & 32)) {
    // the 7 helper words of this output: all loads in flight at once, re-poll only the missing ones
    uint32_t* r = hr;
    if (!(OPT & 256)) {
#pragma unroll
      for (int h = 0; h < 7; ++h) r[h] = dq_ld_relaxed(p0 + (h + 1) * (16 * MT));
    }
    bool pend = true;
    while (pend) {
      pend = false;
#pragma unroll
      for (int h = 0; h < 7; ++h)
        if (r[h] == 0xFFFFFFFFu) { r[h] = dq_ld_relaxed(p0 + (h + 1) * (16 * MT)); pend = true; }
    }
    float v = psum[frow * MT + ftok];
#pragma unroll
    for (int h = 0; h < 7; ++h) {
      v += __uint_as_float(r[h]);
      dq_st_relaxed(p0 + (h + 1) * (16 * MT), 0xFFFFFFFFu);
    }
    if (ftok < M) out[(size_t)ftok * N + rbe * 16 + frow] = __float2bfloat16_rn(v * sce);
  }
  if ((OPT & 2) && l == 0) wd[3] = dl_gt();
}

template <int MT, int NW, int D, int OPT>
static int dlq_launch_t(const void* cw, const void* x, void* out, const float* scl, float* ws, int M, int N, int K,
                        int query, cudaStream_t st, unsigned long long* dbg, const void* trl) {
  auto kern = dlq_gemm<MT, NW, D, OPT>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    init = true;
  }
  if (M < 1 || M > MT || K != 8192 || N != 2304) return -3;
  if ((OPT & 1048576) && M != 1) return -3;
  if ((OPT & 2) && dbg == nullptr) return -4;
  if ((OPT & 8192) && trl == nullptr) return -5;
  if (query) {
    int per_sm = 0, dev = 0, nsm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NW * 32, 0);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    return (long long)per_sm * nsm >= 128 ? 128 : 0;  // owners spin on helpers: all 128 CTAs co-resident
  }
  kern<<<128, NW * 32, 0, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, scl, ws, M, dbg,
                                (const uint4*)trl);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int dlq_run(int cfg, const void* cw, const void* x, void* out, const float* scl, float* ws, int M, int N, int K, int query,
            cudaStream_t st, unsigned long long* dbg, const void* trl) {
  switch (cfg) {
    case 0: return dlq_launch_t<8, 16, 3, 432>(cw, x, out, scl, ws, M, N, K, query, st, dbg, trl);
    case 1: return dlq_launch_t<8, 16, 3, 1048960>(cw, x, out, scl, ws, M, N, K, query, st, dbg, trl);
    default: return -100;
  }
}

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__


DEVI void r2_mma(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
DEVI uint4 r2_ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint4 r2_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint64_t r2_timer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI unsigned long long r2_ld_relaxed64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEVI unsigned long long r2_atom_add64(unsigned long long* p, unsigned long long v) {
  unsigned long long o;
  asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory");
  return o;
}

// wf: [16 tiles][512 steps][2 (hi, lo)][32 lanes] uint4. 1D grid: GC = (16 / RT) * S compute CTAs, then (ZM 5) H
// helpers. block (RT * WPT + 1) * 32: warps 0..NW-1 compute, warp NW controls.
// ctr (uint64): [0] count, [1] generation (ZM 0); [2] tickets, [3] helper arrivals (ZM 5); [4] tickets (ZM 6).
// OPT bits: 1 x as full 128-byte lines (warp-load = 4 tokens x 128 B) moved into the B fragments with shuffles,
// 2 / 4: 2 / 4 independent accumulator chains, 8: stamps (dev): per CTA [0] entry, [1] warp 0 mma done, [2] epilogue
// start, [3] end, [4] helper zeroed, [5] ticket, [6] helpers seen; per warp dbg[4096 + 32 CTA + warp]: its W and x present;
// 16 (ZM 5): the control warp issues the ticket and then a relaxed load of the helper count every ~100 ns without
// waiting for the previous one (16 in flight), so it sees the helpers one L2 latency after they finish instead of one
// full poll round trip later; 32: the epilogue adds with red.global.add.v4.f32 (4 consecutive rows of a token)
template <int MTOK, int RT, int WPT, int S, int ZM, int OPT>
__global__ void __launch_bounds__((RT * WPT + 1) * 32, 1)
rdl3_k(const uint4* __restrict__ wf, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int M,
       unsigned long long* __restrict__ ctr, unsigned long long* __restrict__ dbg, int H) {
  if constexpr ((OPT & 8) == 0) dbg = nullptr;  // timestamps compiled out unless OPT 8 (dev; their branches cost 2-4 %)
  constexpr int NT = MTOK / 8;
  constexpr int NW = RT * WPT;
  constexpr int STEPS = 512;
  constexpr int SPS = STEPS / S;
  constexpr int SPW = SPS / WPT;
  static_assert(SPW * WPT * S == STEPS && SPW % 2 == 0, "steps must split evenly into pairs");
  constexpr int KT = 8192, N = 256, TILES = 16 / RT, GC = TILES * S;
  static_assert((GC & (GC - 1)) == 0, "ticket weights need a power-of-two grid");
  const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31;
  const int bid = (ZM == 5) ? (int)blockIdx.x - H : (int)blockIdx.x;  // ZM 5: the H helpers come first
  __shared__ float red[NW][16][MTOK + 1];
  __shared__ volatile int ready_s;
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 0] = r2_timer();
  if (ZM == 5 && bid < 0) {
    // helper: zero a share of the output, publish
    const int hb = blockIdx.x;
    const int total4 = M * (N / 4);
    float4* o4 = reinterpret_cast<float4*>(out);
    for (int i = hb * blockDim.x + tid; i < total4; i += H * blockDim.x) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      if (dbg) dbg[blockIdx.x * 8 + 4] = r2_timer();
      asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 3) : "memory");
    }
    return;
  }
  const int tile_blk = bid % TILES, kz = bid / TILES;
  if (warp < NW) {
    const int rt = warp / WPT, wk = warp % WPT;
    const int tile = tile_blk * RT + rt;
    const int s0 = kz * SPS + wk * SPW;
    uint4 a[SPW][2];
    uint4 b[SPW / 2][NT];
    const uint4* wp = wf + ((size_t)tile * STEPS + s0) * 64 + l;
#pragma unroll
    for (int i = 0; i < SPW; ++i) {
      a[i][0] = r2_ldw(wp + i * 64);
      a[i][1] = r2_ldw(wp + i * 64 + 32);
    }
    const int q = l & 3, tr = l >> 2;
    static_assert(!(OPT & 1) || SPW % 4 == 0, "line loads: whole 64-k segments per warp");
    if constexpr ((OPT & 1) != 0) {
      // b[2 sg + h][t] = token t * 8 + 4 h + l / 8, bytes [(s0 * 16 + sg * 64) * 2 + (l & 7) * 16, +16)
#pragma unroll
      for (int sg = 0; sg < SPW / 4; ++sg)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok = t * 8 + 4 * h + (l >> 3);
            b[2 * sg + h][t] = tok < M ? r2_ldx(x + (size_t)tok * KT + s0 * 16 + sg * 64 + (l & 7) * 8) : make_uint4(0u, 0u, 0u, 0u);
          }
    } else {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = t * 8 + tr;
#pragma unroll
      for (int p = 0; p < SPW / 2; ++p)
        b[p][t] = tok < M ? r2_ldx(x + (size_t)tok * KT + (s0 + 2 * p) * 16 + q * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    }
    if constexpr ((OPT & 8) != 0) {
      if (__any_sync(0xFFFFFFFFu, (a[SPW - 1][1].w ^ a[0][0].x ^ b[SPW / 2 - 1][NT - 1].w ^ b[0][0].x) == 0x9E3779B9u)) dbg[4095] = 1;
      if (l == 0) dbg[4096 + blockIdx.x * 32 + warp] = r2_timer();
    }
    constexpr int NCH = (OPT & 4) ? 4 : ((OPT & 2) ? 2 : 1);
    float acs[NT][NCH][4];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int c = 0; c < NCH; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) acs[t][c][i] = 0.f;
    if constexpr ((OPT & 1) != 0) {
      const int rd0 = (((l >> 2) & 3) << 3) | ((l >> 4) << 2) | (l & 3), rd1 = rd0 ^ 4;
      const bool hi = (l & 4) != 0;
#pragma unroll
      for (int sg = 0; sg < SPW / 4; ++sg)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          uint32_t* A = reinterpret_cast<uint32_t*>(&b[2 * sg][t]);
          uint32_t* B = reinterpret_cast<uint32_t*>(&b[2 * sg + 1][t]);
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t bx = __shfl_xor_sync(0xFFFFFFFFu, B[w], 4);
            const uint32_t y0 = hi ? bx : A[w], y1 = hi ? A[w] : bx;
            A[w] = __shfl_sync(0xFFFFFFFFu, y0, rd0);
            B[w] = __shfl_sync(0xFFFFFFFFu, y1, rd1);
          }
        }
    }
#pragma unroll
    for (int i = 0; i < SPW; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          const uint4& bv = b[i / 2][t];
          r2_mma(acs[t][(2 * i + h) % NCH], a[i][h], (i & 1) ? bv.z : bv.x, (i & 1) ? bv.w : bv.y);
        }
    float acc[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float v = acs[t][0][i];
#pragma unroll
        for (int c = 1; c < NCH; ++c) v += acs[t][c][i];
        acc[t][i] = v;
      }
    if (dbg && l == 0 && warp == 0) dbg[blockIdx.x * 8 + 1] = r2_timer();
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int row = l >> 2, tok = t * 8 + (l & 3) * 2;
      red[warp][row][tok] = acc[t][0];
      red[warp][row][tok + 1] = acc[t][1];
      red[warp][row + 8][tok] = acc[t][2];
      red[warp][row + 8][tok + 1] = acc[t][3];
    }
  } else if (S > 1 && ZM != 7) {
    // control warp
    if (ZM == 0 || ZM == 6) {
      unsigned long long g0 = 0;
      if (ZM == 0 && l == 0) g0 = r2_ld_relaxed64(ctr + 1);
      const int total4 = M * (N / 4);
      const int per = (total4 + GC - 1) / GC;
      const int z0 = bid * per, z1 = min(z0 + per, total4);
      float4* o4 = reinterpret_cast<float4*>(out);
      for (int i = z0 + l; i < z1; i += 32) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      __syncwarp();
      if (l == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        if (dbg) dbg[blockIdx.x * 8 + 4] = r2_timer();
        if (ZM == 0) {
          const unsigned long long old = r2_atom_add64(ctr, 1ull);
          if (old == GC - 1) {
            ctr[0] = 0;
            asm volatile("red.release.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 1) : "memory");
          }
          if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
          unsigned long long g;
          do { g = r2_ld_relaxed64(ctr + 1); } while (g == g0);
        } else {
          const unsigned long long t = r2_atom_add64(ctr + 4, 1ull);
          if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
          const unsigned long long target = (t / GC + 1) * GC;
          unsigned long long c;
          do { c = r2_ld_relaxed64(ctr + 4); } while (c < target);
        }
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        if (dbg) dbg[blockIdx.x * 8 + 6] = r2_timer();
      }
    } else if (ZM == 5 && (OPT & 16) != 0) {
      if (l == 0) {
        constexpr int NP = 16;
        unsigned long long t, c[NP];
        asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], %2;" : "=l"(t) : "l"(ctr + 2), "l"((1ull << 20) / GC) : "memory");
#pragma unroll
        for (int k = 0; k < NP; ++k) {
          asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(c[k]) : "l"(ctr + 3) : "memory");
          const long long c0 = clock64();
          while (clock64() - c0 < 200) {}
        }
        const unsigned long long target = ((t >> 20) + 1) * (unsigned long long)H;
        if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
        bool seen = false;
#pragma unroll
        for (int k = 0; k < NP; ++k)  // in issue order; stop at the first poll that saw the helpers
          if (c[k] >= target) { seen = true; break; }
        if (!seen) {
          unsigned long long cc;
          do { cc = r2_ld_relaxed64(ctr + 3); } while (cc < target);
        }
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        if (dbg) dbg[blockIdx.x * 8 + 6] = r2_timer();
      }
    } else if (ZM == 5) {
      if (l == 0) {
        // tickets weigh 2^20 / GC: a launch adds 2^20 whatever its grid, t >> 20 is its index
        const unsigned long long t = r2_atom_add64(ctr + 2, (1ull << 20) / GC);
        if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
        const unsigned long long target = ((t >> 20) + 1) * (unsigned long long)H;
        unsigned long long c;
        do { c = r2_ld_relaxed64(ctr + 3); } while (c < target);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        if (dbg) dbg[blockIdx.x * 8 + 6] = r2_timer();
      }
    }
    __syncwarp();
  }
  __syncthreads();
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 2] = r2_timer();
  const int row0 = tile_blk * RT * 16;
  if constexpr ((OPT & 32) != 0 && S > 1) {
    for (int i = tid; i < RT * 4 * MTOK; i += (NW + 1) * 32) {
      const int g = i % (RT * 4), tok = i / (RT * 4);
      if (tok >= M) continue;
      const int rt = g / 4, r = (g % 4) * 4;
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < WPT; ++w)
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] += red[rt * WPT + w][r + j][tok];
      float* p = out + (size_t)tok * N + row0 + g * 4;
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
    }
    if (dbg && tid == 0) dbg[blockIdx.x * 8 + 3] = r2_timer();
    return;
  }
  for (int i = tid; i < RT * 16 * MTOK; i += (NW + 1) * 32) {
    const int row = i % (RT * 16), tok = i / (RT * 16);
    if (tok >= M) continue;
    const int rt = row / 16, r = row % 16;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WPT; ++w) v += red[rt * WPT + w][r][tok];
    float* p = out + (size_t)tok * N + row0 + row;
    if (S > 1) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
    else *p = v;
  }
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 3] = r2_timer();
}

__global__ void rdl3_stamp_k(unsigned long long* d) { if (threadIdx.x == 0) d[0] = r2_timer(); }
void rdl3_stamp(unsigned long long* d, cudaStream_t st) { rdl3_stamp_k<<<1, 32, 0, st>>>(d); }

template <int MTOK, int RT, int WPT, int S, int ZM, int OPT>
static int rdl3_launch_t(const void* wf, const void* x, void* out, int M, int N, int K, unsigned long long* ctr,
                         unsigned long long* dbg, int H, int query, cudaStream_t st) {
  auto kern = rdl3_k<MTOK, RT, WPT, S, ZM, OPT>;
  constexpr int NTH = (RT * WPT + 1) * 32;
  constexpr int GC = (16 / RT) * S;
  if (M > MTOK || M < 1 || K != 8192 || N != 256) return -3;
  if (ZM != 5) H = 0;
  if (ZM == 5 && H < 1) return -4;
  // one CTA per SM (helpers must land on SMs without a compute CTA): pad with dynamic smem
  const int smem = ZM == 5 ? 120 * 1024 : 0;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -1;
    init = true;
  }
  if (S > 1 && ZM != 7) {
    int per_sm = 0, dev = 0, nsm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NTH, smem);
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    // ZM 0 / 6: every CTA waits for every other (all resident); ZM 5: compute CTAs wait only for the helpers, which
    // are dispatched first, so residency is a speed matter (helpers on SMs of their own), not a correctness one
    if (ZM != 5 && (long long)GC > (long long)per_sm * nsm) return query ? 0 : -8;
    if (ZM == 5 && (long long)GC + H > (long long)per_sm * nsm) return query ? 0 : -9;
    if (!query && ctr == nullptr) return -7;
  }
  if (query) return 1;
  kern<<<GC + H, NTH, smem, st>>>((const uint4*)wf, (const __nv_bfloat16*)x, (float*)out, M, ctr, dbg, H);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int rdl3_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, unsigned long long* ctr,
             unsigned long long* dbg, int H, int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return rdl3_launch_t<8, 2, 4, 16, 5, 32>(wf, x, out, M, N, K, ctr, dbg, H, query, st);
    case 1: return rdl3_launch_t<16, 2, 4, 16, 5, 32>(wf, x, out, M, N, K, ctr, dbg, H, query, st);
    case 2: return rdl3_launch_t<32, 2, 4, 16, 5, 32>(wf, x, out, M, N, K, ctr, dbg, H, query, st);
    default: return -100;
  }
}
"""
A2_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
int dl_run(int cfg, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, int query,
           cudaStream_t st, unsigned long long* dbg);
void dl_image(const void* cw, void* img, int NB, cudaStream_t st);
int64_t dlrun(int64_t cfg, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor scl, int64_t M, int64_t N,
              int64_t K, int64_t query, std::optional<torch::Tensor> dbg) {
  int r = dl_run((int)cfg, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (const float*)scl.data_ptr(), (int)M, (int)N,
                 (int)K, (int)query, at::cuda::getCurrentCUDAStream(),
                 dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr);
  TORCH_CHECK(query || r == 0, "dl2 launch failed: ", r);
  return r;
}
void dlimage(torch::Tensor cw, torch::Tensor img, int64_t NB) {
  dl_image(cw.data_ptr(), img.data_ptr(), (int)NB, at::cuda::getCurrentCUDAStream());
}

int dlq_run(int cfg, const void* cw, const void* x, void* out, const float* scl, float* ws, int M, int N, int K, int query,
            cudaStream_t st, unsigned long long* dbg, const void* trl);
int64_t dqrun(int64_t cfg, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor scl, torch::Tensor ws,
              int64_t M, int64_t N, int64_t K, int64_t query, std::optional<torch::Tensor> dbg,
              std::optional<torch::Tensor> trl) {
  int r = dlq_run((int)cfg, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (const float*)scl.data_ptr(),
                  (float*)ws.data_ptr(), (int)M, (int)N, (int)K, (int)query, at::cuda::getCurrentCUDAStream(),
                  dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr,
                  trl.has_value() ? trl->data_ptr() : nullptr);
  TORCH_CHECK(query || r == 0, "dlq launch failed: ", r);
  return r;
}

int rdl3_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, unsigned long long* ctr,
             unsigned long long* dbg, int H, int query, cudaStream_t st);
int64_t r3drun(int64_t cfg, torch::Tensor wf, torch::Tensor x, torch::Tensor out, int64_t M, torch::Tensor ctr, int64_t H,
               int64_t query) {
  int r = rdl3_run((int)cfg, wf.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, 256, 8192,
                   (unsigned long long*)ctr.data_ptr(), nullptr, (int)H, (int)query, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "rdl3 launch failed: ", r);
  return r;
}
"""
A2_DCFGS = [(8, 8, 0, 1, 2, 16, 4096, 2, 48), (8, 64, 1, 1, 4, 16, 1024, 3, 211)]
A2_QCFGS = [(8, 16, 3, 432), (8, 16, 3, 1048960)]
A2_RCFGS = [(8, 2, 4, 16, 5, 32), (16, 2, 4, 16, 5, 32), (32, 2, 4, 16, 5, 32)]
A2_PLAN = {('unpooler', 8): ('d', (8, 8, 0, 1, 2, 16, 4096, 2, 48), 2), ('o', 8): ('d', (8, 64, 1, 1, 4, 16, 1024, 3, 211), 5), ('qkv_gate', 1): ('q', (8, 16, 3, 1048960), 1), ('qkv_gate', 8): ('q', (8, 16, 3, 432), 2), ('pooler', 32): ('m', (32, 32, 4, 5, 8, True), 17), ('qkv_gate', 32): ('c', (32, 4, 4, 2, 4, 2, True, 0, 1, 3, 1, 3, 42), 17), ('router', 8): ('r', (8, 2, 4, 16, 5, 32), 2), ('router', 16): ('r', (16, 2, 4, 16, 5, 32), 9), ('router', 32): ('r', (32, 2, 4, 16, 5, 32), 17)}
A2_SKD = {}  # v44's cfsk stream-K entries re-tuned with another owner delta (none: d=400 did not survive kernel_fn A/Bs)
A2_MCFGS = [(32, 32, 4, 5, 8, True)]
A2_CCFGS = [(32, 4, 4, 2, 4, 2, True, 0, 1, 3)]
A2C_CU = r"""#define SK_DBG_ON 0

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
                         uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
                      uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
               :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

// K-major operand, 128B swizzle, 8-row atoms of 1024 B.
DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
// after fence.mbarrier_init the barrier itself needs no release (CUTLASS: cluster_arrive_relaxed)
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

#include <cudaTypedefs.h>
// trailer capacity: 3 escapes per block (16-byte trailer, the fast path) or 7 (32-byte trailer, for layers whose blocks
// overflow 3; a separate build of the same kernels)
#ifndef C12_TRE
#define C12_TRE 3
#endif
#define C12_BLK (1536 + (C12_TRE > 3 ? 32 : 16))
#ifndef C12_DBG
#define C12_DBG 0  // 1: keep the globaltimer stamps (dev timelines)
#endif
static PFN_cuTensorMapEncodeTiled_v12000 cf_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
// x [M][K] as [K / 64][M][64] BF16, 128B swizzle, box {64, M, 1}: one copy puts a 64-k chunk of the M real rows at
// rows 0..M-1 of a slot's [MT][64] x tile (the rows past M stay zero)
static int cf_xmap(CUtensorMap* tm, const void* x, int M, int K) {
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)}, gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)M, 1}, es[3] = {1, 1, 1};
  return (int)cf_get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t db);

template <> __device__ __forceinline__ void wgmma_rs<8>(float (&d)[4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

DEVI uint64_t cf_gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI float4 cf_ld_relaxed_v4(const float* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI void cf_st_relaxed_v4(float* p, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI bool cf_pending(const float4& v) {
  return (__float_as_uint(v.x) == 0xFFFFFFFFu) | (__float_as_uint(v.y) == 0xFFFFFFFFu) |
         (__float_as_uint(v.z) == 0xFFFFFFFFu) | (__float_as_uint(v.w) == 0xFFFFFFFFu);
}
DEVI uint4 cf_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

// C12b decode of one k16 step of a lane's A fragment (8 weights): m0, m1 = its byte-plane words, e = its exponent word
DEVI uint32_t c12_pair(uint32_t m, uint32_t sel, uint32_t er) { return __byte_perm(m, 0x40404040u, sel) | (er & 0x87008700u); }
DEVI void c12_step(uint32_t (&a)[4], uint32_t m0, uint32_t m1, uint32_t e) {
  a[0] = c12_pair(m0, 0x4140, e);
  a[1] = c12_pair(m0, 0x4342, e << 4);
  a[2] = c12_pair(m1, 0x4140, e << 8);
  a[3] = c12_pair(m1, 0x4342, __funnelshift_l(e, e, 12));
}
// escape entry v = w' bits << 16 | lane << 5 | k16 step << 3 | pair << 1 | half: the lane holding it overwrites the half
DEVI void c12_patch(uint32_t (&a)[4][4], uint32_t v, int l) {
  // branch-free (predicated selects): the lane test would otherwise be a divergent branch
  const uint32_t idx = (((v >> 5) & 31u) == (uint32_t)l) ? ((v >> 1) & 15u) : 16u, sh = (v & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), val = (v >> 16) << sh;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      a[kk][j] = idx == (uint32_t)(kk * 4 + j) ? (a[kk][j] & keep) | val : a[kk][j];
}
// a lane's 4 k16 steps of one 16-row block at shared address blk, without the escapes (the trailer is returned)
DEVI uint4 c12_block_raw(uint32_t (&a)[4][4], uint32_t blk, int l) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
  const uint4 tr = cf_lds128(blk + 1536);
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  return tr;
}
// a lane's 4 k16 steps of one 16-row block at shared address blk; valid: the block holds packed data (a short stage's
// unused slots decode to finite values from any bytes, but their trailers must not be applied: garbage could be a NaN)
DEVI void c12_block(uint32_t (&a)[4][4], uint32_t blk, int l, bool valid = true) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
#ifdef CF_NOPATCH
  const uint4 tr = make_uint4(0u, 0u, 0u, 0u);
#else
  const uint4 tr = cf_lds128(blk + 1536);
#endif
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  if (__any_sync(0xFFFFFFFFu, valid && tr.x != 0u)) {  // warp-uniform (all lanes read the same trailer), rare
    c12_patch(a, tr.y, l);
    if (tr.x > 1) c12_patch(a, tr.z, l);
    if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
    if (tr.x > 3) {
      const uint4 t2 = cf_lds128(blk + 1552);
      c12_patch(a, t2.x, l);
      if (tr.x > 4) c12_patch(a, t2.y, l);
      if (tr.x > 5) c12_patch(a, t2.z, l);
      if (tr.x > 6) c12_patch(a, t2.w, l);
    }
#endif
  }
}

// prepare-time check: decode a packed layer back to BF16 [N][K] with the kernels' own decode
__global__ void c12_decode_k(const uint8_t* __restrict__ cw, const float* __restrict__ scl, __nv_bfloat16* __restrict__ out,
                             int KC, int RB) {
  const int u = blockIdx.x, t = u / KC, kc = u % KC;  // u: (row block, chunk)
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const uint8_t* blk = cw + ((size_t)u * (RB / 16) + w) * C12_BLK;
  uint32_t a[4][4];
  {
    const uint4 ml = *reinterpret_cast<const uint4*>(blk + l * 16), mh = *reinterpret_cast<const uint4*>(blk + 512 + l * 16),
                ev = *reinterpret_cast<const uint4*>(blk + 1024 + l * 16), tr = *reinterpret_cast<const uint4*>(blk + 1536);
    c12_step(a[0], ml.x, ml.y, ev.x);
    c12_step(a[1], ml.z, ml.w, ev.y);
    c12_step(a[2], mh.x, mh.y, ev.z);
    c12_step(a[3], mh.z, mh.w, ev.w);
    if (tr.x) {
      c12_patch(a, tr.y, l);
      if (tr.x > 1) c12_patch(a, tr.z, l);
      if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
      const uint4 t2 = *reinterpret_cast<const uint4*>(blk + 1552);
      if (tr.x > 3) c12_patch(a, t2.x, l);
      if (tr.x > 4) c12_patch(a, t2.y, l);
      if (tr.x > 5) c12_patch(a, t2.z, l);
      if (tr.x > 6) c12_patch(a, t2.w, l);
#endif
    }
  }
  const int K = KC * 64;
  const int r0 = t * RB + w * 16 + l / 4;
  const float s0 = scl[r0], s1 = scl[r0 + 8];
  for (int kk = 0; kk < 4; ++kk) {
    const int k0 = kc * 64 + kk * 16 + (l % 4) * 2;
    for (int j = 0; j < 4; ++j) {
      const int r = r0 + (j & 1) * 8, k = k0 + (j >> 1) * 8;
      const float sc = (j & 1) ? s1 : s0;
      __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&a[kk][j]);
      out[(size_t)r * K + k] = __float2bfloat16_rn(__bfloat162float(v.x) * sc);
      out[(size_t)r * K + k + 1] = __float2bfloat16_rn(__bfloat162float(v.y) * sc);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// cflat: wf_smallm's flat kernel (64-row tiles, REG split K: grid (N / 64, S), the owner kz = 0 takes units
// [0, KC - (S - 1) H) of tile t, helper kz takes [KC - (S - kz) H, KC - (S - kz - 1) H) and leaves its FP32 partial in
// a sentinel-armed L2 slot that the owner's producer polls) with the wgmma A operand decoded from the packed stage into
// registers (RS). NCW consumer warpgroups take the stages in turn (slot s belongs to consumer s % NCW, so no consumer
// can wait two phases ahead on a slot). Stage = [x: CPS x [MT][64] BF16, 128B-swizzled][W: CPS units x 4 blocks].
// XT: x by TMA (one copy per 64-k chunk of the M real rows; the consumers zero the rows past M once) instead of cp.async
// by the 128 producer threads (rows past M zero-filled).
template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
__global__ void __launch_bounds__(128 * (1 + NCW), 1)
cflat_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
           float* __restrict__ ws, const float* __restrict__ scl, int M, int N, int LKC, int S, int H,
           unsigned long long* dbg, const __grid_constant__ CUtensorMap tmx) {
#if !C12_DBG
  dbg = nullptr;  // timestamps compiled out: their branches cost 2-4 % on H200 even with a null pointer
#endif
  static_assert(STAGES % NCW == 0, "STAGES must be a multiple of NCW");
  constexpr int UB = 4 * C12_BLK;  // packed bytes per unit (64 rows x 64 k)
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;  // x tiles first: 1024-aligned
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;  // float4 fragment groups per thread
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int CMB_OFF = STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES;  // second consumer's accumulators
  constexpr int ZB_OFF = ((CMB_OFF + (NCW > 1 ? PSUM_BYTES : 0) + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;  // MT x 64 zero bf16 (x tile of the unused chunk slots)
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  const int t = blockIdx.x, kz = blockIdx.y;
  const int c = t * S + kz;
  const int u0 = (t << LKC) + (kz == 0 ? 0 : KC - (S - kz) * H);
  const int u1 = (t << LKC) + KC - (S - 1 - kz) * H;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      // XT: the expect_tx arrival only; else also the 128 x-loading threads (cp.async noinc)
      mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
      mbar_init(bar_empty + 8 * s, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#ifdef CF_EARLY
    // the first stages' copies before the CTA-wide sync (the other threads' prologue overlaps their latency)
    {
      int u = u0, kc = u0 & (KC - 1);
      for (int it = 0; it < STAGES && u < u1; ++it) {
        const int n = min(min(CPS, KC - kc), u1 - u);
        const uint32_t fb = bar_full + 8 * it, sx = base + it * STAGE_BYTES;
        if constexpr (XT) {
          mbar_expect_tx(fb, n * (UB + M * 128));
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
          for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, n * UB);
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
        }
        u += n;
        kc += n;
        if (kc == KC) kc = 0;
      }
    }
#endif
  }
  __syncthreads();

  if (wg == 0) {
    const uint64_t pw = 0x12F0000000000000ull;  // L2 evict-first (cute TMA::CacheHintSm90)
    int u = u0, kc = u0 & (KC - 1);
    int s = 0, ph = 0, it = 0;
    while (u < u1) {
      const int n = min(min(CPS, KC - kc), u1 - u);
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sx = base + s * STAGE_BYTES;
#ifdef CF_EARLY
      if (tid == 0 && it >= STAGES) {
#else
      if (tid == 0) {
#endif
        if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
        if constexpr (XT) {
          // x: one TMA copy per 64-k chunk of the M real rows (L2 evict-last: every tile reads it)
          mbar_expect_tx(fb, n * (UB + M * 128));
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
          for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, n * UB);
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
        }
      }
      if constexpr (!XT) {
        for (int e = tid; e < n * MT * 8; e += 128) {
          const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
          const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
          const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      }
      u += n;
      kc += n;
      if (kc == KC) kc = 0;
      ++it;
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
    if (kz == 0 && S > 1) {
      // owner: the helper partials (poll, sum, re-arm) into psum
      const int nh = S - 1;
      float4 sum[F4];
#pragma unroll
      for (int i = 0; i < F4; ++i) sum[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
                                      __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
      for (int h0 = 1; h0 <= nh; h0 += HB) {
        float4 v[HB][F4];
        uint32_t need = 0;
#pragma unroll
        for (int hb = 0; hb < HB; ++hb)
          if (h0 + hb <= nh) need |= ((1u << F4) - 1u) << (hb * F4);
        while (need) {
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i)
              if (need & (1u << (hb * F4 + i)))
                v[hb][i] = cf_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4);
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i) {
              const uint32_t bit = 1u << (hb * F4 + i);
              if ((need & bit) && !cf_pending(v[hb][i])) {
                need &= ~bit;
                sum[i].x += v[hb][i].x; sum[i].y += v[hb][i].y; sum[i].z += v[hb][i].z; sum[i].w += v[hb][i].w;
                cf_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4, sent);
              }
            }
        }
      }
#pragma unroll
      for (int i = 0; i < F4; ++i) psum[i * 128 + tid] = sum[i];
      if (dbg && tid == 0) dbg[c * 8 + 4] = cf_gtimer();
      named_bar(2, 256);
    }
  } else {
    const int cw_id = wg - 1;
    const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
    const int r = w * 16 + l / 4;
    float s0 = 0.f, s1 = 0.f;
    if (cw_id == 0 && kz == 0) { s0 = scl[t * 64 + r]; s1 = scl[t * 64 + r + 8]; }  // row scales, early
    for (int i = tid - 128; i < MT * 8; i += 128 * NCW) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (XT) {
      // the x rows past M of every slot: zero once (the producer's copies hold only the M real rows)
      for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 128 * NCW) {
        const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
        const int ss = sj / CPS, j = sj - ss * CPS;
        *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 128 * NCW);
    float acc[NACC][MT / 2];
#pragma unroll
    for (int a = 0; a < NACC; ++a)
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
    const int nit = (u1 - u0 + CPS - 1) / CPS;
    for (int it = cw_id; it < nit; it += NCW) {
      const int s = it % STAGES, ph = (it / STAGES) & 1;
      const int n = min(CPS, u1 - u0 - it * CPS);
      mbar_wait(bar_full + 8 * s, ph);
      if (dbg && tid == 128 && it == 0) dbg[c * 8 + 1] = cf_gtimer();
      const uint32_t sx = base + s * STAGE_BYTES;
      const uint32_t sw = sx + X_BYTES;
      // a short stage (n < CPS units) decodes whatever the unused slots hold (any bytes decode to finite values) and
      // multiplies it by the zero x tile: no divergent path around the wgmmas
#pragma unroll
      for (int j = 0; j < CPS; ++j) {
        uint32_t a[4][4];
        c12_block(a, sw + j * UB + w * C12_BLK, l, j < n);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
          wgmma_rs<MT>(acc[(j * 4 + kk) % NACC], a[kk], db);
        }
      }
      wgmma_commit();
      wgmma_wait<0>();
      if (ct == 0) mbar_arrive(bar_empty + 8 * s);
    }
#pragma unroll
    for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
    for (int a = 1; a < NACC; ++a)
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
    if (NCW > 1) {
      float4* cmb = reinterpret_cast<float4*>(base_ptr + CMB_OFF);
      if (cw_id == 1) {
#pragma unroll
        for (int i = 0; i < F4; ++i) cmb[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
      }
      named_bar(4, 256);
      if (cw_id == 0) {
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          const float4 p = cmb[i * 128 + ct];
          acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
        }
      }
    }
    if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
    if (cw_id != 0) {
    } else if (kz != 0) {
      // helper partial -> slot c (fragment order, 16-byte stores)
      float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
      for (int i = 0; i < F4; ++i)
        cf_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
    } else {
      if (S > 1) {
        named_bar(2, 256);  // psum: the helper partials
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          const float4 p = psum[i * 128 + ct];
          acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
        }
      }
      // row scales, transpose through smem, coalesced BF16 stores
#pragma unroll
      for (int i = 0; i < MT / 8; ++i) {
        const int tk = i * 8 + (l % 4) * 2;
        red[tk * PITCH + r] = acc[0][4 * i + 0] * s0;
        red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1] * s0;
        red[tk * PITCH + r + 8] = acc[0][4 * i + 2] * s1;
        red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3] * s1;
      }
      named_bar(5, 128);
      const int mvalid = M < MT ? M : MT;
      for (int i = ct; i < mvalid * 16; i += 128) {
        const int tt = i >> 4, r4 = (i & 15) * 4;
        const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
        __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
        uint2 pk;
        pk.x = *reinterpret_cast<uint32_t*>(&lo);
        pk.y = *reinterpret_cast<uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(out + (size_t)tt * N + t * 64 + r4) = pk;
      }
    }
    if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
  }
}

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
static int cflat_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
                          int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 * (NCW > 1 ? 2 : 1) + 1023) / 1024) * 1024 +
                       MT * 128 + STAGES * 16;
  auto kern = cflat_gemm<MT, CPS, STAGES, NACC, HB, NCW, XT>;
  static int per_sm = -1;
  if (per_sm < 0) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    int dev = 0, nsm = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 128 * (1 + NCW), SMEM);
    per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;
  if (S < 1 || (S - 1) * H >= KC || (S > 1 && H < 1)) return -4;
  const int G = (N / 64) * S;
  if (G > per_sm) return query ? 0 : -8;  // owners spin on helpers: the whole grid must be resident
  if (query) return G;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<dim3(N / 64, S), 128 * (1 + NCW), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out,
                                                       ws, scl, M, N, LKC, S, H, dbg, tmx);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

// ---------------------------------------------------------------------------------------------------------------------
// cmms: no split K. CTA = RB rows over all of K (grid N / RB); the producer warpgroup bulk-copies the packed stage
// (CPS chunks of RB / 16 blocks) and the x tiles (cp.async by 128 threads, or TMA: XT); NW consumer warps each take BPW
// (chunk, 16-row block) pairs of every stage, always the same 16-row block (warp % RT): decode, ldmatrix B per k16
// step, mma.sync m16n8k16 per token tile. Warp partials meet in smem at the end, where the row scales are applied.
DEVI void cm_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DEVI void cm_mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int MT, int RB, int CPS, int STAGES, int NW, bool XT>
__global__ void __launch_bounds__(32 * (NW + 4), 1)
cmms_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
          const float* __restrict__ scl, int M, int N, int KC, unsigned long long* dbg,
          const __grid_constant__ CUtensorMap tmx) {
#if !C12_DBG
  dbg = nullptr;  // timestamps compiled out: their branches cost 2-4 % on H200 even with a null pointer
#endif
  constexpr int RT = RB / 16;
  constexpr int NTT = MT / 8;
  constexpr int X_BYTES = CPS * MT * 128;  // [chunk][token][64 k], 16-byte chunks XOR-swizzled by token & 7
  constexpr int W_BYTES = CPS * RT * C12_BLK;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int NB = CPS * RT;
  constexpr int NT = 32 * (NW + 4);
  static_assert(NW % RT == 0 && NB % NW == 0, "warps must split the stage's blocks evenly, one row block each");
  constexpr int BPW = NB / NW;
  constexpr int JS = NW / RT;  // chunk stride between a warp's blocks
  constexpr int RP = MT + 1;
  constexpr int RED_BYTES = NW * 16 * RP * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SCS_OFF = (MAIN_BYTES + 15) / 16 * 16;  // row scales (RB)
  constexpr int BAR_OFF = (SCS_OFF + RB * 4 + 15) / 16 * 16;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  float* scs = reinterpret_cast<float*>(base_ptr + SCS_OFF);
  const int tid = threadIdx.x, warp = tid / 32, l = tid & 31;
  const int rb = blockIdx.x, row0 = rb * RB;
  const int nk = KC / CPS;
  const int K = KC * 64;

  if (dbg && tid == 0) dbg[rb * 8] = cf_gtimer();
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
      mbar_init(bar_empty + 8 * s, NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp >= NW) {
    // producer warpgroup: thread 0 bulk-copies the weight stage (and x, XT); else all 128 threads cp.async x
    const int pt = tid - 32 * NW;
    const uint64_t pw = 0x12F0000000000000ull;
    const uint8_t* wbase = cw + (size_t)rb * KC * RT * C12_BLK;
    const float sc = (pt < RB) ? scl[row0 + pt] : 0.f;  // stored after the loop: its latency hides behind the stream
    for (int it = 0; it < nk; ++it) {
      const int s = it % STAGES;
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sx = base + s * STAGE_BYTES;
      const int kc = it * CPS;
      if (pt == 0) {
        if (dbg && it == 0) dbg[rb * 8 + 3] = cf_gtimer();
        if constexpr (XT) {
          mbar_expect_tx(fb, W_BYTES + CPS * M * 128);
          bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
          for (int j = 0; j < CPS; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, W_BYTES);
          bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
        }
      }
      if constexpr (!XT) {
        for (int e = pt; e < CPS * MT * 8; e += 128) {
          const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
          const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
          const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      }
    }
    if (pt < RB) scs[pt] = sc;
    named_bar(1, NT);  // consumers: stages done
    named_bar(2, NT);  // consumers: partials in smem; producer: row scales in smem
  } else {
    float acc[NTT][4];
#pragma unroll
    for (int t = 0; t < NTT; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
    const int rt = warp % RT, jw = warp / RT;
    const int btok = l & 7, bhalf = (l >> 3) & 1;
    if constexpr (XT) {
      for (int i = tid; i < STAGES * CPS * (MT - M) * 8; i += 32 * NW) {
        const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
        const int ss = sj / CPS, j = sj - ss * CPS;
        *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
      named_bar(3, 32 * NW);
    }
    for (int it = 0; it < nk; ++it) {
      const int s = it % STAGES;
      mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
      if (dbg && it == 0 && tid == 0) dbg[rb * 8 + 1] = cf_gtimer();
      const uint32_t sx = base + s * STAGE_BYTES;
      const uint32_t sw = sx + X_BYTES;
#pragma unroll
      for (int i = 0; i < BPW; ++i) {
        const int j = jw + i * JS;
        // B fragments first: the (rarely taken) escape patch below is a scheduling barrier
        uint32_t b[4][NTT][2];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int t = 0; t < NTT; ++t)
            cm_ldsm_x2(b[kk][t], sx + j * MT * 128 + (t * 8 + btok) * 128 + (((2 * kk + bhalf) ^ btok) << 4));
        uint32_t a[4][4];
#if C12_TRE > 3
        const uint32_t blk = sw + (j * RT + rt) * C12_BLK;
        const uint4 tr = c12_block_raw(a, blk, l);
#else
        const uint4 tr = c12_block_raw(a, sw + (j * RT + rt) * C12_BLK, l);
#endif
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int t = 0; t < NTT; ++t) cm_mma(acc[t], a[kk], b[kk][t]);
        // escapes (warp-uniform, rare), off the critical path: the main mmas used the placeholder 2.0, so add
        // x * (-2) and x * w' with fragments that are zero except at the escape (both products exact)
        if (__any_sync(0xFFFFFFFFu, tr.x != 0u)) {
#if C12_TRE > 3
          const uint4 t2 = cf_lds128(blk + 1552);
          for (int q = 0; q < (int)tr.x && q < C12_TRE; ++q) {
            const uint32_t v = q == 0 ? tr.y : q == 1 ? tr.z : q == 2 ? tr.w : q == 3 ? t2.x : q == 4 ? t2.y : q == 5 ? t2.z : t2.w;
#else
          for (int q = 0; q < (int)tr.x; ++q) {
            const uint32_t v = q == 0 ? tr.y : (q == 1 ? tr.z : tr.w);
#endif
            const bool mine = ((v >> 5) & 31u) == (uint32_t)l;
            const uint32_t kq = (v >> 3) & 3u, jq = (v >> 1) & 3u, sh = (v & 1u) * 16u;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              if (kq != (uint32_t)kk) continue;  // warp-uniform
              uint32_t an[4], ap[4];
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) {
                const bool hit = mine && jq == (uint32_t)jj;
                an[jj] = hit ? (0xC000u << sh) : 0u;           // -2.0
                ap[jj] = hit ? ((v >> 16) << sh) : 0u;         // w'
              }
#pragma unroll
              for (int t = 0; t < NTT; ++t) {
                cm_mma(acc[t], an, b[kk][t]);
                cm_mma(acc[t], ap, b[kk][t]);
              }
            }
          }
        }
      }
      __syncwarp();
      if (l == 0) mbar_arrive(bar_empty + 8 * s);
    }
    if (dbg && tid == 0) dbg[rb * 8 + 2] = cf_gtimer();
    float* red = reinterpret_cast<float*>(base_ptr);
    named_bar(1, NT);  // all stages consumed (the partials overwrite them)
#pragma unroll
    for (int t = 0; t < NTT; ++t) {
      const int rr = l / 4, tt = t * 8 + 2 * (l % 4);
      float* p = red + (warp * 16 + rr) * RP + tt;
      p[0] = acc[t][0];
      p[1] = acc[t][1];
      p[8 * RP] = acc[t][2];
      p[8 * RP + 1] = acc[t][3];
    }
    named_bar(2, NT);
  }
  // all threads: sum the warp partials of each (row, token), row scale, BF16 store
  {
    const float* red = reinterpret_cast<const float*>(base_ptr);
    for (int i = tid; i < RB * M; i += NT) {
      const int rr = i % RB, tt = i / RB, r16 = rr & 15, rtt = rr >> 4;
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < JS; ++q) v += red[((q * RT + rtt) * 16 + r16) * RP + tt];
      out[(size_t)tt * N + row0 + rr] = __float2bfloat16_rn(v * scs[rr]);
    }
  }
  if (dbg && tid == 0) dbg[rb * 8 + 6] = cf_gtimer();
}

template <int MT, int RB, int CPS, int STAGES, int NW, bool XT>
static int cmms_launch_t(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
                         unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int RT = RB / 16;
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * RT * C12_BLK + 1023) / 1024 * 1024;
  constexpr int RED_BYTES = NW * 16 * (MT + 1) * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SMEM = 1024 + ((MAIN_BYTES + 15) / 16 * 16 + RB * 4 + 15) / 16 * 16 + STAGES * 16;
  auto kern = cmms_gemm<MT, RB, CPS, STAGES, NW, XT>;
  static bool init = false;
  if (!init) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    init = true;
  }
  if (M < 1 || M > MT || N % RB != 0 || K % 64 != 0 || (K / 64) % CPS != 0) return -3;
  if (query) return N / RB;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<N / RB, 32 * (NW + 4), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, scl, M, N,
                                           K / 64, dbg, tmx);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

void c12_decode(const void* cw, const float* scl, void* out, int N, int K, int RB, cudaStream_t st) {
  const int KC = K / 64;
  c12_decode_k<<<(N / RB) * KC, 2 * RB, 0, st>>>((const uint8_t*)cw, scl, (__nv_bfloat16*)out, KC, RB);
}
int cflat_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
              int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    default: return -100;
  }
}
int cmms_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
             unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    default: return -100;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// cbig: 128-row tiles for the wide token counts (wgmma m64nMTk16 RS, MT = 64 / 128). Two consumer warpgroups decode
// rows 0-63 and 64-127 of every stage (the halves are units of 64-row tiles 2T and 2T + 1 of the packed layout, one
// bulk copy each); x by TMA. Grid (N / 128, S): CTA (T, kz) takes chunks [kz KC / S, (kz + 1) KC / S). Split-K
// partials meet by reduce-scatter: slice z = consumer warps [z 8 / S, (z + 1) 8 / S) (16 rows each); every CTA writes
// the slices it does not own to its sentinel-armed L2 slot, then all 384 threads poll, sum and re-arm the S - 1 peers'
// copies of its own slice, which its slice warps scale and store.
template <int MT, int CPS, int STAGES>
__global__ void __launch_bounds__(384, 1)
cbig_gemm(const uint8_t* __restrict__ cw, __nv_bfloat16* __restrict__ out, float* __restrict__ ws,
          const float* __restrict__ scl, int M, int N, int KC, int S, unsigned long long* dbg,
          const __grid_constant__ CUtensorMap tmx) {
  constexpr int UB = 4 * C12_BLK;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = 2 * CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int F4 = MT / 8;          // float4 accumulator groups per thread
  constexpr int RP = 17;              // transpose pitch (floats per token row of a warp's 16 rows)
  constexpr int ZB_OFF = STAGES * STAGE_BYTES;
  constexpr int BAR_OFF = ZB_OFF + MT * 128;
  static_assert(MT * 68 * 4 + 8 * F4 * 32 * 16 <= STAGES * STAGE_BYTES, "epilogue buffers reuse the stages");
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, wg = tid >> 7;
  const int T = blockIdx.x, kz = blockIdx.y, c = T * S + kz;
  const int k0 = (kz * KC) / S, k1 = ((kz + 1) * KC) / S;
  const int nit = (k1 - k0 + CPS - 1) / CPS;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, 1);
      mbar_init(bar_empty + 8 * s, 2);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
  const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
  const int gw = wg >= 1 ? (wg - 1) * 4 + w : -1;  // consumer warp: rows gw * 16 .. + 15 of the tile
  float s0 = 0.f, s1 = 0.f;
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pw = 0x12F0000000000000ull;
      for (int it = 0; it < nit; ++it) {
        const int s = it % STAGES;
        if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
        const uint32_t fb = bar_full + 8 * s;
        const uint32_t sx = base + s * STAGE_BYTES;
        const int kc = k0 + it * CPS, n = min(CPS, k1 - kc);
        if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
        mbar_expect_tx(fb, n * (2 * UB + M * 128));
        bulk_load(sx + X_BYTES, cw + ((size_t)(2 * T) * KC + kc) * UB, n * UB, fb, pw);
        bulk_load(sx + X_BYTES + CPS * UB, cw + ((size_t)(2 * T + 1) * KC + kc) * UB, n * UB, fb, pw);
        for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
      }
    }
  } else {
    const int h = wg - 1;
    const int r = gw * 16 + l / 4;
    s0 = scl[T * 128 + r];
    s1 = scl[T * 128 + r + 8];
    for (int i = tid - 128; i < MT * 8; i += 256) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 256) {
      const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
      const int ss = sj / CPS, j = sj - ss * CPS;
      *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 256);
    // software pipeline: unit 0 of stage it + 1 is decoded (into the other register set) while stage it's wgmmas run
    auto wsrc = [&](int it) { return base + (it % STAGES) * STAGE_BYTES + X_BYTES + h * CPS * UB + w * C12_BLK; };
    auto nof = [&](int it) { return min(CPS, k1 - k0 - it * CPS); };
    auto body = [&](int it, uint32_t (&ac)[4][4], uint32_t (&anx)[4][4]) {
      const int s = it % STAGES, n = nof(it);
      const uint32_t sx = base + s * STAGE_BYTES;
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, ac[kk], make_desc(sx + kk * 32));
#pragma unroll
      for (int j = 1; j < CPS; ++j) {
        uint32_t a[4][4];
        c12_block(a, wsrc(it) + j * UB, l, j < n);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, a[kk], make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32));
      }
      wgmma_commit();
      if (it + 1 < nit) {
        mbar_wait(bar_full + 8 * ((it + 1) % STAGES), ((it + 1) / STAGES) & 1);
        c12_block(anx, wsrc(it + 1), l, true);
      }
      wgmma_wait<0>();
      if (ct == 0) mbar_arrive(bar_empty + 8 * s);
    };
    uint32_t ae[4][4], ao[4][4];
    mbar_wait(bar_full, 0);
    if (dbg && tid == 128) dbg[c * 8 + 1] = cf_gtimer();
    c12_block(ae, wsrc(0), l, true);
    for (int it = 0; it < nit; it += 2) {
      body(it, ae, ao);
      if (it + 1 < nit) body(it + 1, ao, ae);
    }
    fence_regs(acc);
    if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
  }
  const int spw = 8 / S;                       // warps per slice
  const bool mine = gw >= 0 && gw / spw == kz;  // this warp's rows are this CTA's slice
  __syncthreads();  // all stages consumed: the epilogue buffers reuse them
  if (dbg && tid == 128) dbg[c * 8 + 4] = cf_gtimer();
  float4* part = reinterpret_cast<float4*>(base_ptr);                    // [8 warps][F4][32]: my partials
  float* red = reinterpret_cast<float*>(base_ptr + 8 * F4 * 32 * 16);    // [8 warps][MT tokens][RP]
  if (gw >= 0 && S > 1) {
#pragma unroll
    for (int i = 0; i < F4; ++i) part[(gw * F4 + i) * 32 + l] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
  }
  if (S > 1) {
    // the S CTAs of the tile form one cluster: each keeps its partials in its own shared memory, and the slice
    // warps sum their peers' copies of their rows over DSMEM
    cluster_sync();
    if (dbg && tid == 128) dbg[c * 8 + 5] = cf_gtimer();
    if (mine) {
      const uint32_t mine_addr = smem_u32(part + gw * F4 * 32 + l);
      for (int zz = 0; zz < S; ++zz) {
        if (zz == kz) continue;
        const uint32_t pa = mapa(mine_addr, (uint32_t)zz);
        float4 v[F4];
#pragma unroll
        for (int i = 0; i < F4; ++i) v[i] = ld_dsmem_v4(pa + i * 32 * 16);
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          acc[4 * i] += v[i].x; acc[4 * i + 1] += v[i].y; acc[4 * i + 2] += v[i].z; acc[4 * i + 3] += v[i].w;
        }
      }
    }
    cluster_sync();  // no CTA leaves while a peer may still read its shared memory
    if (dbg && tid == 128) dbg[c * 8 + 7] = cf_gtimer();
  }
  // epilogue: scaled BF16 pairs (row g, row g + 8) of my slice's warps into the CTA tile ot [token][68 words] (word
  // gw * 8 + g of a token row; the pitch spreads the 4 token pairs a warp writes over the banks), then every thread
  // stores 4-row (8-byte) pieces of token rows: a warp writes 256 / S contiguous bytes per token
  uint32_t* ot = reinterpret_cast<uint32_t*>(red);
  if (mine) {
    const int g = l / 4, q2 = (l % 4) * 2;
#pragma unroll
    for (int i = 0; i < F4; ++i) {
      const int tk = i * 8 + q2;
      __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[4 * i] * s0, acc[4 * i + 2] * s1);
      __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[4 * i + 1] * s0, acc[4 * i + 3] * s1);
      ot[tk * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v0);
      ot[(tk + 1) * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v1);
    }
  }
  __syncthreads();
  {
    const int lpt = 32 / S;  // 4-row pieces per token in my slice
    for (int it = tid; it < M * lpt; it += 384) {
      const int tk = it / lpt, li = it - tk * lpt;
      const int rr4 = kz * lpt + li;  // 4-row group within the tile
      const int gwq = rr4 >> 2, sub = rr4 & 3;
      const uint4 v = *reinterpret_cast<const uint4*>(ot + tk * 68 + gwq * 8 + (sub & 1) * 4);
      const uint32_t sel = (sub >> 1) ? 0x7632u : 0x5410u;  // the hi or lo halves (rows + 8 or rows)
      uint2 pk;
      pk.x = __byte_perm(v.x, v.y, sel);
      pk.y = __byte_perm(v.z, v.w, sel);
      *reinterpret_cast<uint2*>(out + (size_t)tk * N + T * 128 + rr4 * 4) = pk;
    }
  }
  if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
}

template <int MT, int CPS, int STAGES>
static int cbig_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
                         int S, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + 2 * CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + STAGES * STAGE_BYTES + MT * 128 + STAGES * 16;
  auto kern = cbig_gemm<MT, CPS, STAGES>;
  static int per_sm = -1;
  if (per_sm < 0) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    int dev = 0, nsm = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 384, SMEM);
    per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 128 != 0 || K % 64 != 0) return -3;
  if (S < 1 || S > 8 || 8 % S != 0 || (K / 64) < S) return -4;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (!query && cf_xmap(&tmx, x, M, K) != 0) return -9;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 128, S);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;  // the S CTAs of a tile: one cluster (DSMEM reduce-scatter)
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  if (query) {
    if (S == 1) return N / 128;
    int nc = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
    if (e != cudaSuccess) { cudaGetLastError(); return 0; }
    return nc > 0 ? N / 128 * S : 0;
  }
  (void)per_sm;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)cw, (__nv_bfloat16*)out, ws, scl, M, N, K / 64, S, dbg, tmx);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}
int cbig_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
             int S, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    default: return -100;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// cfsk: stream-K partition (see the module docstring). e[c] = b_c | nh_c << 16 (nh_c: helpers of the tile c owns), e[G] = U.
#ifndef SK_MAXG
#define SK_MAXG 136
#endif
#ifndef PNS
#define PNS 128
#endif
#ifndef SK_DBG_ON
#define SK_DBG_ON 1
#endif
struct SkPart { uint32_t e[SK_MAXG + 1]; };
DEVI void sk_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

// POLL: 0 every producer thread polls its words of all helper slots from its last issue on; 1: the same with a
// __nanosleep(PNS) between rounds; 2: first the slots' first words only (one load per warp and slot: the helpers are
// still running), then the full poll; 3: the full poll from the time the own consumers released the last-but-one stage
template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT, int POLL, int MINB, int CLU>
__global__ void __launch_bounds__(128 * (1 + NCW), MINB)
cfsk_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
          float* __restrict__ ws, const float* __restrict__ scl, int M, int N, int LKC, unsigned long long* dbg,
          const __grid_constant__ CUtensorMap tmx, const __grid_constant__ SkPart part) {
  static_assert(STAGES % NCW == 0, "STAGES must be a multiple of NCW");
  static_assert(NCW == 1 || NCW == 2, "one or two consumer warpgroups");
  constexpr int UB = 4 * C12_BLK;  // packed bytes per unit (64 rows x 64 k)
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int CMB_OFF = STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES;   // consumer 1's owner-segment accumulators
  constexpr int CMBH_OFF = CMB_OFF + (NCW > 1 ? PSUM_BYTES : 0);           // the helper segment's other consumer copy
  constexpr int ZB_OFF = ((CMBH_OFF + (NCW > 1 ? PSUM_BYTES : 0) + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  // CLU > 1: the helpers' partials land here (owner), [CLU - 1][64 * MT] floats, then its mbarrier
  const uint32_t rcv = bar_empty + STAGES * 8;
  const uint32_t rbar = rcv + (CLU > 1 ? (CLU - 1) * 64 * MT * 4 : 0);
  const float4* rcv_ptr = reinterpret_cast<const float4*>(base_ptr + ZB_OFF + MT * 128 + STAGES * 16);
  bool cl_waited = false;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  const int c = blockIdx.x;
  const uint32_t e0 = part.e[c], e1 = part.e[c + 1];
  const int u0 = (int)(e0 & 0xFFFFu), u1 = (int)(e1 & 0xFFFFu), nh = (int)(e0 >> 16);
  const int kcA = u0 & (KC - 1), tA = u0 >> LKC;
  const int endA = min(u1, (tA + 1) << LKC);
  const int lenH = kcA ? endA - u0 : 0;                 // helper segment (first), when u0 is inside a tile
  const bool hasO = (kcA == 0) || (u1 > endA);          // owner segment (last)
  const int tO = kcA == 0 ? tA : tA + 1;
  const int nH = (lenH + CPS - 1) / CPS;
  const int lenO = u1 - u0 - lenH;
  const int nit = nH + (lenO + CPS - 1) / CPS;
  if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 0] = cf_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
      mbar_init(bar_empty + 8 * s, 1);
    }
    if (CLU > 1 && hasO && nh > 0) mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (CLU > 1 && hasO && nh > 0) mbar_expect_tx(rbar, nh * 64 * MT * 4);
  }
  __syncthreads();
  if constexpr (CLU > 1) cluster_arrive_relaxed();  // every peer's receive barrier is armed before any push (waited below)

  if (wg == 0) {
    const uint64_t pw = 0x12F0000000000000ull;
    int u = u0, kc = kcA;
    int s = 0, ph = 0, it = 0;
    while (u < u1) {
      const int n = min(min(CPS, KC - kc), u1 - u);
      if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
      const uint32_t fb = bar_full + 8 * s;
      const uint32_t sx = base + s * STAGE_BYTES;
      if (tid == 0) {
        if (SK_DBG_ON && dbg && it == 0) dbg[c * 16 + 3] = cf_gtimer();
        if constexpr (XT) {
          mbar_expect_tx(fb, n * (UB + M * 128));
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
          for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
        } else {
          mbar_expect_tx(fb, n * UB);
          bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
        }
      }
      if constexpr (!XT) {
        for (int e = tid; e < n * MT * 8; e += 128) {
          const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
          const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
          const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
      }
      u += n;
      kc += n;
      if (kc == KC) kc = 0;
      ++it;
      if (++s == STAGES) { s = 0; ph ^= 1; }
    }
    if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 7] = cf_gtimer();
    if (CLU > 1 && hasO && nh > 0) {
      // owner: the helpers' partials arrived by st.async into rcv (one mbarrier phase)
      asm volatile("{\n.reg .pred P1;\nRCVW:\n"
                   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n"
                   "@P1 bra RCVD;\nbra RCVW;\nRCVD:\n}\n" :: "r"(rbar) : "memory");
      if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 8] = cf_gtimer();
      float4 sum[F4];
#pragma unroll
      for (int i = 0; i < F4; ++i) sum[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int h = 1; h <= nh; ++h)
#pragma unroll
        for (int i = 0; i < F4; ++i) {
          const float4 v = rcv_ptr[(h - 1) * (64 * MT / 4) + i * 128 + tid];
          sum[i].x += v.x; sum[i].y += v.y; sum[i].z += v.z; sum[i].w += v.w;
        }
#pragma unroll
      for (int i = 0; i < F4; ++i) psum[i * 128 + tid] = sum[i];
      if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 4] = cf_gtimer();
      named_bar(2, 256);
    } else if (hasO && nh > 0) {
      // owner: the helper partials of tile tO (slots c + 1 .. c + nh): poll, sum, re-arm
      if constexpr (POLL == 2) {
        for (int h = 1; h <= nh; ++h) {
          const float* p = ws + (size_t)(c + h) * (64 * MT);
          while (cf_pending(cf_ld_relaxed_v4(p))) __nanosleep(64);
        }
      }
      if constexpr (POLL == 3) {
        if (nit >= 2) {
          const int q = nit - 2;
          mbar_wait(bar_empty + 8 * (q % STAGES), (q / STAGES) & 1);
        }
      }
      float4 sum[F4];
#pragma unroll
      for (int i = 0; i < F4; ++i) sum[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 13] = cf_gtimer();
      int rounds = 0;
      bool got = false;
      const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
                                      __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
      for (int h0 = 1; h0 <= nh; h0 += HB) {
        float4 v[HB][F4];
        uint32_t need = 0;
#pragma unroll
        for (int hb = 0; hb < HB; ++hb)
          if (h0 + hb <= nh) need |= ((1u << F4) - 1u) << (hb * F4);
        bool first = true;
        while (need) {
          if (POLL == 1 && !first) __nanosleep(PNS);
          first = false;
          if (SK_DBG_ON) ++rounds;
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i)
              if (need & (1u << (hb * F4 + i)))
                v[hb][i] = cf_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4);
#pragma unroll
          for (int hb = 0; hb < HB; ++hb)
#pragma unroll
            for (int i = 0; i < F4; ++i) {
              const uint32_t bit = 1u << (hb * F4 + i);
              if ((need & bit) && !cf_pending(v[hb][i])) {
                need &= ~bit;
                sum[i].x += v[hb][i].x; sum[i].y += v[hb][i].y; sum[i].z += v[hb][i].z; sum[i].w += v[hb][i].w;
                cf_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4, sent);
                if (SK_DBG_ON && dbg && tid == 0 && !got) { got = true; dbg[c * 16 + 8] = cf_gtimer(); }
              }
            }
        }
      }
      if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 9] = rounds;
      (void)got;
#pragma unroll
      for (int i = 0; i < F4; ++i) psum[i * 128 + tid] = sum[i];
      if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 4] = cf_gtimer();
      named_bar(2, 256);
    }
  } else {
    const int cw_id = wg - 1;
    const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
    const int r = w * 16 + l / 4;
    float s0 = 0.f, s1 = 0.f;
    if (cw_id == 0 && hasO) { s0 = scl[tO * 64 + r]; s1 = scl[tO * 64 + r + 8]; }
    for (int i = tid - 128; i < MT * 8; i += 128 * NCW) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (XT) {
      for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 128 * NCW) {
        const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
        const int ss = sj / CPS, j = sj - ss * CPS;
        *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 128 * NCW);
    float acc[NACC][MT / 2];
#pragma unroll
    for (int a = 0; a < NACC; ++a)
#pragma unroll
      for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
    // the helper segment's partial: both consumers' sums -> L2 slot c (the consumer of its last stage stores it)
    auto flush_h = [&]() {
#pragma unroll
      for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
      for (int a = 1; a < NACC; ++a)
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
      const int pub = (nH - 1) % NCW;
      if (SK_DBG_ON && dbg && ct == 0 && cw_id == pub) dbg[c * 16 + 10] = cf_gtimer();
      if (NCW > 1 && nH >= 2) {
        float4* cmbh = reinterpret_cast<float4*>(base_ptr + CMBH_OFF);
        if (cw_id != pub) {
#pragma unroll
          for (int i = 0; i < F4; ++i) cmbh[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
          sk_bar_arrive(3, 256);
        } else {
          named_bar(3, 256);
#pragma unroll
          for (int i = 0; i < F4; ++i) {
            const float4 p = cmbh[i * 128 + ct];
            acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
          }
        }
      }
      if (CLU > 1 && cw_id == pub) {
        cluster_wait();
        cl_waited = true;
        const uint32_t rk = (uint32_t)(c % CLU);
        const uint32_t dst = mapa(rcv + ((rk - 1) * (64 * MT) + ct * 4) * 4, 0), dbar = mapa(rbar, 0);
#pragma unroll
        for (int i = 0; i < F4; ++i)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst + i * 128 * 16), "f"(acc[0][4 * i]), "f"(acc[0][4 * i + 1]), "f"(acc[0][4 * i + 2]),
                          "f"(acc[0][4 * i + 3]), "r"(dbar) : "memory");
        if (SK_DBG_ON && dbg && ct == 0) dbg[c * 16 + 5] = cf_gtimer();
      } else if (cw_id == pub) {
        float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
        for (int i = 0; i < F4; ++i)
          cf_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
        if (SK_DBG_ON && dbg && ct == 0) dbg[c * 16 + 5] = cf_gtimer();
      }
#pragma unroll
      for (int a = 0; a < NACC; ++a)
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
    };
    bool flushed = nH == 0;
    for (int it = cw_id; it < nit; it += NCW) {
      if (!flushed && it >= nH) { flush_h(); flushed = true; }
      const int s = it % STAGES, ph = (it / STAGES) & 1;
      const int n = it < nH ? min(CPS, lenH - it * CPS) : min(CPS, lenO - (it - nH) * CPS);
      mbar_wait(bar_full + 8 * s, ph);
      if (SK_DBG_ON && dbg && tid == 128 && it == 0) dbg[c * 16 + 1] = cf_gtimer();
      const uint32_t sx = base + s * STAGE_BYTES;
      const uint32_t sw = sx + X_BYTES;
#pragma unroll
      for (int j = 0; j < CPS; ++j) {
        uint32_t a[4][4];
        c12_block(a, sw + j * UB + w * C12_BLK, l, j < n);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
          wgmma_rs<MT>(acc[(j * 4 + kk) % NACC], a[kk], db);
        }
      }
      wgmma_commit();
      wgmma_wait<0>();
      if (ct == 0) mbar_arrive(bar_empty + 8 * s);
    }
    if (!flushed) flush_h();
    if (SK_DBG_ON && dbg && ct == 0 && cw_id == ((nit - 1) % NCW)) dbg[c * 16 + 2] = cf_gtimer();
    if (hasO) {
#pragma unroll
      for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
      for (int a = 1; a < NACC; ++a)
#pragma unroll
        for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
      if (NCW > 1) {
        float4* cmb = reinterpret_cast<float4*>(base_ptr + CMB_OFF);
        if (cw_id == 1) {
#pragma unroll
          for (int i = 0; i < F4; ++i) cmb[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
        }
        named_bar(4, 256);
        if (SK_DBG_ON && dbg && tid == 128) dbg[c * 16 + 11] = cf_gtimer();
        if (cw_id == 0) {
#pragma unroll
          for (int i = 0; i < F4; ++i) {
            const float4 p = cmb[i * 128 + ct];
            acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
          }
        }
      }
      if (cw_id == 0) {
        if (nh > 0) {
          named_bar(2, 256);
          if (SK_DBG_ON && dbg && tid == 128) dbg[c * 16 + 12] = cf_gtimer();
#pragma unroll
          for (int i = 0; i < F4; ++i) {
            const float4 p = psum[i * 128 + ct];
            acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
          }
        }
#pragma unroll
        for (int i = 0; i < MT / 8; ++i) {
          const int tk = i * 8 + (l % 4) * 2;
          red[tk * PITCH + r] = acc[0][4 * i + 0] * s0;
          red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1] * s0;
          red[tk * PITCH + r + 8] = acc[0][4 * i + 2] * s1;
          red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3] * s1;
        }
        named_bar(5, 128);
        const int mvalid = M < MT ? M : MT;
        for (int i = ct; i < mvalid * 16; i += 128) {
          const int tt = i >> 4, r4 = (i & 15) * 4;
          const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
          __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
          uint2 pk;
          pk.x = *reinterpret_cast<uint32_t*>(&lo);
          pk.y = *reinterpret_cast<uint32_t*>(&hi);
          *reinterpret_cast<uint2*>(out + (size_t)tt * N + tO * 64 + r4) = pk;
        }
      }
    }
    if (SK_DBG_ON && dbg && tid == 128) dbg[c * 16 + 6] = cf_gtimer();
  }
  if constexpr (CLU > 1) {
    if (!cl_waited) cluster_wait();
  }
}

// host: the partition table for (NT tiles, KC chunks per tile, G ranges, delta / 100), cached
#include <map>
#include <tuple>
#include <vector>
#include <cmath>
// gr: boundaries on multiples of gr units (gr = CPS: no partly filled stage)
static int sk_partition(int NT, int KC, int G, int d100, SkPart* p, int gr = 1) {
  const int U = NT * KC;
  if (G < 1 || G > SK_MAXG || U >= 65536 || G * gr > U || gr < 1 || KC % gr != 0) return -1;
  std::vector<int> b(G + 1);
  const double d = d100 / 100.0;
  auto walk = [&](double L) {
    double x = 0.0;
    b[0] = 0;
    for (int c = 0; c < G; ++c) {
      const int bc = b[c];
      const int nxt = (bc / KC + 1) * KC;
      const bool own = (bc % KC == 0) || ((long long)llround((x + L) / gr) * gr > nxt);
      x += own ? L + d : L;
      b[c + 1] = (int)llround(x / gr) * gr;
    }
    return x;
  };
  double lo = 0.0, hi = (double)KC + 1.0;
  for (int i = 0; i < 200; ++i) {
    const double mid = 0.5 * (lo + hi);
    if (walk(mid) < U - 0.25) lo = mid; else hi = mid;
  }
  walk(hi);
  b[G] = U;
  for (int c = 1; c < G; ++c) b[c] = std::min(b[c], U - (G - c) * gr);
  for (int c = 0; c < G; ++c) {
    const int len = b[c + 1] - b[c];
    if (len < 1 || len > KC) return -2;
  }
  for (int c = 0; c < G; ++c) {
    const int u0 = b[c], u1 = b[c + 1];
    int tO = -1;
    if (u0 % KC == 0) tO = u0 / KC;
    else if ((u1 - 1) / KC > u0 / KC) tO = u0 / KC + 1;
    int nh = 0;
    if (tO >= 0) {
      const int ue = (tO + 1) * KC - 1;
      int j = c;
      while (j + 1 < G && b[j + 1] <= ue) ++j;
      nh = j - c;
    }
    p->e[c] = (uint32_t)u0 | ((uint32_t)nh << 16);
  }
  p->e[G] = (uint32_t)U;
  return 0;
}
// REG split (the installed cflat's): tile t = CTAs t S .. t S + S - 1, owner [0, KC - (S - 1) H), helper kz
// [KC - (S - kz) H, KC - (S - kz - 1) H)
static int sk_partition_reg(int NT, int KC, int S, int H, SkPart* p) {
  const int G = NT * S;
  if (S < 1 || G > SK_MAXG || NT * KC >= 65536 || (S - 1) * H >= KC || (S > 1 && H < 1)) return -1;
  for (int t = 0; t < NT; ++t)
    for (int kz = 0; kz < S; ++kz) {
      const int u0 = t * KC + (kz == 0 ? 0 : KC - (S - kz) * H);
      p->e[t * S + kz] = (uint32_t)u0 | ((uint32_t)(kz == 0 ? S - 1 : 0) << 16);
    }
  p->e[G] = (uint32_t)(NT * KC);
  return 0;
}
// mode 0: stream-K (a = G, b = 100 delta); 1: REG (a = S, b = H); g >= 2: stream-K on multiples of g units
static int sk_grid(int mode, int NT, int a) { return mode == 1 ? NT * a : a; }
static int sk_make(int NT, int KC, int mode, int a, int b, SkPart* p) {
  return mode == 1 ? sk_partition_reg(NT, KC, a, b, p) : sk_partition(NT, KC, a, b, p, mode >= 2 ? mode : 1);
}
static const SkPart* sk_get_part(int NT, int KC, int mode, int a, int b) {
  static std::map<std::tuple<int, int, int, int, int>, SkPart> cache;
  auto key = std::make_tuple(NT, KC, mode, a, b);
  auto f = cache.find(key);
  if (f != cache.end()) return &f->second;
  SkPart p;
  memset(&p, 0, sizeof(p));
  if (sk_make(NT, KC, mode, a, b, &p) != 0) return nullptr;
  return &(cache[key] = p);
}

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT, int POLL, int MINB, int CLU>
static int cfsk_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
                         int mode, int a, int b, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 * (NCW > 1 ? 3 : 1) + 1023) / 1024) * 1024 +
                       MT * 128 + STAGES * 16 + (CLU > 1 ? (CLU - 1) * 64 * MT * 4 + 16 : 0);
  auto kern = cfsk_gemm<MT, CPS, STAGES, NACC, HB, NCW, XT, POLL, MINB, CLU>;
  static int per_sm = -1;
  if (per_sm < 0) {
    if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
      cudaGetLastError();
      return -1;
    }
    int dev = 0, nsm = 0, b = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 128 * (1 + NCW), SMEM);
    per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;
  const int G = sk_grid(mode, N / 64, a);
  if (G < 1 || G > per_sm) return query ? 0 : -8;  // owners spin on helpers: the whole grid must be resident
  if (CLU > 1) {
    if (mode != 1 || a != CLU || G % CLU != 0) return query ? 0 : -11;
    static int ncl = -1;
    if (ncl < 0) {
      cudaLaunchConfig_t qc;
      memset(&qc, 0, sizeof(qc));
      qc.gridDim = dim3(G, 1, 1);
      qc.blockDim = dim3(128 * (1 + NCW), 1, 1);
      qc.dynamicSmemBytes = SMEM;
      cudaLaunchAttribute qa[1];
      qa[0].id = cudaLaunchAttributeClusterDimension;
      qa[0].val.clusterDim.x = CLU; qa[0].val.clusterDim.y = 1; qa[0].val.clusterDim.z = 1;
      qc.attrs = qa;
      qc.numAttrs = 1;
      if (cudaOccupancyMaxActiveClusters(&ncl, kern, &qc) != cudaSuccess) { cudaGetLastError(); ncl = 0; }
    }
    if (ncl < G / CLU) return query ? 0 : -12;  // the whole grid must be resident
  }
  const SkPart* part = sk_get_part(N / 64, KC, mode, a, b);
  if (!part) return query ? 0 : -4;
  if (query) return G;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.gridDim = dim3(G, 1, 1);
  cfg.blockDim = dim3(128 * (1 + NCW), 1, 1);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CLU; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = CLU > 1 ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, ws, scl, M, N, LKC, dbg,
                     tmx, *part);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}
int cfsk_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
             int mode, int a, int b, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
    case 0: return cfsk_launch_t<32, 4, 4, 2, 4, 2, true, 0, 1, 3>(cw, x, out, ws, scl, M, N, K, mode, a, b, dbg, query, st);
    default: return -100;
  }
}
// the partition table, for tests: e[0..G]
int sk_table(int NT, int KC, int mode, int a, int b, int* outp) {
  SkPart p;
  memset(&p, 0, sizeof(p));
  const int r = sk_make(NT, KC, mode, a, b, &p);
  if (r) return r;
  for (int i = 0; i <= sk_grid(mode, NT, a); ++i) outp[i] = (int)p.e[i];
  return 0;
}
"""
_a2c = {}


def _build_a2c(tre=3):
    if tre not in _a2c:
        import hashlib
        src = ("#define C12_TRE 7\n" if tre > 3 else "") + A2C_CU
        hc = hashlib.sha1((src + CFSK_CPP).encode()).hexdigest()[:10]
        _a2c[tre] = load_inline(name=f"muse_a2c_{hc}", cpp_sources=CFSK_CPP, cuda_sources=src, functions=["skrun"],
                                extra_cuda_cflags=_CFSK_FLAGS)
    return _a2c[tre]
_a2 = {}
_a2m = {}


def _a2_cmms_src():
    """v44's C12 module source with only the cmms instances of A2_MCFGS (cflat / cbig dispatch emptied)."""
    src = C12_CU

    def cases(src, fn, body):
        i = src.index(fn)
        j = src.index("switch (cfg_id) {", i) + len("switch (cfg_id) {")
        k = src.index("    default: return -100;", j)
        return src[:j] + "\n" + body + src[k:]
    src = cases(src, "int cflat_run(", "")
    src = cases(src, "int cbig_run(", "")
    body = "".join(f"    case {i}: return cmms_launch_t<{c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]}, {'true' if c[5] else 'false'}>"
                   f"(cw, x, out, scl, M, N, K, dbg, query, st);\n" for i, c in enumerate(A2_MCFGS))
    return cases(src, "int cmms_run(", body)


def _build_a2m(tre=3):
    if tre not in _a2m:
        import hashlib
        src = ("#define C12_TRE 7\n" if tre > 3 else "") + _a2_cmms_src()
        hm = hashlib.sha1((src + C12_CPP).encode()).hexdigest()[:10]
        _a2m[tre] = load_inline(name=f"muse_a2m_{hm}", cpp_sources=C12_CPP, cuda_sources=src,
                                functions=["cfrun", "cmrun", "c12dec"], extra_cuda_cflags=_C12_FLAGS)
    return _a2m[tre]


def _build_a2(tre=3):
    if tre not in _a2:
        _a2[tre] = load_inline(name=f"muse_a2_df5ebca456_t{tre}", cpp_sources=A2_CPP,
                               cuda_sources=("#define C12_TRE 7\n" if tre > 3 else "") + A2_CU,
                               functions=["dlrun", "dlimage", "dqrun", "r3drun"], extra_cuda_cflags=_C12_FLAGS)
    return _a2[tre]


def _a2_layout_maps(n, k, fmt, device="cuda"):
    """(row, k) of every decoded half: int64 [NB, 32 lanes, 4 kk, 4 j, 2 p], blocks in memory order
    [row block][k block]."""
    l = torch.arange(32, device=device).view(1, 1, 32, 1, 1, 1)
    kk = torch.arange(4, device=device).view(1, 1, 1, 4, 1, 1)
    j = torch.arange(4, device=device).view(1, 1, 1, 1, 4, 1)
    p = torch.arange(2, device=device).view(1, 1, 1, 1, 1, 2)
    if fmt == 0:
        rbh, kb = 8, 128
        row_in = (l // 4) + 0 * (kk + j + p)
        k_in = 32 * kk + 8 * (l % 4) + 4 * (j >> 1) + 2 * (j & 1) + p
    else:
        rbh, kb = 16, 64
        row_in = (l // 4) + 8 * (j & 1) + 0 * (kk + p)
        k_in = 32 * (kk // 2) + 8 * (l % 4) + 4 * (kk % 2) + 2 * (j >> 1) + p
    nrb, nkb = n // rbh, k // kb
    rb = torch.arange(nrb, device=device).view(nrb, 1, 1, 1, 1, 1)
    kbi = torch.arange(nkb, device=device).view(1, nkb, 1, 1, 1, 1)
    rows = (rb * rbh + row_in).expand(nrb, nkb, 32, 4, 4, 2).reshape(nrb * nkb, 32, 4, 4, 2)
    ks = (kbi * kb + k_in).expand(nrb, nkb, 32, 4, 4, 2).reshape(nrb * nkb, 32, 4, 4, 2)
    return rows, ks


def _a2_pack(w, fmt, tre=3):
    """w: [N, K] BF16. Returns dict(cw uint8, scl f32 [N] = 2^(B_n - 143), fmt, tre, nesc) or None (format does not
    apply: |w| >= 2^16, inf / nan, a block with more than tre escapes, inexact w')."""
    n, k = w.shape
    w = w.contiguous()
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    s = bits >> 15
    e = (bits >> 7) & 0xFF
    m = bits & 0x7F
    B = e.amax(dim=1).clamp(min=17)
    if int(B.max()) > 142:
        return None
    ep = e - B[:, None] + 15
    esc = ep < 0
    ep = torch.where(esc, torch.zeros_like(ep), ep)
    low = torch.where(esc, torch.zeros_like(m), ((ep & 1) << 7) | m)
    s = torch.where(esc, torch.zeros_like(s), s)
    rows, ks = _a2_layout_maps(n, k, fmt, w.device)
    nb = rows.shape[0]
    lg, sg, eg, xg = low[rows, ks], s[rows, ks], ep[rows, ks], esc[rows, ks]  # [NB, 32, 4, 4, 2]
    # byte plane: section kk // 2, lane, kk % 2, j, p
    lowb = lg.view(nb, 32, 2, 2, 4, 2).permute(0, 2, 1, 3, 4, 5).reshape(nb, 1024).to(torch.uint8)
    word = torch.zeros((nb, 32, 4), dtype=torch.int64, device=w.device)
    sg64, eg64 = sg.to(torch.int64), eg.to(torch.int64)
    for jj in range(4):
        for pp in range(2):
            ps, p3, p2, p1 = _C12_INFO_POS[pp]
            ev = eg64[..., jj, pp]
            info = (sg64[..., jj, pp] << ps) | (((ev >> 3) & 1) << p3) | (((ev >> 2) & 1) << p2) | (((ev >> 1) & 1) << p1)
            r = 4 * jj
            info = ((info >> r) | (info << (32 - r))) & 0xFFFFFFFF if r else info
            word |= info
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    evb = word.contiguous().view(torch.uint8).view(nb, 512)
    tw = 4 if tre <= 3 else 8
    trailer = torch.zeros((nb, tw), dtype=torch.int64, device=w.device)
    idx = xg.nonzero()
    if idx.shape[0]:
        bi, li, kki, ji, pi = idx.unbind(1)
        r_, k_ = rows[bi, li, kki, ji, pi], ks[bi, li, kki, ji, pi]
        scale = ((143 - B[r_]).to(torch.int32) + 127 << 23).view(torch.float32)
        exact = w[r_, k_].float() * scale
        wv = exact.to(torch.bfloat16)
        if not torch.equal(wv.float(), exact):
            return None
        vbits = wv.view(torch.int16).to(torch.int64) & 0xFFFF
        entry = vbits << 16 | li << 5 | kki << 3 | ji << 1 | pi
        cnt = torch.bincount(bi, minlength=nb)
        if int(cnt.max()) > tre:
            return None
        order = torch.argsort(bi, stable=True)
        bi, entry = bi[order], entry[order]
        start = torch.zeros(nb, dtype=torch.int64, device=w.device)
        start[1:] = cnt.cumsum(0)[:-1]
        slot = torch.arange(bi.numel(), device=w.device) - start[bi]
        trailer[:, 0] = cnt
        trailer[bi, 1 + slot] = entry
    trailer = torch.where(trailer >= 2 ** 31, trailer - 2 ** 32, trailer).to(torch.int32)
    tb = trailer.contiguous().view(torch.uint8).view(nb, 4 * tw)
    cw = torch.cat([lowb, evb, tb], dim=1).reshape(-1).contiguous()
    scl = ((B - 16).to(torch.int32) << 23).view(torch.float32).contiguous()
    return {"cw": cw, "scl": scl, "fmt": fmt, "tre": tre, "nesc": int(idx.shape[0]), "n": n, "k": k}



def _a2_verify(mod, pk, w):
    n, k = w.shape
    rows, ks = _a2_layout_maps(n, k, pk["fmt"], w.device)
    nb = rows.shape[0]
    img = torch.empty((nb, 32, 4, 4), dtype=torch.int32, device=w.device)
    mod.dlimage(pk["cw"], img, nb)
    back = (img.view(torch.bfloat16).view(nb, 32, 4, 4, 2).float() * pk["scl"][rows]).to(torch.bfloat16)
    return torch.equal(back.view(torch.int16), w[rows, ks].view(torch.int16))


def _a2_bucket(m):
    return 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))


def _a2_launch(e, x, out, m, n, k, ws, query=0):
    fam, cid, c, mlo, pk, mod = e
    if fam == "c":
        return mod.skrun(cid, pk["cw"], x, out, pk["ws"], pk["scl"], m, n, k, c[10], c[11], c[12], None, query)
    if fam == "s":
        return mod.skrun(cid, pk["cw"], x, out, pk["ws"], pk["scl"], m, n, k, pk["mode"], pk["a"], pk["d"], None, query)
    if fam == "m":
        return mod.cmrun(cid, pk["cw"], x, out, pk["scl"], m, n, k, None, query)
    if fam == "r":
        return mod.r3drun(cid, pk["wf"], x, out, m, pk["ctr"], 4, query)
    if fam == "q":
        return mod.dqrun(cid, pk["cw"], x, out, pk["scl"], ws, m, n, k, query, None, None)
    return mod.dlrun(cid, pk["cw"], x, out, pk["scl"], m, n, k, query, None)


_prepare_a2_base = prepare
_kernel_fn_a2_base = kernel_fn


def prepare(weights):
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(_build_a2)] + ([ex.submit(_build_a2m)] if A2_MCFGS else []) + \
            ([ex.submit(_build_a2c)] if A2_CCFGS else [])  # compile while the base builds
        state = _prepare_a2_base(weights)
        for fut in futs:
            try:
                fut.result()
            except Exception as e:
                print("a2 module unavailable:", repr(e)[:300])
    state["a2"] = {}
    for key, (d, mlo) in A2_SKD.items():  # v44's cfsk entry (same kernel, same pack) with delta d, after one trial launch
        e = state.get("cfsk", {}).get(key)
        if e is None or "c12_ws" not in state:
            continue
        c, mode, a, bb, pk, mod = e
        try:
            n, k = weights[key[0]].shape
            x = torch.randn((c[0], k), device="cuda").to(torch.bfloat16)
            o = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
            if mod.skrun(CFSK_CFG[c], pk["cw"], x, o, state["c12_ws"], pk["scl"], c[0], n, k, mode, a, d, None, 1) <= 0:
                continue
            mod.skrun(CFSK_CFG[c], pk["cw"], x, o, state["c12_ws"], pk["scl"], c[0], n, k, mode, a, d, None, 0)
            r = x.float() @ weights[key[0]].float().T
            if bool(((o.float() - r).norm() <= 1e-2 * r.norm()).item()):
                state["a2"][key] = ("s", CFSK_CFG[c], c, mlo, dict(pk, ws=state["c12_ws"], mode=mode, a=a, d=d), mod)
        except Exception as ex:
            print("a2 cfsk re-tune failed:", repr(ex)[:300])
    if 3 not in _a2:
        return state
    # dlq's helper slots, armed with the sentinel (each owner re-arms the slots it consumed)
    state["a2_ws"] = torch.full((128 * 16 * 32,), -1, dtype=torch.int32, device="cuda").view(torch.float32)
    packs = {}
    for (layer, b), (fam, c, mlo) in A2_PLAN.items():
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        k = weights[layer].shape[1]
        if fam == "c":
            try:  # the C12 overlay's rb=64 packed copy of this layer (already round-trip checked)
                src = next((v for (l2, _), v in state.get("c12", {}).items() if l2 == layer and v[0][0] == "cf"), None)
                if src is None or "c12_ws" not in state:
                    continue
                pk = dict(src[1])
                pk["ws"] = state["c12_ws"]
                mod = _build_a2c(pk.get("tre", 3))
                e = ("c", A2_CCFGS.index(c[:10]), c, mlo, pk, mod)
                x = torch.randn((c[0], k), device="cuda").to(torch.bfloat16)
                o = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
                if _a2_launch(e, x, o, c[0], n, k, None, 1) <= 0:
                    continue
                for _ in range(2):
                    _a2_launch(e, x, o, c[0], n, k, None)
                r = x.float() @ weights[layer][:n].float().T
                if bool(((o.float() - r).norm() <= 1e-2 * r.norm()).item()):
                    state["a2"][(layer, b)] = e
            except Exception as ex:
                print("a2 cfskc trial failed:", repr(ex)[:300])
            continue
        if fam == "m":
            try:  # the C12 overlay's packed copy of this layer (row block c[1], already round-trip checked)
                src = next((v for (l2, _), v in state.get("c12", {}).items() if l2 == layer and v[0][0] == "cm"
                            and v[0][1][1] == c[1]), None)
                if src is None:
                    continue
                pk = src[1]
                mod = _build_a2m(pk.get("tre", 3))
                e = ("m", A2_MCFGS.index(c), c, mlo, pk, mod)
                x = torch.randn((c[0], k), device="cuda").to(torch.bfloat16)
                o = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
                if _a2_launch(e, x, o, c[0], n, k, None, 1) <= 0:
                    continue
                _a2_launch(e, x, o, c[0], n, k, None)
                r = x.float() @ weights[layer][:n].float().T
                if bool(((o.float() - r).norm() <= 1e-2 * r.norm()).item()):
                    state["a2"][(layer, b)] = e
            except Exception as ex:
                print("a2 cmms trial failed:", repr(ex)[:300])
            continue
        if fam == "r":
            try:
                if "rwf" not in packs:
                    packs["rwf"] = _router_pack_rdl(weights["router"].contiguous())
                e = ("r", A2_RCFGS.index(c), c, mlo, {"wf": packs["rwf"], "ctr": torch.zeros(8, dtype=torch.int64, device="cuda")}, _a2[3])
                x = torch.randn((c[0], k), device="cuda").to(torch.bfloat16)
                o = torch.empty((c[0], n), dtype=torch.float32, device="cuda")
                if _a2_launch(e, x, o, c[0], n, k, None, 1) != 1:
                    continue
                for _ in range(2):
                    _a2_launch(e, x, o, c[0], n, k, None)
                r = x.double() @ weights[layer].double().T
                if bool(((o.double() - r).norm() <= 1e-5 * r.norm()).item()):
                    state["a2"][(layer, b)] = e
            except Exception as ex:
                print("a2 router trial failed:", repr(ex)[:300])
            continue
        fmt = 1 if fam == "q" else c[2]
        key = (layer, n, fmt)
        if key not in packs:
            w = weights[layer][:n].contiguous()
            got = (None, None)
            for tre in (3, 7):
                pk = _a2_pack(w, fmt, tre)
                if pk is None:
                    continue
                try:
                    mod = _build_a2(tre)
                except Exception as e:
                    print("a2 build for", tre, "escapes unavailable:", repr(e)[:300])
                    break
                if _a2_verify(mod, pk, w):
                    got = (pk, mod)
                break
            packs[key] = got
        pk, mod = packs[key]
        if pk is None:
            continue
        cid = (A2_QCFGS if fam == "q" else A2_DCFGS).index(c)
        e = (fam, cid, c, mlo, pk, mod)
        try:  # one real launch against the reference before the shape is routed here
            mt = 1 if (fam == "q" and c[3] & 1048576) else c[0]  # dlq OPT 1048576: m = 1 only
            x = torch.randn((mt, k), device="cuda").to(torch.bfloat16)
            o = torch.empty((mt, n), dtype=torch.bfloat16, device="cuda")
            if _a2_launch(e, x, o, mt, n, k, state["a2_ws"], 1) <= 0:
                continue
            _a2_launch(e, x, o, mt, n, k, state["a2_ws"])
            r = x.float() @ weights[layer][:n].float().T
            ok = bool(((o.float() - r).norm() <= 1e-2 * r.norm()).item())
        except Exception as ex:
            print("a2 trial launch failed:", repr(ex)[:300])
            ok = False
        if ok:
            state["a2"][(layer, b)] = e
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    m = x.shape[0]
    a2 = state.get("a2")
    if a2 and m <= 32 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        e = a2.get((cfg["layer"], _a2_bucket(m)))
        if e is not None and e[3] <= m <= e[2][0]:
            out = torch.empty((m, cfg["n"]), dtype=torch.float32 if e[0] == "r" else torch.bfloat16, device=x.device)
            _a2_launch(e, x, out, m, cfg["n"], cfg["k"], state["a2_ws"])
            return out
    return _kernel_fn_a2_base(data, state)
