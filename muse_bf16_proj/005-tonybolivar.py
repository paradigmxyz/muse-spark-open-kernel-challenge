# okc: problem=muse_bf16_proj
"""Dense projections (union build u1): v12 kernels for the router, o m=1, pooler m<=8 and the
unpooler slice; otherwise the decode layer's own projection kernels (stack e184a008).

Weights: BF16 stored in a lossless 12-bit code (C12: low byte verbatim, high byte as a 4-bit code into the matrix's
most frequent exponent pairs, exact power-of-two prescale folded into the output; every weight outside the window,
zero or subnormal, is an exact sparse FP32 correction record). prepare() decodes every encoding back bit-exactly and
runs a layer through cuBLAS if any weight differs. Router: FP32 weights (router_f32, m <= 8) or a BF16 hi + lo pair
with FP32 accumulation (m > 8).
Kernels per (layer, m), as the layer runs them:
  qkv_gate  m <= 8: t2 PROJ_Q8 (C12)        m 9-32: t2 FIXED 2 (C12)   m 64-128: pk (wgmma)   m 129-256: pinned cuBLASLt
  o         m <= 8: gemv (BF16 fragments)   m 9-16: t2 generic (C12)   else cuBLAS
  pooler    m 1: lrows (C12)                m 2-8: t2 generic (C12)    m 9-32: t2 FIXED 1 (C12)   else cuBLAS
  unpooler  m <= 8: gemv (BF16 fragments, 1024-row slice)               m 9-32: t2 FIXED 3 / 4 (C12) else cuBLAS
  router    m <= 8: router_f32 (FP32)        m 9-32: gsk_router2 (hi + lo) else cuBLAS hi + lo
The layer kernels red.add into zeroed FP32 accumulators; bp_fin converts to the output dtype and re-zeroes them.
"""

import concurrent.futures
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
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


HIDDEN = 8192
QKV = 2304
D_EXPERT = 4096
N_EXPERTS = 256
UNPOOL_SLICE = 1024


GEMV_CFG = {
    "qkv": (64, 16, 16),
    "o": (128, 4, 16),
    "pool": (64, 32, 8),
    "rt": (64, 16, 8),
    "unpool": (128, 32, 8),
}


PROJ_CUDA = r"""#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define FMT_RAW 0
#define FMT_C12 1
#define FMT_HILO 2
template<int FMT> struct UnitInfo;
template<> struct UnitInfo<FMT_RAW>  { static constexpr int BYTES = 2048; };
template<> struct UnitInfo<FMT_C12>  { static constexpr int BYTES = 1536; };
template<> struct UnitInfo<FMT_HILO> { static constexpr int BYTES = 4096; };

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tma_load_evf(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g) : "memory");
}

// Decode k-step ks (0..3) of one 16x64 unit into mma A fragments (4 x bf16x2).
// FMT_C12 lane data: d[0] = low bytes of k-steps 0,1; d[1] = low bytes of k-steps 2,3; d[2] = nibble words.
template<int FMT>
__device__ __forceinline__ void decode_ks(const uint4* d, int ks, uint32_t* A, uint32_t* Alo) {
  if constexpr (FMT == FMT_RAW) {
    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
  } else if constexpr (FMT == FMT_HILO) {
    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
    Alo[0] = d[4 + ks].x; Alo[1] = d[4 + ks].y; Alo[2] = d[4 + ks].z; Alo[3] = d[4 + ks].w;
  } else {
    const uint4 lo = d[ks >> 1];
    uint32_t w0 = (ks & 1) ? lo.z : lo.x;
    uint32_t w1 = (ks & 1) ? lo.w : lo.y;
    uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;
    uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);
    uint32_t R = __funnelshift_l(N, N, 4);
    uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);
    A[0] = __byte_perm(w0, H0, 0x5140);
    A[1] = __byte_perm(w0, H0, 0x7362);
    A[2] = __byte_perm(w1, H1, 0x5140);
    A[3] = __byte_perm(w1, H1, 0x7362);
  }
}

// MMA over one unit's 4 k-steps: A fragments decoded, B fragments from x in shared memory (ldmatrix).
template<int NT, int FMT>
__device__ __forceinline__ void unit_mma(float (*acc)[4], const uint4* d, uint32_t xs_base, const uint32_t* loff, uint32_t kbyte) {
  uint32_t A[4][4], Alo[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ks++) decode_ks<FMT>(d, ks, A[ks], Alo[ks]);
  if constexpr (NT == 1) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint32_t b0, b1, b2, b3;
      ldsm4(xs_base + loff[0] + kbyte + h * 64, b0, b1, b2, b3);
      mma16816(acc[0], A[2 * h], b0, b1);
      mma16816(acc[0], A[2 * h + 1], b2, b3);
      if constexpr (FMT == FMT_HILO) {
        mma16816(acc[0], Alo[2 * h], b0, b1);
        mma16816(acc[0], Alo[2 * h + 1], b2, b3);
      }
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
#pragma unroll
      for (int pp = 0; pp < NT / 2; pp++) {
        uint32_t b0, b1, b2, b3;
        ldsm4(xs_base + loff[pp] + kbyte + ks * 32, b0, b1, b2, b3);
        mma16816(acc[2 * pp], A[ks], b0, b1);
        mma16816(acc[2 * pp + 1], A[ks], b2, b3);
        if constexpr (FMT == FMT_HILO) {
          mma16816(acc[2 * pp], Alo[ks], b0, b1);
          mma16816(acc[2 * pp + 1], Alo[ks], b2, b3);
        }
      }
    }
  }
}

// Per-lane ldmatrix row offsets into x staged as [token][k] rows of XS bytes; tokens >= m alias row 0.
template<int NT>
__device__ __forceinline__ void make_loff(uint32_t* loff, int lane, int m, int XS) {
  const int mi = lane >> 3, r = lane & 7;
  if constexpr (NT == 1) {
    int row = (r < m) ? r : 0;
    loff[0] = row * XS + mi * 16;
  } else {
#pragma unroll
    for (int pp = 0; pp < NT / 2; pp++) {
      int tok = (pp * 2 + (mi >> 1)) * 8 + r;
      int row = (tok < m) ? tok : 0;
      loff[pp] = row * XS + (mi & 1) * 16;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// tma2: region-packed streaming GEMV/skinny GEMM. Weights are packed per config so that CTA (group g,
// split q) owns one contiguous region of KU k-units x RT row tiles, ordered [ku][rt]. Each pipeline stage is
// UPS k-units x RT row tiles = one TMA bulk copy. Warp roles: [0, NC) consumers, NCM = producer,
// NCM+1 = exceptions. RT <= NC: WPR = NC/RT warps per row tile split each stage's k-units;
// RT > NC (RT % NC == 0): RPW = RT/NC row tiles per warp, accumulators for all of them.
// Split reduction: CS > 1 -> cluster DSMEM push to owner rank; GS > 1 -> FP32 red.global into ws,
// last-arriving CTA of the group writes out and re-zeroes ws/cnt.
// ---------------------------------------------------------------------------------------------
struct T2Params {
  const uint8_t* w;          // region-packed units
  const __nv_bfloat16* x;
  void* out;
  const int* exc_ptr;   // per-CTA CSR (region order): records of CTA b in [exc_ptr[b], exc_ptr[b+1])
  const int4* exc;      // (global row, global col, val1 bits, val2 bits)
  float* ws;
  int* cnt;
  int ldx, ldo;
  int m, n, k;
  int RT, KU, CS, GS;
  int ns, ups, nc;
  float scale;
  int accum;   // 1: out is FP32 and partials are red.add-ed into it (caller zeroes out beforehand); no counters
  int pdl;     // 1: launched with programmatic stream serialization; x is read after griddepcontrol.wait
};
#define T2_EXC_SMEM 512
struct T2Smem {
  int XS, S, R, KC, WPR, RPW;
  size_t ring, xs, part, corr, wslot, recv, excs, bars, total;
};
template<int NT, int UB>
__host__ __device__ inline T2Smem t2_layout(int m, int RT, int KU, int CS, int NS, int UPS, int NC) {
  T2Smem L;
  L.R = RT * 16; L.KC = KU * 64; L.XS = L.KC * 2 + 16;
  L.S = L.R + ((L.R % 32 == 0) ? 4 : 20);
  L.WPR = RT <= NC ? NC / RT : 1; L.RPW = RT > NC ? RT / NC : 1;
  size_t o = 0;
  L.ring = o; o += (size_t)NS * UPS * RT * UB;
  L.xs = o; o += ((size_t)m * L.XS + 127) & ~(size_t)127;
  L.part = o; o += (size_t)NT * 8 * L.S * 4;
  L.corr = o; o += ((size_t)m * L.R * 4 + 15) & ~(size_t)15;
  L.wslot = o; o += (L.WPR > 1) ? (size_t)NC * NT * 8 * 16 * 4 : 0;
  L.recv = o; o += (CS > 1) ? (size_t)CS * m * (L.R / CS) * 4 : 0;
  L.excs = o; o += (size_t)T2_EXC_SMEM * 16;
  L.bars = o; o += (size_t)(2 * NS + 3) * 8;
  L.total = o;
  return L;
}

template<int NT, int FMT, bool OUTF32, int NCM, int MAXRPW, int MA>
__global__ void __launch_bounds__((NCM + 2) * 32, 1) t2_kernel(const T2Params p) {
  constexpr int UB = UnitInfo<FMT>::BYTES;
  constexpr int NPART = UB / 512;
  constexpr int NTH = (NCM + 2) * 32;
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int is_last;
  const int NC = p.nc;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int cs = 1;
  const int GS = p.GS;
  const int nsplit = cs > 1 ? cs : GS;
  int rank = 0;
  if (cs > 1) { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); rank = r; }
  else rank = blockIdx.x % GS;
  const int grp = blockIdx.x / nsplit;
  const int RT = p.RT, KU = p.KU, NS = p.ns, UPS = p.ups;
  const int m = p.m;
  const T2Smem L = t2_layout<NT, UB>(m, RT, KU, cs, NS, UPS, NC);
  const int R = L.R, KC = L.KC, XS = L.XS, S = L.S, WPR = L.WPR, RPW = L.RPW;
  const int rt0 = grp * RT;
  const int kb = rank * KC;
  const int nrt_total = (p.n + 15) / 16;
  const int rt_valid = min(RT, nrt_total - rt0);
  uint8_t* ring = smem + L.ring;
  uint8_t* xs = smem + L.xs;
  float* part = (float*)(smem + L.part);
  float* corr = (float*)(smem + L.corr);
  float* wslot = (float*)(smem + L.wslot);
  float* recv = (float*)(smem + L.recv);
  uint64_t* full = (uint64_t*)(smem + L.bars);
  uint64_t* empty = full + NS;
  uint64_t* xbar = full + 2 * NS;
  uint64_t* ebar = xbar + 1;
  int4* excs = (int4*)(smem + L.excs);
  const uint32_t STAGE = (uint32_t)UPS * RT * UB;
  constexpr bool modeA = MA == 1;
  const int nactive = modeA ? RT * WPR : NC;
  const int nstages = KU / UPS;
  const uint8_t* region = p.w + (size_t)blockIdx.x * KU * RT * UB;

  if (tid == 0) {
    for (int s = 0; s < NS; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], nactive); }
    mbar_init(xbar, 1);
    mbar_init(ebar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int idx = tid; idx < m * R; idx += NTH) corr[idx] = 0.f;
  {
    const int kvalid = min(KC, p.k - kb);
    if (kvalid < KC) {
      const int tail = KC - kvalid;
      for (int idx = tid; idx < m * tail; idx += NTH) {
        int t = idx / tail, c = kvalid + idx % tail;
        *(__nv_bfloat16*)(xs + t * XS + c * 2) = __float2bfloat16_rn(0.f);
      }
    }
  }
  __syncthreads();

  if (warp == NCM) {
    if (lane == 0) {
      const int kvalid = min(KC, p.k - kb);
      int s0 = 0;
      const bool evf = (p.pdl >> 18) & 1;
      uint64_t pol = 0;
      if (evf) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      if ((p.pdl & 15) == 1) {
        const int pmax = (p.pdl >> 4) & 15;
        const int npre = pmax ? min(pmax, min(NS, nstages)) : min(NS, nstages);
        for (; s0 < npre; s0++) {
          mbar_expect(&full[s0], STAGE);
          if (evf) tma_load_evf(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0], pol);
          else tma_load(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0]);
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
      } else if ((p.pdl & 15) == 3) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
      }
      mbar_expect(xbar, (uint32_t)(m * kvalid * 2));
      for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid * 2, xbar);
      for (int s = s0; s < nstages; s++) {
        const int slot = s % NS;
        if (s >= NS) mbar_wait(&empty[slot], ((s / NS) - 1) & 1);
        mbar_expect(&full[slot], STAGE);
        if (evf) tma_load_evf(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot], pol);
        else tma_load(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot]);
      }
    }
  } else if (warp == NCM + 1) {
    const int e0 = p.exc_ptr[blockIdx.x], e1 = p.exc_ptr[blockIdx.x + 1];
    if (lane == 0) {
      const int ne = min(e1 - e0, T2_EXC_SMEM);
      if (ne > 0) { mbar_expect(ebar, (uint32_t)ne * 16); tma_load(excs, p.exc + e0, (uint32_t)ne * 16, ebar); }
      else mbar_arrive(ebar);
    }
    mbar_wait(xbar, 0);
    mbar_wait(ebar, 0);
    for (int eb = e0; eb < e1; eb += 32) {
      int4 rec = make_int4(0, 0, 0, 0);
      if (eb + lane < e1) rec = (eb + lane - e0 < T2_EXC_SMEM) ? excs[eb + lane - e0] : p.exc[eb + lane];
      const int cnt = min(32, e1 - eb);
      for (int j = 0; j < cnt; j++) {
        int rx = __shfl_sync(0xffffffffu, rec.x, j);
        int ry = __shfl_sync(0xffffffffu, rec.y, j);
        int rz = __shfl_sync(0xffffffffu, rec.z, j);
        int rw = __shfl_sync(0xffffffffu, rec.w, j);
        int col = ry - kb;
        if (col >= 0 && col < KC) {
          int row = rx - rt0 * 16;
          const float v1 = __int_as_float(rz), v2 = __int_as_float(rw);
          for (int t = lane; t < m; t += 32) {
            float xv = __bfloat162float(*(const __nv_bfloat16*)(xs + t * XS + col * 2));
            float cv = corr[t * R + row];
            cv = fmaf(xv, v1, cv);
            cv = fmaf(xv, v2, cv);
            corr[t * R + row] = cv;
          }
        }
      }
    }
  } else if (warp < nactive) {
    const uint32_t xs_base = smem_u32(xs);
    uint32_t loff[(NT + 1) / 2];
    make_loff<NT>(loff, lane, m, XS);
    float acc[MAXRPW][NT][4];
#pragma unroll
    for (int j = 0; j < MAXRPW; j++)
#pragma unroll
      for (int a = 0; a < NT; a++) { acc[j][a][0] = acc[j][a][1] = acc[j][a][2] = acc[j][a][3] = 0.f; }
    const int g = lane >> 2, t4 = lane & 3;
    const int my_rt = modeA ? warp / WPR : warp;
    const int ph = modeA ? warp % WPR : 0;
    mbar_wait(xbar, 0);
    for (int s = 0; s < nstages; s++) {
      const int slot = s % NS;
      mbar_wait(&full[slot], (s / NS) & 1);
      const uint8_t* sb = ring + (size_t)slot * STAGE;
      if (modeA) {
        int par = 0;
        for (int ul = ph; ul < UPS; ul += WPR, par ^= 1) {
          const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt) * UB) + lane;
          uint4 d[NPART];
#pragma unroll
          for (int j = 0; j < NPART; j++) d[j] = src[j * 32];
          if (MAXRPW >= 2 && par) unit_mma<NT, FMT>(acc[MAXRPW >= 2 ? 1 : 0], d, xs_base, loff, (s * UPS + ul) * 128);
          else unit_mma<NT, FMT>(acc[0], d, xs_base, loff, (s * UPS + ul) * 128);
        }
      } else {
        for (int ul = 0; ul < UPS; ul++) {
#pragma unroll
          for (int j = 0; j < MAXRPW; j++) {
            if (j < RPW) {
              const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt + j * NC) * UB) + lane;
              uint4 d[NPART];
#pragma unroll
              for (int jj = 0; jj < NPART; jj++) d[jj] = src[jj * 32];
              unit_mma<NT, FMT>(acc[j], d, xs_base, loff, (s * UPS + ul) * 128);
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[slot]);
    }
    if (modeA && MAXRPW >= 2) {
#pragma unroll
      for (int a = 0; a < NT; a++) {
        acc[0][a][0] += acc[MAXRPW >= 2 ? 1 : 0][a][0]; acc[0][a][1] += acc[MAXRPW >= 2 ? 1 : 0][a][1];
        acc[0][a][2] += acc[MAXRPW >= 2 ? 1 : 0][a][2]; acc[0][a][3] += acc[MAXRPW >= 2 ? 1 : 0][a][3];
      }
    }
    if (modeA && WPR > 1) {
      float* wsp = wslot + warp * (NT * 8 * 16);
#pragma unroll
      for (int a = 0; a < NT; a++) {
        int tok = a * 8 + 2 * t4;
        wsp[tok * 16 + g] = acc[0][a][0];
        wsp[(tok + 1) * 16 + g] = acc[0][a][1];
        wsp[tok * 16 + g + 8] = acc[0][a][2];
        wsp[(tok + 1) * 16 + g + 8] = acc[0][a][3];
      }
    } else {
#pragma unroll
      for (int j = 0; j < MAXRPW; j++) {
        if (j < RPW) {
          const int rt = my_rt + j * NC;
#pragma unroll
          for (int a = 0; a < NT; a++) {
            int tok = a * 8 + 2 * t4;
            int row = rt * 16 + g;
            part[tok * S + row] = acc[j][a][0];
            part[(tok + 1) * S + row] = acc[j][a][1];
            part[tok * S + row + 8] = acc[j][a][2];
            part[(tok + 1) * S + row + 8] = acc[j][a][3];
          }
        }
      }
    }
  }
  __syncthreads();

  const int nbase = rt0 * 16;
  auto total_at = [&](int t, int r) -> float {
    float v = corr[t * R + r];
    if (modeA && WPR > 1) {
      int rtl = r >> 4, rr = r & 15;
      for (int q = 0; q < WPR; q++) v += wslot[(rtl * WPR + q) * (NT * 8 * 16) + t * 16 + rr];
    } else {
      v += part[t * S + r];
    }
    return v;
  };
  auto store4 = [&](int t, int r, float4 v) {
    v.x *= p.scale; v.y *= p.scale; v.z *= p.scale; v.w *= p.scale;
    if constexpr (OUTF32) {
      *(float4*)((float*)p.out + (size_t)t * p.ldo + nbase + r) = v;
    } else {
      __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk; pk.x = *(uint32_t*)&a; pk.y = *(uint32_t*)&b;
      *(uint2*)((__nv_bfloat16*)p.out + (size_t)t * p.ldo + nbase + r) = pk;
    }
  };
  const int nq = R / 4;
  if ((p.pdl & 15) && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  {
    for (int idx = tid; idx < m * nq; idx += NTH) {
      int t = idx / nq, r = (idx - t * nq) * 4;
      if (nbase + r < p.n) {
        float* dst = (float*)p.out + (size_t)t * p.ldo + nbase + r;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r) * p.scale), "f"(total_at(t, r + 1) * p.scale),
                     "f"(total_at(t, r + 2) * p.scale), "f"(total_at(t, r + 3) * p.scale) : "memory");
      }
    }
    return;
  }
  if (GS > 1) {
    for (int idx = tid; idx < m * nq; idx += NTH) {
      int t = idx / nq, r = (idx - t * nq) * 4;
      if (nbase + r < p.n) {
        float* dst = p.ws + (size_t)t * p.n + nbase + r;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r)), "f"(total_at(t, r + 1)), "f"(total_at(t, r + 2)), "f"(total_at(t, r + 3)) : "memory");
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) is_last = (atomicAdd(&p.cnt[grp], 1) == GS - 1);
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    for (int idx = tid; idx < m * nq; idx += NTH) {
      int t = idx / nq, r = (idx - t * nq) * 4;
      if (nbase + r < p.n) {
        float4* src = (float4*)(p.ws + (size_t)t * p.n + nbase + r);
        float4 v = __ldcg(src);
        __stcg(src, make_float4(0.f, 0.f, 0.f, 0.f));
        store4(t, r, v);
      }
    }
    if (tid == 0) p.cnt[grp] = 0;
    return;
  }
  if (cs > 1) {
    const int rows_per = R / cs;
    const int nqo = rows_per / 4;
    for (int idx = tid; idx < m * cs * nqo; idx += NTH) {
      int t = idx / (cs * nqo), rem = idx - t * cs * nqo;
      int owner = rem / nqo, j = (rem - owner * nqo) * 4;
      int r = owner * rows_per + j;
      float4 v = make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3));
      uint32_t local = smem_u32(&recv[(rank * m + t) * rows_per + j]);
      uint32_t remote;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(owner));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int idx = tid; idx < m * nqo; idx += NTH) {
      int t = idx / nqo, j = (idx - t * nqo) * 4;
      int r = rank * rows_per + j;
      if (nbase + r < p.n) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int q = 0; q < cs; q++) {
          const float* rp = &recv[(q * m + t) * rows_per + j];
          v.x += rp[0]; v.y += rp[1]; v.z += rp[2]; v.w += rp[3];
        }
        store4(t, r, v);
      }
    }
    return;
  }
  for (int idx = tid; idx < m * nq; idx += NTH) {
    int t = idx / nq, r = (idx - t * nq) * 4;
    if (nbase + r < p.n) store4(t, r, make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3)));
  }
}

template<int NT, int FMT, bool OUTF32, int MAXRPW, int MA>
void launch_t2(const T2Params& p, cudaStream_t st) {
  constexpr int NCM = 12;
  constexpr int UB = UnitInfo<FMT>::BYTES;
  T2Smem L = t2_layout<NT, UB>(p.m, p.RT, p.KU, p.CS, p.ns, p.ups, p.nc);
  int rts = (p.n + 15) / 16;
  int grid = ((rts + p.RT - 1) / p.RT) * (p.CS > 1 ? p.CS : p.GS);
  auto kern = t2_kernel<NT, FMT, OUTF32, NCM, MAXRPW, MA>;
  cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total);
  TORCH_CHECK(e0 == cudaSuccess, "t2 smem attr: ", cudaGetErrorString(e0), " smem=", L.total);
  cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (p.CS > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3((NCM + 2) * 32);
  cfg.dynamicSmemBytes = L.total;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = p.CS; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = (p.pdl & 15) ? 2 : 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
  TORCH_CHECK(e == cudaSuccess, "t2 launch: ", cudaGetErrorString(e));
}


struct GR2Params {
  const uint8_t* w;
  const __nv_bfloat16* x;
  float* out;
  int ldx, ldo;
  int m, kutot, nkc;
  int xwait;
};
template<bool EVF>
__device__ __forceinline__ uint4 gr2_ld(const void* p, uint64_t pol) {
  uint4 v;
  if constexpr (EVF)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  else
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template<int NT, int UPW, bool EVF>
__global__ void __launch_bounds__(128) gskr2_kernel(const GR2Params p) {
  constexpr int UB = UnitInfo<FMT_HILO>::BYTES;
  constexpr int NPART = UB / 512;
  constexpr int KCH = UPW * 64;
  constexpr int XS = KCH * 2 + 16;
  constexpr int MT = NT * 8;
  constexpr int XB0 = MT * XS, XB1 = 4 * MT * 16 * 4;
  constexpr int XB = XB0 > XB1 ? XB0 : XB1;
  __shared__ __align__(16) uint8_t xs[XB];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rg = blockIdx.x / p.nkc, kc = blockIdx.x - rg * p.nkc;
  const int rt = rg * 4 + warp;
  const int m = p.m;
  const int kbase = kc * KCH;
  uint64_t pol = 0;
  if constexpr (EVF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const uint8_t* q = p.w + ((size_t)rt * p.kutot + (size_t)kc * UPW) * UB + lane * 16;
  uint4 b0[NPART], b1[NPART];
  if (p.xwait == 2) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#pragma unroll
  for (int j = 0; j < NPART; j++) b0[j] = gr2_ld<EVF>(q + j * 512, pol);
#pragma unroll
  for (int j = 0; j < NPART; j++) b1[j] = gr2_ld<EVF>(q + UB + j * 512, pol);
  if (p.xwait == 1) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  {
    const uint32_t xb = smem_u32(xs);
    constexpr int CPR = KCH / 8;
    for (int idx = tid; idx < m * CPR; idx += 128) {
      int t = idx / CPR, c = idx - t * CPR;
      cp_async16(xb + t * XS + c * 16, p.x + (size_t)t * p.ldx + kbase + c * 8);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
  }
  __syncthreads();
  float acc[NT][4];
#pragma unroll
  for (int a = 0; a < NT; a++) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; }
  const uint32_t xs_base = smem_u32(xs);
  uint32_t loff[(NT + 1) / 2];
  make_loff<NT>(loff, lane, m, XS);
#pragma unroll
  for (int u = 0; u < UPW; u += 2) {
    unit_mma<NT, FMT_HILO>(acc, b0, xs_base, loff, u * 128);
    if (u + 2 < UPW) {
#pragma unroll
      for (int j = 0; j < NPART; j++) b0[j] = gr2_ld<EVF>(q + (u + 2) * UB + j * 512, pol);
    }
    unit_mma<NT, FMT_HILO>(acc, b1, xs_base, loff, (u + 1) * 128);
    if (u + 3 < UPW) {
#pragma unroll
      for (int j = 0; j < NPART; j++) b1[j] = gr2_ld<EVF>(q + (u + 3) * UB + j * 512, pol);
    }
  }
  __syncthreads();
  float* slot = (float*)xs + warp * MT * 16;
  {
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int a = 0; a < NT; a++) {
      int tok = a * 8 + 2 * t4;
      slot[tok * 16 + g] = acc[a][0];
      slot[(tok + 1) * 16 + g] = acc[a][1];
      slot[tok * 16 + g + 8] = acc[a][2];
      slot[(tok + 1) * 16 + g + 8] = acc[a][3];
    }
  }
  __syncwarp();
  for (int idx = lane; idx < m * 4; idx += 32) {
    int t = idx >> 2, r4 = (idx & 3) * 4;
    const float4 v = *(const float4*)&slot[t * 16 + r4];
    float* dst = p.out + (size_t)t * p.ldo + rt * 16 + r4;
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
  }
}

template<int NT, int UPW, bool EVF>
void launch_gskr2(const GR2Params& p, int grid, int pdl, cudaStream_t st) {
  auto kern = gskr2_kernel<NT, UPW, EVF>;
  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess, "gskr2 carveout");
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
  TORCH_CHECK(e == cudaSuccess, "gskr2 launch: ", cudaGetErrorString(e));
}

void gsk_router2(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t n, int64_t k, int64_t upw, int64_t evf, int64_t pdl) {
  GR2Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.out = out.data_ptr<float>();
  p.ldx = x.stride(0); p.ldo = out.stride(0);
  p.m = x.size(0);
  p.kutot = k / 64;
  const int kch = upw * 64;
  TORCH_CHECK(out.scalar_type() == torch::kFloat32 && k % kch == 0 && n % 64 == 0 && p.m > 8 && p.m <= 32 &&
              p.ldo % 4 == 0 && p.ldx % 8 == 0, "gsk_router2: shape");
  p.nkc = k / kch;
  p.xwait = (int)pdl;
  const int grid = (n / 64) * p.nkc;
  auto st = c10::cuda::getCurrentCUDAStream();
  const bool nt2 = p.m <= 16;
  #define GR2_L(U, E) { if (nt2) launch_gskr2<2, U, E>(p, grid, (int)pdl, st); else launch_gskr2<4, U, E>(p, grid, (int)pdl, st); }
  if (upw == 4) { if (evf) GR2_L(4, true) else GR2_L(4, false) }
  else if (upw == 8) { if (evf) GR2_L(8, true) else GR2_L(8, false) }
  else if (upw == 2) { if (evf) GR2_L(2, true) else GR2_L(2, false) }
  else TORCH_CHECK(false, "gsk_router2: upw");
  #undef GR2_L
}

int64_t t2_smem_bytes(int64_t m, int64_t RT, int64_t KU, int64_t CS, int64_t ns, int64_t ups, int64_t nc, int64_t fmt) {
  int nt = m <= 8 ? 1 : m <= 16 ? 2 : m <= 32 ? 4 : 8;
  T2Smem L;
  if (fmt == FMT_HILO) {
    if (nt == 1) L = t2_layout<1, 4096>(m, RT, KU, CS, ns, ups, nc);
    else if (nt == 2) L = t2_layout<2, 4096>(m, RT, KU, CS, ns, ups, nc);
    else if (nt == 4) L = t2_layout<4, 4096>(m, RT, KU, CS, ns, ups, nc);
    else L = t2_layout<8, 4096>(m, RT, KU, CS, ns, ups, nc);
  } else {
    if (nt == 1) L = t2_layout<1, 1536>(m, RT, KU, CS, ns, ups, nc);
    else if (nt == 2) L = t2_layout<2, 1536>(m, RT, KU, CS, ns, ups, nc);
    else if (nt == 4) L = t2_layout<4, 1536>(m, RT, KU, CS, ns, ups, nc);
    else L = t2_layout<8, 1536>(m, RT, KU, CS, ns, ups, nc);
  }
  return (int64_t)L.total + 64;
}

void skinny_t2(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,
               torch::Tensor ws, torch::Tensor cnt, int64_t n, int64_t k, int64_t RT, int64_t KU, int64_t CS, int64_t GS,
               int64_t fmt, double scale, int64_t ns, int64_t nc, int64_t ups, int64_t accum, int64_t pdl) {
  T2Params p;
  p.accum = accum; p.pdl = pdl;
  TORCH_CHECK(!accum || out.scalar_type() == torch::kFloat32, "accum needs fp32 out");
  p.w = (const uint8_t*)w.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.out = out.data_ptr();
  p.exc_ptr = exc_ptr.data_ptr<int>();
  p.exc = (const int4*)exc.data_ptr();
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.ldx = x.stride(0); p.ldo = out.stride(0);
  p.m = x.size(0); p.n = n; p.k = k;
  p.RT = RT; p.KU = KU; p.CS = CS; p.GS = GS;
  p.ns = ns; p.ups = ups; p.nc = nc;
  p.scale = (float)scale;
  TORCH_CHECK(nc <= 12 && (CS == 1 || GS == 1), "t2: bad cfg");
  TORCH_CHECK(accum == 1 && CS == 1, "t2: this build has accum 1, CS 1 only");
  TORCH_CHECK(RT <= nc ? (nc % RT == 0 || true) : (RT % nc == 0 && RT / nc <= 4), "t2: RT/NC");
  TORCH_CHECK(KU % ups == 0, "t2: KU % ups");
  TORCH_CHECK(p.ldo % 4 == 0 && p.n % 4 == 0, "t2: n/ldo % 4");
  auto st = c10::cuda::getCurrentCUDAStream();
  const int nt = p.m <= 8 ? 1 : p.m <= 16 ? 2 : p.m <= 32 ? 4 : 8;
  const bool f32 = out.scalar_type() == torch::kFloat32;
  const int rpw = RT <= nc ? 2 : RT / nc;
  const bool ma = RT <= nc;
  TORCH_CHECK(f32 && rpw <= 2 && nt <= 4, "t2: this build has fp32 out, rpw <= 2, m <= 32");
  #define T2_NT(FMTV, F32V) \
    if (nt == 1) { if (ma) launch_t2<1, FMTV, F32V, 2, 1>(p, st); else launch_t2<1, FMTV, F32V, 2, 0>(p, st); } \
    else if (nt == 2) { if (ma) launch_t2<2, FMTV, F32V, 2, 1>(p, st); else launch_t2<2, FMTV, F32V, 2, 0>(p, st); } \
    else { if (ma) launch_t2<4, FMTV, F32V, 2, 1>(p, st); else launch_t2<4, FMTV, F32V, 2, 0>(p, st); }
  if (fmt == FMT_C12) { T2_NT(FMT_C12, true) }
  else if (fmt == FMT_HILO) { T2_NT(FMT_HILO, true) }
  else TORCH_CHECK(false, "t2: unsupported fmt/out");
}
"""


PROJ_CPP = r"""
void skinny_t2(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,
               torch::Tensor ws, torch::Tensor cnt, int64_t n, int64_t k, int64_t RT, int64_t KU, int64_t CS, int64_t GS,
               int64_t fmt, double scale, int64_t ns, int64_t nc, int64_t ups, int64_t accum, int64_t pdl);
int64_t t2_smem_bytes(int64_t m, int64_t RT, int64_t KU, int64_t CS, int64_t ns, int64_t ups, int64_t nc, int64_t fmt);
void gsk_router2(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t n, int64_t k, int64_t upw, int64_t evf, int64_t pdl);
"""


FMT_RAW, FMT_C12, FMT_HILO = 0, 1, 2


WIN0 = 56


ACCUM_CFG = {
    ("qkv_gate", 16): dict(RT=18, KU=8, CS=1, GS=16, NC=9, UPS=1, NS=3),
    ("qkv_gate", 32): dict(RT=18, KU=8, CS=1, GS=16, NC=9, UPS=1, NS=3),
    ("pooler", 16): dict(RT=16, KU=16, CS=1, GS=8, NC=8, UPS=1, NS=3),
    ("pooler", 32): dict(RT=16, KU=16, CS=1, GS=8, NC=8, UPS=1, NS=3),
    ("unpooler", 16): dict(RT=16, KU=16, CS=1, GS=4, NC=8, UPS=1, NS=6),
    ("unpooler", 32): dict(RT=16, KU=16, CS=1, GS=4, NC=8, UPS=1, NS=3),
    ("qkv_gate", 8): dict(RT=9, KU=16, CS=1, GS=8, NC=9, UPS=2, NS=3),
    ("pooler", 8): dict(RT=8, KU=32, CS=1, GS=4, NC=8, UPS=2, NS=7),
    ("pooler", 1): dict(RT=2, KU=128, CS=1, GS=1, NC=8, UPS=16, NS=4),
    ("o", 16): dict(RT=4, KU=8, CS=1, GS=2, NC=4, UPS=2, NS=2),
}


def _bits_to_bf16(bits):
    b = bits & 0xFFFF
    b = (b ^ 0x8000) - 0x8000
    return b.to(torch.int16).view(torch.bfloat16)


def _frag_order(device):
    ks = torch.arange(4, device=device).view(4, 1, 1)
    lane = torch.arange(32, device=device).view(1, 32, 1)
    i = torch.arange(8, device=device).view(1, 1, 8)
    g, t4 = lane >> 2, lane & 3
    row = g + 8 * ((i >> 1) & 1)
    col = ks * 16 + 2 * t4 + (i & 1) + 8 * (i >> 2)
    return (row * 64 + col).reshape(-1)


def to_units(w):
    """[n, k] -> [n/16, k/64, 1024] in mma A-fragment order ([k-step][lane][elem]); pads with zeros."""
    n, k = w.shape
    n_rt, n_ku = (n + 15) // 16, (k + 63) // 64
    if n_rt * 16 != n or n_ku * 64 != k:
        wp = torch.zeros((n_rt * 16, n_ku * 64), dtype=w.dtype, device=w.device)
        wp[:n, :k] = w
        w = wp
    u = w.view(n_rt, 16, n_ku, 64).permute(0, 2, 1, 3).reshape(n_rt, n_ku, 1024)
    return u[:, :, _frag_order(w.device)].contiguous()


def pack_hilo(w32):
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)
    return torch.stack([to_units(hi), to_units(lo)], dim=2).view(torch.uint8)  # [n_rt, n_ku, 4096]


def pack_c12(w, max_exc_frac=0.01):
    """Lossless 12-bit code. Returns dict(units [n_rt, n_ku, 1536] uint8, exc [E,4] int32 (row, col, v1, v2)
    sorted by (row, col), exc_ptr [n_rt+1] CSR by 16-row tile, scale) or None if it doesn't compress."""
    n, k = w.shape
    dev = w.device
    wf = w.float()
    if not torch.isfinite(wf).all():
        return None
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    if bool((bits == 0x8000).any()):
        return None
    pair = (bits >> 8) & 0x7F
    hist = torch.bincount(pair.reshape(-1), minlength=128).double()
    win = torch.stack([hist[p:p + 8].sum() for p in range(121)])
    p0 = int(win.argmax())
    shift = 2 * (WIN0 - p0)
    if abs(shift) > 100:
        return None
    v = w.double() * (2.0 ** shift)
    if not torch.isfinite(v).all():
        return None
    vb = v.to(torch.bfloat16)
    exact = vb.double() == v
    vbits = vb.view(torch.int16).to(torch.int32) & 0xFFFF
    s = vbits >> 15
    vpair = (vbits >> 8) & 0x7F
    inwin = exact & (vpair >= WIN0) & (vpair < WIN0 + 8)
    n_exc = int((~inwin).sum())
    if n_exc > max_exc_frac * n * k:
        return None
    big = v.abs() >= 2.0
    idx = torch.where(inwin, vpair - WIN0, torch.where(big, 7, 0))
    low = torch.where(inwin, vbits & 0xFF, torch.where(big, 0xFF, 0x00))
    code = (s << 3) | idx
    er, ec = (~inwin).nonzero(as_tuple=True)
    dec = _bits_to_bf16((s[er, ec] << 15) | ((idx[er, ec] + WIN0) << 8) | low[er, ec]).double()
    vt = v[er, ec]
    d32 = (vt - dec).float().double()
    t_s = dec + d32
    t_b = t_s - dec
    t_e = (dec - (t_s - t_b)) + (d32 - t_b)
    single = (t_s == vt) & (t_e == 0)
    if not bool(single.all()):
        return None
    val1 = torch.where(single, d32, -dec).float()
    want2 = torch.where(single, torch.zeros_like(vt), vt)
    val2 = want2.float()
    if not bool((val2.double() == want2).all()):
        return None
    order = torch.argsort(er.long() * (k + 1) + ec.long())
    er, ec, val1, val2 = er[order], ec[order], val1[order], val2[order]
    n_rt = (n + 15) // 16
    counts = torch.bincount((er // 16).long(), minlength=n_rt)
    exc_ptr = torch.zeros(n_rt + 1, dtype=torch.int32, device=dev)
    exc_ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
    exc = torch.stack([er.to(torch.int32), ec.to(torch.int32), val1.view(torch.int32), val2.view(torch.int32)], dim=1).contiguous()
    codes = to_units(code.to(torch.int16)).view(-1, 4, 32, 8).to(torch.int32)
    lows = to_units(low.to(torch.int16)).view(-1, 4, 32, 8).to(torch.int32)
    nu = codes.shape[0]
    lo_parts = lows.view(nu, 2, 2, 32, 8).permute(0, 1, 3, 2, 4).reshape(nu, 1024).to(torch.uint8)
    sgn, ix = codes >> 3, codes & 7
    b = torch.arange(4, device=dev)
    byte = (sgn[..., b] << 7) | ix[..., b] | (sgn[..., 4 + b] << 3) | (ix[..., 4 + ((b + 1) % 4)] << 4)
    nib = byte.permute(0, 2, 1, 3).reshape(nu, 512).to(torch.uint8)
    units = torch.cat([lo_parts, nib], dim=1).view(n_rt, (k + 63) // 64, 1536).contiguous()
    return dict(units=units, exc=exc, exc_ptr=exc_ptr, scale=2.0 ** (-shift))


def region_pack(units, RT, KU, nsplit, nrt):
    """Natural units [n_rt, n_ku, UB] -> CTA-major regions: CTA (group g, split q) owns KU k-units x RT row
    tiles, ordered [ku][rt]; groups padded to a multiple of RT row tiles."""
    u = units[:nrt]
    n_ku, UB = u.shape[1], u.shape[2]
    assert n_ku == KU * nsplit
    ngrp = (nrt + RT - 1) // RT
    if ngrp * RT != nrt:
        u = torch.cat([u, torch.zeros((ngrp * RT - nrt, n_ku, UB), dtype=u.dtype, device=u.device)], 0)
    return u.reshape(ngrp, RT, nsplit, KU, UB).permute(0, 2, 3, 1, 4).contiguous().view(-1)


def region_exceptions(exc, exc_ptr, RT, KU, nsplit, nrt):
    """Regroup exception records per CTA (same order as region_pack): returns (ptr [nctas+1], recs)."""
    nexc = int(exc_ptr[nrt].item())
    e = exc[:nexc]
    nb = ((nrt + RT - 1) // RT) * nsplit
    dev = exc_ptr.device
    if nexc:
        b = (e[:, 0] // 16 // RT) * nsplit + (e[:, 1] // 64 // KU)
        order = torch.argsort(b, stable=True)
        e = e[order].contiguous()
        counts = torch.bincount(b[order].long(), minlength=nb)
    else:
        e = torch.zeros((1, 4), dtype=torch.int32, device=dev)
        counts = torch.zeros(nb, dtype=torch.long, device=dev)
    ptr = torch.zeros(nb + 1, dtype=torch.int32, device=dev)
    ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
    return ptr, e


PROJ_FAST_CUDA = '#include <torch/extension.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <c10/cuda/CUDAStream.h>\n#include <stdint.h>\n\n#define FMT_RAW 0\n#define FMT_C12 1\n#define FMT_HILO 2\ntemplate<int FMT> struct UnitInfo;\ntemplate<> struct UnitInfo<FMT_RAW>  { static constexpr int BYTES = 2048; };\ntemplate<> struct UnitInfo<FMT_C12>  { static constexpr int BYTES = 1536; };\ntemplate<> struct UnitInfo<FMT_HILO> { static constexpr int BYTES = 4096; };\n\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }\n__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory"); }\n__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }\n__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) {\n  asm volatile("{\\n .reg .pred p;\\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra W;\\n}" :: "r"(smem_u32(b)), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ void tma_load_evf(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"\n    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");\n}\n__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {\n  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;\n}\n__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));\n}\n__device__ __forceinline__ uint4 ldg_stream(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g) : "memory");\n}\n\n// Decode k-step ks (0..3) of one 16x64 unit into mma A fragments (4 x bf16x2).\n// FMT_C12 lane data: d[0] = low bytes of k-steps 0,1; d[1] = low bytes of k-steps 2,3; d[2] = nibble words.\ntemplate<int FMT>\n__device__ __forceinline__ void decode_ks(const uint4* d, int ks, uint32_t* A, uint32_t* Alo) {\n  if constexpr (FMT == FMT_RAW) {\n    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;\n  } else if constexpr (FMT == FMT_HILO) {\n    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;\n    Alo[0] = d[4 + ks].x; Alo[1] = d[4 + ks].y; Alo[2] = d[4 + ks].z; Alo[3] = d[4 + ks].w;\n  } else {\n    const uint4 lo = d[ks >> 1];\n    uint32_t w0 = (ks & 1) ? lo.z : lo.x;\n    uint32_t w1 = (ks & 1) ? lo.w : lo.y;\n    uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;\n    uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);\n    uint32_t R = __funnelshift_l(N, N, 4);\n    uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);\n    A[0] = __byte_perm(w0, H0, 0x5140);\n    A[1] = __byte_perm(w0, H0, 0x7362);\n    A[2] = __byte_perm(w1, H1, 0x5140);\n    A[3] = __byte_perm(w1, H1, 0x7362);\n  }\n}\n\n// MMA over one unit\'s 4 k-steps: A fragments decoded, B fragments from x in shared memory (ldmatrix).\ntemplate<int NT, int FMT>\n__device__ __forceinline__ void unit_mma(float (*acc)[4], const uint4* d, uint32_t xs_base, const uint32_t* loff, uint32_t kbyte) {\n  uint32_t A[4][4], Alo[4][4];\n#pragma unroll\n  for (int ks = 0; ks < 4; ks++) decode_ks<FMT>(d, ks, A[ks], Alo[ks]);\n  if constexpr (NT == 1) {\n#pragma unroll\n    for (int h = 0; h < 2; h++) {\n      uint32_t b0, b1, b2, b3;\n      ldsm4(xs_base + loff[0] + kbyte + h * 64, b0, b1, b2, b3);\n      mma16816(acc[0], A[2 * h], b0, b1);\n      mma16816(acc[0], A[2 * h + 1], b2, b3);\n      if constexpr (FMT == FMT_HILO) {\n        mma16816(acc[0], Alo[2 * h], b0, b1);\n        mma16816(acc[0], Alo[2 * h + 1], b2, b3);\n      }\n    }\n  } else {\n#pragma unroll\n    for (int ks = 0; ks < 4; ks++) {\n#pragma unroll\n      for (int pp = 0; pp < NT / 2; pp++) {\n        uint32_t b0, b1, b2, b3;\n        ldsm4(xs_base + loff[pp] + kbyte + ks * 32, b0, b1, b2, b3);\n        mma16816(acc[2 * pp], A[ks], b0, b1);\n        mma16816(acc[2 * pp + 1], A[ks], b2, b3);\n        if constexpr (FMT == FMT_HILO) {\n          mma16816(acc[2 * pp], Alo[ks], b0, b1);\n          mma16816(acc[2 * pp + 1], Alo[ks], b2, b3);\n        }\n      }\n    }\n  }\n}\n\n// Per-lane ldmatrix row offsets into x staged as [token][k] rows of XS bytes; tokens >= m alias row 0.\ntemplate<int NT>\n__device__ __forceinline__ void make_loff(uint32_t* loff, int lane, int m, int XS) {\n  const int mi = lane >> 3, r = lane & 7;\n  if constexpr (NT == 1) {\n    int row = (r < m) ? r : 0;\n    loff[0] = row * XS + mi * 16;\n  } else {\n#pragma unroll\n    for (int pp = 0; pp < NT / 2; pp++) {\n      int tok = (pp * 2 + (mi >> 1)) * 8 + r;\n      int row = (tok < m) ? tok : 0;\n      loff[pp] = row * XS + (mi & 1) * 16;\n    }\n  }\n}\n\n// ---------------------------------------------------------------------------------------------\n// tma2: region-packed streaming GEMV/skinny GEMM. Weights are packed per config so that CTA (group g,\n// split q) owns one contiguous region of KU k-units x RT row tiles, ordered [ku][rt]. Each pipeline stage is\n// UPS k-units x RT row tiles = one TMA bulk copy. Warp roles: [0, NC) consumers, NCM = producer,\n// NCM+1 = exceptions. RT <= NC: WPR = NC/RT warps per row tile split each stage\'s k-units;\n// RT > NC (RT % NC == 0): RPW = RT/NC row tiles per warp, accumulators for all of them.\n// Split reduction: CS > 1 -> cluster DSMEM push to owner rank; GS > 1 -> FP32 red.global into ws,\n// last-arriving CTA of the group writes out and re-zeroes ws/cnt.\n// ---------------------------------------------------------------------------------------------\nstruct T2Params {\n  const uint8_t* w;          // region-packed units\n  const __nv_bfloat16* x;\n  void* out;\n  const int* exc_ptr;   // per-CTA CSR (region order): records of CTA b in [exc_ptr[b], exc_ptr[b+1])\n  const int4* exc;      // (global row, global col, val1 bits, val2 bits)\n  float* ws;\n  int* cnt;\n  int ldx, ldo;\n  int m, n, k;\n  int RT, KU, CS, GS;\n  int ns, ups, nc;\n  float scale;\n  int accum;   // 1: out is FP32 and partials are red.add-ed into it (caller zeroes out beforehand); no counters\n  int pdl;     // 1: launched with programmatic stream serialization; x is read after griddepcontrol.wait\n};\n#define T2_EXC_SMEM 512\nstruct T2Smem {\n  int XS, S, R, KC, WPR, RPW;\n  size_t ring, xs, part, corr, wslot, recv, excs, bars, total;\n};\ntemplate<int NT, int UB>\n__host__ __device__ inline T2Smem t2_layout(int m, int RT, int KU, int CS, int NS, int UPS, int NC) {\n  T2Smem L;\n  L.R = RT * 16; L.KC = KU * 64; L.XS = L.KC * 2 + 16;\n  L.S = L.R + ((L.R % 32 == 0) ? 4 : 20);\n  L.WPR = RT <= NC ? NC / RT : 1; L.RPW = RT > NC ? RT / NC : 1;\n  size_t o = 0;\n  L.ring = o; o += (size_t)NS * UPS * RT * UB;\n  L.xs = o; o += ((size_t)m * L.XS + 127) & ~(size_t)127;\n  L.part = o; o += (size_t)NT * 8 * L.S * 4;\n  L.corr = o; o += ((size_t)m * L.R * 4 + 15) & ~(size_t)15;\n  L.wslot = o; o += (L.WPR > 1) ? (size_t)NC * NT * 8 * 16 * 4 : 0;\n  L.recv = o; o += (CS > 1) ? (size_t)CS * m * (L.R / CS) * 4 : 0;\n  L.excs = o; o += (size_t)T2_EXC_SMEM * 16;\n  L.bars = o; o += (size_t)(2 * NS + 3) * 8;\n  L.total = o;\n  return L;\n}\n\ntemplate<int NT, int FMT, bool OUTF32, int NCM, int MAXRPW, int MA, int FIXED>\n__global__ void __launch_bounds__((NCM + 2) * 32, 1) t2_kernel(const T2Params p) {\n  constexpr int UB = UnitInfo<FMT>::BYTES;\n  constexpr int NPART = UB / 512;\n  constexpr int NTH = (NCM + 2) * 32;\n  extern __shared__ __align__(128) uint8_t smem[];\n  __shared__ int is_last;\n  constexpr int NC = FIXED == 2 ? 9 : FIXED == 5 ? 4 : 8;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  constexpr int cs = 1;\n  constexpr int GS = FIXED == 1 ? 8 : FIXED == 2 ? 16 : FIXED == 5 ? 2 : 4;\n  const int nsplit = cs > 1 ? cs : GS;\n  int rank = 0;\n  if (cs > 1) { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); rank = r; }\n  else rank = blockIdx.x % GS;\n  const int grp = blockIdx.x / nsplit;\n  constexpr int RT = FIXED == 2 ? 18 : FIXED == 5 ? 4 : 16;\n  constexpr int KU = FIXED == 2 || FIXED == 5 ? 8 : 16;\n  constexpr int NS = FIXED == 3 ? 6 : FIXED == 5 ? 2 : 3;\n  constexpr int UPS = FIXED == 5 ? 2 : 1;\n  const int m = p.m;\n  const T2Smem L = t2_layout<NT, UB>(m, RT, KU, cs, NS, UPS, NC);\n  const int R = L.R, KC = L.KC, XS = L.XS, S = L.S, WPR = L.WPR, RPW = L.RPW;\n  const int rt0 = grp * RT;\n  const int kb = rank * KC;\n  const int nrt_total = (p.n + 15) / 16;\n  const int rt_valid = min(RT, nrt_total - rt0);\n  uint8_t* ring = smem + L.ring;\n  uint8_t* xs = smem + L.xs;\n  float* part = (float*)(smem + L.part);\n  float* corr = (float*)(smem + L.corr);\n  float* wslot = (float*)(smem + L.wslot);\n  float* recv = (float*)(smem + L.recv);\n  uint64_t* full = (uint64_t*)(smem + L.bars);\n  uint64_t* empty = full + NS;\n  uint64_t* xbar = full + 2 * NS;\n  uint64_t* ebar = xbar + 1;\n  int4* excs = (int4*)(smem + L.excs);\n  const uint32_t STAGE = (uint32_t)UPS * RT * UB;\n  constexpr bool modeA = MA == 1;\n  const int nactive = modeA ? RT * WPR : NC;\n  const int nstages = KU / UPS;\n  const uint8_t* region = p.w + (size_t)blockIdx.x * KU * RT * UB;\n\n  if (tid == 0) {\n    for (int s = 0; s < NS; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], nactive); }\n    mbar_init(xbar, 1);\n    mbar_init(ebar, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    if (((p.pdl >> 24) & 1) && (p.pdl & 15) == 3) {\n      const bool exq_ = (p.pdl >> 29) & 1;\n      int ee0_ = 0, ee1_ = 0;\n      if (exq_) { ee0_ = p.exc_ptr[blockIdx.x]; ee1_ = p.exc_ptr[blockIdx.x + 1]; }\n      asm volatile("griddepcontrol.wait;" ::: "memory");\n      const bool evf_ = (p.pdl >> 18) & 1;\n      uint64_t pol_ = 0;\n      if (evf_) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_));\n      const int pw_ = min((p.pdl >> 4) & 15, min(NS, nstages));\n      const int pe_ = min(NS, nstages);\n      for (int s = 0; s < pw_; s++) { mbar_expect(&full[s], STAGE); if (evf_) tma_load_evf(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s], pol_); else tma_load(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s]); }\n      const int kvalid_ = min(KC, p.k - kb);\n      mbar_expect(xbar, (uint32_t)(m * kvalid_ * 2));\n      for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid_ * 2, xbar);\n      if (exq_) {\n        const int ne_ = min(ee1_ - ee0_, T2_EXC_SMEM);\n        if (ne_ > 0) { mbar_expect(ebar, (uint32_t)ne_ * 16); tma_load(excs, p.exc + ee0_, (uint32_t)ne_ * 16, ebar); }\n        else mbar_arrive(ebar);\n      }\n      for (int s = pw_; s < pe_; s++) { mbar_expect(&full[s], STAGE); if (evf_) tma_load_evf(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s], pol_); else tma_load(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s]); }\n    }\n  }\n  for (int idx = tid; idx < m * R; idx += NTH) corr[idx] = 0.f;\n  {\n    const int kvalid = min(KC, p.k - kb);\n    if (kvalid < KC) {\n      const int tail = KC - kvalid;\n      for (int idx = tid; idx < m * tail; idx += NTH) {\n        int t = idx / tail, c = kvalid + idx % tail;\n        *(__nv_bfloat16*)(xs + t * XS + c * 2) = __float2bfloat16_rn(0.f);\n      }\n    }\n  }\n  __syncthreads();\n\n  if (warp == NCM) {\n    if (lane == 0) {\n      const int kvalid = min(KC, p.k - kb);\n      int s0 = 0;\n      const bool evf = (p.pdl >> 18) & 1;\n      uint64_t pol = 0;\n      if (evf) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n      if ((p.pdl & 15) == 1) {\n        const int pmax = (p.pdl >> 4) & 15;\n        const int npre = pmax ? min(pmax, min(NS, nstages)) : min(NS, nstages);\n        for (; s0 < npre; s0++) {\n          mbar_expect(&full[s0], STAGE);\n          if (evf) tma_load_evf(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0], pol);\n          else tma_load(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0]);\n        }\n        asm volatile("griddepcontrol.wait;" ::: "memory");\n      } else if ((p.pdl & 15) == 3) {\n        if ((p.pdl >> 24) & 1) {\n          s0 = min(NS, nstages);\n        } else {\n          asm volatile("griddepcontrol.wait;" ::: "memory");\n          const int pw = min((p.pdl >> 4) & 15, min(NS, nstages));\n          for (; s0 < pw; s0++) { mbar_expect(&full[s0], STAGE); if (evf) tma_load_evf(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0], pol); else tma_load(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0]); }\n        }\n      }\n      if (!(((p.pdl >> 24) & 1) && (p.pdl & 15) == 3)) {\n        mbar_expect(xbar, (uint32_t)(m * kvalid * 2));\n        for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid * 2, xbar);\n      }\n      for (int s = s0; s < nstages; s++) {\n        const int slot = s % NS;\n        if (s >= NS) mbar_wait(&empty[slot], ((s / NS) - 1) & 1);\n        mbar_expect(&full[slot], STAGE);\n        if (evf) tma_load_evf(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot], pol);\n        else tma_load(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot]);\n      }\n    }\n  } else if (warp == NCM + 1) {\n    const int e0 = p.exc_ptr[blockIdx.x], e1 = p.exc_ptr[blockIdx.x + 1];\n    if (lane == 0 && !(((p.pdl >> 29) & 1) && ((p.pdl >> 24) & 1) && (p.pdl & 15) == 3)) {\n      const int ne = min(e1 - e0, T2_EXC_SMEM);\n      if (ne > 0) { mbar_expect(ebar, (uint32_t)ne * 16); tma_load(excs, p.exc + e0, (uint32_t)ne * 16, ebar); }\n      else mbar_arrive(ebar);\n    }\n    mbar_wait(xbar, 0);\n    mbar_wait(ebar, 0);\n    for (int eb = e0; eb < e1; eb += 32) {\n      int4 rec = make_int4(0, 0, 0, 0);\n      if (eb + lane < e1) rec = (eb + lane - e0 < T2_EXC_SMEM) ? excs[eb + lane - e0] : p.exc[eb + lane];\n      const int cnt = min(32, e1 - eb);\n      for (int j = 0; j < cnt; j++) {\n        int rx = __shfl_sync(0xffffffffu, rec.x, j);\n        int ry = __shfl_sync(0xffffffffu, rec.y, j);\n        int rz = __shfl_sync(0xffffffffu, rec.z, j);\n        int rw = __shfl_sync(0xffffffffu, rec.w, j);\n        int col = ry - kb;\n        if (col >= 0 && col < KC) {\n          int row = rx - rt0 * 16;\n          const float v1 = __int_as_float(rz), v2 = __int_as_float(rw);\n          for (int t = lane; t < m; t += 32) {\n            float xv = __bfloat162float(*(const __nv_bfloat16*)(xs + t * XS + col * 2));\n            float cv = corr[t * R + row];\n            cv = fmaf(xv, v1, cv);\n            cv = fmaf(xv, v2, cv);\n            corr[t * R + row] = cv;\n          }\n        }\n      }\n    }\n  } else if (warp < nactive) {\n    const uint32_t xs_base = smem_u32(xs);\n    uint32_t loff[(NT + 1) / 2];\n    make_loff<NT>(loff, lane, m, XS);\n    float acc[MAXRPW][NT][4];\n#pragma unroll\n    for (int j = 0; j < MAXRPW; j++)\n#pragma unroll\n      for (int a = 0; a < NT; a++) { acc[j][a][0] = acc[j][a][1] = acc[j][a][2] = acc[j][a][3] = 0.f; }\n    const int g = lane >> 2, t4 = lane & 3;\n    const int my_rt = modeA ? warp / WPR : warp;\n    const int ph = modeA ? warp % WPR : 0;\n    mbar_wait(xbar, 0);\n    for (int s = 0; s < nstages; s++) {\n      const int slot = s % NS;\n      mbar_wait(&full[slot], (s / NS) & 1);\n      const uint8_t* sb = ring + (size_t)slot * STAGE;\n      if (modeA) {\n        int par = 0;\n        for (int ul = ph; ul < UPS; ul += WPR, par ^= 1) {\n          const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt) * UB) + lane;\n          uint4 d[NPART];\n#pragma unroll\n          for (int j = 0; j < NPART; j++) d[j] = src[j * 32];\n          if (MAXRPW >= 2 && par) unit_mma<NT, FMT>(acc[MAXRPW >= 2 ? 1 : 0], d, xs_base, loff, (s * UPS + ul) * 128);\n          else unit_mma<NT, FMT>(acc[0], d, xs_base, loff, (s * UPS + ul) * 128);\n        }\n      } else {\n        for (int ul = 0; ul < UPS; ul++) {\n#pragma unroll\n          for (int j = 0; j < MAXRPW; j++) {\n            if (j < RPW) {\n              const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt + j * NC) * UB) + lane;\n              uint4 d[NPART];\n#pragma unroll\n              for (int jj = 0; jj < NPART; jj++) d[jj] = src[jj * 32];\n              unit_mma<NT, FMT>(acc[j], d, xs_base, loff, (s * UPS + ul) * 128);\n            }\n          }\n        }\n      }\n      __syncwarp();\n      if (lane == 0) mbar_arrive(&empty[slot]);\n    }\n    if (modeA && MAXRPW >= 2) {\n#pragma unroll\n      for (int a = 0; a < NT; a++) {\n        acc[0][a][0] += acc[MAXRPW >= 2 ? 1 : 0][a][0]; acc[0][a][1] += acc[MAXRPW >= 2 ? 1 : 0][a][1];\n        acc[0][a][2] += acc[MAXRPW >= 2 ? 1 : 0][a][2]; acc[0][a][3] += acc[MAXRPW >= 2 ? 1 : 0][a][3];\n      }\n    }\n    if (modeA && WPR > 1) {\n      float* wsp = wslot + warp * (NT * 8 * 16);\n#pragma unroll\n      for (int a = 0; a < NT; a++) {\n        int tok = a * 8 + 2 * t4;\n        wsp[tok * 16 + g] = acc[0][a][0];\n        wsp[(tok + 1) * 16 + g] = acc[0][a][1];\n        wsp[tok * 16 + g + 8] = acc[0][a][2];\n        wsp[(tok + 1) * 16 + g + 8] = acc[0][a][3];\n      }\n    } else {\n#pragma unroll\n      for (int j = 0; j < MAXRPW; j++) {\n        if (j < RPW) {\n          const int rt = my_rt + j * NC;\n#pragma unroll\n          for (int a = 0; a < NT; a++) {\n            int tok = a * 8 + 2 * t4;\n            int row = rt * 16 + g;\n            part[tok * S + row] = acc[j][a][0];\n            part[(tok + 1) * S + row] = acc[j][a][1];\n            part[tok * S + row + 8] = acc[j][a][2];\n            part[(tok + 1) * S + row + 8] = acc[j][a][3];\n          }\n        }\n      }\n    }\n  }\n  __syncthreads();\n\n  const int nbase = rt0 * 16;\n  auto total_at = [&](int t, int r) -> float {\n    float v = corr[t * R + r];\n    if (modeA && WPR > 1) {\n      int rtl = r >> 4, rr = r & 15;\n      for (int q = 0; q < WPR; q++) v += wslot[(rtl * WPR + q) * (NT * 8 * 16) + t * 16 + rr];\n    } else {\n      v += part[t * S + r];\n    }\n    return v;\n  };\n  auto store4 = [&](int t, int r, float4 v) {\n    v.x *= p.scale; v.y *= p.scale; v.z *= p.scale; v.w *= p.scale;\n    if constexpr (OUTF32) {\n      *(float4*)((float*)p.out + (size_t)t * p.ldo + nbase + r) = v;\n    } else {\n      __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);\n      uint2 pk; pk.x = *(uint32_t*)&a; pk.y = *(uint32_t*)&b;\n      *(uint2*)((__nv_bfloat16*)p.out + (size_t)t * p.ldo + nbase + r) = pk;\n    }\n  };\n  const int nq = R / 4;\n  if ((p.pdl & 15) && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  {\n    for (int idx = tid; idx < m * nq; idx += NTH) {\n      int t = idx / nq, r = (idx - t * nq) * 4;\n      if (nbase + r < p.n) {\n        float* dst = (float*)p.out + (size_t)t * p.ldo + nbase + r;\n        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r) * p.scale), "f"(total_at(t, r + 1) * p.scale),\n                     "f"(total_at(t, r + 2) * p.scale), "f"(total_at(t, r + 3) * p.scale) : "memory");\n      }\n    }\n    return;\n  }\n  if (GS > 1) {\n    for (int idx = tid; idx < m * nq; idx += NTH) {\n      int t = idx / nq, r = (idx - t * nq) * 4;\n      if (nbase + r < p.n) {\n        float* dst = p.ws + (size_t)t * p.n + nbase + r;\n        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r)), "f"(total_at(t, r + 1)), "f"(total_at(t, r + 2)), "f"(total_at(t, r + 3)) : "memory");\n      }\n    }\n    __threadfence();\n    __syncthreads();\n    if (tid == 0) is_last = (atomicAdd(&p.cnt[grp], 1) == GS - 1);\n    __syncthreads();\n    if (!is_last) return;\n    __threadfence();\n    for (int idx = tid; idx < m * nq; idx += NTH) {\n      int t = idx / nq, r = (idx - t * nq) * 4;\n      if (nbase + r < p.n) {\n        float4* src = (float4*)(p.ws + (size_t)t * p.n + nbase + r);\n        float4 v = __ldcg(src);\n        __stcg(src, make_float4(0.f, 0.f, 0.f, 0.f));\n        store4(t, r, v);\n      }\n    }\n    if (tid == 0) p.cnt[grp] = 0;\n    return;\n  }\n  if (cs > 1) {\n    const int rows_per = R / cs;\n    const int nqo = rows_per / 4;\n    for (int idx = tid; idx < m * cs * nqo; idx += NTH) {\n      int t = idx / (cs * nqo), rem = idx - t * cs * nqo;\n      int owner = rem / nqo, j = (rem - owner * nqo) * 4;\n      int r = owner * rows_per + j;\n      float4 v = make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3));\n      uint32_t local = smem_u32(&recv[(rank * m + t) * rows_per + j]);\n      uint32_t remote;\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(owner));\n      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n    }\n    asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n    for (int idx = tid; idx < m * nqo; idx += NTH) {\n      int t = idx / nqo, j = (idx - t * nqo) * 4;\n      int r = rank * rows_per + j;\n      if (nbase + r < p.n) {\n        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n        for (int q = 0; q < cs; q++) {\n          const float* rp = &recv[(q * m + t) * rows_per + j];\n          v.x += rp[0]; v.y += rp[1]; v.z += rp[2]; v.w += rp[3];\n        }\n        store4(t, r, v);\n      }\n    }\n    return;\n  }\n  for (int idx = tid; idx < m * nq; idx += NTH) {\n    int t = idx / nq, r = (idx - t * nq) * 4;\n    if (nbase + r < p.n) store4(t, r, make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3)));\n  }\n}\n\ntemplate<int NT, int FMT, bool OUTF32, int MAXRPW, int MA, int FIXED>\nvoid launch_t2(const T2Params& p, cudaStream_t st) {\n  constexpr int NCM = 12;\n  constexpr int UB = UnitInfo<FMT>::BYTES;\n  T2Smem L = t2_layout<NT, UB>(p.m, p.RT, p.KU, p.CS, p.ns, p.ups, p.nc);\n  int rts = (p.n + 15) / 16;\n  int grid = ((rts + p.RT - 1) / p.RT) * (p.CS > 1 ? p.CS : p.GS);\n  auto kern = t2_kernel<NT, FMT, OUTF32, NCM, MAXRPW, MA, FIXED>;\n  cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total);\n  TORCH_CHECK(e0 == cudaSuccess, "t2 smem attr: ", cudaGetErrorString(e0), " smem=", L.total);\n  cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n  if (p.CS > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(grid);\n  cfg.blockDim = dim3((NCM + 2) * 32);\n  cfg.dynamicSmemBytes = L.total;\n  cfg.stream = st;\n  cudaLaunchAttribute attr[2];\n  attr[0].id = cudaLaunchAttributeClusterDimension;\n  attr[0].val.clusterDim.x = p.CS; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;\n  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[1].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr; cfg.numAttrs = (p.pdl & 15) ? 2 : 1;\n  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);\n  TORCH_CHECK(e == cudaSuccess, "t2 launch: ", cudaGetErrorString(e));\n}\n\n\nstruct GR2Params {\n  const uint8_t* w;\n  const __nv_bfloat16* x;\n  float* out;\n  int ldx, ldo;\n  int m, kutot, nkc;\n  int xwait;\n};\ntemplate<bool EVF>\n__device__ __forceinline__ uint4 gr2_ld(const void* p, uint64_t pol) {\n  uint4 v;\n  if constexpr (EVF)\n    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));\n  else\n    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\ntemplate<int NT, int UPW, bool EVF>\n__global__ void __launch_bounds__(128) gskr2_kernel(const GR2Params p) {\n  constexpr int UB = UnitInfo<FMT_HILO>::BYTES;\n  constexpr int NPART = UB / 512;\n  constexpr int KCH = UPW * 64;\n  constexpr int XS = KCH * 2 + 16;\n  constexpr int MT = NT * 8;\n  constexpr int XB0 = MT * XS, XB1 = 4 * MT * 16 * 4;\n  constexpr int XB = XB0 > XB1 ? XB0 : XB1;\n  __shared__ __align__(16) uint8_t xs[XB];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int rg = blockIdx.x / p.nkc, kc = blockIdx.x - rg * p.nkc;\n  const int rt = rg * 4 + warp;\n  const int m = p.m;\n  const int kbase = kc * KCH;\n  uint64_t pol = 0;\n  if constexpr (EVF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n  const uint8_t* q = p.w + ((size_t)rt * p.kutot + (size_t)kc * UPW) * UB + lane * 16;\n  uint4 b0[NPART], b1[NPART];\n  if (p.xwait == 2) {\n    asm volatile("griddepcontrol.wait;" ::: "memory");\n    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  }\n#pragma unroll\n  for (int j = 0; j < NPART; j++) b0[j] = gr2_ld<EVF>(q + j * 512, pol);\n#pragma unroll\n  for (int j = 0; j < NPART; j++) b1[j] = gr2_ld<EVF>(q + UB + j * 512, pol);\n  if (p.xwait == 1) {\n    asm volatile("griddepcontrol.wait;" ::: "memory");\n    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  }\n  {\n    const uint32_t xb = smem_u32(xs);\n    constexpr int CPR = KCH / 8;\n    for (int idx = tid; idx < m * CPR; idx += 128) {\n      int t = idx / CPR, c = idx - t * CPR;\n      cp_async16(xb + t * XS + c * 16, p.x + (size_t)t * p.ldx + kbase + c * 8);\n    }\n    asm volatile("cp.async.commit_group;\\ncp.async.wait_group 0;" ::: "memory");\n  }\n  __syncthreads();\n  float acc[NT][4];\n#pragma unroll\n  for (int a = 0; a < NT; a++) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; }\n  const uint32_t xs_base = smem_u32(xs);\n  uint32_t loff[(NT + 1) / 2];\n  make_loff<NT>(loff, lane, m, XS);\n#pragma unroll\n  for (int u = 0; u < UPW; u += 2) {\n    unit_mma<NT, FMT_HILO>(acc, b0, xs_base, loff, u * 128);\n    if (u + 2 < UPW) {\n#pragma unroll\n      for (int j = 0; j < NPART; j++) b0[j] = gr2_ld<EVF>(q + (u + 2) * UB + j * 512, pol);\n    }\n    unit_mma<NT, FMT_HILO>(acc, b1, xs_base, loff, (u + 1) * 128);\n    if (u + 3 < UPW) {\n#pragma unroll\n      for (int j = 0; j < NPART; j++) b1[j] = gr2_ld<EVF>(q + (u + 3) * UB + j * 512, pol);\n    }\n  }\n  __syncthreads();\n  float* slot = (float*)xs + warp * MT * 16;\n  {\n    const int g = lane >> 2, t4 = lane & 3;\n#pragma unroll\n    for (int a = 0; a < NT; a++) {\n      int tok = a * 8 + 2 * t4;\n      slot[tok * 16 + g] = acc[a][0];\n      slot[(tok + 1) * 16 + g] = acc[a][1];\n      slot[tok * 16 + g + 8] = acc[a][2];\n      slot[(tok + 1) * 16 + g + 8] = acc[a][3];\n    }\n  }\n  __syncwarp();\n  for (int idx = lane; idx < m * 4; idx += 32) {\n    int t = idx >> 2, r4 = (idx & 3) * 4;\n    const float4 v = *(const float4*)&slot[t * 16 + r4];\n    float* dst = p.out + (size_t)t * p.ldo + rt * 16 + r4;\n    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n  }\n}\n\ntemplate<int NT, int UPW, bool EVF>\nvoid launch_gskr2(const GR2Params& p, int grid, int pdl, cudaStream_t st) {\n  auto kern = gskr2_kernel<NT, UPW, EVF>;\n  static bool init = false;\n  if (!init) {\n    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess, "gskr2 carveout");\n    init = true;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(grid);\n  cfg.blockDim = dim3(128);\n  cfg.dynamicSmemBytes = 0;\n  cfg.stream = st;\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;\n  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);\n  TORCH_CHECK(e == cudaSuccess, "gskr2 launch: ", cudaGetErrorString(e));\n}\n\nvoid gsk_router2(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t n, int64_t k, int64_t upw, int64_t evf, int64_t pdl) {\n  GR2Params p;\n  p.w = (const uint8_t*)w.data_ptr();\n  p.x = (const __nv_bfloat16*)x.data_ptr();\n  p.out = out.data_ptr<float>();\n  p.ldx = x.stride(0); p.ldo = out.stride(0);\n  p.m = x.size(0);\n  p.kutot = k / 64;\n  const int kch = upw * 64;\n  TORCH_CHECK(out.scalar_type() == torch::kFloat32 && k % kch == 0 && n % 64 == 0 && p.m > 8 && p.m <= 32 &&\n              p.ldo % 4 == 0 && p.ldx % 8 == 0, "gsk_router2: shape");\n  p.nkc = k / kch;\n  p.xwait = (int)pdl;\n  const int grid = (n / 64) * p.nkc;\n  auto st = c10::cuda::getCurrentCUDAStream();\n  const bool nt2 = p.m <= 16;\n  #define GR2_L(U, E) { if (nt2) launch_gskr2<2, U, E>(p, grid, (int)pdl, st); else launch_gskr2<4, U, E>(p, grid, (int)pdl, st); }\n  if (upw == 4) { if (evf) GR2_L(4, true) else GR2_L(4, false) }\n  else if (upw == 8) { if (evf) GR2_L(8, true) else GR2_L(8, false) }\n  else TORCH_CHECK(false, "gsk_router2: upw");\n  #undef GR2_L\n}\n\nint64_t t2_smem_bytes(int64_t m, int64_t RT, int64_t KU, int64_t CS, int64_t ns, int64_t ups, int64_t nc, int64_t fmt) {\n  int nt = m <= 8 ? 1 : m <= 16 ? 2 : m <= 32 ? 4 : 8;\n  T2Smem L;\n  if (fmt == FMT_HILO) {\n    if (nt == 1) L = t2_layout<1, 4096>(m, RT, KU, CS, ns, ups, nc);\n    else if (nt == 2) L = t2_layout<2, 4096>(m, RT, KU, CS, ns, ups, nc);\n    else if (nt == 4) L = t2_layout<4, 4096>(m, RT, KU, CS, ns, ups, nc);\n    else L = t2_layout<8, 4096>(m, RT, KU, CS, ns, ups, nc);\n  } else {\n    if (nt == 1) L = t2_layout<1, 1536>(m, RT, KU, CS, ns, ups, nc);\n    else if (nt == 2) L = t2_layout<2, 1536>(m, RT, KU, CS, ns, ups, nc);\n    else if (nt == 4) L = t2_layout<4, 1536>(m, RT, KU, CS, ns, ups, nc);\n    else L = t2_layout<8, 1536>(m, RT, KU, CS, ns, ups, nc);\n  }\n  return (int64_t)L.total + 64;\n}\n\nvoid skinny_t2(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,\n               torch::Tensor ws, torch::Tensor cnt, int64_t n, int64_t k, int64_t RT, int64_t KU, int64_t CS, int64_t GS,\n               int64_t fmt, double scale, int64_t ns, int64_t nc, int64_t ups, int64_t accum, int64_t pdl) {\n  T2Params p;\n  p.accum = accum; p.pdl = pdl;\n  TORCH_CHECK(!accum || out.scalar_type() == torch::kFloat32, "accum needs fp32 out");\n  p.w = (const uint8_t*)w.data_ptr();\n  p.x = (const __nv_bfloat16*)x.data_ptr();\n  p.out = out.data_ptr();\n  p.exc_ptr = exc_ptr.data_ptr<int>();\n  p.exc = (const int4*)exc.data_ptr();\n  p.ws = ws.data_ptr<float>();\n  p.cnt = cnt.data_ptr<int>();\n  p.ldx = x.stride(0); p.ldo = out.stride(0);\n  p.m = x.size(0); p.n = n; p.k = k;\n  p.RT = RT; p.KU = KU; p.CS = CS; p.GS = GS;\n  p.ns = ns; p.ups = ups; p.nc = nc;\n  p.scale = (float)scale;\n  TORCH_CHECK(nc <= 12 && (CS == 1 || GS == 1), "t2: bad cfg");\n  TORCH_CHECK(accum == 1 && CS == 1, "t2: this build has accum 1, CS 1 only");\n  TORCH_CHECK(RT <= nc ? (nc % RT == 0 || true) : (RT % nc == 0 && RT / nc <= 4), "t2: RT/NC");\n  TORCH_CHECK(KU % ups == 0, "t2: KU % ups");\n  TORCH_CHECK(p.ldo % 4 == 0 && p.n % 4 == 0, "t2: n/ldo % 4");\n  auto st = c10::cuda::getCurrentCUDAStream();\n  const int nt = p.m <= 8 ? 1 : p.m <= 16 ? 2 : p.m <= 32 ? 4 : 8;\n  const bool f32 = out.scalar_type() == torch::kFloat32;\n  const int rpw = RT <= nc ? 2 : RT / nc;\n  const bool ma = RT <= nc;\n  TORCH_CHECK(f32 && rpw <= 2 && nt <= 4, "t2: this build has fp32 out, rpw <= 2, m <= 32");\n  TORCH_CHECK(fmt == FMT_C12 && CS == 1 && p.m > 8 && p.m <= 32,\n              "fixed projection: format/config mismatch");\n  if (n == 4096 && k == 8192 && RT == 16 && KU == 16 && GS == 8 && nc == 8 && ns == 3 && ups == 1) {\n    if (p.m <= 16) launch_t2<2, FMT_C12, true, 2, 0, 1>(p, st);\n    else launch_t2<4, FMT_C12, true, 2, 0, 1>(p, st);\n  } else if (n == 2304 && k == 8192 && RT == 18 && KU == 8 && GS == 16 && nc == 9 && ns == 3 && ups == 1) {\n    if (p.m <= 16) launch_t2<2, FMT_C12, true, 2, 0, 2>(p, st);\n    else launch_t2<4, FMT_C12, true, 2, 0, 2>(p, st);\n  } else if (n == 8192 && k == 4096 && RT == 16 && KU == 16 && GS == 4 && nc == 8 && ups == 1) {\n    if (p.m <= 16 && ns == 6) launch_t2<2, FMT_C12, true, 2, 0, 3>(p, st);\n    else if (p.m > 16 && ns == 3) launch_t2<4, FMT_C12, true, 2, 0, 4>(p, st);\n    else TORCH_CHECK(false, "fixed unpool: stage mismatch");\n  } else if (n == 8192 && k == 1024 && p.m <= 16 && RT == 4 && KU == 8 && GS == 2 && nc == 4 && ns == 2 && ups == 2) {\n    launch_t2<2, FMT_C12, true, 2, 1, 5>(p, st);\n  } else TORCH_CHECK(false, "fixed projection: unsupported geometry");\n}\n'


_PROJ_FAST = None


def _proj_fast_ext():
    global _PROJ_FAST
    if _PROJ_FAST is None:
        _PROJ_FAST = load_inline(name="layer_bf16proj_fixed_all_6e11542e_wse1f_ex",
            cpp_sources=PROJ_CPP, cuda_sources=PROJ_FAST_CUDA, functions=["skinny_t2"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
    return _PROJ_FAST


PROJ_Q8_CUDA = '#include <torch/extension.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <c10/cuda/CUDAStream.h>\n#include <stdint.h>\n\n#define FMT_RAW 0\n#define FMT_C12 1\n#define FMT_HILO 2\ntemplate<int FMT> struct UnitInfo;\ntemplate<> struct UnitInfo<FMT_RAW>  { static constexpr int BYTES = 2048; };\ntemplate<> struct UnitInfo<FMT_C12>  { static constexpr int BYTES = 1536; };\ntemplate<> struct UnitInfo<FMT_HILO> { static constexpr int BYTES = 4096; };\n\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }\n__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory"); }\n__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }\n__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) {\n  asm volatile("{\\n .reg .pred p;\\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra W;\\n}" :: "r"(smem_u32(b)), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ void tma_load_evf(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"\n    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");\n}\n__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {\n  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;\n}\n__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));\n}\n__device__ __forceinline__ uint4 ldg_stream(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g) : "memory");\n}\n\n// Decode k-step ks (0..3) of one 16x64 unit into mma A fragments (4 x bf16x2).\n// FMT_C12 lane data: d[0] = low bytes of k-steps 0,1; d[1] = low bytes of k-steps 2,3; d[2] = nibble words.\ntemplate<int FMT>\n__device__ __forceinline__ void decode_ks(const uint4* d, int ks, uint32_t* A, uint32_t* Alo) {\n  if constexpr (FMT == FMT_RAW) {\n    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;\n  } else if constexpr (FMT == FMT_HILO) {\n    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;\n    Alo[0] = d[4 + ks].x; Alo[1] = d[4 + ks].y; Alo[2] = d[4 + ks].z; Alo[3] = d[4 + ks].w;\n  } else {\n    const uint4 lo = d[ks >> 1];\n    uint32_t w0 = (ks & 1) ? lo.z : lo.x;\n    uint32_t w1 = (ks & 1) ? lo.w : lo.y;\n    uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;\n    uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);\n    uint32_t R = __funnelshift_l(N, N, 4);\n    uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);\n    A[0] = __byte_perm(w0, H0, 0x5140);\n    A[1] = __byte_perm(w0, H0, 0x7362);\n    A[2] = __byte_perm(w1, H1, 0x5140);\n    A[3] = __byte_perm(w1, H1, 0x7362);\n  }\n}\n\n// MMA over one unit\'s 4 k-steps: A fragments decoded, B fragments from x in shared memory (ldmatrix).\ntemplate<int NT, int FMT>\n__device__ __forceinline__ void unit_mma(float (*acc)[4], const uint4* d, uint32_t xs_base, const uint32_t* loff, uint32_t kbyte) {\n  uint32_t A[4][4], Alo[4][4];\n#pragma unroll\n  for (int ks = 0; ks < 4; ks++) decode_ks<FMT>(d, ks, A[ks], Alo[ks]);\n  if constexpr (NT == 1) {\n#pragma unroll\n    for (int h = 0; h < 2; h++) {\n      uint32_t b0, b1, b2, b3;\n      ldsm4(xs_base + loff[0] + kbyte + h * 64, b0, b1, b2, b3);\n      mma16816(acc[0], A[2 * h], b0, b1);\n      mma16816(acc[0], A[2 * h + 1], b2, b3);\n      if constexpr (FMT == FMT_HILO) {\n        mma16816(acc[0], Alo[2 * h], b0, b1);\n        mma16816(acc[0], Alo[2 * h + 1], b2, b3);\n      }\n    }\n  } else {\n#pragma unroll\n    for (int ks = 0; ks < 4; ks++) {\n#pragma unroll\n      for (int pp = 0; pp < NT / 2; pp++) {\n        uint32_t b0, b1, b2, b3;\n        ldsm4(xs_base + loff[pp] + kbyte + ks * 32, b0, b1, b2, b3);\n        mma16816(acc[2 * pp], A[ks], b0, b1);\n        mma16816(acc[2 * pp + 1], A[ks], b2, b3);\n        if constexpr (FMT == FMT_HILO) {\n          mma16816(acc[2 * pp], Alo[ks], b0, b1);\n          mma16816(acc[2 * pp + 1], Alo[ks], b2, b3);\n        }\n      }\n    }\n  }\n}\n\n// Per-lane ldmatrix row offsets into x staged as [token][k] rows of XS bytes; tokens >= m alias row 0.\ntemplate<int NT>\n__device__ __forceinline__ void make_loff(uint32_t* loff, int lane, int m, int XS) {\n  const int mi = lane >> 3, r = lane & 7;\n  if constexpr (NT == 1) {\n    int row = (r < m) ? r : 0;\n    loff[0] = row * XS + mi * 16;\n  } else {\n#pragma unroll\n    for (int pp = 0; pp < NT / 2; pp++) {\n      int tok = (pp * 2 + (mi >> 1)) * 8 + r;\n      int row = (tok < m) ? tok : 0;\n      loff[pp] = row * XS + (mi & 1) * 16;\n    }\n  }\n}\n\n// ---------------------------------------------------------------------------------------------\n// tma2: region-packed streaming GEMV/skinny GEMM. Weights are packed per config so that CTA (group g,\n// split q) owns one contiguous region of KU k-units x RT row tiles, ordered [ku][rt]. Each pipeline stage is\n// UPS k-units x RT row tiles = one TMA bulk copy. Warp roles: [0, NC) consumers, NCM = producer,\n// NCM+1 = exceptions. RT <= NC: WPR = NC/RT warps per row tile split each stage\'s k-units;\n// RT > NC (RT % NC == 0): RPW = RT/NC row tiles per warp, accumulators for all of them.\n// Split reduction: CS > 1 -> cluster DSMEM push to owner rank; GS > 1 -> FP32 red.global into ws,\n// last-arriving CTA of the group writes out and re-zeroes ws/cnt.\n// ---------------------------------------------------------------------------------------------\nstruct T2Params {\n  const uint8_t* w;          // region-packed units\n  const __nv_bfloat16* x;\n  void* out;\n  const int* exc_ptr;   // per-CTA CSR (region order): records of CTA b in [exc_ptr[b], exc_ptr[b+1])\n  const int4* exc;      // (global row, global col, val1 bits, val2 bits)\n  float* ws;\n  int* cnt;\n  int ldx, ldo;\n  int m, n, k;\n  int RT, KU, CS, GS;\n  int ns, ups, nc;\n  float scale;\n  int accum;   // 1: out is FP32 and partials are red.add-ed into it (caller zeroes out beforehand); no counters\n  int pdl;     // 1: launched with programmatic stream serialization; x is read after griddepcontrol.wait\n};\n#define T2_EXC_SMEM 512\nstruct T2Smem {\n  int XS, S, R, KC, WPR, RPW;\n  size_t ring, xs, part, corr, wslot, recv, excs, bars, total;\n};\ntemplate<int NT, int UB>\n__host__ __device__ inline T2Smem t2_layout(int m, int RT, int KU, int CS, int NS, int UPS, int NC) {\n  T2Smem L;\n  L.R = RT * 16; L.KC = KU * 64; L.XS = L.KC * 2 + 16;\n  L.S = L.R + ((L.R % 32 == 0) ? 4 : 20);\n  L.WPR = RT <= NC ? NC / RT : 1; L.RPW = RT > NC ? RT / NC : 1;\n  size_t o = 0;\n  L.ring = o; o += (size_t)NS * UPS * RT * UB;\n  L.xs = o; o += ((size_t)m * L.XS + 127) & ~(size_t)127;\n  L.part = o; o += (size_t)NT * 8 * L.S * 4;\n  L.corr = o; o += ((size_t)m * L.R * 4 + 15) & ~(size_t)15;\n  L.wslot = o; o += (L.WPR > 1) ? (size_t)NC * NT * 8 * 16 * 4 : 0;\n  L.recv = o; o += (CS > 1) ? (size_t)CS * m * (L.R / CS) * 4 : 0;\n  L.excs = o; o += (size_t)T2_EXC_SMEM * 16;\n  L.bars = o; o += (size_t)(2 * NS + 3) * 8;\n  L.total = o;\n  return L;\n}\n\ntemplate<int NT, int FMT, bool OUTF32, int NCM, int MAXRPW, int MA, int FIXED>\n__global__ void __launch_bounds__((NCM + 2) * 32, 1) t2_kernel(const T2Params p) {\n  constexpr int UB = UnitInfo<FMT>::BYTES;\n  constexpr int NPART = UB / 512;\n  constexpr int NTH = (NCM + 2) * 32;\n  extern __shared__ __align__(128) uint8_t smem[];\n  __shared__ int is_last;\n  constexpr int NC = FIXED == 1 ? 8 : 9;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  constexpr int cs = 1;\n  constexpr int GS = FIXED == 2 ? 16 : 8;\n  const int nsplit = cs > 1 ? cs : GS;\n  int rank = 0;\n  if (cs > 1) { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); rank = r; }\n  else rank = blockIdx.x % GS;\n  const int grp = blockIdx.x / nsplit;\n  constexpr int RT = FIXED == 1 ? 16 : FIXED == 2 ? 18 : 9;\n  constexpr int KU = FIXED == 2 ? 8 : 16;\n  constexpr int NS = FIXED == 3 ? 4 : 3, UPS = (FIXED == 3 || FIXED == 9) ? 2 : 1;\n  const int m = p.m;\n  const T2Smem L = t2_layout<NT, UB>(m, RT, KU, cs, NS, UPS, NC);\n  const int R = L.R, KC = L.KC, XS = L.XS, S = L.S, WPR = L.WPR, RPW = L.RPW;\n  const int rt0 = grp * RT;\n  const int kb = rank * KC;\n  const int nrt_total = (p.n + 15) / 16;\n  const int rt_valid = min(RT, nrt_total - rt0);\n  uint8_t* ring = smem + L.ring;\n  uint8_t* xs = smem + L.xs;\n  float* part = (float*)(smem + L.part);\n  float* corr = (float*)(smem + L.corr);\n  float* wslot = (float*)(smem + L.wslot);\n  float* recv = (float*)(smem + L.recv);\n  uint64_t* full = (uint64_t*)(smem + L.bars);\n  uint64_t* empty = full + NS;\n  uint64_t* xbar = full + 2 * NS;\n  uint64_t* ebar = xbar + 1;\n  int4* excs = (int4*)(smem + L.excs);\n  const uint32_t STAGE = (uint32_t)UPS * RT * UB;\n  constexpr bool modeA = MA == 1;\n  const int nactive = modeA ? RT * WPR : NC;\n  constexpr bool XQ8 = (FIXED == 9 || FIXED == 3) && NT == 1 && MA == 1;\n  constexpr bool XSW = XQ8 && false;\n  constexpr int XG = 8;\n  const int nstages = KU / UPS;\n  const uint8_t* region = p.w + (size_t)blockIdx.x * KU * RT * UB;\n\n  if (tid == 0) {\n    for (int s = 0; s < NS; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], nactive); }\n    mbar_init(xbar, 1);\n    mbar_init(ebar, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    if (((p.pdl >> 24) & 1) && (p.pdl & 15) == 3) {\n      const bool exq_ = (p.pdl >> 29) & 1;\n      int ee0_ = 0, ee1_ = 0;\n      if (exq_) { ee0_ = p.exc_ptr[blockIdx.x]; ee1_ = p.exc_ptr[blockIdx.x + 1]; }\n      asm volatile("griddepcontrol.wait;" ::: "memory");\n      const bool evf_ = (p.pdl >> 18) & 1;\n      uint64_t pol_ = 0;\n      if (evf_) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_));\n      const int pw_ = min((p.pdl >> 4) & 15, min(NS, nstages));\n      const int pe_ = min(NS, nstages);\n      for (int s = 0; s < pw_; s++) { mbar_expect(&full[s], STAGE); if (evf_) tma_load_evf(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s], pol_); else tma_load(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s]); }\n      const int kvalid_ = min(KC, p.k - kb);\n      mbar_expect(xbar, (uint32_t)(m * kvalid_ * 2));\n      for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid_ * 2, xbar);\n      if (exq_) {\n        const int ne_ = min(ee1_ - ee0_, T2_EXC_SMEM);\n        if (ne_ > 0) { mbar_expect(ebar, (uint32_t)ne_ * 16); tma_load(excs, p.exc + ee0_, (uint32_t)ne_ * 16, ebar); }\n        else mbar_arrive(ebar);\n      }\n      for (int s = pw_; s < pe_; s++) { mbar_expect(&full[s], STAGE); if (evf_) tma_load_evf(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s], pol_); else tma_load(ring + (size_t)s * STAGE, region + (size_t)s * STAGE, STAGE, &full[s]); }\n    }\n  }\n  for (int idx = tid; idx < m * R; idx += NTH) corr[idx] = 0.f;\n  {\n    const int kvalid = min(KC, p.k - kb);\n    if (kvalid < KC) {\n      const int tail = KC - kvalid;\n      for (int idx = tid; idx < m * tail; idx += NTH) {\n        int t = idx / tail, c = kvalid + idx % tail;\n        *(__nv_bfloat16*)(xs + t * XS + c * 2) = __float2bfloat16_rn(0.f);\n      }\n    }\n  }\n  __syncthreads();\n\n  if (warp == NCM) {\n    if (lane == 0) {\n      const int kvalid = min(KC, p.k - kb);\n      int s0 = 0;\n      const bool evf = (p.pdl >> 18) & 1;\n      uint64_t pol = 0;\n      if (evf) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n      if ((p.pdl & 15) == 1) {\n        const int pmax = (p.pdl >> 4) & 15;\n        const int npre = pmax ? min(pmax, min(NS, nstages)) : min(NS, nstages);\n        for (; s0 < npre; s0++) {\n          mbar_expect(&full[s0], STAGE);\n          if (evf) tma_load_evf(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0], pol);\n          else tma_load(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0]);\n        }\n        asm volatile("griddepcontrol.wait;" ::: "memory");\n      } else if ((p.pdl & 15) == 3) {\n        if ((p.pdl >> 24) & 1) {\n          s0 = min(NS, nstages);\n        } else {\n          asm volatile("griddepcontrol.wait;" ::: "memory");\n          const int pw = min((p.pdl >> 4) & 15, min(NS, nstages));\n          for (; s0 < pw; s0++) { mbar_expect(&full[s0], STAGE); if (evf) tma_load_evf(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0], pol); else tma_load(ring + (size_t)s0 * STAGE, region + (size_t)s0 * STAGE, STAGE, &full[s0]); }\n        }\n      }\n      if (!(((p.pdl >> 24) & 1) && (p.pdl & 15) == 3)) {\n        mbar_expect(xbar, (uint32_t)(m * kvalid * 2));\n        for (int t = 0; t < m; t++) tma_load(xs + t * XS, p.x + (size_t)t * p.ldx + kb, kvalid * 2, xbar);\n      }\n      for (int s = s0; s < nstages; s++) {\n        const int slot = s % NS;\n        if (s >= NS) mbar_wait(&empty[slot], ((s / NS) - 1) & 1);\n        mbar_expect(&full[slot], STAGE);\n        if (evf) tma_load_evf(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot], pol);\n        else tma_load(ring + (size_t)slot * STAGE, region + (size_t)s * STAGE, STAGE, &full[slot]);\n      }\n    }\n  } else if (warp == NCM + 1) {\n    const int e0 = p.exc_ptr[blockIdx.x], e1 = p.exc_ptr[blockIdx.x + 1];\n    if (lane == 0 && !(((p.pdl >> 29) & 1) && ((p.pdl >> 24) & 1) && (p.pdl & 15) == 3)) {\n      const int ne = min(e1 - e0, T2_EXC_SMEM);\n      if (ne > 0) { mbar_expect(ebar, (uint32_t)ne * 16); tma_load(excs, p.exc + e0, (uint32_t)ne * 16, ebar); }\n      else mbar_arrive(ebar);\n    }\n    mbar_wait(xbar, 0);\n    mbar_wait(ebar, 0);\n    bool xdone_ = false;\n    if constexpr (XQ8) {\n      if (e1 - e0 <= T2_EXC_SMEM) {\n        const int t = lane;\n        const bool tv = t < m;\n        const int tsw = XSW ? (t & 7) : 0;\n        float* crow = corr + (tv ? t : 0) * R;\n        const __nv_bfloat16* xrow = (const __nv_bfloat16*)(xs + (tv ? t : 0) * XS);\n        for (int i = e0; i < e1; i += XG) {\n          int rw[XG], ca[XG];\n          bool ok[XG];\n          float v1[XG], v2[XG], xv[XG], cv[XG], nv[XG];\n#pragma unroll\n          for (int q = 0; q < XG; q++) {\n            const int4 r = excs[min(i + q, e1 - 1) - e0];\n            const int col = r.y - kb;\n            const int row = r.x - rt0 * 16;\n            ok[q] = i + q < e1 && col >= 0 && col < KC;\n            rw[q] = row;\n            v1[q] = __int_as_float(r.z);\n            v2[q] = __int_as_float(r.w);\n            ca[q] = ok[q] ? (row ^ tsw) : 0;\n            xv[q] = __bfloat162float(xrow[ok[q] ? col : 0]);\n            cv[q] = crow[ca[q]];\n          }\n#pragma unroll\n          for (int q = 0; q < XG; q++) {\n            float b = cv[q];\n#pragma unroll\n            for (int k = 0; k < q; k++) b = (ok[k] && rw[k] == rw[q]) ? nv[k] : b;\n            b = fmaf(xv[q], v1[q], b);\n            nv[q] = fmaf(xv[q], v2[q], b);\n          }\n#pragma unroll\n          for (int q = 0; q < XG; q++)\n            if (ok[q] && tv) crow[ca[q]] = nv[q];\n        }\n        xdone_ = true;\n      }\n    }\n    if (!xdone_) {\n    for (int eb = e0; eb < e1; eb += 32) {\n      int4 rec = make_int4(0, 0, 0, 0);\n      if (eb + lane < e1) rec = (eb + lane - e0 < T2_EXC_SMEM) ? excs[eb + lane - e0] : p.exc[eb + lane];\n      const int cnt = min(32, e1 - eb);\n      for (int j = 0; j < cnt; j++) {\n        int rx = __shfl_sync(0xffffffffu, rec.x, j);\n        int ry = __shfl_sync(0xffffffffu, rec.y, j);\n        int rz = __shfl_sync(0xffffffffu, rec.z, j);\n        int rw = __shfl_sync(0xffffffffu, rec.w, j);\n        int col = ry - kb;\n        if (col >= 0 && col < KC) {\n          int row = rx - rt0 * 16;\n          const float v1 = __int_as_float(rz), v2 = __int_as_float(rw);\n          for (int t = lane; t < m; t += 32) {\n            float xv = __bfloat162float(*(const __nv_bfloat16*)(xs + t * XS + col * 2));\n            const int ci_ = t * R + (XSW ? (row ^ (t & 7)) : row);\n            float cv = corr[ci_];\n            cv = fmaf(xv, v1, cv);\n            cv = fmaf(xv, v2, cv);\n            corr[ci_] = cv;\n          }\n        }\n      }\n    }\n    }\n  } else if (warp < nactive) {\n    const uint32_t xs_base = smem_u32(xs);\n    uint32_t loff[(NT + 1) / 2];\n    make_loff<NT>(loff, lane, m, XS);\n    float acc[MAXRPW][NT][4];\n#pragma unroll\n    for (int j = 0; j < MAXRPW; j++)\n#pragma unroll\n      for (int a = 0; a < NT; a++) { acc[j][a][0] = acc[j][a][1] = acc[j][a][2] = acc[j][a][3] = 0.f; }\n    const int g = lane >> 2, t4 = lane & 3;\n    const int my_rt = modeA ? warp / WPR : warp;\n    const int ph = modeA ? warp % WPR : 0;\n    mbar_wait(xbar, 0);\n    for (int s = 0; s < nstages; s++) {\n      const int slot = s % NS;\n      mbar_wait(&full[slot], (s / NS) & 1);\n      const uint8_t* sb = ring + (size_t)slot * STAGE;\n      if (modeA) {\n        int par = 0;\n        for (int ul = ph; ul < UPS; ul += WPR, par ^= 1) {\n          const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt) * UB) + lane;\n          uint4 d[NPART];\n#pragma unroll\n          for (int j = 0; j < NPART; j++) d[j] = src[j * 32];\n          if (MAXRPW >= 2 && par) unit_mma<NT, FMT>(acc[MAXRPW >= 2 ? 1 : 0], d, xs_base, loff, (s * UPS + ul) * 128);\n          else unit_mma<NT, FMT>(acc[0], d, xs_base, loff, (s * UPS + ul) * 128);\n        }\n      } else {\n        for (int ul = 0; ul < UPS; ul++) {\n#pragma unroll\n          for (int j = 0; j < MAXRPW; j++) {\n            if (j < RPW) {\n              const uint4* src = (const uint4*)(sb + (size_t)(ul * RT + my_rt + j * NC) * UB) + lane;\n              uint4 d[NPART];\n#pragma unroll\n              for (int jj = 0; jj < NPART; jj++) d[jj] = src[jj * 32];\n              unit_mma<NT, FMT>(acc[j], d, xs_base, loff, (s * UPS + ul) * 128);\n            }\n          }\n        }\n      }\n      __syncwarp();\n      if (lane == 0) mbar_arrive(&empty[slot]);\n    }\n    if (modeA && MAXRPW >= 2) {\n#pragma unroll\n      for (int a = 0; a < NT; a++) {\n        acc[0][a][0] += acc[MAXRPW >= 2 ? 1 : 0][a][0]; acc[0][a][1] += acc[MAXRPW >= 2 ? 1 : 0][a][1];\n        acc[0][a][2] += acc[MAXRPW >= 2 ? 1 : 0][a][2]; acc[0][a][3] += acc[MAXRPW >= 2 ? 1 : 0][a][3];\n      }\n    }\n    if (modeA && WPR > 1) {\n      float* wsp = wslot + warp * (NT * 8 * 16);\n#pragma unroll\n      for (int a = 0; a < NT; a++) {\n        int tok = a * 8 + 2 * t4;\n        wsp[tok * 16 + g] = acc[0][a][0];\n        wsp[(tok + 1) * 16 + g] = acc[0][a][1];\n        wsp[tok * 16 + g + 8] = acc[0][a][2];\n        wsp[(tok + 1) * 16 + g + 8] = acc[0][a][3];\n      }\n    } else {\n#pragma unroll\n      for (int j = 0; j < MAXRPW; j++) {\n        if (j < RPW) {\n          const int rt = my_rt + j * NC;\n#pragma unroll\n          for (int a = 0; a < NT; a++) {\n            int tok = a * 8 + 2 * t4;\n            int row = rt * 16 + g;\n            part[tok * S + row] = acc[j][a][0];\n            part[(tok + 1) * S + row] = acc[j][a][1];\n            part[tok * S + row + 8] = acc[j][a][2];\n            part[(tok + 1) * S + row + 8] = acc[j][a][3];\n          }\n        }\n      }\n    }\n  }\n  __syncthreads();\n\n  const int nbase = rt0 * 16;\n  auto total_at = [&](int t, int r) -> float {\n    float v = corr[t * R + (XSW ? (r ^ (t & 7)) : r)];\n    if (modeA && WPR > 1) {\n      int rtl = r >> 4, rr = r & 15;\n      for (int q = 0; q < WPR; q++) v += wslot[(rtl * WPR + q) * (NT * 8 * 16) + t * 16 + rr];\n    } else {\n      v += part[t * S + r];\n    }\n    return v;\n  };\n  auto store4 = [&](int t, int r, float4 v) {\n    v.x *= p.scale; v.y *= p.scale; v.z *= p.scale; v.w *= p.scale;\n    if constexpr (OUTF32) {\n      *(float4*)((float*)p.out + (size_t)t * p.ldo + nbase + r) = v;\n    } else {\n      __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);\n      uint2 pk; pk.x = *(uint32_t*)&a; pk.y = *(uint32_t*)&b;\n      *(uint2*)((__nv_bfloat16*)p.out + (size_t)t * p.ldo + nbase + r) = pk;\n    }\n  };\n  const int nq = R / 4;\n  if ((p.pdl & 15) && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  {\n    for (int idx = tid; idx < m * nq; idx += NTH) {\n      int t = idx / nq, r = (idx - t * nq) * 4;\n      if (nbase + r < p.n) {\n        float* dst = (float*)p.out + (size_t)t * p.ldo + nbase + r;\n        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r) * p.scale), "f"(total_at(t, r + 1) * p.scale),\n                     "f"(total_at(t, r + 2) * p.scale), "f"(total_at(t, r + 3) * p.scale) : "memory");\n      }\n    }\n    return;\n  }\n  if (GS > 1) {\n    for (int idx = tid; idx < m * nq; idx += NTH) {\n      int t = idx / nq, r = (idx - t * nq) * 4;\n      if (nbase + r < p.n) {\n        float* dst = p.ws + (size_t)t * p.n + nbase + r;\n        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(total_at(t, r)), "f"(total_at(t, r + 1)), "f"(total_at(t, r + 2)), "f"(total_at(t, r + 3)) : "memory");\n      }\n    }\n    __threadfence();\n    __syncthreads();\n    if (tid == 0) is_last = (atomicAdd(&p.cnt[grp], 1) == GS - 1);\n    __syncthreads();\n    if (!is_last) return;\n    __threadfence();\n    for (int idx = tid; idx < m * nq; idx += NTH) {\n      int t = idx / nq, r = (idx - t * nq) * 4;\n      if (nbase + r < p.n) {\n        float4* src = (float4*)(p.ws + (size_t)t * p.n + nbase + r);\n        float4 v = __ldcg(src);\n        __stcg(src, make_float4(0.f, 0.f, 0.f, 0.f));\n        store4(t, r, v);\n      }\n    }\n    if (tid == 0) p.cnt[grp] = 0;\n    return;\n  }\n  if (cs > 1) {\n    const int rows_per = R / cs;\n    const int nqo = rows_per / 4;\n    for (int idx = tid; idx < m * cs * nqo; idx += NTH) {\n      int t = idx / (cs * nqo), rem = idx - t * cs * nqo;\n      int owner = rem / nqo, j = (rem - owner * nqo) * 4;\n      int r = owner * rows_per + j;\n      float4 v = make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3));\n      uint32_t local = smem_u32(&recv[(rank * m + t) * rows_per + j]);\n      uint32_t remote;\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(owner));\n      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n    }\n    asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n    for (int idx = tid; idx < m * nqo; idx += NTH) {\n      int t = idx / nqo, j = (idx - t * nqo) * 4;\n      int r = rank * rows_per + j;\n      if (nbase + r < p.n) {\n        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n        for (int q = 0; q < cs; q++) {\n          const float* rp = &recv[(q * m + t) * rows_per + j];\n          v.x += rp[0]; v.y += rp[1]; v.z += rp[2]; v.w += rp[3];\n        }\n        store4(t, r, v);\n      }\n    }\n    return;\n  }\n  for (int idx = tid; idx < m * nq; idx += NTH) {\n    int t = idx / nq, r = (idx - t * nq) * 4;\n    if (nbase + r < p.n) store4(t, r, make_float4(total_at(t, r), total_at(t, r + 1), total_at(t, r + 2), total_at(t, r + 3)));\n  }\n}\n\ntemplate<int NT, int FMT, bool OUTF32, int MAXRPW, int MA, int FIXED>\nvoid launch_t2(const T2Params& p, cudaStream_t st) {\n  constexpr int NCM = 12;\n  constexpr int UB = UnitInfo<FMT>::BYTES;\n  T2Smem L = t2_layout<NT, UB>(p.m, p.RT, p.KU, p.CS, p.ns, p.ups, p.nc);\n  int rts = (p.n + 15) / 16;\n  int grid = ((rts + p.RT - 1) / p.RT) * (p.CS > 1 ? p.CS : p.GS);\n  auto kern = t2_kernel<NT, FMT, OUTF32, NCM, MAXRPW, MA, FIXED>;\n  cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L.total);\n  TORCH_CHECK(e0 == cudaSuccess, "t2 smem attr: ", cudaGetErrorString(e0), " smem=", L.total);\n  cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n  if (p.CS > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(grid);\n  cfg.blockDim = dim3((NCM + 2) * 32);\n  cfg.dynamicSmemBytes = L.total;\n  cfg.stream = st;\n  cudaLaunchAttribute attr[2];\n  attr[0].id = cudaLaunchAttributeClusterDimension;\n  attr[0].val.clusterDim.x = p.CS; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;\n  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[1].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr; cfg.numAttrs = (p.pdl & 15) ? 2 : 1;\n  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);\n  TORCH_CHECK(e == cudaSuccess, "t2 launch: ", cudaGetErrorString(e));\n}\n\n\nstruct GR2Params {\n  const uint8_t* w;\n  const __nv_bfloat16* x;\n  float* out;\n  int ldx, ldo;\n  int m, kutot, nkc;\n  int xwait;\n};\ntemplate<bool EVF>\n__device__ __forceinline__ uint4 gr2_ld(const void* p, uint64_t pol) {\n  uint4 v;\n  if constexpr (EVF)\n    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));\n  else\n    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\ntemplate<int NT, int UPW, bool EVF>\n__global__ void __launch_bounds__(128) gskr2_kernel(const GR2Params p) {\n  constexpr int UB = UnitInfo<FMT_HILO>::BYTES;\n  constexpr int NPART = UB / 512;\n  constexpr int KCH = UPW * 64;\n  constexpr int XS = KCH * 2 + 16;\n  constexpr int MT = NT * 8;\n  constexpr int XB0 = MT * XS, XB1 = 4 * MT * 16 * 4;\n  constexpr int XB = XB0 > XB1 ? XB0 : XB1;\n  __shared__ __align__(16) uint8_t xs[XB];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int rg = blockIdx.x / p.nkc, kc = blockIdx.x - rg * p.nkc;\n  const int rt = rg * 4 + warp;\n  const int m = p.m;\n  const int kbase = kc * KCH;\n  uint64_t pol = 0;\n  if constexpr (EVF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n  const uint8_t* q = p.w + ((size_t)rt * p.kutot + (size_t)kc * UPW) * UB + lane * 16;\n  uint4 b0[NPART], b1[NPART];\n  if (p.xwait == 2) {\n    asm volatile("griddepcontrol.wait;" ::: "memory");\n    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  }\n#pragma unroll\n  for (int j = 0; j < NPART; j++) b0[j] = gr2_ld<EVF>(q + j * 512, pol);\n#pragma unroll\n  for (int j = 0; j < NPART; j++) b1[j] = gr2_ld<EVF>(q + UB + j * 512, pol);\n  if (p.xwait == 1) {\n    asm volatile("griddepcontrol.wait;" ::: "memory");\n    if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  }\n  {\n    const uint32_t xb = smem_u32(xs);\n    constexpr int CPR = KCH / 8;\n    for (int idx = tid; idx < m * CPR; idx += 128) {\n      int t = idx / CPR, c = idx - t * CPR;\n      cp_async16(xb + t * XS + c * 16, p.x + (size_t)t * p.ldx + kbase + c * 8);\n    }\n    asm volatile("cp.async.commit_group;\\ncp.async.wait_group 0;" ::: "memory");\n  }\n  __syncthreads();\n  float acc[NT][4];\n#pragma unroll\n  for (int a = 0; a < NT; a++) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; }\n  const uint32_t xs_base = smem_u32(xs);\n  uint32_t loff[(NT + 1) / 2];\n  make_loff<NT>(loff, lane, m, XS);\n#pragma unroll\n  for (int u = 0; u < UPW; u += 2) {\n    unit_mma<NT, FMT_HILO>(acc, b0, xs_base, loff, u * 128);\n    if (u + 2 < UPW) {\n#pragma unroll\n      for (int j = 0; j < NPART; j++) b0[j] = gr2_ld<EVF>(q + (u + 2) * UB + j * 512, pol);\n    }\n    unit_mma<NT, FMT_HILO>(acc, b1, xs_base, loff, (u + 1) * 128);\n    if (u + 3 < UPW) {\n#pragma unroll\n      for (int j = 0; j < NPART; j++) b1[j] = gr2_ld<EVF>(q + (u + 3) * UB + j * 512, pol);\n    }\n  }\n  __syncthreads();\n  float* slot = (float*)xs + warp * MT * 16;\n  {\n    const int g = lane >> 2, t4 = lane & 3;\n#pragma unroll\n    for (int a = 0; a < NT; a++) {\n      int tok = a * 8 + 2 * t4;\n      slot[tok * 16 + g] = acc[a][0];\n      slot[(tok + 1) * 16 + g] = acc[a][1];\n      slot[tok * 16 + g + 8] = acc[a][2];\n      slot[(tok + 1) * 16 + g + 8] = acc[a][3];\n    }\n  }\n  __syncwarp();\n  for (int idx = lane; idx < m * 4; idx += 32) {\n    int t = idx >> 2, r4 = (idx & 3) * 4;\n    const float4 v = *(const float4*)&slot[t * 16 + r4];\n    float* dst = p.out + (size_t)t * p.ldo + rt * 16 + r4;\n    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n  }\n}\n\ntemplate<int NT, int UPW, bool EVF>\nvoid launch_gskr2(const GR2Params& p, int grid, int pdl, cudaStream_t st) {\n  auto kern = gskr2_kernel<NT, UPW, EVF>;\n  static bool init = false;\n  if (!init) {\n    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess, "gskr2 carveout");\n    init = true;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(grid);\n  cfg.blockDim = dim3(128);\n  cfg.dynamicSmemBytes = 0;\n  cfg.stream = st;\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;\n  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);\n  TORCH_CHECK(e == cudaSuccess, "gskr2 launch: ", cudaGetErrorString(e));\n}\n\nvoid gsk_router2(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t n, int64_t k, int64_t upw, int64_t evf, int64_t pdl) {\n  GR2Params p;\n  p.w = (const uint8_t*)w.data_ptr();\n  p.x = (const __nv_bfloat16*)x.data_ptr();\n  p.out = out.data_ptr<float>();\n  p.ldx = x.stride(0); p.ldo = out.stride(0);\n  p.m = x.size(0);\n  p.kutot = k / 64;\n  const int kch = upw * 64;\n  TORCH_CHECK(out.scalar_type() == torch::kFloat32 && k % kch == 0 && n % 64 == 0 && p.m > 8 && p.m <= 32 &&\n              p.ldo % 4 == 0 && p.ldx % 8 == 0, "gsk_router2: shape");\n  p.nkc = k / kch;\n  p.xwait = (int)pdl;\n  const int grid = (n / 64) * p.nkc;\n  auto st = c10::cuda::getCurrentCUDAStream();\n  const bool nt2 = p.m <= 16;\n  #define GR2_L(U, E) { if (nt2) launch_gskr2<2, U, E>(p, grid, (int)pdl, st); else launch_gskr2<4, U, E>(p, grid, (int)pdl, st); }\n  if (upw == 4) { if (evf) GR2_L(4, true) else GR2_L(4, false) }\n  else if (upw == 8) { if (evf) GR2_L(8, true) else GR2_L(8, false) }\n  else TORCH_CHECK(false, "gsk_router2: upw");\n  #undef GR2_L\n}\n\nint64_t t2_smem_bytes(int64_t m, int64_t RT, int64_t KU, int64_t CS, int64_t ns, int64_t ups, int64_t nc, int64_t fmt) {\n  int nt = m <= 8 ? 1 : m <= 16 ? 2 : m <= 32 ? 4 : 8;\n  T2Smem L;\n  if (fmt == FMT_HILO) {\n    if (nt == 1) L = t2_layout<1, 4096>(m, RT, KU, CS, ns, ups, nc);\n    else if (nt == 2) L = t2_layout<2, 4096>(m, RT, KU, CS, ns, ups, nc);\n    else if (nt == 4) L = t2_layout<4, 4096>(m, RT, KU, CS, ns, ups, nc);\n    else L = t2_layout<8, 4096>(m, RT, KU, CS, ns, ups, nc);\n  } else {\n    if (nt == 1) L = t2_layout<1, 1536>(m, RT, KU, CS, ns, ups, nc);\n    else if (nt == 2) L = t2_layout<2, 1536>(m, RT, KU, CS, ns, ups, nc);\n    else if (nt == 4) L = t2_layout<4, 1536>(m, RT, KU, CS, ns, ups, nc);\n    else L = t2_layout<8, 1536>(m, RT, KU, CS, ns, ups, nc);\n  }\n  return (int64_t)L.total + 64;\n}\n\nvoid skinny_t2(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,\n               torch::Tensor ws, torch::Tensor cnt, int64_t n, int64_t k, int64_t RT, int64_t KU, int64_t CS, int64_t GS,\n               int64_t fmt, double scale, int64_t ns, int64_t nc, int64_t ups, int64_t accum, int64_t pdl) {\n  T2Params p;\n  p.accum = accum; p.pdl = pdl;\n  TORCH_CHECK(!accum || out.scalar_type() == torch::kFloat32, "accum needs fp32 out");\n  p.w = (const uint8_t*)w.data_ptr();\n  p.x = (const __nv_bfloat16*)x.data_ptr();\n  p.out = out.data_ptr();\n  p.exc_ptr = exc_ptr.data_ptr<int>();\n  p.exc = (const int4*)exc.data_ptr();\n  p.ws = ws.data_ptr<float>();\n  p.cnt = cnt.data_ptr<int>();\n  p.ldx = x.stride(0); p.ldo = out.stride(0);\n  p.m = x.size(0); p.n = n; p.k = k;\n  p.RT = RT; p.KU = KU; p.CS = CS; p.GS = GS;\n  p.ns = ns; p.ups = ups; p.nc = nc;\n  p.scale = (float)scale;\n  TORCH_CHECK(nc <= 12 && (CS == 1 || GS == 1), "t2: bad cfg");\n  TORCH_CHECK(accum == 1 && CS == 1, "t2: this build has accum 1, CS 1 only");\n  TORCH_CHECK(RT <= nc ? (nc % RT == 0 || true) : (RT % nc == 0 && RT / nc <= 4), "t2: RT/NC");\n  TORCH_CHECK(KU % ups == 0, "t2: KU % ups");\n  TORCH_CHECK(p.ldo % 4 == 0 && p.n % 4 == 0, "t2: n/ldo % 4");\n  auto st = c10::cuda::getCurrentCUDAStream();\n  const int nt = p.m <= 8 ? 1 : p.m <= 16 ? 2 : p.m <= 32 ? 4 : 8;\n  const bool f32 = out.scalar_type() == torch::kFloat32;\n  const int rpw = RT <= nc ? 2 : RT / nc;\n  const bool ma = RT <= nc;\n  TORCH_CHECK(f32 && rpw <= 2 && nt <= 4, "t2: this build has fp32 out, rpw <= 2, m <= 32");\n  TORCH_CHECK(fmt == FMT_C12 && k == 8192 && CS == 1,\n              "fixed projection: format/config mismatch");\n  if (n == 4096 && p.m > 8 && p.m <= 16 && RT == 16 && KU == 16 && GS == 8 && nc == 8 && ns == 3 && ups == 1) {\n    launch_t2<2, FMT_C12, true, 2, 0, 1>(p, st);\n  } else if (n == 2304 && p.m > 8 && p.m <= 32 && RT == 18 && KU == 8 && GS == 16 && nc == 9 && ns == 3 && ups == 1) {\n    if (p.m <= 16) launch_t2<2, FMT_C12, true, 2, 0, 2>(p, st);\n    else launch_t2<4, FMT_C12, true, 2, 0, 2>(p, st);\n  } else if (n == 2304 && p.m > 0 && p.m <= 8 && RT == 9 && KU == 16 && GS == 8 && nc == 9 && (ns == 3 || ns == 4) && ups == 2) {\n    if (ns == 3) launch_t2<1, FMT_C12, true, 2, 1, 9>(p, st);\n    else launch_t2<1, FMT_C12, true, 2, 1, 3>(p, st);\n  } else TORCH_CHECK(false, "fixed projection: unsupported geometry");\n}\n'


_PROJ_Q8 = None


def _proj_q8_ext():
    global _PROJ_Q8
    if _PROJ_Q8 is None:
        _PROJ_Q8 = load_inline(name="layer_bf16proj_fixed_pq8_76f1189b_q8e_h2tf_fx",
            cpp_sources=PROJ_CPP, cuda_sources=PROJ_Q8_CUDA, functions=["skinny_t2"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
    return _PROJ_Q8


_PROJ = None


def _proj_ext():
    global _PROJ
    if _PROJ is None:
        _PROJ = load_inline(name="layer_bf16proj_t2s1m_ev_pw_g4_u2", cpp_sources=PROJ_CPP, cuda_sources=PROJ_CUDA,
                            functions=["skinny_t2", "t2_smem_bytes", "gsk_router2"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
                            verbose=False)
    return _PROJ


def proj_prepare(w, cfg, c12=None):
    """bf16 [N, K] -> region-packed 12-bit weights + per-CTA exception lists for one config."""
    c12 = c12 or pack_c12(w)
    if c12 is None:
        return None
    n = w.shape[0]
    nrt = (n + 15) // 16
    nsplit = cfg["CS"] if cfg["CS"] > 1 else cfg["GS"]
    wr = region_pack(c12["units"], cfg["RT"], cfg["KU"], nsplit, nrt)
    eptr, eexc = region_exceptions(c12["exc"], c12["exc_ptr"], cfg["RT"], cfg["KU"], nsplit, nrt)
    dev = w.device
    return dict(w=wr, exc_ptr=eptr, exc=eexc, scale=c12["scale"], n=n, k=w.shape[1], cfg=dict(cfg),
                ws=torch.zeros(64 * n, dtype=torch.float32, device=dev),
                cnt=torch.zeros(nrt + 1, dtype=torch.int32, device=dev))


def proj_run(P, x, out, pdl=1):
    """out fp32 [m, n] += x [m, k] @ W^T (red.add; caller zeroes out), launched with PDL."""
    c = P["cfg"]
    m = x.shape[0]
    small_qkv = (P.get("fmt", FMT_C12) == FMT_C12 and 0 < m <= 8 and P["n"] == 2304 and P["k"] == 8192 and
                 c["CS"] == 1 and c["RT"] == 9 and c["KU"] == 16 and c["GS"] == 8 and c["NC"] == 9 and c["NS"] in (3, 4) and c["UPS"] == 2)
    fast = (P.get("fmt", FMT_C12) == FMT_C12 and 8 < m <= 32 and c["CS"] == 1 and
            ((P["n"] == 4096 and P["k"] == 8192 and c["RT"] == 16 and c["KU"] == 16 and c["GS"] == 8 and c["NC"] == 8 and c["NS"] == 3 and c["UPS"] == 1) or
             (P["n"] == 2304 and P["k"] == 8192 and c["RT"] == 18 and c["KU"] == 8 and c["GS"] == 16 and c["NC"] == 9 and c["NS"] == 3 and c["UPS"] == 1) or
             (P["n"] == 8192 and P["k"] == 4096 and c["RT"] == 16 and c["KU"] == 16 and c["GS"] == 4 and c["NC"] == 8 and c["NS"] == (6 if m <= 16 else 3) and c["UPS"] == 1)))
    implementation = _PROJ_Q8 if small_qkv else _PROJ_FAST if fast else _PROJ
    implementation.skinny_t2(P["w"], x, out, P["exc_ptr"], P["exc"], P["ws"], P["cnt"], P["n"], P["k"], c["RT"], c["KU"],
                    c["CS"], c["GS"], P.get("fmt", FMT_C12), P["scale"], c["NS"], c["NC"], c["UPS"], 1, pdl)


def _frag_layout(w, rg_rows, ks):
    """[N, K] bf16 -> mma.m16n8k16 A fragments ordered [row group][k split][row tile][k step][lane]."""
    n, k = w.shape
    rt, steps = rg_rows // 16, k // 16 // ks
    v = w.contiguous().view(n // rg_rows, rt, 2, 8, ks, steps, 2, 4, 2)
    return v.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).contiguous().view(-1)


ROWS_CUDA = r"""#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define FMT_RAW 0
#define FMT_C12 1
#define FMT_HILO 2
template<int FMT> struct UnitInfo;
template<> struct UnitInfo<FMT_RAW>  { static constexpr int BYTES = 2048; };
template<> struct UnitInfo<FMT_C12>  { static constexpr int BYTES = 1536; };
template<> struct UnitInfo<FMT_HILO> { static constexpr int BYTES = 4096; };

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g) : "memory");
}

// Decode k-step ks (0..3) of one 16x64 unit into mma A fragments (4 x bf16x2).
// FMT_C12 lane data: d[0] = low bytes of k-steps 0,1; d[1] = low bytes of k-steps 2,3; d[2] = nibble words.
template<int FMT>
__device__ __forceinline__ void decode_ks(const uint4* d, int ks, uint32_t* A, uint32_t* Alo) {
  if constexpr (FMT == FMT_RAW) {
    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
  } else if constexpr (FMT == FMT_HILO) {
    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
    Alo[0] = d[4 + ks].x; Alo[1] = d[4 + ks].y; Alo[2] = d[4 + ks].z; Alo[3] = d[4 + ks].w;
  } else {
    const uint4 lo = d[ks >> 1];
    uint32_t w0 = (ks & 1) ? lo.z : lo.x;
    uint32_t w1 = (ks & 1) ? lo.w : lo.y;
    uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;
    uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);
    uint32_t R = __funnelshift_l(N, N, 4);
    uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);
    A[0] = __byte_perm(w0, H0, 0x5140);
    A[1] = __byte_perm(w0, H0, 0x7362);
    A[2] = __byte_perm(w1, H1, 0x5140);
    A[3] = __byte_perm(w1, H1, 0x7362);
  }
}

// MMA over one unit's 4 k-steps: A fragments decoded, B fragments from x in shared memory (ldmatrix).
template<int NT, int FMT>
__device__ __forceinline__ void unit_mma(float (*acc)[4], const uint4* d, uint32_t xs_base, const uint32_t* loff, uint32_t kbyte) {
  uint32_t A[4][4], Alo[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ks++) decode_ks<FMT>(d, ks, A[ks], Alo[ks]);
  if constexpr (NT == 1) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint32_t b0, b1, b2, b3;
      ldsm4(xs_base + loff[0] + kbyte + h * 64, b0, b1, b2, b3);
      mma16816(acc[0], A[2 * h], b0, b1);
      mma16816(acc[0], A[2 * h + 1], b2, b3);
      if constexpr (FMT == FMT_HILO) {
        mma16816(acc[0], Alo[2 * h], b0, b1);
        mma16816(acc[0], Alo[2 * h + 1], b2, b3);
      }
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
#pragma unroll
      for (int pp = 0; pp < NT / 2; pp++) {
        uint32_t b0, b1, b2, b3;
        ldsm4(xs_base + loff[pp] + kbyte + ks * 32, b0, b1, b2, b3);
        mma16816(acc[2 * pp], A[ks], b0, b1);
        mma16816(acc[2 * pp + 1], A[ks], b2, b3);
        if constexpr (FMT == FMT_HILO) {
          mma16816(acc[2 * pp], Alo[ks], b0, b1);
          mma16816(acc[2 * pp + 1], Alo[ks], b2, b3);
        }
      }
    }
  }
}

// Per-lane ldmatrix row offsets into x staged as [token][k] rows of XS bytes; tokens >= m alias row 0.
template<int NT>
__device__ __forceinline__ void make_loff(uint32_t* loff, int lane, int m, int XS) {
  const int mi = lane >> 3, r = lane & 7;
  if constexpr (NT == 1) {
    int row = (r < m) ? r : 0;
    loff[0] = row * XS + mi * 16;
  } else {
#pragma unroll
    for (int pp = 0; pp < NT / 2; pp++) {
      int tok = (pp * 2 + (mi >> 1)) * 8 + r;
      int row = (tok < m) ? tok : 0;
      loff[pp] = row * XS + (mi & 1) * 16;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// "rows" kernel: no k-split. CTA b owns rows [b*RB, (b+1)*RB) over the full k range, as FT full 16-row tiles
// plus an optional partial tile of PR (< 16) rows. Weights are packed per CTA, contiguous, ordered
// [k-unit][tile]: full C12 unit 1536 B, partial C12 unit PR*96 B (lanes g < PR: per k-step a0,a1,a4,a5 of row g),
// partial HILO unit PR*256 B. A TMA producer streams stages of UPS k-units (one bulk copy each) through a ring;
// T = FT + (PR > 0) tiles, T | 8; consumer warp w -> tile w % T, k-share (w / T); an exception warp applies the
// sparse corrections from TMA-fetched records into corr; epilogue sums warp partials + corr and stores.
// ---------------------------------------------------------------------------------------------
#define RW_NC 8
#define RW_EXC_SMEM 256
struct RwParams {
  const uint8_t* w;
  const __nv_bfloat16* x;
  void* out;
  const int* exc_ptr;    // [grid + 1]
  const int4* exc;       // (global row, global col, v1, v2)
  int ldx, ldo;
  int m, n, k;
  int RB, FT, PR, UPS, NS;
  int kutot;
  float scale;
  int accum, pdl;
  int nstages, T, WPT, per;      // host-precomputed: kutot/UPS, tiles, warps per tile, units per warp per stage
  int stage_bytes, xchunks, kchunk;  // x is loaded in xchunks pieces of kchunk elements (barrier each)
  long long region_bytes;        // bytes per CTA region
  int smem_xs, smem_slot, smem_corr, smem_excs, smem_bars, XS;
};
#define RW_XCH_MAX 8
struct RwSmem { int XS; size_t ring, xs, slot, corr, excs, bars, total; };
template<int NT>
__host__ __device__ inline RwSmem rw_layout(int m, int k, int NS, size_t stage_bytes, int RB) {
  RwSmem L;
  L.XS = k * 2 + 16;
  size_t o = 0;
  L.ring = o; o += (size_t)NS * stage_bytes;
  L.ring = 0;
  o = ((o + 127) & ~(size_t)127);
  L.xs = o; o += ((size_t)m * L.XS + 127) & ~(size_t)127;
  L.slot = o; o += (size_t)RW_NC * NT * 8 * 16 * 4;
  L.corr = o; o += (((size_t)m * RB * 4) + 15) & ~(size_t)15;
  L.excs = o; o += (size_t)RW_EXC_SMEM * 16;
  L.bars = o; o += (size_t)(2 * NS + 2) * 8;
  L.total = o;
  return L;
}

// Partial C12 unit decode: lane holds 16 low bytes (uint4: ks0..3 x {a0,a1,a4,a5}) and 16 nibbles (uint2).
__device__ __forceinline__ void decode_partial_c12(const uint4& lo, const uint2& nb, int ks, uint32_t* A) {
  uint32_t N = (ks < 2) ? nb.x : nb.y;
  uint32_t H = (ks & 1) ? lop_and_or(__funnelshift_l(N, N, 4), 0x87878787u, 0x38383838u) : lop_and_or(N, 0x87878787u, 0x38383838u);
  uint32_t lw = (ks == 0) ? lo.x : (ks == 1) ? lo.y : (ks == 2) ? lo.z : lo.w;
  A[0] = __byte_perm(lw, H, 0x5140);
  A[1] = 0u;
  A[2] = __byte_perm(lw, H, 0x7362);
  A[3] = 0u;
}

// MMA for k-steps (ks, ks+1) of one unit given A fragments A0 (ks) and A1 (ks+1); x via ldmatrix.
template<int NT>
__device__ __forceinline__ void mma_2ks(float (*acc)[4], const uint32_t* A0, const uint32_t* A1, uint32_t xs_base,
                                        const uint32_t* loff, uint32_t kbyte) {
  if constexpr (NT == 1) {
    uint32_t b0, b1, b2, b3;
    ldsm4(xs_base + loff[0] + kbyte, b0, b1, b2, b3);
    mma16816(acc[0], A0, b0, b1);
    mma16816(acc[0], A1, b2, b3);
  } else {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t* A = h ? A1 : A0;
#pragma unroll
      for (int pp = 0; pp < NT / 2; pp++) {
        uint32_t b0, b1, b2, b3;
        ldsm4(xs_base + loff[pp] + kbyte + h * 32, b0, b1, b2, b3);
        mma16816(acc[2 * pp], A, b0, b1);
        mma16816(acc[2 * pp + 1], A, b2, b3);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// "lrows": LDG-streamed rows kernel. Same packing as kern_rows (CTA b owns RB rows = FT full 16-row tiles +
// a PR-row partial tile over the full k range, region order [k-unit][tile]). 16 warps; warp w streams a fixed
// (tile, k-unit range) assignment with a register prefetch pipeline of LP units (all issued at entry); x is
// staged once with cp.async (issued before the weight loads); warp 16 prefetches exception records and
// accumulates corrections; epilogue sums warp partials (plain smem stores, no atomics) and stores.
// ---------------------------------------------------------------------------------------------
#define LR_NW 16
#define LR_LP 4
#define LR_EXC 256
struct LrParams {
  const uint8_t* w;
  const __nv_bfloat16* x;
  void* out;
  const int* exc_ptr;
  const int4* exc;
  const int* wmap;          // [16][4]: tile, k-unit begin, k-unit end, slot (per warp)
  int ldx, ldo, m, n, k;
  int RB, FT, PR, kutot;
  long long region_bytes;
  int ku_bytes;
  float scale;
  int accum;
  int pdl;                  // 1: weights prefetched before griddepcontrol.wait, x staged after it (PDL dependent)
};

// FT full tiles + PT (0/1) partial tile per CTA; every warp takes an equal k-unit range and processes all tiles
// of each k-unit; LP k-units of prefetch in registers.
template<int NT, bool OUTF32, int FT, int PT, int LP, int MC = 0>
__global__ void __launch_bounds__((LR_NW + 1) * 32, 1) lrows_kernel(const LrParams p) {
  constexpr int T = FT + PT;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int m = p.m, RB = p.RB, PR = p.PR;
  const int XS = p.k * 2 + 16;
  uint8_t* xs = smem;
  float* slot = (float*)(smem + (((size_t)m * XS + 127) & ~(size_t)127));      // [LR_NW][T][NT*8][16]
  float* corr = slot + LR_NW * T * NT * 8 * 16;
  int4* excs = (int4*)(corr + ((m * RB + 3) & ~3));
  __shared__ __align__(8) uint64_t xall;
  __shared__ __align__(8) uint64_t xbar[MC ? LR_NW : 1];
  const int r0 = blockIdx.x * RB;
  const uint8_t* region = p.w + (size_t)blockIdx.x * (size_t)p.region_bytes;
  const size_t ku_bytes = (size_t)p.ku_bytes;
  if (tid == 0) {
    mbar_init(&xall, LR_NW);
    if constexpr (MC) {
      // MC: the CTA pair (2i, 2i+1) shares x: warp w's slice is loaded once, by rank (w & 1), multicast to both
      for (int w = 0; w < LR_NW; w++) {
        mbar_init(&xbar[w], 1);
        const int b0 = p.kutot * w / LR_NW, b1 = p.kutot * (w + 1) / LR_NW;
        mbar_expect(&xbar[w], (uint32_t)(m * (b1 - b0) * 128));
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  float e_scale; int e_ldo, e_n, e_accum; unsigned long long e_out;
  asm volatile("mov.b32 %0, %1;" : "=f"(e_scale) : "f"(p.scale));
  asm volatile("mov.b32 %0, %1;" : "=r"(e_ldo) : "r"(p.ldo));
  asm volatile("mov.b32 %0, %1;" : "=r"(e_n) : "r"(p.n));
  asm volatile("mov.b32 %0, %1;" : "=r"(e_accum) : "r"(p.accum));
  asm volatile("mov.b64 %0, %1;" : "=l"(e_out) : "l"((unsigned long long)p.out));
#ifndef LR_STAGGER
  const int wr = warp;
#else
  const int wr = (warp + blockIdx.x) % LR_NW;     // optional stagger (measured neutral)
#endif
  const int kb = p.kutot * wr / LR_NW, ke = p.kutot * (wr + 1) / LR_NW;
  auto stage_x = [&]() {
    // this warp's x slice: tokens [0, m) x k-units [kb, ke)
    const uint32_t xb = smem_u32(xs);
    const int cpr = (ke - kb) * 8;              // 16-byte chunks per token row
    for (int idx = lane; idx < m * cpr; idx += 32) {
      const int t = idx / cpr, c = idx - t * cpr;
      cp_async16(xb + t * XS + kb * 128 + c * 16, p.x + (size_t)t * p.ldx + kb * 64 + c * 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if (!MC && !p.pdl && warp < LR_NW) stage_x();
  const bool act = (lane >> 2) < PR;
  // prefetch buffers: per k-unit, FT full units (3 uint4) + partial (uint4 + uint2)
  uint4 fb[LP][FT > 0 ? FT : 1][3];
  uint4 pb[LP][2];
  auto load_ku = [&](int slot_i, int ku) {
    const uint8_t* base = region + (size_t)ku * ku_bytes;
#pragma unroll
    for (int t = 0; t < FT; t++) {
      const uint4* s = (const uint4*)(base + (size_t)t * 1536) + lane;
      fb[slot_i][t][0] = ldg_stream(s); fb[slot_i][t][1] = ldg_stream(s + 32); fb[slot_i][t][2] = ldg_stream(s + 64);
    }
    if constexpr (PT) {
      if (act) {
        const uint8_t* ub = base + (size_t)FT * 1536;
        pb[slot_i][0] = ldg_stream((const uint4*)ub + lane);
        const uint2 nb = *(const uint2*)(ub + PR * 64 + lane * 8);
        pb[slot_i][1] = make_uint4(nb.x, nb.y, 0u, 0u);
      } else {
        pb[slot_i][0] = make_uint4(0, 0, 0, 0); pb[slot_i][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  if (warp < LR_NW) {
#pragma unroll
    for (int j = 0; j < LP; j++) if (kb + j < ke) load_ku(j, kb + j);
  }
  if (p.pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!MC && warp < LR_NW) stage_x();
  }
  if constexpr (MC) {
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    // all threads of both CTAs: the partner's barriers are initialised before any multicast signals them
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp < LR_NW && (uint32_t)(warp & 1) == rank && lane == 0) {
      const uint32_t xb = smem_u32(xs), mb = smem_u32(&xbar[warp]);
      const uint16_t mask = 3;
      for (int t = 0; t < m; t++) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                     :: "r"(xb + t * XS + kb * 128), "l"(p.x + (size_t)t * p.ldx + kb * 64), "r"((ke - kb) * 128), "r"(mb), "h"(mask)
                     : "memory");
      }
    }
  }
  const int e0 = p.exc_ptr[blockIdx.x], e1 = p.exc_ptr[blockIdx.x + 1];
  if (warp == LR_NW) {
    for (int e = e0 + lane; e < min(e1, e0 + LR_EXC); e += 32) excs[e - e0] = p.exc[e];
    for (int idx = lane; idx < m * RB; idx += 32) corr[idx] = 0.f;
    __syncwarp();
    if constexpr (MC) { for (int w = 0; w < LR_NW; w++) mbar_wait(&xbar[w], 0); }
    else mbar_wait(&xall, 0);
    for (int eb = e0; eb < e1; eb += 32) {
      int4 rec = make_int4(0, 0, 0, 0);
      if (eb + lane < e1) rec = (eb + lane - e0 < LR_EXC) ? excs[eb + lane - e0] : p.exc[eb + lane];
      const int cnt = min(32, e1 - eb);
      for (int j = 0; j < cnt; j++) {
        const int rx = __shfl_sync(0xffffffffu, rec.x, j), ry = __shfl_sync(0xffffffffu, rec.y, j);
        const float v1 = __int_as_float(__shfl_sync(0xffffffffu, rec.z, j)), v2 = __int_as_float(__shfl_sync(0xffffffffu, rec.w, j));
        const int row = rx - r0;
        for (int t = lane; t < m; t += 32) {
          const float xv = __bfloat162float(*(const __nv_bfloat16*)(xs + t * XS + ry * 2));
          float c = corr[t * RB + row];
          c = fmaf(xv, v1, c);
          corr[t * RB + row] = fmaf(xv, v2, c);
        }
      }
    }
  } else {
    if constexpr (MC) {
      mbar_wait(&xbar[warp], 0);
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(&xall);
    }
    const uint32_t xs_base = smem_u32(xs);
    uint32_t loff[(NT + 1) / 2];
    make_loff<NT>(loff, lane, m, XS);
    float acc[T][NT][4];
#pragma unroll
    for (int t = 0; t < T; t++)
#pragma unroll
      for (int a = 0; a < NT; a++) { acc[t][a][0] = acc[t][a][1] = acc[t][a][2] = acc[t][a][3] = 0.f; }
    for (int ku = kb; ku < ke; ku += LP) {
#pragma unroll
      for (int j = 0; j < LP; j++) {
        const int u = ku + j;
        if (u < ke) {
          uint4 cf[FT > 0 ? FT : 1][3];
          uint4 cp0 = pb[j][0], cp1 = pb[j][1];
#pragma unroll
          for (int t = 0; t < FT; t++) { cf[t][0] = fb[j][t][0]; cf[t][1] = fb[j][t][1]; cf[t][2] = fb[j][t][2]; }
          if (u + LP < ke) load_ku(j, u + LP);
#pragma unroll
          for (int t = 0; t < FT; t++) unit_mma<NT, FMT_C12>(acc[t], cf[t], xs_base, loff, u * 128);
          if constexpr (PT) {
            const uint2 nb = make_uint2(cp1.x, cp1.y);
#pragma unroll
            for (int h = 0; h < 2; h++) {
              uint32_t A0[4], A1[4];
              decode_partial_c12(cp0, nb, 2 * h, A0);
              decode_partial_c12(cp0, nb, 2 * h + 1, A1);
              if (!act) { A0[0] = A0[2] = A1[0] = A1[2] = 0u; }
              mma_2ks<NT>(acc[FT], A0, A1, xs_base, loff, u * 128 + h * 64);
            }
          }
        }
      }
    }
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int t = 0; t < T; t++) {
      float* sp = slot + (warp * T + t) * (NT * 8 * 16);
#pragma unroll
      for (int a = 0; a < NT; a++) {
        const int tok = a * 8 + 2 * t4;
        sp[tok * 16 + g] = acc[t][a][0];
        sp[(tok + 1) * 16 + g] = acc[t][a][1];
        sp[tok * 16 + g + 8] = acc[t][a][2];
        sp[(tok + 1) * 16 + g + 8] = acc[t][a][3];
      }
    }
  }
  if (p.pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();
  const int nq = (RB + 3) >> 2;
  void* const outp = (void*)e_out;
  for (int idx = tid; idx < m * nq; idx += (LR_NW + 1) * 32) {
    const int t = idx / nq, r = (idx - t * nq) * 4;
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int rc = min(r + e, RB - 1);
      const int tl = rc >> 4, ri = rc & 15;
      const float* sp = slot + tl * (NT * 8 * 16) + t * 16 + ri;
      float s0 = corr[t * RB + rc], s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
      for (int w = 0; w < LR_NW; w += 4) {
        s0 += sp[(w + 0) * T * (NT * 8 * 16)];
        s1 += sp[(w + 1) * T * (NT * 8 * 16)];
        s2 += sp[(w + 2) * T * (NT * 8 * 16)];
        s3 += sp[(w + 3) * T * (NT * 8 * 16)];
      }
      v[e] = ((s0 + s1) + (s2 + s3)) * e_scale;
    }
    const int ncol = r0 + r;
    if (ncol + 3 < e_n && r + 3 < RB && (ncol & 3) == 0 && (e_ldo & 3) == 0) {
      if (e_accum) {
        float* dst = (float*)outp + (size_t)t * e_ldo + ncol;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
      } else if constexpr (OUTF32) {
        *(float4*)((float*)outp + (size_t)t * e_ldo + ncol) = make_float4(v[0], v[1], v[2], v[3]);
      } else {
        __nv_bfloat162 a2 = __floats2bfloat162_rn(v[0], v[1]), b2 = __floats2bfloat162_rn(v[2], v[3]);
        uint2 pk; pk.x = *(uint32_t*)&a2; pk.y = *(uint32_t*)&b2;
        *(uint2*)((__nv_bfloat16*)outp + (size_t)t * e_ldo + ncol) = pk;
      }
    } else {
#pragma unroll
      for (int e = 0; e < 4; e++) {
        if (r + e < RB && ncol + e < e_n) {
          if (e_accum) atomicAdd((float*)outp + (size_t)t * e_ldo + ncol + e, v[e]);
          else if constexpr (OUTF32) ((float*)outp)[(size_t)t * e_ldo + ncol + e] = v[e];
          else ((__nv_bfloat16*)outp)[(size_t)t * e_ldo + ncol + e] = __float2bfloat16_rn(v[e]);
        }
      }
    }
  }
}

template<int NT, bool OUTF32, int FT, int PT, int LP, int MC = 0>
void launch_lrows(const LrParams& p, int grid, size_t smem, cudaStream_t st) {
  auto kern = lrows_kernel<NT, OUTF32, FT, PT, LP, MC>;
  cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  TORCH_CHECK(e0 == cudaSuccess, "lrows smem attr: ", cudaGetErrorString(e0), " smem=", smem);
  if constexpr (MC) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3((LR_NW + 1) * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
    TORCH_CHECK(e == cudaSuccess, "lrows mc launch: ", cudaGetErrorString(e));
    return;
  }
  if (p.pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3((LR_NW + 1) * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
    TORCH_CHECK(e == cudaSuccess, "lrows pdl launch: ", cudaGetErrorString(e));
    return;
  }
  kern<<<grid, (LR_NW + 1) * 32, smem, st>>>(p);
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "lrows launch: ", cudaGetErrorString(e));
}

void skinny_lrows(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc, torch::Tensor wmap,
                  int64_t n, int64_t k, int64_t RB, int64_t FT, int64_t PR, double scale, int64_t accum, int64_t lp, int64_t pdl) {
  LrParams p;
  p.w = (const uint8_t*)w.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.out = out.data_ptr();
  p.exc_ptr = exc_ptr.data_ptr<int>();
  p.exc = (const int4*)exc.data_ptr();
  p.wmap = wmap.data_ptr<int>();
  p.ldx = x.stride(0); p.ldo = out.stride(0); p.m = x.size(0); p.n = n; p.k = k;
  p.RB = RB; p.FT = FT; p.PR = PR; p.kutot = k / 64;
  p.ku_bytes = (int)(FT * 1536 + PR * 96);
  p.region_bytes = (long long)p.kutot * p.ku_bytes;
  p.scale = (float)scale; p.accum = accum; p.pdl = (int)pdl;
  TORCH_CHECK(p.m <= 32, "lrows: m <= 32");
  TORCH_CHECK(!(pdl && lp == 100), "lrows: pdl with the multicast pair is not supported");
  TORCH_CHECK(lp != 100 || ((((uintptr_t)x.data_ptr()) & 15) == 0 && (p.ldx % 8) == 0), "lrows mc: x must be 16-byte aligned");
  const int nt = p.m <= 8 ? 1 : p.m <= 16 ? 2 : 4;
  const int T = (int)FT + (PR > 0);
  const size_t smem = (((size_t)p.m * (k * 2 + 16) + 127) & ~(size_t)127) + (size_t)LR_NW * T * nt * 8 * 16 * 4 +
                      (((size_t)p.m * RB + 3) & ~(size_t)3) * 4 + LR_EXC * 16;
  const int grid = (n + RB - 1) / RB;
  auto st = c10::cuda::getCurrentCUDAStream();
  const bool f32 = out.scalar_type() == torch::kFloat32;
  TORCH_CHECK(nt == 1 && f32 && (lp == 1 || lp == 2), "lrows: this build has m <= 8, fp32 out, lp 1 / 2");
  if (FT == 1 && PR > 0 && lp == 1) launch_lrows<1, true, 1, 1, 1>(p, grid, smem, st);
  else if (FT == 1 && PR > 0) launch_lrows<1, true, 1, 1, 2>(p, grid, smem, st);
  else if (FT == 2 && PR == 0) launch_lrows<1, true, 2, 0, 2>(p, grid, smem, st);
  else TORCH_CHECK(false, "lrows: unsupported tile layout");
}

"""


ROWS_CPP = r"""void skinny_lrows(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc, torch::Tensor wmap,
                  int64_t n, int64_t k, int64_t RB, int64_t FT, int64_t PR, double scale, int64_t accum, int64_t lp, int64_t pdl);
"""


def c12_codes(w, max_exc_frac=0.01):
    """Per-weight 12-bit code of a BF16 matrix: code [n, k] int32 (sign<<3 | window index), low [n, k] int32
    (exponent bit 0 + mantissa), exc [E, 4] int32 (row, col, v1, v2) sorted by (row, col), scale = 2^-shift.
    Returns None when the matrix has non-finite values or more than max_exc_frac exceptions."""
    n, k = w.shape
    dev = w.device
    wf = w.float()
    if not torch.isfinite(wf).all():
        return None
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    if bool((bits == 0x8000).any()):
        return None
    pair = (bits >> 8) & 0x7F
    hist = torch.bincount(pair.reshape(-1), minlength=128).double()
    win = torch.stack([hist[p:p + 8].sum() for p in range(121)])
    p0 = int(win.argmax())
    shift = 2 * (WIN0 - p0)
    if abs(shift) > 100:
        return None
    v = w.double() * (2.0 ** shift)
    if not torch.isfinite(v).all():
        return None
    vb = v.to(torch.bfloat16)
    exact = vb.double() == v
    vbits = vb.view(torch.int16).to(torch.int32) & 0xFFFF
    s = vbits >> 15
    vpair = (vbits >> 8) & 0x7F
    inwin = exact & (vpair >= WIN0) & (vpair < WIN0 + 8)
    n_exc = int((~inwin).sum())
    if n_exc > max_exc_frac * n * k:
        return None
    big = v.abs() >= 2.0
    idx = torch.where(inwin, vpair - WIN0, torch.where(big, 7, 0))
    low = torch.where(inwin, vbits & 0xFF, torch.where(big, 0xFF, 0x00))
    code = (s << 3) | idx
    er, ec = (~inwin).nonzero(as_tuple=True)
    dec = _bits_to_bf16((s[er, ec] << 15) | ((idx[er, ec] + WIN0) << 8) | low[er, ec]).double()
    vt = v[er, ec]
    d32 = (vt - dec).float().double()
    t_s = dec + d32
    t_b = t_s - dec
    t_e = (dec - (t_s - t_b)) + (d32 - t_b)
    single = (t_s == vt) & (t_e == 0)
    if not bool(single.all()):
        return None
    val1 = torch.where(single, d32, -dec).float()
    want2 = torch.where(single, torch.zeros_like(vt), vt)
    val2 = want2.float()
    if not bool((val2.double() == want2).all()):
        return None
    order = torch.argsort(er.long() * (k + 1) + ec.long())
    er, ec, val1, val2 = er[order], ec[order], val1[order], val2[order]
    exc = torch.stack([er.to(torch.int32), ec.to(torch.int32), val1.view(torch.int32), val2.view(torch.int32)], dim=1).contiguous()
    return dict(code=code, low=low, exc=exc, scale=2.0 ** (-shift), shift=shift)


def _nibble_bytes(c):
    """c [..., 8] codes -> [..., 4] bytes: byte b = s(c_b)<<7 | i(c_b) | s(c_{4+b})<<3 | i(c_{4+((b+1)%4)})<<4."""
    sgn, ix = c >> 3, c & 7
    b = torch.arange(4, device=c.device)
    return (sgn[..., b] << 7) | ix[..., b] | (sgn[..., 4 + b] << 3) | (ix[..., 4 + ((b + 1) % 4)] << 4)


def units_full_c12(code, low):
    """code/low [16T, k] -> [T, k/64, 1536] uint8 full C12 units."""
    codes = to_units(code.to(torch.int16)).to(torch.int32)
    lows = to_units(low.to(torch.int16)).to(torch.int32)
    T, nku = codes.shape[0], codes.shape[1]
    codes = codes.view(-1, 4, 32, 8)
    lows = lows.view(-1, 4, 32, 8)
    nu = codes.shape[0]
    lo_parts = lows.view(nu, 2, 2, 32, 8).permute(0, 1, 3, 2, 4).reshape(nu, 1024).to(torch.uint8)
    nib = _nibble_bytes(codes).permute(0, 2, 1, 3).reshape(nu, 512).to(torch.uint8)
    return torch.cat([lo_parts, nib], dim=1).view(T, nku, 1536).contiguous()


def _partial_elems(a, PR):
    """a [PR, k] -> [k/64, 4PR lanes, 4 ks, 4] elements (a0, a1, a4, a5) per lane per k-step (lane = 4g + t4)."""
    PRr, k = a.shape
    nku = k // 64
    g = torch.arange(PR, device=a.device).view(PR, 1, 1, 1)
    t4 = torch.arange(4, device=a.device).view(1, 4, 1, 1)
    ks = torch.arange(4, device=a.device).view(1, 1, 4, 1)
    e = torch.tensor([0, 1, 8, 9], device=a.device).view(1, 1, 1, 4)
    col = ks * 16 + 2 * t4 + e                     # [1, 4, 4, 4] within a k-unit
    u = torch.arange(nku, device=a.device).view(nku, 1, 1, 1, 1)
    cols = u * 64 + col.unsqueeze(0)               # [nku, 1, 4, 4, 4]
    rows = g.unsqueeze(0).expand(nku, PR, 4, 4, 4)
    vals = a[rows, cols.expand(nku, PR, 4, 4, 4)]  # [nku, PR, 4(t4), 4(ks), 4]
    return vals.reshape(nku, PR * 4, 4, 4)


def units_partial_c12(code, low):
    """code/low [PR, k] -> [k/64, PR*96] uint8: lo part (4PR lanes x 16 B: ks0..3 x a0,a1,a4,a5), then nibble
    part (4PR lanes x 8 B: two words, word j covers k-steps 2j (bits 7,2..0) and 2j+1 (rotated))."""
    PR = code.shape[0]
    c = _partial_elems(code, PR)           # [nku, L, 4ks, 4]
    l = _partial_elems(low, PR)
    nku, L = c.shape[0], c.shape[1]
    lo = l.reshape(nku, L, 16).to(torch.uint8).reshape(nku, L * 16)
    c8 = c.reshape(nku, L, 2, 8)           # word j: ks 2j (4) + ks 2j+1 (4)
    nb = _nibble_bytes(c8).reshape(nku, L, 8).to(torch.uint8).reshape(nku, L * 8)
    return torch.cat([lo, nb], dim=1).contiguous()


def units_partial_hilo(w32):
    """w32 [PR, k] FP32 -> [k/64, PR*256] uint8: 4 parts (hi ks0-1, hi ks2-3, lo ks0-1, lo ks2-3) x 4PR lanes x 16 B;
    each 16 B = {a0a1, a4a5} of ks, {a0a1, a4a5} of ks+1 as bf16x2."""
    PR = w32.shape[0]
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)
    out = []
    for t in (hi, lo):
        e = _partial_elems(t.view(torch.int16).to(torch.int32) & 0xFFFF, PR)  # [nku, L, 4ks, 4] 16-bit
        nku, L = e.shape[0], e.shape[1]
        words = e[..., 0::2] | (e[..., 1::2] << 16)                            # [nku, L, 4ks, 2]
        words = words.reshape(nku, L, 2, 4)                                   # part h: ks 2h, 2h+1
        for h in range(2):
            out.append(words[:, :, h, :])                                     # [nku, L, 4]
    parts = torch.stack(out, dim=1)                                           # [nku, 4, L, 4] int32
    return parts.contiguous().view(torch.uint8).reshape(parts.shape[0], -1)


def rows_pack(n, k, RB, FT, PR, codes=None, w32=None):
    """Pack weights for the rows kernel: CTA b owns rows [b*RB, b*RB+RB) = FT full tiles + PR-row partial tile,
    region order [k-unit][tile]. codes: c12_codes(...) result (C12) or w32 (FP32 router, HILO partial only).
    Returns dict(w, exc_ptr [G+1], exc, scale, fmt, ub, pb)."""
    G = (n + RB - 1) // RB
    nku = k // 64
    dev = (codes["code"] if codes is not None else w32).device
    chunks = []
    for b in range(G):
        parts = []
        r0 = b * RB
        if FT:
            rows = torch.arange(r0, r0 + 16 * FT, device=dev).clamp(max=n - 1)
            parts.append(units_full_c12(codes["code"][rows], codes["low"][rows]).permute(1, 0, 2).reshape(nku, FT * 1536))
        if PR:
            rows = torch.arange(r0 + 16 * FT, r0 + 16 * FT + PR, device=dev).clamp(max=n - 1)
            if codes is not None:
                parts.append(units_partial_c12(codes["code"][rows], codes["low"][rows]))
            else:
                parts.append(units_partial_hilo(w32[rows]))
        chunks.append(torch.cat(parts, dim=1).reshape(-1))
    w = torch.cat(chunks).contiguous()
    if codes is not None and codes["exc"].shape[0]:
        e = codes["exc"]
        bidx = (e[:, 0] // RB).long()
        order = torch.argsort(bidx, stable=True)
        e = e[order].contiguous()
        counts = torch.bincount(bidx[order], minlength=G)
    else:
        e = torch.zeros((1, 4), dtype=torch.int32, device=dev)
        counts = torch.zeros(G, dtype=torch.long, device=dev)
    ptr = torch.zeros(G + 1, dtype=torch.int32, device=dev)
    ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
    return dict(w=w, exc_ptr=ptr, exc=e, scale=codes["scale"] if codes is not None else 1.0,
                fmt=FMT_C12 if codes is not None else FMT_HILO, RB=RB, FT=FT, PR=PR, n=n, k=k)


_ROWS = None


def _rows_ext():
    global _ROWS
    if _ROWS is None:
        _ROWS = load_inline(name="layer_rows_v2_h2tf", cpp_sources=ROWS_CPP, cuda_sources=ROWS_CUDA,
                            functions=["skinny_lrows"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
                            verbose=False)
    return _ROWS


def _nib_unpack(byte):
    """inverse of the nibble bytes: byte [..., 4] -> codes [..., 8] (sign << 3 | window index)."""
    lo4 = (((byte >> 7) & 1) << 3) | (byte & 7)
    hi4 = (((byte >> 3) & 1) << 3) | torch.roll((byte >> 4) & 7, 1, -1)
    return torch.cat([lo4, hi4], -1)


def _c12_unpack_full(units):
    """[nt, nku, 1536] uint8 full C12 units -> (code, low) [nt*16, nku*64] int32."""
    nt, nku = units.shape[0], units.shape[1]
    nu = nt * nku
    u = units.reshape(nu, 1536).to(torch.int32)
    low = u[:, :1024].reshape(nu, 2, 32, 2, 8).permute(0, 1, 3, 2, 4).reshape(nu, 1024)
    code = _nib_unpack(u[:, 1024:].reshape(nu, 32, 4, 4).permute(0, 2, 1, 3)).reshape(nu, 1024)
    fo = _frag_order(units.device)

    def unfrag(a):
        t = torch.empty_like(a)
        t[:, fo] = a
        return t.view(nt, nku, 16, 64).permute(0, 2, 1, 3).reshape(nt * 16, nku * 64)

    return unfrag(code), unfrag(low)


def _c12_unpack_partial(pu, PR):
    """[G, nku, PR*96] uint8 partial C12 units -> (code, low) [G, PR, nku*64] int32."""
    G, nku = pu.shape[0], pu.shape[1]
    L = 4 * PR
    u = pu.to(torch.int32)
    lo = u[:, :, :L * 16].reshape(G, nku, PR, 4, 4, 4)
    cc = _nib_unpack(u[:, :, L * 16:].reshape(G, nku, L, 2, 4)).reshape(G, nku, PR, 4, 4, 4)
    dev = pu.device
    col = (torch.arange(nku, device=dev).view(nku, 1, 1, 1) * 64 + torch.arange(4, device=dev).view(1, 4, 1, 1) * 2
           + torch.arange(4, device=dev).view(1, 1, 4, 1) * 16
           + torch.tensor([0, 1, 8, 9], device=dev).view(1, 1, 1, 4)).reshape(-1)
    out = []
    for a in (cc, lo):
        t = torch.empty((G, PR, nku * 64), dtype=torch.int32, device=dev)
        t[:, :, col] = a.permute(0, 2, 1, 3, 4, 5).reshape(G, PR, nku * 64)
        out.append(t)
    return out[0], out[1]


def _c12_decode_matches(w, code, low, exc, scale):
    """True when code/low plus the exception records decode (exactly, dec + v1 + v2 per record) to w's bits."""
    n, k = w.shape
    bits = ((code >> 3) << 15) | (((code & 7) + WIN0) << 8) | low
    val = _bits_to_bf16(bits).double()
    if exc.shape[0]:
        r, c = exc[:, 0].long(), exc[:, 1].long()
        if bool(((r < 0) | (r >= n) | (c < 0) | (c >= k)).any()):
            return False
        if torch.unique(r * k + c).numel() != exc.shape[0]:
            return False
        v1 = exc[:, 2].contiguous().view(torch.float32).double()
        v2 = exc[:, 3].contiguous().view(torch.float32).double()
        d = val[r, c]
        s1 = d + v1
        b1 = s1 - d
        e1 = (d - (s1 - b1)) + (v1 - b1)
        s2 = s1 + v2
        b2 = s2 - s1
        e2 = (s1 - (s2 - b2)) + (v2 - b2)
        if not bool(((e1 == 0) & (e2 == 0)).all()):
            return False
        val[r, c] = s2
    out = val * float(scale)
    ob = out.to(torch.bfloat16)
    if not bool((ob.double() == out).all()):
        return False
    return torch.equal(ob.view(torch.int16), w.contiguous().view(torch.int16))


def _c12_check(w, c12):
    """t2 packing: natural-order units + (row, col)-sorted records with a CSR pointer per 16-row tile."""
    n, k = w.shape
    code, low = _c12_unpack_full(c12["units"])
    ptr, exc = c12["exc_ptr"].long(), c12["exc"]
    E = int(ptr[-1].item())
    if E != exc.shape[0] or int(ptr[0].item()) != 0 or bool((ptr[1:] < ptr[:-1]).any()):
        return False
    if E:
        tile = torch.repeat_interleave(torch.arange(ptr.numel() - 1, device=ptr.device), ptr[1:] - ptr[:-1])
        if not torch.equal(tile, exc[:, 0].long() // 16):
            return False
    return _c12_decode_matches(w, code[:n, :k], low[:n, :k], exc[:E], c12["scale"])


def _region_exc_check(P, nexc):
    """t2 per-CTA record lists: every record sits in the CTA that owns its (row tile group, k range)."""
    cfg = P["cfg"]
    nsplit = cfg["CS"] if cfg["CS"] > 1 else cfg["GS"]
    ptr = P["exc_ptr"].long()
    if int(ptr[-1].item()) != nexc or bool((ptr[1:] < ptr[:-1]).any()):
        return False
    if nexc == 0:
        return True
    e = P["exc"][:nexc]
    owner = (e[:, 0].long() // 16 // cfg["RT"]) * nsplit + e[:, 1].long() // 64 // cfg["KU"]
    cta = torch.repeat_interleave(torch.arange(ptr.numel() - 1, device=ptr.device), ptr[1:] - ptr[:-1])
    return torch.equal(owner, cta)


def _rows_check(w, P):
    """rows packing: CTA b = FT full tiles + a PR-row partial tile, [k-unit][tile]; records sorted per CTA."""
    n, k = w.shape
    RB, FT, PR = P["RB"], P["FT"], P["PR"]
    if RB != 16 * FT + PR or P.get("fmt") != FMT_C12:
        return False
    G, nku = (n + RB - 1) // RB, k // 64
    wv = P["w"].view(G, nku, FT * 1536 + PR * 96)
    code = torch.zeros((G, RB, k), dtype=torch.int32, device=w.device)
    low = torch.zeros_like(code)
    if FT:
        fu = wv[:, :, :FT * 1536].reshape(G, nku, FT, 1536).permute(0, 2, 1, 3).reshape(G * FT, nku, 1536)
        c, l = _c12_unpack_full(fu)
        code[:, :16 * FT] = c.view(G, 16 * FT, k)
        low[:, :16 * FT] = l.view(G, 16 * FT, k)
    if PR:
        c, l = _c12_unpack_partial(wv[:, :, FT * 1536:], PR)
        code[:, 16 * FT:] = c
        low[:, 16 * FT:] = l
    ptr = P["exc_ptr"].long()
    E = int(ptr[-1].item())
    if int(ptr[0].item()) != 0 or bool((ptr[1:] < ptr[:-1]).any()) or ptr.numel() != G + 1:
        return False
    exc = P["exc"][:E]
    if E:
        cta = torch.repeat_interleave(torch.arange(G, device=ptr.device), ptr[1:] - ptr[:-1])
        if not torch.equal(cta, exc[:, 0].long() // RB):
            return False
    return _c12_decode_matches(w, code.view(G * RB, k)[:n], low.view(G * RB, k)[:n], exc, P["scale"])


_EXC_CTA_CAP = 96


def _exc_cap_ok(ptr):
    """True when no CTA owns more than _EXC_CTA_CAP exception records (records are walked serially per CTA)."""
    p = ptr.long()
    return p.numel() < 2 or int((p[1:] - p[:-1]).max().item()) <= _EXC_CTA_CAP


def rows_prepare(w, RB, FT, PR):
    """bf16 [N, K] -> rows-kernel packing (C12, no k-split) + per-CTA exceptions (row order and column order)."""
    c = c12_codes(w)
    if c is None:
        return None
    P = rows_pack(w.shape[0], w.shape[1], RB, FT, PR, codes=c)
    if not _rows_check(w, P) or not _exc_cap_ok(P["exc_ptr"]):
        return None
    P["wmap"] = torch.zeros((16, 4), dtype=torch.int32, device=w.device)
    e, ptr = P["exc"], P["exc_ptr"]
    ne = int(ptr[-1].item())
    if ne > 0:
        G = ptr.numel() - 1
        b = torch.repeat_interleave(torch.arange(G, device=e.device), (ptr[1:] - ptr[:-1]).long())
        order = torch.argsort(b.long() * (1 << 24) + e[:ne, 1].long())
        P["excc"] = e[:ne][order].contiguous()
    else:
        P["excc"] = e
    return P


def rows_run(P, x, out, kind, lp=2, pdl=1):
    """out fp32 [m, n] += x [m, k] @ W^T (red.add; caller zeroes out). kind 'lrows' or 'lrx'."""
    if kind == "lrows":
        _ROWS.skinny_lrows(P["w"], x, out, P["exc_ptr"], P["exc"], P["wmap"], P["n"], P["k"], P["RB"], P["FT"],
                           P["PR"], P["scale"], 1, lp, pdl)
    else:
        raise ValueError("rows kind " + kind)


T256LTP_CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstring>
#include <cublasLt.h>
static cublasLtHandle_t g_ltp = nullptr;
static cublasLtHandle_t ltp_handle() {
  if (!g_ltp) TORCH_CHECK(cublasLtCreate(&g_ltp) == CUBLAS_STATUS_SUCCESS, "t256_ltp: cublasLtCreate");
  return g_ltp;
}
struct LtpDescs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  ~LtpDescs() {
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};
// out[m, n] = x[m, k] @ w[n, k]^T: column-major D(n x m) = op(A = w, transposed) * (B = x), BF16 in, FP32 compute
static bool ltp_make(LtpDescs& d, int64_t m, int64_t n, int64_t k, int64_t ldw, int64_t ldx, int64_t ldo, bool f32out) {
  if (cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  return cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, ldw) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, ldx) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&d.c, f32out ? CUDA_R_32F : CUDA_R_16BF, n, m, ldo) == CUBLAS_STATUS_SUCCESS;
}
int64_t t256_ltp_version() {
  ltp_handle();
  return (int64_t)cublasLtGetVersion();
}
// cfg int64 [9]: algo id, tile, stages, split-K, reduction scheme, CTA swizzling, custom option, inner shape, cluster
// shape; returns the 64-byte cublasLtMatmulAlgo_t (CPU uint8), or an empty tensor if any step is rejected
torch::Tensor t256_ltp_init(int64_t f32out, torch::Tensor cfg) {
  TORCH_CHECK(cfg.numel() == 9 && cfg.scalar_type() == torch::kInt64 && cfg.is_cpu(), "t256_ltp_init: cfg int64 [9] cpu");
  const int64_t* c = cfg.data_ptr<int64_t>();
  auto empty = torch::zeros({0}, torch::dtype(torch::kUInt8));
  cublasLtMatmulAlgo_t a;
  const cudaDataType_t ot = f32out ? CUDA_R_32F : CUDA_R_16BF;
  if (cublasLtMatmulAlgoInit(ltp_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ot, ot, (int)c[0], &a) !=
      CUBLAS_STATUS_SUCCESS) return empty;
  const uint32_t tile = (uint32_t)c[1], stages = (uint32_t)c[2], red = (uint32_t)c[4], swz = (uint32_t)c[5],
                 cust = (uint32_t)c[6];
  const int32_t sk = (int32_t)c[3];
  const uint16_t inner = (uint16_t)c[7], clus = (uint16_t)c[8];
  if (cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cust, sizeof(cust)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &inner, sizeof(inner)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &clus, sizeof(clus)) != CUBLAS_STATUS_SUCCESS)
    return empty;
  auto t = torch::zeros({64}, torch::dtype(torch::kUInt8));
  memcpy(t.data_ptr<uint8_t>(), &a, 64);
  return t;
}
// workspace bytes the algo needs for out[m, n] = x[m, k] @ w[n, k]^T with these leading dims, -1 if rejected
int64_t t256_ltp_check(torch::Tensor algo, int64_t m, int64_t n, int64_t k, int64_t ldw, int64_t ldx, int64_t f32out) {
  TORCH_CHECK(algo.numel() == 64 && algo.is_cpu(), "t256_ltp_check: algo uint8 [64] cpu");
  LtpDescs d;
  if (!ltp_make(d, m, n, k, ldw, ldx, n, f32out)) return -1;
  cublasLtMatmulAlgo_t a;
  memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  cublasLtMatmulHeuristicResult_t r;
  if (cublasLtMatmulAlgoCheck(ltp_handle(), d.op, d.a, d.b, d.c, d.c, &a, &r) != CUBLAS_STATUS_SUCCESS) return -1;
  return (int64_t)r.workspaceSize;
}
void t256_ltp_mm(torch::Tensor algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  TORCH_CHECK(algo.numel() == 64 && algo.is_cpu(), "t256_ltp_mm: algo uint8 [64] cpu");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16 && x.stride(1) == 1 &&
              w.stride(1) == 1 && out.is_contiguous() && x.size(1) == w.size(1) && out.size(0) == x.size(0) &&
              out.size(1) == w.size(0), "t256_ltp_mm: x [m, k] / w [n, k] bf16 unit column stride, out [m, n] contiguous");
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  const bool f32 = out.scalar_type() == torch::kFloat32;
  LtpDescs d;
  TORCH_CHECK(ltp_make(d, m, n, k, w.stride(0), x.stride(0), n, f32), "t256_ltp_mm: descriptors");
  cublasLtMatmulAlgo_t a;
  memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  const float alpha = 1.f, beta = 0.f;
  const cublasStatus_t st = cublasLtMatmul(ltp_handle(), d.op, &alpha, w.data_ptr(), d.a, x.data_ptr(), d.b, &beta,
                                           out.data_ptr(), d.c, out.data_ptr(), d.c, &a, ws.data_ptr(), ws.numel(),
                                           c10::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "t256_ltp_mm: cublasLtMatmul failed ", (int)st);
}
"""


_T256LTP = None


_LTP_VER = 130101


_LTP_CFG = {('qkv', 128): [66, 92, 35, 1, 0, 0, 2, 0, 7], ('qkv', 256): [66, 134, 35, 1, 0, 0, 2, 0, 9], ('pr', 128): [66, 134, 35, 1, 0, 0, 0, 0, 4]}


_LTP_WS = 1 << 20


def _t256ltp_ext():
    global _T256LTP
    if _T256LTP is None:
        _T256LTP = load_inline(name="t256_ltp_v1", cpp_sources=T256LTP_CPP,
                               functions=["t256_ltp_version", "t256_ltp_init", "t256_ltp_check", "t256_ltp_mm"],
                               with_cuda=True, extra_cflags=["-O2", "-std=c++20"], extra_ldflags=["-lcublasLt"],
                               verbose=False)
    return _T256LTP


def _ltp_prepare(device):
    algos = {}
    if not _LTP_CFG:
        return algos
    ext = _t256ltp_ext()
    if ext.t256_ltp_version() != _LTP_VER:
        return algos
    for (name, b), cfg in _LTP_CFG.items():
        a = ext.t256_ltp_init(1, torch.tensor(cfg, dtype=torch.int64))
        if a.numel() == 64:
            algos[(name, b)] = a
    return algos


def _ltp_mm(state, name, x, w, T):
    """x[T, k] @ w[n, k]^T -> FP32 [T, n] with the pinned algo of T's bucket, or torch.mm."""
    algos = state.get("ltp")
    b = 128 if 64 <= T <= 128 else 256 if 128 < T <= 256 else 0
    a = algos.get((name, b)) if algos else None
    if a is not None and x.stride(1) == 1 and w.stride(1) == 1 and x.stride(0) % 8 == 0 and w.stride(0) % 8 == 0:
        key = (name, T, x.stride(0), w.stride(0), w.size(0), w.size(1))
        ok = state["ltp_ok"].get(key)
        if ok is None:
            need = _T256LTP.t256_ltp_check(a, T, w.size(0), w.size(1), w.stride(0), x.stride(0), 1)
            ok = 0 <= need <= _LTP_WS
            state["ltp_ok"][key] = ok
        if ok:
            out = torch.empty((T, w.size(0)), device=x.device, dtype=torch.float32)
            _T256LTP.t256_ltp_mm(a, x, w, out, state["ltp_ws"])
            return out
    return torch.mm(x, w.t(), out_dtype=torch.float32)


PK_CPP = '\nint64_t pk_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t T, int64_t N, int64_t K, torch::Tensor cfg,\n                torch::Tensor trace, torch::Tensor scratch);\n'


PK_CUDA = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <cudaTypedefs.h>\n#include <cuda.h>\n#include <cstdint>\n\n#define DEV __device__ __forceinline__\n\nDEV uint32_t pk_su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nDEV void pk_mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(pk_su32(b)), "r"(c) : "memory"); }\nDEV void pk_mbar_expect(uint64_t* b, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(pk_su32(b)), "r"(bytes) : "memory");\n}\nDEV void pk_mbar_wait(uint64_t* b, int parity) {\n  asm volatile("{\\n .reg .pred p;\\n PKW%=:\\n mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\\n @!p bra PKW%=;\\n}"\n               :: "r"(pk_su32(b)), "r"(parity) : "memory");\n}\nDEV void pk_arrive_pred(uint64_t* b, int p) {\n  asm volatile("{\\n .reg .pred q;\\n setp.ne.b32 q, %1, 0;\\n @q mbarrier.arrive.shared.b64 _, [%0];\\n}"\n               :: "r"(pk_su32(b)), "r"(p) : "memory");\n}\nDEV void pk_bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"((unsigned long long)src), "r"(bytes), "r"(bar) : "memory");\n}\nDEV void pk_tma_load(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n               :: "r"(dst), "l"((unsigned long long)tm), "r"(c0), "r"(c1), "r"(bar) : "memory");\n}\nDEV uint64_t pk_desc(uint32_t saddr) {\n  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);\n}\nDEV long long pk_now() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }\nDEV void pk_cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }\nDEV void pk_cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }\nDEV void pk_cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }\n\nDEV void pk_wgmma_n64(float* d, uint64_t ad, uint64_t bd, int sc) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %34, 0;\\n"\n      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\\n}\\n"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n      : "l"(ad), "l"(bd), "r"(sc));\n}\n\n\ntemplate <int R> DEV void pk_mma(float* acc, uint64_t ad, uint64_t bd, int sc) {\n  if constexpr (R == 64) pk_wgmma_n64(acc, ad, bd, sc);\n}\n\nstruct PkArgs {\n  const __nv_bfloat16* wp;\n  void* out;\n  float* scr;\n  long long* trc;\n  int T, N, K, NS, flags, PW, XBYTES;\n};\n\ntemplate <int R, int OBF> constexpr int pk_gc() { return (OBF && (R / 8) % 4 == 0) ? 4 : 1; }\ntemplate <int NWG, int R, int CK, int OBF>\nconstexpr size_t pk_xbytes() {\n  return (size_t)(CK - 1) * (4 * NWG) * ((R / 8 / pk_gc<R, OBF>() + CK - 1) / CK) * pk_gc<R, OBF>() * 32 * 16;\n}\ntemplate <int NWG, int R, int CK, int OBF, int XM>\nconstexpr size_t pk_recv_bytes() {\n  if constexpr (XM == 0 || XM == 3)\n    return (size_t)(CK - 1) * ((4 * NWG * (R / 8 / pk_gc<R, OBF>()) + CK - 1) / CK) * pk_gc<R, OBF>() * 32 * 16;\n  else if constexpr (XM == 1)\n    return pk_xbytes<NWG, R, CK, OBF>();\n  else\n    return 0;\n}\n\ntemplate <int NWG, int R, int CK, int OBF, int XM, int NSC>\n__global__ void __launch_bounds__(NWG * 128 + 32, 1) pk_kernel(const __grid_constant__ CUtensorMap tmx, const PkArgs a) {\n  constexpr int TT = 64 * NWG;\n  constexpr int NCT = NWG * 128;\n  constexpr int NACC = R / 2;\n  constexpr int WB = R * 128;\n  constexpr int XB = TT * 128;\n  constexpr int SB = WB + XB;\n  constexpr int NCH = R / 8;\n  constexpr int GC = pk_gc<R, OBF>();\n  constexpr int NG = NCH / GC;\n  constexpr int UPO = (4 * NWG * NG + CK - 1) / CK;\n  extern __shared__ __align__(1024) uint8_t pk_smem_raw[];\n  uint8_t* smem = pk_smem_raw + ((1024u - (pk_su32(pk_smem_raw) & 1023u)) & 1023u);\n  constexpr int NS = NSC;\n  uint8_t* stg = smem;\n  constexpr size_t RB = pk_recv_bytes<NWG, R, CK, OBF, XM>();\n  float* recv = reinterpret_cast<float*>(stg + (size_t)NS * SB);\n  float* stage = reinterpret_cast<float*>(stg + (size_t)NS * SB + RB);\n  uint64_t* full = reinterpret_cast<uint64_t*>(stg + (size_t)NS * SB + (XM == 1 ? 2 : 1) * RB);\n  uint64_t* empty = full + NS;\n  uint64_t* rbar = empty + NS;\n  constexpr int NW4 = 4 * NWG;\n  constexpr int KPW = (NG + CK - 1) / CK;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  long long* trc = a.trc;\n  uint32_t rank = 0;\n  if constexpr (CK > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));\n  const int mt = blockIdx.x / CK;\n  const int nkb = a.K / 64;\n  const int kb0 = (nkb * (int)rank) / CK, kb1 = (nkb * ((int)rank + 1)) / CK;\n  const int nk = kb1 - kb0;\n  if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 0] = pk_now();\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n  if (tid == NCT) {\n    asm volatile("prefetch.tensormap [%0];" :: "l"((unsigned long long)&tmx) : "memory");\n    for (int s = 0; s < NS; ++s) { pk_mbar_init(&full[s], 1); pk_mbar_init(&empty[s], NWG); }\n    if constexpr (XM == 1 && CK > 1) {\n      pk_mbar_init(rbar, 1);\n      int e = 0;\n      for (int w = 0; w < NW4; ++w) {\n        const int g0 = ((((int)rank - w * NG) % CK) + CK) % CK;\n        e += g0 < NG ? (NG - g0 + CK - 1) / CK : 0;\n      }\n      pk_mbar_expect(rbar, (uint32_t)(e * GC * 512 * (CK - 1)));\n    }\n    if constexpr (XM == 3 && CK > 1) {\n      pk_mbar_init(rbar, 1);\n      const int e = (NW4 * NG - (int)rank + CK - 1) / CK;\n      pk_mbar_expect(rbar, (uint32_t)(e * GC * 512 * (CK - 1)));\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if constexpr (CK > 1) pk_cl_arrive_relaxed();\n  if (tid >= NCT) {\n    if (lane == 0) {\n      const uint8_t* wbase = reinterpret_cast<const uint8_t*>(a.wp) + ((size_t)mt * nkb + kb0) * WB;\n      const bool nox = (a.flags & 32) != 0;\n      const uint32_t sbytes = nox ? (uint32_t)WB : (uint32_t)(WB + a.XBYTES);\n      auto issue_w = [&](int j, int s) { pk_bulk_load(pk_su32(stg + (size_t)s * SB), wbase + (size_t)j * WB, WB, pk_su32(&full[s])); };\n      auto issue_x = [&](int j, int s) {\n        if (!nox) pk_tma_load(pk_su32(stg + (size_t)s * SB + WB), &tmx, (kb0 + j) * 64, 0, pk_su32(&full[s]));\n      };\n      const int pre = NS < nk ? NS : nk;\n      const int pw = a.PW < pre ? a.PW : pre;\n      for (int j = 0; j < pw; ++j) { pk_mbar_expect(&full[j], sbytes); issue_w(j, j); }\n      asm volatile("griddepcontrol.wait;" ::: "memory");\n      if (trc != nullptr) trc[blockIdx.x * 16 + 1] = pk_now();\n      for (int j = 0; j < pre; ++j) {\n        if (j >= pw) pk_mbar_expect(&full[j], sbytes);\n        issue_x(j, j);\n        if (j >= pw) issue_w(j, j);\n      }\n      int s = pre % NS, ph = pre / NS;\n      int j = pre;\n      if (pre == NS) {\n        for (; j + NS <= nk; j += NS, ++ph) {\n#pragma unroll\n          for (int u = 0; u < NS; ++u) {\n            pk_mbar_wait(&empty[u], (ph - 1) & 1);\n            pk_mbar_expect(&full[u], sbytes);\n            issue_w(j + u, u);\n            issue_x(j + u, u);\n          }\n        }\n      }\n      for (; j < nk; ++j) {\n        pk_mbar_wait(&empty[s], (ph - 1) & 1);\n        pk_mbar_expect(&full[s], sbytes);\n        issue_w(j, s);\n        issue_x(j, s);\n        if (++s == NS) { s = 0; ++ph; }\n      }\n    }\n    __syncwarp();\n    if constexpr (CK > 1) {\n      pk_cl_wait();\n      if constexpr (XM != 3) { pk_cl_arrive(); pk_cl_wait(); }\n    }\n    return;\n  }\n  const int g = warp >> 2;\n  float acc[NACC];\n  const int rel = (tid & 127) == 0;\n  pk_mbar_wait(&full[0], 0);\n  if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 2] = pk_now();\n  if (a.flags & 4) {\n    int s = 0, ph = 0;\n    for (int j = 0; j < nk; ++j) {\n      pk_mbar_wait(&full[s], ph & 1);\n      pk_arrive_pred(&empty[s], rel && j + NS < nk);\n      if (++s == NS) { s = 0; ++ph; }\n    }\n#pragma unroll\n    for (int r = 0; r < NACC; ++r) acc[r] = 0.f;\n  } else {\n    const uint32_t sw0 = pk_su32(stg), sx0 = pk_su32(stg + WB) + g * 8192;\n    int s = 0, ph = 0, sp = NS - 1;\n    int j = 0;\n    for (; j + NS <= nk; j += NS, ph ^= 1) {\n#pragma unroll\n      for (int u = 0; u < NS; ++u) {\n        pk_mbar_wait(&full[u], ph);\n        const uint32_t sw = sw0 + u * SB, sx = sx0 + u * SB;\n        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n#pragma unroll\n        for (int ks = 0; ks < 4; ++ks) pk_mma<R>(acc, pk_desc(sx + ks * 32), pk_desc(sw + ks * 32), ((j + u) | ks) ? 1 : 0);\n        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n        pk_arrive_pred(&empty[(u + NS - 1) % NS], rel && (j + u) > 0 && (j + u) - 1 + NS < nk);\n      }\n    }\n    sp = NS - 1;\n    for (; j < nk; ++j) {\n      pk_mbar_wait(&full[s], ph & 1);\n      const uint32_t sw = sw0 + s * SB, sx = sx0 + s * SB;\n      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n#pragma unroll\n      for (int ks = 0; ks < 4; ++ks) pk_mma<R>(acc, pk_desc(sx + ks * 32), pk_desc(sw + ks * 32), (j | ks) ? 1 : 0);\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      pk_arrive_pred(&empty[sp], rel && j > 0 && j - 1 + NS < nk);\n      sp = s;\n      if (++s == NS) { s = 0; ++ph; }\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n#pragma unroll\n    for (int r = 0; r < NACC; ++r) asm volatile("" : "+f"(acc[r]) :: "memory");\n  }\n  if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 3] = pk_now();\n  const int wl = warp & 3, gq = lane >> 2, t4 = lane & 3;\n  if constexpr (CK > 1 && XM == 1) {\n    pk_cl_wait();\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const int gi = c / GC;\n      const int own = (warp * NG + gi) % CK;\n      if (own != (int)rank) {\n        const int dsti = own < (int)rank ? own : own - 1;\n        reinterpret_cast<float4*>(stage)[(size_t)((((dsti * NW4 + warp) * KPW + gi / CK) * GC + c % GC) * 32 + lane)] =\n            make_float4(acc[4 * c], acc[4 * c + 1], acc[4 * c + 2], acc[4 * c + 3]);\n      }\n    }\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n    __syncwarp();\n    if (lane == 0) {\n      for (int o = 0; o < CK; ++o) {\n        if (o == (int)rank) continue;\n        const int g0 = (((o - warp * NG) % CK) + CK) % CK;\n        const int cnt = g0 < NG ? (NG - g0 + CK - 1) / CK : 0;\n        if (cnt == 0) continue;\n        const int dsti = o < (int)rank ? o : o - 1;\n        const int sidx = (int)rank < o ? (int)rank : (int)rank - 1;\n        const uint32_t src = pk_su32(stage) + (uint32_t)((dsti * NW4 + warp) * KPW * GC * 512);\n        const uint32_t dl = pk_su32(recv) + (uint32_t)((sidx * NW4 + warp) * KPW * GC * 512);\n        uint32_t rd, rb;\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(dl), "r"(o));\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pk_su32(rbar)), "r"(o));\n        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n                     :: "r"(rd), "r"(src), "r"(cnt * GC * 512), "r"(rb) : "memory");\n      }\n    }\n    pk_mbar_wait(rbar, 0);\n    pk_cl_arrive();\n    if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 6] = pk_now();\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const int gi = c / GC;\n      if ((warp * NG + gi) % CK == (int)rank) {\n        const float4* src = reinterpret_cast<const float4*>(recv) + (size_t)(((warp * KPW + gi / CK) * GC + c % GC) * 32 + lane);\n#pragma unroll\n        for (int q = 0; q < CK - 1; ++q) {\n          const float4 v = src[(size_t)q * NW4 * KPW * GC * 32];\n          acc[4 * c] += v.x; acc[4 * c + 1] += v.y; acc[4 * c + 2] += v.z; acc[4 * c + 3] += v.w;\n        }\n      }\n    }\n  }\n  if constexpr (CK > 1 && XM == 2) {\n    constexpr size_t XU = pk_xbytes<NWG, R, CK, OBF>() / 16;\n    float4* my = reinterpret_cast<float4*>(a.scr) + (size_t)blockIdx.x * XU;\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const int gi = c / GC;\n      const int own = (warp * NG + gi) % CK;\n      if (own != (int)rank) {\n        const int dsti = own < (int)rank ? own : own - 1;\n        my[(size_t)((((dsti * NW4 + warp) * KPW + gi / CK) * GC + c % GC) * 32 + lane)] =\n            make_float4(acc[4 * c], acc[4 * c + 1], acc[4 * c + 2], acc[4 * c + 3]);\n      }\n    }\n    pk_cl_arrive();\n    pk_cl_wait();\n    if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 6] = pk_now();\n    const float4* base = reinterpret_cast<const float4*>(a.scr) + (size_t)(blockIdx.x - rank) * XU;\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const int gi = c / GC;\n      if ((warp * NG + gi) % CK == (int)rank) {\n#pragma unroll\n        for (int p = 0; p < CK; ++p) {\n          if (p == (int)rank) continue;\n          const int dsti = (int)rank < p ? (int)rank : (int)rank - 1;\n          const float4 v = __ldcg(base + (size_t)p * XU + (size_t)((((dsti * NW4 + warp) * KPW + gi / CK) * GC + c % GC) * 32 + lane));\n          acc[4 * c] += v.x; acc[4 * c + 1] += v.y; acc[4 * c + 2] += v.z; acc[4 * c + 3] += v.w;\n        }\n      }\n    }\n  }\n  if constexpr (CK > 1 && (XM == 0 || XM == 3)) {\n    pk_cl_wait();\n    if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 8] = pk_now();\n    {\n      const uint32_t rbase = pk_su32(recv) + (uint32_t)lane * 16u;\n      const int sidx_lo = (int)rank;\n#pragma unroll\n      for (int c = 0; c < NCH; ++c) {\n        const int u = warp * NG + c / GC;\n        const int own = u % CK;\n        if (own != (int)rank && !(a.flags & 256)) {\n          const int sidx = sidx_lo < own ? sidx_lo : sidx_lo - 1;\n          const uint32_t loc = rbase + (uint32_t)(((sidx * UPO + u / CK) * GC + c % GC) * 512);\n          uint32_t rem;\n          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(own));\n          if constexpr (XM == 3) {\n            uint32_t rb;\n            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pk_su32(rbar)), "r"(own));\n            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n                         :: "r"(rem), "f"(acc[4 * c]), "f"(acc[4 * c + 1]), "f"(acc[4 * c + 2]), "f"(acc[4 * c + 3]), "r"(rb) : "memory");\n          } else {\n            asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};"\n                         :: "r"(rem), "f"(acc[4 * c]), "f"(acc[4 * c + 1]), "f"(acc[4 * c + 2]), "f"(acc[4 * c + 3]) : "memory");\n          }\n        }\n      }\n    }\n    if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 9] = pk_now();\n    if constexpr (XM == 3) {\n      pk_mbar_wait(rbar, 0);\n    } else {\n      pk_cl_arrive();\n      pk_cl_wait();\n    }\n    if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 6] = pk_now();\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const int u = warp * NG + c / GC;\n      if (u % CK == (int)rank) {\n        const float4* src = reinterpret_cast<const float4*>(recv) + (size_t)((u / CK) * GC + c % GC) * 32 + lane;\n#pragma unroll\n        for (int q = 0; q < CK - 1; ++q) {\n          const float4 v = src[(size_t)q * UPO * GC * 32];\n          acc[4 * c] += v.x; acc[4 * c + 1] += v.y; acc[4 * c + 2] += v.z; acc[4 * c + 3] += v.w;\n        }\n      }\n    }\n  }\n  if (trc != nullptr && tid == 0) trc[blockIdx.x * 16 + 7] = pk_now();\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n  if (!(a.flags & 16)) {\n    const int T = a.T, N = a.N;\n    const int colb = mt * R + 2 * t4;\n    const int tok0 = 64 * g + 16 * wl + gq;\n    if constexpr (GC == 4) {\n#pragma unroll\n      for (int gi = 0; gi < NG; ++gi) {\n        const int u = warp * NG + gi;\n        if (CK == 1 || u % CK == (int)rank) {\n#pragma unroll\n          for (int h = 0; h < 2; ++h) {\n            uint32_t w4[4];\n#pragma unroll\n            for (int q = 0; q < 4; ++q) {\n              __nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * (4 * gi + q) + 2 * h], acc[4 * (4 * gi + q) + 2 * h + 1]);\n              w4[q] = *reinterpret_cast<uint32_t*>(&v);\n            }\n            uint32_t x = (t4 & 1) ? w4[0] : w4[1], y = (t4 & 1) ? w4[2] : w4[3];\n            x = __shfl_xor_sync(0xffffffffu, x, 1);\n            y = __shfl_xor_sync(0xffffffffu, y, 1);\n            if (t4 & 1) { w4[0] = x; w4[2] = y; } else { w4[1] = x; w4[3] = y; }\n            x = (t4 & 2) ? w4[0] : w4[2];\n            y = (t4 & 2) ? w4[1] : w4[3];\n            x = __shfl_xor_sync(0xffffffffu, x, 2);\n            y = __shfl_xor_sync(0xffffffffu, y, 2);\n            if (t4 & 2) { w4[0] = x; w4[1] = y; } else { w4[2] = x; w4[3] = y; }\n            const int tok = tok0 + 8 * h;\n            if (tok < T)\n              *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)tok * N + mt * R + 32 * gi + 8 * t4) =\n                  make_uint4(w4[0], w4[1], w4[2], w4[3]);\n          }\n        }\n      }\n    } else {\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const int u = warp * NCH + c;\n      if (CK == 1 || u % CK == (int)rank) {\n        const int col = colb + 8 * c;\n#pragma unroll\n        for (int h = 0; h < 2; ++h) {\n          const int tok = tok0 + 8 * h;\n          if (tok < T) {\n            if constexpr (OBF) {\n              __nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * c + 2 * h], acc[4 * c + 2 * h + 1]);\n              *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)tok * N + col) = v;\n            } else {\n              *reinterpret_cast<float2*>(reinterpret_cast<float*>(a.out) + (size_t)tok * N + col) =\n                  make_float2(acc[4 * c + 2 * h], acc[4 * c + 2 * h + 1]);\n            }\n          }\n        }\n      }\n    }\n    }\n  }\n  if (trc != nullptr && tid == 0) {\n    trc[blockIdx.x * 16 + 4] = pk_now();\n    uint32_t smid;\n    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));\n    trc[blockIdx.x * 16 + 5] = smid;\n  }\n  if constexpr (CK > 1 && XM == 1) pk_cl_wait();\n}\n\nstatic PFN_cuTensorMapEncodeTiled_v12000 g_pk_encode = nullptr;\nstatic void pk_tmap(CUtensorMap* tm, const void* ptr, int rows, int cols, int64_t ld_elems, int box_rows) {\n  if (!g_pk_encode) {\n    cudaDriverEntryPointQueryResult q;\n    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_pk_encode, cudaEnableDefault, &q);\n    TORCH_CHECK(g_pk_encode != nullptr, "pk: no cuTensorMapEncodeTiled");\n  }\n  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};\n  cuuint64_t strides[1] = {(cuuint64_t)ld_elems * 2};\n  cuuint32_t box[2] = {64u, (cuuint32_t)box_rows};\n  cuuint32_t es[2] = {1, 1};\n  CUresult r = g_pk_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,\n                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,\n                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "pk: tensor map encode failed ", (int)r);\n}\n\ntemplate <int NWG, int R, int CK, int OBF, int XM>\nstatic size_t pk_smem(int NS) {\n  return (size_t)NS * (R + 64 * NWG) * 128 + (XM == 1 ? 2 : 1) * pk_recv_bytes<NWG, R, CK, OBF, XM>() + (size_t)(2 * NS + 1) * 8 + 1024;\n}\n\ntemplate <int NWG, int R, int CK, int OBF, int XM, int NSC>\nstatic void pk_launch(const CUtensorMap& tx, const PkArgs& a, cudaStream_t st) {\n  const size_t smem = pk_smem<NWG, R, CK, OBF, XM>(a.NS);\n  TORCH_CHECK(smem <= 232448, "pk: smem ", (int)smem);\n  static size_t done = 0;\n  if (smem > done) {\n    const cudaError_t e = cudaFuncSetAttribute(pk_kernel<NWG, R, CK, OBF, XM, NSC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n    TORCH_CHECK(e == cudaSuccess, "pk smem attribute: ", cudaGetErrorString(e), " ", (int)smem);\n    done = smem;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((a.N / R) * CK);\n  cfg.blockDim = dim3(NWG * 128 + 32);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = st;\n  cudaLaunchAttribute attr[2];\n  int na = 0;\n  attr[na].id = cudaLaunchAttributeClusterDimension;\n  attr[na].val.clusterDim.x = CK;\n  attr[na].val.clusterDim.y = 1;\n  attr[na].val.clusterDim.z = 1;\n  ++na;\n  if (!(a.flags & 1)) {\n    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n    attr[na].val.programmaticStreamSerializationAllowed = 1;\n    ++na;\n  }\n  cfg.attrs = attr;\n  cfg.numAttrs = na;\n  const cudaError_t e = cudaLaunchKernelEx(&cfg, pk_kernel<NWG, R, CK, OBF, XM, NSC>, tx, a);\n  TORCH_CHECK(e == cudaSuccess, "pk launch: ", cudaGetErrorString(e));\n}\n\ntemplate <int NWG, int R, int CK, int OBF, int XM, int NSC>\nstatic int pk_occ(int NS) {\n  const size_t smem = pk_smem<NWG, R, CK, OBF, XM>(NS);\n  if (smem > 232448) return -2;\n  cudaFuncSetAttribute(pk_kernel<NWG, R, CK, OBF, XM, NSC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(132 / CK * CK);\n  cfg.blockDim = dim3(NWG * 128 + 32);\n  cfg.dynamicSmemBytes = smem;\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeClusterDimension;\n  attr[0].val.clusterDim.x = CK;\n  attr[0].val.clusterDim.y = 1;\n  attr[0].val.clusterDim.z = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = 1;\n  int n = -1;\n  const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, pk_kernel<NWG, R, CK, OBF, XM, NSC>, &cfg);\n  return e == cudaSuccess ? n : -1000 - (int)e;\n}\n\n// wp: packed weights (pg_src.pg_pack(w, R)); x bf16 [>= T, K] unit column stride; out [>= T, N] contiguous rows,\n// fp32 (OBF 0) or bf16 (OBF 1). cfg = [NWG, R, CK, NS, OBF, flags, PW(, XM)]. Returns 0, or the max active clusters\n// when flags & 1024 (query only, nothing launched). scratch: fp32 CUDA tensor, >= pk_scratch_floats(...) for XM 2.\nint64_t pk_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t T, int64_t N, int64_t K, torch::Tensor cfg,\n                torch::Tensor trace, torch::Tensor scratch) {\n  TORCH_CHECK(cfg.device().is_cpu() && cfg.scalar_type() == at::kLong && (cfg.numel() == 7 || cfg.numel() == 8),\n              "pk: cfg cpu int64[7 or 8]");\n  const int64_t* c = cfg.data_ptr<int64_t>();\n  const int NWG = (int)c[0], R = (int)c[1], CK = (int)c[2], OBF = (int)c[4], XM = cfg.numel() == 8 ? (int)c[7] : 0;\n  PkArgs a;\n  a.wp = reinterpret_cast<const __nv_bfloat16*>(wp.data_ptr());\n  a.out = out.data_ptr();\n  a.T = (int)T; a.N = (int)N; a.K = (int)K; a.NS = (int)c[3]; a.flags = (int)c[5]; a.PW = (int)c[6];\n  const int xrows = (int)(T < 64 * NWG ? T : 64 * NWG);\n  a.XBYTES = xrows * 128;\n  const bool query = (a.flags & 1024) != 0;\n  if (!query) {\n    TORCH_CHECK(T >= 1 && T <= 64 * NWG, "pk: T <= 64 * NWG");\n    TORCH_CHECK(N % R == 0 && K % 64 == 0 && K / 64 >= CK, "pk: N multiple of R, K of 64");\n    TORCH_CHECK(a.NS >= 2, "pk: NS >= 2");\n    TORCH_CHECK(wp.numel() * wp.element_size() == N * K * 2, "pk: packed size");\n    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.size(1) == K && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&\n                x.size(0) >= T, "pk: x bf16 [>= T, K]");\n    TORCH_CHECK(out.scalar_type() == (OBF ? at::kBFloat16 : at::kFloat) && out.size(1) == N && out.stride(1) == 1 &&\n                out.stride(0) == N && out.size(0) >= T, "pk: out [>= T, N] contiguous rows");\n    TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)wp.data_ptr() & 15) == 0 &&\n                ((uintptr_t)out.data_ptr() & 15) == 0, "pk: 16-byte alignment");\n  }\n  CUtensorMap tx;\n  if (!query) pk_tmap(&tx, x.data_ptr(), (int)T, (int)K, x.stride(0), xrows);\n  a.trc = trace.numel() >= (int64_t)(N / R) * CK * 16 ? reinterpret_cast<long long*>(trace.data_ptr()) : nullptr;\n  a.scr = nullptr;\n  if (XM == 2 && CK > 1) {\n    const int64_t need = (int64_t)(N / R) * CK * (CK - 1) * (4 * NWG) * ((R / 8 / ((OBF && (R / 8) % 4 == 0) ? 4 : 1) + CK - 1) / CK) *\n                         ((OBF && (R / 8) % 4 == 0) ? 4 : 1) * 32 * 4;\n    TORCH_CHECK(query || (scratch.is_cuda() && scratch.scalar_type() == at::kFloat && scratch.numel() >= need &&\n                ((uintptr_t)scratch.data_ptr() & 15) == 0), "pk: scratch fp32 >= ", need, " floats");\n    if (!query) a.scr = scratch.data_ptr<float>();\n  }\n  cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();\n  int64_t ret = -1;\n  if (NWG == 1 && R == 64 && CK == 3 && OBF == 0 && XM == 3 && a.NS == 8) { if (query) ret = pk_occ<1,64,3,0,3,8>(a.NS); else { pk_launch<1,64,3,0,3,8>(tx, a, st); ret = 0; } }\n  if (NWG == 2 && R == 64 && CK == 3 && OBF == 0 && XM == 3 && a.NS == 7) { if (query) ret = pk_occ<2,64,3,0,3,7>(a.NS); else { pk_launch<2,64,3,0,3,7>(tx, a, st); ret = 0; } }\n\n  TORCH_CHECK(ret != -1, "pk: unsupported config ", NWG, " ", R, " ", CK, " ", OBF, " ", XM, " NS ", a.NS);\n  return ret;\n}\n'


PK_EXT_NAME = 'a4_pkcn_bdd56255'


_PK = None


_PK_PLAN = {'qkv': [(64, 64, [1, 64, 3, 8, 0, 0, 1, 3]), (65, 128, [2, 64, 3, 7, 0, 0, 1, 3])]}


_PK_SHAPE = {'qkv': (2304, 8192), 'o': (8192, 1024), 'pr': (4608, 8192), 'unpool': (8192, 4096)}


def _pk_ext():
    global _PK
    if _PK is None:
        _PK = load_inline(name=PK_EXT_NAME, cpp_sources=PK_CPP, cuda_sources=PK_CUDA, functions=["pk_gemm"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
                          verbose=False)
    return _PK


def _pk_pack(w, R):
    N, K = w.shape
    t = w.reshape(N // R, R, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(R, device=w.device).view(R, 1)
    c = torch.arange(8, device=w.device).view(1, 8)
    idx = (c ^ (r & 7)).view(1, 1, R, 8, 1).expand(N // R, K // 64, R, 8, 8)
    return torch.gather(t, 3, idx).contiguous().view(-1)


def _pk_prepare(dense, device):
    st = {"w": {}, "cfg": {}, "none": torch.empty(0, dtype=torch.int64, device=device),
          "nonef": torch.empty(0, dtype=torch.float32, device=device)}
    for name, entries in _PK_PLAN.items():
        w = dense[name].to(torch.bfloat16).contiguous()
        for lo, hi, c in entries:
            if (name, c[1]) not in st["w"]:
                st["w"][(name, c[1])] = _pk_pack(w, c[1])
            st["cfg"][tuple(c)] = torch.tensor(c, dtype=torch.int64)
    return st


def _pk_try(state, name, x, T):
    for lo, hi, c in _PK_PLAN.get(name, ()):
        if lo <= T <= hi and T <= 64 * c[0]:
            break
    else:
        return None
    N, K = _PK_SHAPE[name]
    if not (x.dtype == torch.bfloat16 and x.dim() == 2 and x.size(1) == K and x.stride(1) == 1 and x.stride(0) % 8 == 0
            and x.data_ptr() % 16 == 0 and x.size(0) >= T):
        return None
    pk = state["pk"]
    out = torch.empty((T, N), device=x.device, dtype=torch.bfloat16 if c[4] else torch.float32)
    _PK.pk_gemm(pk["w"][(name, c[1])], x, out, T, N, K, pk["cfg"][tuple(c)], pk["none"], pk["nonef"])
    return out


_QKV1_PD = 553648147


_GSK_CFG = {16: (4, 1), 32: (2, 0)}


_GSK_EVF = 1


_T2_PRE = {('pool', 32): 2, ('unpool', 16): 5, ('unpool', 32): 2}


_T2_EVF = {('pool', 16): 262144, ('pool', 32): 262144, ('unpool', 16): 262144, ('unpool', 32): 262144, ('qkv', 16): 262144, ('qkv', 32): 262144, ('router', 16): 262144, ('router', 32): 262144, ('o', 16): 262144}


_T2_EX = {('qkv', 8): 536870912, ('qkv', 16): 536870912, ('qkv', 32): 536870912}


_T2_QW = {('qkv', 8): 1, ('qkv', 16): 1, ('qkv', 32): 1}


_T2_QE = {('qkv', 8): 16777216, ('qkv', 16): 16777216, ('qkv', 32): 16777216}

MINI_CUDA = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <cuda_fp8.h>\n#include <cstdint>\n\n#define DEV __device__ __forceinline__\n\nDEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }\nDEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }\nDEV void prefetch_l2(const void* p, uint32_t bytes) {\n  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");\n}\nDEV uint4 ldg_nc(const uint4* p) {\n  uint4 r;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"\n               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)\n               : "l"(p));\n  return r;\n}\nDEV void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "\n      "{%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\nDEV float warp_sum(float v) {\n#pragma unroll\n  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n  return v;\n}\ntemplate <int NW>\nDEV float block_sum(float v, float* red) {\n  v = warp_sum(v);\n  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;\n  if (l == 0) red[w] = v;\n  __syncthreads();\n  float s = 0.f;\n#pragma unroll\n  for (int i = 0; i < NW; ++i) s += red[i];\n  __syncthreads();\n  return s;\n}\nDEV float sigmoidf_(float x) { return 1.f / (1.f + expf(-x)); }\n\nDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nDEV uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }\nDEV void cluster_sync() {\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n}\nDEV float dsmem_ld(const float* p, uint32_t rank) {\n  uint32_t local = smem_u32(p), remote;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local), "r"(rank));\n  float v;\n  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote) : "memory");\n  return v;\n}\n// Sum of v over the CTA, then over the C CTAs of the cluster; slot selects a smem cell so that\n// consecutive reductions do not race. All threads get the result.\ntemplate <int NW, int C>\nDEV float cluster_sum(float v, float* part, float* cell, float* bcast) {\n  v = warp_sum(v);\n  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;\n  if (l == 0) part[w] = v;\n  __syncthreads();\n  if (threadIdx.x == 0) {\n    float s = 0.f;\n#pragma unroll\n    for (int i = 0; i < NW; ++i) s += part[i];\n    *cell = s;\n  }\n  cluster_sync();\n  if (w == 0) {\n    float x = l < C ? dsmem_ld(cell, l) : 0.f;\n    x = warp_sum(x);\n    if (l == 0) *bcast = x;\n  }\n  __syncthreads();\n  return *bcast;\n}\n\n// Four sums over the CTA and then the C CTAs of the cluster in one DSMEM round.\ntemplate <int NW, int C>\nDEV float4 cluster_sum4(float4 v, float (*part)[NW], float* cells, float4* bcast) {\n  v.x = warp_sum(v.x); v.y = warp_sum(v.y); v.z = warp_sum(v.z); v.w = warp_sum(v.w);\n  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;\n  if (l == 0) { part[0][w] = v.x; part[1][w] = v.y; part[2][w] = v.z; part[3][w] = v.w; }\n  __syncthreads();\n  if (threadIdx.x < 4) {\n    float s = 0.f;\n#pragma unroll\n    for (int i = 0; i < NW; ++i) s += part[threadIdx.x][i];\n    cells[threadIdx.x] = s;\n  }\n  cluster_sync();\n  if (w == 0) {\n    const int q = l & 3, r = l >> 2;\n    float x = r < C ? dsmem_ld(&cells[q], r) : 0.f;\n#pragma unroll\n    for (int o = 4; o < 32; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);\n    const float x0 = __shfl_sync(0xffffffffu, x, 0), x1 = __shfl_sync(0xffffffffu, x, 1);\n    const float x2 = __shfl_sync(0xffffffffu, x, 2), x3 = __shfl_sync(0xffffffffu, x, 3);\n    if (l == 0) *bcast = make_float4(x0, x1, x2, x3);\n  }\n  __syncthreads();\n  return *bcast;\n}\n\nDEV void pcl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }\nDEV void pcl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }\nDEV uint32_t pcl_mapa(uint32_t a, uint32_t rank) {\n  uint32_t r;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));\n  return r;\n}\nDEV void pcl_bar_init(uint64_t* b, uint32_t bytes) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(b)) : "memory");\n  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }" :: "r"(smem_u32(b)), "r"(bytes) : "memory");\n}\nDEV void pcl_st_async4(uint32_t a, float4 v, uint32_t bar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"\n               :: "r"(a), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)),\n                  "r"(__float_as_uint(v.w)), "r"(bar) : "memory");\n}\nDEV void pcl_bar_wait(uint64_t* b, uint32_t parity) {\n  const uint32_t a = smem_u32(b);\n  uint32_t ok = 0;\n  do {\n    asm volatile("{ .reg .pred q; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"\n                 : "=r"(ok) : "r"(a), "r"(parity) : "memory");\n  } while (!ok);\n}\n// cluster_sum4<NW, 8> with a push exchange: same summation order, no cluster barrier round trip, no remote load.\ntemplate <int NW>\nDEV float4 cluster_sum4_push(float4 v, float (*part)[NW], float4* rcv, uint64_t* bar) {\n  v.x = warp_sum(v.x); v.y = warp_sum(v.y); v.z = warp_sum(v.z); v.w = warp_sum(v.w);\n  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;\n  if (l == 0) { part[0][w] = v.x; part[1][w] = v.y; part[2][w] = v.z; part[3][w] = v.w; }\n  __syncthreads();\n  if (w == 0) {\n    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;\n#pragma unroll\n    for (int i = 0; i < NW; ++i) { s0 += part[0][i]; s1 += part[1][i]; s2 += part[2][i]; s3 += part[3][i]; }\n    pcl_wait();\n    if (l < 8) {\n      const uint32_t me = cluster_rank();\n      pcl_st_async4(pcl_mapa(smem_u32(&rcv[me]), l), make_float4(s0, s1, s2, s3), pcl_mapa(smem_u32(bar), l));\n    }\n  }\n  pcl_bar_wait(bar, 0);\n  float4 c[8];\n#pragma unroll\n  for (int r = 0; r < 8; ++r) c[r] = rcv[r];\n  float4 S;\n  S.x = ((c[0].x + c[1].x) + (c[2].x + c[3].x)) + ((c[4].x + c[5].x) + (c[6].x + c[7].x));\n  S.y = ((c[0].y + c[1].y) + (c[2].y + c[3].y)) + ((c[4].y + c[5].y) + (c[6].y + c[7].y));\n  S.z = ((c[0].z + c[1].z) + (c[2].z + c[3].z)) + ((c[4].z + c[5].z) + (c[6].z + c[7].z));\n  S.w = ((c[0].w + c[1].w) + (c[2].w + c[3].w)) + ((c[4].w + c[5].w) + (c[6].w + c[7].w));\n  return S;\n}\n\ntemplate <typename Kern, typename... Args>\nstatic void launch_pdl_cluster(Kern kern, dim3 grid, dim3 block, int cluster, Args... args) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = grid;\n  cfg.blockDim = block;\n  cfg.dynamicSmemBytes = 0;\n  cfg.stream = at::cuda::getCurrentCUDAStream().stream();\n  cudaLaunchAttribute attr[2];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  attr[1].id = cudaLaunchAttributeClusterDimension;\n  attr[1].val.clusterDim.x = cluster;\n  attr[1].val.clusterDim.y = 1;\n  attr[1].val.clusterDim.z = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = 2;\n  const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);\n  TORCH_CHECK(e == cudaSuccess, "cluster launch: ", cudaGetErrorString(e));\n}\n\ntemplate <typename Kern, typename... Args>\nstatic void launch_pdl(Kern kern, dim3 grid, dim3 block, size_t smem, Args... args) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = grid;\n  cfg.blockDim = block;\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream().stream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = 1;\n  const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);\n  TORCH_CHECK(e == cudaSuccess, "pdl launch: ", cudaGetErrorString(e));\n}\n\n// ---------------------------------------------------------------------------------------------\n// Skinny GEMV, T <= 8: acc[t, n] += sum_k W[n, k] x[t, k] over this CTA\'s (row group, k-split).\n// W is in fragment order [rg][ks][rt][s][lane] (uint4 each); CTA b = rg * KS + ks.\n// MODE 0: x is bf16 [T, K]. MODE 1: x = rms_head(attn[t, :]) * sigmoid(gate[t, :]) per 64-wide head.\nstruct GemvArgs {\n  const uint4* w;\n  const __nv_bfloat16* x;\n  const __nv_bfloat16* gate;\n  float* acc;\n  float* zero_ptr;\n  const float* Y;\n  const float* ssq;\n  const int* pos;\n  const float* tw;\n  int T, N, K, RG, KS, prefetch, zero_n;\n  const long long* pf_tab;   // optional L2 prefetch of later kernels\' weights: (addr, bytes) chunks\n  int pf_n;\n};\n\ntemplate <int U, int MODE>\n__global__ void __launch_bounds__(256) gemv_kernel(const GemvArgs a) {\n  extern __shared__ __align__(16) unsigned char smem[];\n  __shared__ float red[8 * 4 * 32];\n  pdl_trigger();\n  const int S = a.K >> 4, KSTEPS = S / a.KS;\n  const int b = blockIdx.x, ks = b % a.KS, rg = b / a.KS;\n  const int RT = a.RG >> 4;\n  const int klen = KSTEPS * 16, kbase = ks * klen, ldx = klen + 8;\n  const uint4* wslice = a.w + (int64_t)b * RT * KSTEPS * 32;\n  if (threadIdx.x == 0 && a.prefetch) prefetch_l2(wslice, (uint32_t)RT * KSTEPS * 512);\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;\n  const int WK = 8 / RT;\n  const int rt = warp / WK, wk = warp % WK;\n  const int steps = KSTEPS / WK;\n  const uint4* wp = wslice + ((int64_t)rt * KSTEPS + wk * steps) * 32 + lane;\n  uint4 a0[U];\n#pragma unroll\n  for (int u = 0; u < U; ++u) a0[u] = u < steps ? ldg_nc(wp + u * 32) : make_uint4(0, 0, 0, 0);\n  if (a.pf_n && threadIdx.x == 0) {\n    unsigned long long pol;\n    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));\n    for (int i = blockIdx.x; i < a.pf_n; i += gridDim.x)\n      asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"\n                   :: "l"(a.pf_tab[2 * i]), "r"((unsigned)a.pf_tab[2 * i + 1]), "l"(pol) : "memory");\n  }\n  pdl_wait();\n  if (a.zero_n) {\n    const int per = (a.zero_n + gridDim.x - 1) / gridDim.x;\n    for (int i = threadIdx.x; i < per; i += 256) {\n      const int idx = b * per + i;\n      if (idx < a.zero_n) a.zero_ptr[idx] = 0.f;\n    }\n  }\n  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);\n  if (MODE == 4) {\n    // MoE finalize folded in: x[t, k] = sum over the token\'s local slots of w * rsqrt(ssq/4096 + 1e-8) * Y[pos, k]\n    const int q4 = klen >> 2;\n    for (int i = threadIdx.x; i < 8 * q4; i += 256) {\n      const int t = i / q4, k = (i - t * q4) * 4;\n      float4 acc4 = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (t < a.T) {\n        int ps8[8];\n#pragma unroll\n        for (int sl = 0; sl < 8; ++sl) ps8[sl] = a.pos[t * 8 + sl];\n        float sq8[8];\n        float4 v8[8];\n#pragma unroll\n        for (int sl = 0; sl < 8; ++sl) {\n          if (ps8[sl] >= 0) {\n            sq8[sl] = __ldcg(a.ssq + ps8[sl]);\n            v8[sl] = __ldcg(reinterpret_cast<const float4*>(a.Y + (int64_t)ps8[sl] * 4096 + kbase + k));\n          }\n        }\n#pragma unroll\n        for (int sl = 0; sl < 8; ++sl) {\n          if (ps8[sl] < 0) continue;\n          const float c = a.tw[t * 8 + sl] * rsqrtf(sq8[sl] * (1.f / 4096.f) + 1e-8f);\n          const float4 v = v8[sl];\n          acc4.x += c * v.x; acc4.y += c * v.y; acc4.z += c * v.z; acc4.w += c * v.w;\n        }\n      }\n      __nv_bfloat162 h0 = __floats2bfloat162_rn(acc4.x, acc4.y);\n      __nv_bfloat162 h1 = __floats2bfloat162_rn(acc4.z, acc4.w);\n      uint2 o;\n      o.x = *reinterpret_cast<uint32_t*>(&h0);\n      o.y = *reinterpret_cast<uint32_t*>(&h1);\n      *reinterpret_cast<uint2*>(xs + t * ldx + k) = o;\n    }\n  } else if (MODE == 0) {\n    const int chunks = klen >> 3;\n    for (int i = threadIdx.x; i < 8 * chunks; i += 256) {\n      const int t = i / chunks, c = (i - t * chunks) * 8;\n      uint4 v = make_uint4(0, 0, 0, 0);\n      if (t < a.T) v = *reinterpret_cast<const uint4*>(a.x + (int64_t)t * a.K + kbase + c);\n      *reinterpret_cast<uint4*>(xs + t * ldx + c) = v;\n    }\n  } else {\n    const int nh = klen >> 6;\n    for (int item = warp; item < 8 * nh; item += 8) {\n      const int t = item / nh, h = item - t * nh;\n      float x0 = 0.f, x1 = 0.f;\n      if (t < a.T) {\n        const int col = kbase + h * 64 + lane * 2;\n        const __nv_bfloat162 av = *reinterpret_cast<const __nv_bfloat162*>(a.x + (int64_t)t * a.K + col);\n        const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(a.gate + (int64_t)t * a.K + col);\n        const float v0 = __low2float(av), v1 = __high2float(av);\n        const float r = rsqrtf(warp_sum(v0 * v0 + v1 * v1) * (1.f / 64.f) + 1e-5f);\n        x0 = v0 * r * sigmoidf_(__low2float(gv));\n        x1 = v1 * r * sigmoidf_(__high2float(gv));\n      }\n      *reinterpret_cast<__nv_bfloat162*>(xs + t * ldx + h * 64 + lane * 2) = __floats2bfloat162_rn(x0, x1);\n    }\n  }\n  __syncthreads();\n  const int g = lane >> 2, tq = lane & 3;\n  const uint32_t* xr = reinterpret_cast<const uint32_t*>(xs + g * ldx);\n  float acc[4] = {0.f, 0.f, 0.f, 0.f};\n  const int kl0 = wk * steps * 16 + tq * 2;\n#pragma unroll\n  for (int u = 0; u < U; ++u) {\n    if (u < steps) {\n      const int kk = kl0 + u * 16;\n      mma16816(acc, a0[u], xr[kk >> 1], xr[(kk + 8) >> 1]);\n    }\n  }\n  for (int i = U; i < steps; i += U) {\n    uint4 av[U];\n#pragma unroll\n    for (int u = 0; u < U; ++u) av[u] = ldg_nc(wp + (int64_t)(i + u) * 32);\n#pragma unroll\n    for (int u = 0; u < U; ++u) {\n      const int kk = kl0 + (i + u) * 16;\n      mma16816(acc, av[u], xr[kk >> 1], xr[(kk + 8) >> 1]);\n    }\n  }\n  if (WK > 1) {\n#pragma unroll\n    for (int q = 0; q < 4; ++q) red[(warp * 4 + q) * 32 + lane] = acc[q];\n    __syncthreads();\n    if (wk == 0) {\n      for (int w2 = 1; w2 < WK; ++w2)\n#pragma unroll\n        for (int q = 0; q < 4; ++q) acc[q] += red[((warp + w2) * 4 + q) * 32 + lane];\n    }\n  }\n  if (wk == 0) {\n    const int m0 = (rg * RT + rt) * 16 + g;\n    const int n0 = tq * 2;\n    if (n0 < a.T) {\n      atomicAdd(a.acc + (int64_t)n0 * a.N + m0, acc[0]);\n      atomicAdd(a.acc + (int64_t)n0 * a.N + m0 + 8, acc[2]);\n    }\n    if (n0 + 1 < a.T) {\n      atomicAdd(a.acc + (int64_t)(n0 + 1) * a.N + m0, acc[1]);\n      atomicAdd(a.acc + (int64_t)(n0 + 1) * a.N + m0 + 8, acc[3]);\n    }\n  }\n}\n\n__global__ void __launch_bounds__(256) router_f32_kernel(const float* __restrict__ w, const float* __restrict__ h,\n                                                         float* __restrict__ out, int T) {\n  extern __shared__ __align__(16) float hsm[];\n  pdl_trigger();\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;\n  const int ks = blockIdx.x & 7, row0 = (blockIdx.x >> 3) * 16 + warp * 2, k0 = ks * 1024;\n  float4 wv[2][8];\n#pragma unroll\n  for (int r = 0; r < 2; ++r) {\n    const float4* wr = reinterpret_cast<const float4*>(w + (int64_t)(row0 + r) * 8192 + k0);\n#pragma unroll\n    for (int i = 0; i < 8; ++i) wv[r][i] = __ldg(wr + i * 32 + lane);\n  }\n  pdl_wait();\n  float4* hs4 = reinterpret_cast<float4*>(hsm);\n  for (int i = threadIdx.x; i < T * 256; i += 256) {\n    const int t = i >> 8, c = i & 255;\n    hs4[i] = __ldcg(reinterpret_cast<const float4*>(h + (int64_t)t * 8192 + k0) + c);\n  }\n  __syncthreads();\n  float acc[8][2];\n#pragma unroll\n  for (int t = 0; t < 8; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; }\n#pragma unroll\n  for (int t = 0; t < 8; ++t) {\n    if (t < T) {\n#pragma unroll\n      for (int i = 0; i < 8; ++i) {\n        const float4 hv = hs4[t * 256 + i * 32 + lane];\n        acc[t][0] = fmaf(wv[0][i].x, hv.x, acc[t][0]); acc[t][0] = fmaf(wv[0][i].y, hv.y, acc[t][0]);\n        acc[t][0] = fmaf(wv[0][i].z, hv.z, acc[t][0]); acc[t][0] = fmaf(wv[0][i].w, hv.w, acc[t][0]);\n        acc[t][1] = fmaf(wv[1][i].x, hv.x, acc[t][1]); acc[t][1] = fmaf(wv[1][i].y, hv.y, acc[t][1]);\n        acc[t][1] = fmaf(wv[1][i].z, hv.z, acc[t][1]); acc[t][1] = fmaf(wv[1][i].w, hv.w, acc[t][1]);\n      }\n    }\n  }\n#pragma unroll\n  for (int t = 0; t < 8; ++t) {\n    if (t < T) {\n      const float a0 = warp_sum(acc[t][0]), a1 = warp_sum(acc[t][1]);\n      if (lane == 0) {\n        atomicAdd(out + t * 256 + row0, a0);\n        atomicAdd(out + t * 256 + row0 + 1, a1);\n      }\n    }\n  }\n}\n\nvoid router_f32(torch::Tensor w, torch::Tensor h, torch::Tensor out, int64_t T) {\n  launch_pdl(router_f32_kernel, dim3(128), dim3(256), (size_t)T * 1024 * 4, (const float*)w.data_ptr<float>(),\n             (const float*)h.data_ptr<float>(), out.data_ptr<float>(), (int)T);\n}\n\n__global__ void __launch_bounds__(256) ffn_boundary_cl_kernel(\n    float* __restrict__ branch, int width, const float* __restrict__ stream, const float* __restrict__ post_w,\n    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,\n    float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out, int zero, float* __restrict__ zssq,\n    const int* __restrict__ zpos) {\n  __shared__ float part[4][8];\n  __shared__ __align__(16) float4 rcv[8];\n  __shared__ __align__(8) uint64_t rbar;\n  pdl_trigger();\n  if (threadIdx.x == 0) pcl_bar_init(&rbar, 8 * 16);\n  pcl_arrive_relaxed();\n  const int t = blockIdx.x >> 3, rank = blockIdx.x & 7;\n  const int c = rank * 1024 + threadIdx.x * 4;\n  const float4 al = *reinterpret_cast<const float4*>(alpha + c);\n  const float4 be = *reinterpret_cast<const float4*>(beta + c);\n  const float4 nw = *reinterpret_cast<const float4*>(next_w + c);\n  const float4 pw = *reinterpret_cast<const float4*>(post_w + c);\n  if (threadIdx.x == 0)\n    asm volatile("cp.async.bulk.prefetch.L2.global [%0], 4096;" :: "l"(stream + (int64_t)t * 8192 + rank * 1024) : "memory");\n  pdl_wait();\n  const float4 sv = *reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c);\n  float f[4] = {0.f, 0.f, 0.f, 0.f};\n  if (zssq != nullptr && rank == 0 && threadIdx.x < 8) {\n    const int ps = zpos[t * 8 + threadIdx.x];\n    if (ps >= 0) zssq[ps] = 0.f;\n  }\n  if (c < width) {\n    float* brow = branch + (int64_t)t * width + c;\n    const float4 b = *reinterpret_cast<const float4*>(brow);\n    if (zero) *reinterpret_cast<float4*>(brow) = make_float4(0.f, 0.f, 0.f, 0.f);\n    f[0] = __bfloat162float(__float2bfloat16(b.x * pw.x));\n    f[1] = __bfloat162float(__float2bfloat16(b.y * pw.y));\n    f[2] = __bfloat162float(__float2bfloat16(b.z * pw.z));\n    f[3] = __bfloat162float(__float2bfloat16(b.w * pw.w));\n  }\n  const float as[4] = {al.x * sv.x, al.y * sv.y, al.z * sv.z, al.w * sv.w};\n  const float bf[4] = {be.x * f[0], be.y * f[1], be.z * f[2], be.w * f[3]};\n  float4 p = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n  for (int i = 0; i < 4; ++i) { p.x += f[i] * f[i]; p.y += as[i] * as[i]; p.z += as[i] * bf[i]; p.w += bf[i] * bf[i]; }\n  const float4 S = cluster_sum4_push<8>(p, part, rcv, &rbar);\n  const float r = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);\n  const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;\n  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);\n  float4 n;\n  n.x = as[0] + bf[0] * r;\n  n.y = as[1] + bf[1] * r;\n  n.z = as[2] + bf[2] * r;\n  n.w = as[3] + bf[3] * r;\n  *reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;\n  __nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);\n  __nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);\n  uint2 o;\n  o.x = *reinterpret_cast<uint32_t*>(&o0);\n  o.y = *reinterpret_cast<uint32_t*>(&o1);\n  *reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;\n}\n\n\ntemplate <int NW>\nDEV float4 block_sum4(float4 v, float4* part, float4* bcast) {\n  v.x = warp_sum(v.x); v.y = warp_sum(v.y); v.z = warp_sum(v.z); v.w = warp_sum(v.w);\n  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;\n  if (l == 0) part[w] = v;\n  __syncthreads();\n  if (w == 0) {\n    float4 x = l < NW ? part[l] : make_float4(0.f, 0.f, 0.f, 0.f);\n    x.x = warp_sum(x.x); x.y = warp_sum(x.y); x.z = warp_sum(x.z); x.w = warp_sum(x.w);\n    if (l == 0) *bcast = x;\n  }\n  __syncthreads();\n  return *bcast;\n}\n\n// Large-T boundaries: one 512-thread CTA per token, 4 float4 chunks per thread (columns (j*512+tid)*4),\n// one block reduction of the four sums.\n__global__ void __launch_bounds__(512) attn_boundary_big_kernel(\n    float* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,\n    const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,\n    __nv_bfloat16* __restrict__ h_out, int zero, float* __restrict__ zbuf, int zlen) {\n  __shared__ float4 part[16];\n  __shared__ float4 bc;\n  pdl_trigger();\n  const int t = blockIdx.x;\n  float4 as[4], ba[4], al4[4], be4[4], ga4[4];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    as[j] = *reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c);\n    al4[j] = *reinterpret_cast<const float4*>(alpha + c);\n    be4[j] = *reinterpret_cast<const float4*>(beta + c);\n    ga4[j] = *reinterpret_cast<const float4*>(gain + c);\n  }\n  pdl_wait();\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    float* arow = acc + (int64_t)t * 8192 + (j * 512 + threadIdx.x) * 4;\n    ba[j] = *reinterpret_cast<const float4*>(arow);\n    if (zero) *reinterpret_cast<float4*>(arow) = make_float4(0.f, 0.f, 0.f, 0.f);\n  }\n  if (zlen)\n    for (int i = threadIdx.x * 4; i < zlen; i += 2048)\n      *reinterpret_cast<float4*>(zbuf + (int64_t)t * zlen + i) = make_float4(0.f, 0.f, 0.f, 0.f);\n  float4 p = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 al = al4[j];\n    const float4 be = be4[j];\n    const float4 a = ba[j];\n    p.x += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;\n    as[j] = make_float4(al.x * as[j].x, al.y * as[j].y, al.z * as[j].z, al.w * as[j].w);\n    ba[j] = make_float4(be.x * a.x, be.y * a.y, be.z * a.z, be.w * a.w);\n    p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;\n    p.z += as[j].x * ba[j].x + as[j].y * ba[j].y + as[j].z * ba[j].z + as[j].w * ba[j].w;\n    p.w += ba[j].x * ba[j].x + ba[j].y * ba[j].y + ba[j].z * ba[j].z + ba[j].w * ba[j].w;\n  }\n  const float4 S = block_sum4<16>(p, part, &bc);\n  const float r = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);\n  const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;\n  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 ga = ga4[j];\n    float4 n;\n    n.x = as[j].x + ba[j].x * r;\n    n.y = as[j].y + ba[j].y * r;\n    n.z = as[j].z + ba[j].z * r;\n    n.w = as[j].w + ba[j].w * r;\n    *reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);\n    __nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;\n  }\n}\n\n__global__ void __launch_bounds__(512) ffn_boundary_big_kernel(\n    float* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,\n    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,\n    float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out, int zero) {\n  __shared__ float4 part[16];\n  __shared__ float4 bc;\n  pdl_trigger();\n  const int t = blockIdx.x;\n  float4 as[4], bf[4], al4[4], be4[4], pw4[4], nw4[4];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    as[j] = *reinterpret_cast<const float4*>(stream + (int64_t)t * 8192 + c);\n    al4[j] = *reinterpret_cast<const float4*>(alpha + c);\n    be4[j] = *reinterpret_cast<const float4*>(beta + c);\n    pw4[j] = *reinterpret_cast<const float4*>(post_w + c);\n    nw4[j] = *reinterpret_cast<const float4*>(next_w + c);\n  }\n  pdl_wait();\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    float* brow = branch + (int64_t)t * 8192 + c;\n    bf[j] = *reinterpret_cast<const float4*>(brow);\n    if (zero) *reinterpret_cast<float4*>(brow) = make_float4(0.f, 0.f, 0.f, 0.f);\n  }\n  float4 p = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 al = al4[j];\n    const float4 be = be4[j];\n    const float4 pw = pw4[j];\n    const float4 b = bf[j];\n    const float f0 = __bfloat162float(__float2bfloat16(b.x * pw.x));\n    const float f1 = __bfloat162float(__float2bfloat16(b.y * pw.y));\n    const float f2 = __bfloat162float(__float2bfloat16(b.z * pw.z));\n    const float f3 = __bfloat162float(__float2bfloat16(b.w * pw.w));\n    p.x += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;\n    as[j] = make_float4(al.x * as[j].x, al.y * as[j].y, al.z * as[j].z, al.w * as[j].w);\n    bf[j] = make_float4(be.x * f0, be.y * f1, be.z * f2, be.w * f3);\n    p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;\n    p.z += as[j].x * bf[j].x + as[j].y * bf[j].y + as[j].z * bf[j].z + as[j].w * bf[j].w;\n    p.w += bf[j].x * bf[j].x + bf[j].y * bf[j].y + bf[j].z * bf[j].z + bf[j].w * bf[j].w;\n  }\n  const float4 S = block_sum4<16>(p, part, &bc);\n  const float r = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);\n  const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;\n  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 nw = nw4[j];\n    float4 n;\n    n.x = as[j].x + bf[j].x * r;\n    n.y = as[j].y + bf[j].y * r;\n    n.z = as[j].z + bf[j].z * r;\n    n.w = as[j].w + bf[j].w * r;\n    *reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);\n    __nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;\n  }\n}\n\n\nDEV void bnd_mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c) : "memory"); }\nDEV void bnd_mbar_expect(uint64_t* b, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");\n}\nDEV void bnd_mbar_wait(uint64_t* b, int parity) {\n  asm volatile("{\\n .reg .pred p;\\n BND_WAIT%=:\\n mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\\n @!p bra BND_WAIT%=;\\n}"\n               :: "r"(smem_u32(b)), "r"(parity) : "memory");\n}\nDEV void bnd_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n}\n\n// Large-T boundaries with the two 32 KB token rows fetched by TMA bulk copies (one CTA per token, 512 threads).\n__global__ void __launch_bounds__(512) attn_boundary_tma_kernel(\n    const float* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,\n    const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,\n    __nv_bfloat16* __restrict__ h_out) {\n  extern __shared__ __align__(128) float bsm[];\n  __shared__ __align__(8) uint64_t bar[2];\n  __shared__ float4 part[16];\n  __shared__ float4 bc;\n  pdl_trigger();\n  const int t = blockIdx.x;\n  if (threadIdx.x == 0) {\n    bnd_mbar_init(&bar[0], 1);\n    bnd_mbar_init(&bar[1], 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    bnd_mbar_expect(&bar[0], 32768);\n    bnd_g2s(bsm, stream + (int64_t)t * 8192, 32768, &bar[0]);\n  }\n  __syncthreads();\n  pdl_wait();\n  if (threadIdx.x == 0) {\n    bnd_mbar_expect(&bar[1], 32768);\n    bnd_g2s(bsm + 8192, acc + (int64_t)t * 8192, 32768, &bar[1]);\n  }\n  float4 al[4], be[4];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    al[j] = *reinterpret_cast<const float4*>(alpha + c);\n    be[j] = *reinterpret_cast<const float4*>(beta + c);\n  }\n  bnd_mbar_wait(&bar[0], 0);\n  bnd_mbar_wait(&bar[1], 0);\n  float4 as[4], ba[4];\n  float4 p = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 sv = *reinterpret_cast<const float4*>(bsm + c);\n    const float4 a = *reinterpret_cast<const float4*>(bsm + 8192 + c);\n    p.x += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;\n    as[j] = make_float4(al[j].x * sv.x, al[j].y * sv.y, al[j].z * sv.z, al[j].w * sv.w);\n    ba[j] = make_float4(be[j].x * a.x, be[j].y * a.y, be[j].z * a.z, be[j].w * a.w);\n    p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;\n    p.z += as[j].x * ba[j].x + as[j].y * ba[j].y + as[j].z * ba[j].z + as[j].w * ba[j].w;\n    p.w += ba[j].x * ba[j].x + ba[j].y * ba[j].y + ba[j].z * ba[j].z + ba[j].w * ba[j].w;\n  }\n  const float4 S = block_sum4<16>(p, part, &bc);\n  const float r = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);\n  const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;\n  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 ga = *reinterpret_cast<const float4*>(gain + c);\n    float4 n;\n    n.x = as[j].x + ba[j].x * r;\n    n.y = as[j].y + ba[j].y * r;\n    n.z = as[j].z + ba[j].z * r;\n    n.w = as[j].w + ba[j].w * r;\n    *reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);\n    __nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;\n  }\n}\n\n__global__ void __launch_bounds__(512) ffn_boundary_tma_kernel(\n    const float* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,\n    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,\n    float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out) {\n  extern __shared__ __align__(128) float bsm[];\n  __shared__ __align__(8) uint64_t bar[1];\n  __shared__ float4 part[16];\n  __shared__ float4 bc;\n  pdl_trigger();\n  const int t = blockIdx.x;\n  if (threadIdx.x == 0) {\n    bnd_mbar_init(&bar[0], 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  pdl_wait();\n  if (threadIdx.x == 0) {\n    bnd_mbar_expect(&bar[0], 65536);\n    bnd_g2s(bsm, stream + (int64_t)t * 8192, 32768, &bar[0]);\n    bnd_g2s(bsm + 8192, branch + (int64_t)t * 8192, 32768, &bar[0]);\n  }\n  float4 al[4], be[4], pw[4];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    al[j] = *reinterpret_cast<const float4*>(alpha + c);\n    be[j] = *reinterpret_cast<const float4*>(beta + c);\n    pw[j] = *reinterpret_cast<const float4*>(post_w + c);\n  }\n  bnd_mbar_wait(&bar[0], 0);\n  float4 as[4], bf[4];\n  float4 p = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 sv = *reinterpret_cast<const float4*>(bsm + c);\n    const float4 b = *reinterpret_cast<const float4*>(bsm + 8192 + c);\n    const float f0 = __bfloat162float(__float2bfloat16(b.x * pw[j].x));\n    const float f1 = __bfloat162float(__float2bfloat16(b.y * pw[j].y));\n    const float f2 = __bfloat162float(__float2bfloat16(b.z * pw[j].z));\n    const float f3 = __bfloat162float(__float2bfloat16(b.w * pw[j].w));\n    p.x += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;\n    as[j] = make_float4(al[j].x * sv.x, al[j].y * sv.y, al[j].z * sv.z, al[j].w * sv.w);\n    bf[j] = make_float4(be[j].x * f0, be[j].y * f1, be[j].z * f2, be[j].w * f3);\n    p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;\n    p.z += as[j].x * bf[j].x + as[j].y * bf[j].y + as[j].z * bf[j].z + as[j].w * bf[j].w;\n    p.w += bf[j].x * bf[j].x + bf[j].y * bf[j].y + bf[j].z * bf[j].z + bf[j].w * bf[j].w;\n  }\n  const float4 S = block_sum4<16>(p, part, &bc);\n  const float r = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);\n  const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;\n  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 nw = *reinterpret_cast<const float4*>(next_w + c);\n    float4 n;\n    n.x = as[j].x + bf[j].x * r;\n    n.y = as[j].y + bf[j].y * r;\n    n.z = as[j].z + bf[j].z * r;\n    n.w = as[j].w + bf[j].w * r;\n    *reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);\n    __nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;\n  }\n}\n\n__global__ void __launch_bounds__(512) attn_boundary_tma16_kernel(\n    const __nv_bfloat16* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,\n    const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,\n    __nv_bfloat16* __restrict__ h_out) {\n  extern __shared__ __align__(128) float bsm[];\n  __shared__ __align__(8) uint64_t bar[2];\n  __shared__ float4 part[16];\n  __shared__ float4 bc;\n  pdl_trigger();\n  const int t = blockIdx.x;\n  if (threadIdx.x == 0) {\n    bnd_mbar_init(&bar[0], 1);\n    bnd_mbar_init(&bar[1], 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    bnd_mbar_expect(&bar[0], 32768);\n    bnd_g2s(bsm, stream + (int64_t)t * 8192, 32768, &bar[0]);\n  }\n  __syncthreads();\n  pdl_wait();\n  if (threadIdx.x == 0) {\n    bnd_mbar_expect(&bar[1], 16384);\n    bnd_g2s(bsm + 8192, acc + (int64_t)t * 8192, 16384, &bar[1]);\n  }\n  float4 al[4], be[4];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    al[j] = *reinterpret_cast<const float4*>(alpha + c);\n    be[j] = *reinterpret_cast<const float4*>(beta + c);\n  }\n  bnd_mbar_wait(&bar[0], 0);\n  bnd_mbar_wait(&bar[1], 0);\n  float4 as[4], ba[4];\n  float4 p = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 sv = *reinterpret_cast<const float4*>(bsm + c);\n    const uint2 araw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(bsm + 8192) + c);\n    const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&araw.x));\n    const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&araw.y));\n    const float4 a = make_float4(a01.x, a01.y, a23.x, a23.y);\n    p.x += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;\n    as[j] = make_float4(al[j].x * sv.x, al[j].y * sv.y, al[j].z * sv.z, al[j].w * sv.w);\n    ba[j] = make_float4(be[j].x * a.x, be[j].y * a.y, be[j].z * a.z, be[j].w * a.w);\n    p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;\n    p.z += as[j].x * ba[j].x + as[j].y * ba[j].y + as[j].z * ba[j].z + as[j].w * ba[j].w;\n    p.w += ba[j].x * ba[j].x + ba[j].y * ba[j].y + ba[j].z * ba[j].z + ba[j].w * ba[j].w;\n  }\n  const float4 S = block_sum4<16>(p, part, &bc);\n  const float r = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);\n  const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;\n  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 ga = *reinterpret_cast<const float4*>(gain + c);\n    float4 n;\n    n.x = as[j].x + ba[j].x * r;\n    n.y = as[j].y + ba[j].y * r;\n    n.z = as[j].z + ba[j].z * r;\n    n.w = as[j].w + ba[j].w * r;\n    *reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);\n    __nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;\n  }\n}\n\n__global__ void __launch_bounds__(512) ffn_boundary_tma16_kernel(\n    const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,\n    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,\n    float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out) {\n  extern __shared__ __align__(128) float bsm[];\n  __shared__ __align__(8) uint64_t bar[1];\n  __shared__ float4 part[16];\n  __shared__ float4 bc;\n  pdl_trigger();\n  const int t = blockIdx.x;\n  if (threadIdx.x == 0) {\n    bnd_mbar_init(&bar[0], 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  pdl_wait();\n  if (threadIdx.x == 0) {\n    bnd_mbar_expect(&bar[0], 49152);\n    bnd_g2s(bsm, stream + (int64_t)t * 8192, 32768, &bar[0]);\n    bnd_g2s(bsm + 8192, branch + (int64_t)t * 8192, 16384, &bar[0]);\n  }\n  float4 al[4], be[4], pw[4];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    al[j] = *reinterpret_cast<const float4*>(alpha + c);\n    be[j] = *reinterpret_cast<const float4*>(beta + c);\n    pw[j] = *reinterpret_cast<const float4*>(post_w + c);\n  }\n  bnd_mbar_wait(&bar[0], 0);\n  float4 as[4], bf[4];\n  float4 p = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 sv = *reinterpret_cast<const float4*>(bsm + c);\n    const uint2 braw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(bsm + 8192) + c);\n    const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.x));\n    const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&braw.y));\n    const float4 b = make_float4(b01.x, b01.y, b23.x, b23.y);\n    const float f0 = __bfloat162float(__float2bfloat16(b.x * pw[j].x));\n    const float f1 = __bfloat162float(__float2bfloat16(b.y * pw[j].y));\n    const float f2 = __bfloat162float(__float2bfloat16(b.z * pw[j].z));\n    const float f3 = __bfloat162float(__float2bfloat16(b.w * pw[j].w));\n    p.x += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;\n    as[j] = make_float4(al[j].x * sv.x, al[j].y * sv.y, al[j].z * sv.z, al[j].w * sv.w);\n    bf[j] = make_float4(be[j].x * f0, be[j].y * f1, be[j].z * f2, be[j].w * f3);\n    p.y += as[j].x * as[j].x + as[j].y * as[j].y + as[j].z * as[j].z + as[j].w * as[j].w;\n    p.z += as[j].x * bf[j].x + as[j].y * bf[j].y + as[j].z * bf[j].z + as[j].w * bf[j].w;\n    p.w += bf[j].x * bf[j].x + bf[j].y * bf[j].y + bf[j].z * bf[j].z + bf[j].w * bf[j].w;\n  }\n  const float4 S = block_sum4<16>(p, part, &bc);\n  const float r = rsqrtf(S.x * (1.f / 8192.f) + 1e-8f);\n  const float ss2 = S.y + 2.f * r * S.z + r * r * S.w;\n  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const int c = (j * 512 + threadIdx.x) * 4;\n    const float4 nw = *reinterpret_cast<const float4*>(next_w + c);\n    float4 n;\n    n.x = as[j].x + bf[j].x * r;\n    n.y = as[j].y + bf[j].y * r;\n    n.z = as[j].z + bf[j].z * r;\n    n.w = as[j].w + bf[j].w * r;\n    *reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);\n    __nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;\n  }\n}\n\n// Routing + pre-expert norm, 4 CTAs per token: pooler columns rank*1024 + tid*4; rank 0 warp 0 routes.\n\n// Post-expert norm + weighted sum, 4 CTAs per token (1024 columns each); the 8 slots\' row sums of\n// squares go through one DSMEM all-reduce.\n\n// Router top-8: logits = rt[t, e] + rt[t, 256 + e] (hi and lo halves), sigmoid, bias, top 8, weights.\n__global__ void __launch_bounds__(128) topk_kernel(float* __restrict__ rt, const float* __restrict__ bias,\n                                                   int* __restrict__ ids_out, float* __restrict__ w_out, int T,\n                                                   float mult, int zero, int ld, int summed, int* __restrict__ tkflag) {\n  const int l = threadIdx.x & 31;\n  if (tkflag != nullptr) pdl_trigger();\n  float bsv[8];\n#pragma unroll\n  for (int j = 0; j < 8; ++j) bsv[j] = bias[l + 32 * j];\n  pdl_wait();\n  const int t = blockIdx.x * 4 + (threadIdx.x >> 5);\n  if (t >= T) return;\n  float* row = rt + (int64_t)t * ld;\n  float sc[8], bs[8];\n#pragma unroll\n  for (int j = 0; j < 8; ++j) {\n    const float lg = summed ? row[l + 32 * j] : row[l + 32 * j] + row[256 + l + 32 * j];\n    const float s = sigmoidf_(lg * mult);\n    sc[j] = s;\n    bs[j] = s + bsv[j];\n  }\n  if (zero) {\n#pragma unroll\n    for (int j = 0; j < 8; ++j) {\n      row[l + 32 * j] = 0.f;\n      if (!summed) row[256 + l + 32 * j] = 0.f;\n    }\n  }\n  int sel_id = 0;\n  float sel_s = 0.f, total = 0.f;\n  unsigned taken_ = 0u;\n#pragma unroll 1\n  for (int k = 0; k < 8; ++k) {\n    float best = -INFINITY, bsc_ = 0.f;\n    int bj = 0;\n#pragma unroll\n    for (int j = 0; j < 8; ++j) {\n      const float cv_ = ((taken_ >> j) & 1u) ? -INFINITY : bs[j];\n      if (cv_ > best) { best = cv_; bsc_ = sc[j]; bj = j; }\n    }\n    const unsigned ub_ = __float_as_uint(best);\n    const unsigned key_ = ub_ ^ ((ub_ >> 31) ? 0xFFFFFFFFu : 0x80000000u);\n    const unsigned mk_ = __reduce_max_sync(0xffffffffu, key_);\n    const int bi = (int)__reduce_min_sync(0xffffffffu, key_ == mk_ ? (unsigned)(l + 32 * bj) : 0xFFFFFFFFu);\n    const bool mine_ = (bi & 31) == l;\n    float s = mine_ ? bsc_ : 0.f;\n    taken_ |= mine_ ? (1u << bj) : 0u;\n    s = __shfl_sync(0xffffffffu, s, bi & 31);\n    total += s;\n    if (l == k) { sel_id = bi; sel_s = s; }\n  }\n  if (l < 8) {\n    ids_out[t * 8 + l] = sel_id;\n    w_out[t * 8 + l] = sel_s / (total + 1e-15f);\n  }\n  if (tkflag != nullptr) {\n    __syncwarp();\n    if (l == 0) {\n      __threadfence();\n      if (atomicAdd(tkflag + 1, 1) == T - 1) {\n        tkflag[1] = 0;\n        __threadfence();\n        atomicExch(tkflag, 1);\n      }\n    }\n  }\n}\n\n// Pre-expert norm, 4 CTAs per token (1024 columns each): x = rms(p) * gain as bf16 (eps 1e-5).\n__global__ void __launch_bounds__(256) pre_norm_cl_kernel(float* __restrict__ pool, const float* __restrict__ gain,\n                                                          __nv_bfloat16* __restrict__ x_out, int zero, int ld) {\n  __shared__ float part[8], cells[1], bc[1];\n  pdl_trigger();\n  const int t = blockIdx.x >> 2, rank = blockIdx.x & 3;\n  const int c = rank * 1024 + threadIdx.x * 4;\n  const float4 ga = *reinterpret_cast<const float4*>(gain + c);\n  pdl_wait();\n  float* row = pool + (int64_t)t * ld;\n  const float4 v = *reinterpret_cast<const float4*>(row + c);\n  if (zero) *reinterpret_cast<float4*>(row + c) = make_float4(0.f, 0.f, 0.f, 0.f);\n  const float ss = cluster_sum<8, 4>(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w, part, &cells[0], &bc[0]);\n  const float r = rsqrtf(ss * (1.f / 4096.f) + 1e-5f);\n  __nv_bfloat162 o0 = __floats2bfloat162_rn(v.x * r * ga.x, v.y * r * ga.y);\n  __nv_bfloat162 o1 = __floats2bfloat162_rn(v.z * r * ga.z, v.w * r * ga.w);\n  uint2 o;\n  o.x = *reinterpret_cast<uint32_t*>(&o0);\n  o.y = *reinterpret_cast<uint32_t*>(&o1);\n  *reinterpret_cast<uint2*>(x_out + (int64_t)t * 4096 + c) = o;\n  cluster_sync();\n}\n\n\n// Pre-expert norm, one 512-thread CTA per token (T = 9..32): x = rms(p) * gain as bf16 (eps 1e-5).\n__global__ void __launch_bounds__(512) pre_norm_big_kernel(float* __restrict__ pool, const float* __restrict__ gain,\n                                                           __nv_bfloat16* __restrict__ x_out, int zero, int ld) {\n  __shared__ float red[16];\n  pdl_trigger();\n  const int t = blockIdx.x;\n  const int c0 = threadIdx.x * 4, c1 = 2048 + threadIdx.x * 4;\n  const float4 g0 = *reinterpret_cast<const float4*>(gain + c0);\n  const float4 g1 = *reinterpret_cast<const float4*>(gain + c1);\n  pdl_wait();\n  float* row = pool + (int64_t)t * ld;\n  const float4 v0 = *reinterpret_cast<const float4*>(row + c0);\n  const float4 v1 = *reinterpret_cast<const float4*>(row + c1);\n  if (zero) {\n    *reinterpret_cast<float4*>(row + c0) = make_float4(0.f, 0.f, 0.f, 0.f);\n    *reinterpret_cast<float4*>(row + c1) = make_float4(0.f, 0.f, 0.f, 0.f);\n  }\n  const float ss = block_sum<16>(v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w +\n                                 v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w, red);\n  const float r = rsqrtf(ss * (1.f / 4096.f) + 1e-5f);\n  __nv_bfloat162 o0 = __floats2bfloat162_rn(v0.x * r * g0.x, v0.y * r * g0.y);\n  __nv_bfloat162 o1 = __floats2bfloat162_rn(v0.z * r * g0.z, v0.w * r * g0.w);\n  __nv_bfloat162 o2 = __floats2bfloat162_rn(v1.x * r * g1.x, v1.y * r * g1.y);\n  __nv_bfloat162 o3 = __floats2bfloat162_rn(v1.z * r * g1.z, v1.w * r * g1.w);\n  uint2 oa, ob;\n  oa.x = *reinterpret_cast<uint32_t*>(&o0);\n  oa.y = *reinterpret_cast<uint32_t*>(&o1);\n  ob.x = *reinterpret_cast<uint32_t*>(&o2);\n  ob.y = *reinterpret_cast<uint32_t*>(&o3);\n  *reinterpret_cast<uint2*>(x_out + (int64_t)t * 4096 + c0) = oa;\n  *reinterpret_cast<uint2*>(x_out + (int64_t)t * 4096 + c1) = ob;\n}\n\n// Multi-token boundaries for larger T: a cluster of 8 CTAs covers TPC tokens (1024 columns per CTA),\n// so the per-column vectors are read once per TPC tokens and one DSMEM round serves all of them.\ntemplate <int TPC>\nDEV void cluster_sum_mt(float (&p)[TPC][4], float* part /*[TPC*4][8]*/, float* cells /*[TPC*4]*/,\n                        float* gath /*[8][TPC*4]*/, float* tot /*[TPC*4]*/) {\n  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;\n#pragma unroll\n  for (int j = 0; j < TPC; ++j)\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      const float x = warp_sum(p[j][q]);\n      if (l == 0) part[(j * 4 + q) * 8 + w] = x;\n    }\n  __syncthreads();\n  if (threadIdx.x < TPC * 4) {\n    float x = 0.f;\n#pragma unroll\n    for (int i = 0; i < 8; ++i) x += part[threadIdx.x * 8 + i];\n    cells[threadIdx.x] = x;\n  }\n  cluster_sync();\n  if (threadIdx.x < TPC * 4 * 8) {\n    const int r = threadIdx.x / (TPC * 4), c = threadIdx.x % (TPC * 4);\n    gath[r * TPC * 4 + c] = dsmem_ld(&cells[c], r);\n  }\n  __syncthreads();\n  if (threadIdx.x < TPC * 4) {\n    float x = 0.f;\n#pragma unroll\n    for (int r = 0; r < 8; ++r) x += gath[r * TPC * 4 + threadIdx.x];\n    tot[threadIdx.x] = x;\n  }\n  __syncthreads();\n}\n\ntemplate <int TPC>\n__global__ void __launch_bounds__(256) attn_boundary_mt_kernel(\n    const float* __restrict__ acc, const float* __restrict__ stream, const float* __restrict__ alpha,\n    const float* __restrict__ beta, const float* __restrict__ gain, float* __restrict__ s1_out,\n    __nv_bfloat16* __restrict__ h_out, int T) {\n  __shared__ float part[TPC * 4 * 8], cells[TPC * 4], gath[8 * TPC * 4], tot[TPC * 4];\n  pdl_trigger();\n  const int tok0 = (blockIdx.x >> 3) * TPC, rank = blockIdx.x & 7;\n  const int c = rank * 1024 + threadIdx.x * 4;\n  const float4 al = *reinterpret_cast<const float4*>(alpha + c);\n  const float4 be = *reinterpret_cast<const float4*>(beta + c);\n  const float4 ga = *reinterpret_cast<const float4*>(gain + c);\n  float4 sv[TPC];\n#pragma unroll\n  for (int j = 0; j < TPC; ++j)\n    sv[j] = tok0 + j < T ? *reinterpret_cast<const float4*>(stream + (int64_t)(tok0 + j) * 8192 + c)\n                         : make_float4(0.f, 0.f, 0.f, 0.f);\n  pdl_wait();\n  float4 av[TPC];\n  float p[TPC][4];\n#pragma unroll\n  for (int j = 0; j < TPC; ++j) {\n    av[j] = tok0 + j < T ? *reinterpret_cast<const float4*>(acc + (int64_t)(tok0 + j) * 8192 + c)\n                         : make_float4(0.f, 0.f, 0.f, 0.f);\n    const float as0 = al.x * sv[j].x, as1 = al.y * sv[j].y, as2 = al.z * sv[j].z, as3 = al.w * sv[j].w;\n    const float b0 = be.x * av[j].x, b1 = be.y * av[j].y, b2 = be.z * av[j].z, b3 = be.w * av[j].w;\n    p[j][0] = av[j].x * av[j].x + av[j].y * av[j].y + av[j].z * av[j].z + av[j].w * av[j].w;\n    p[j][1] = as0 * as0 + as1 * as1 + as2 * as2 + as3 * as3;\n    p[j][2] = as0 * b0 + as1 * b1 + as2 * b2 + as3 * b3;\n    p[j][3] = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;\n  }\n  cluster_sum_mt<TPC>(p, part, cells, gath, tot);\n#pragma unroll\n  for (int j = 0; j < TPC; ++j) {\n    const int t = tok0 + j;\n    if (t >= T) break;\n    const float r = rsqrtf(tot[j * 4] * (1.f / 8192.f) + 1e-8f);\n    const float ss2 = tot[j * 4 + 1] + 2.f * r * tot[j * 4 + 2] + r * r * tot[j * 4 + 3];\n    const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);\n    float4 n;\n    n.x = al.x * sv[j].x + be.x * av[j].x * r;\n    n.y = al.y * sv[j].y + be.y * av[j].y * r;\n    n.z = al.z * sv[j].z + be.z * av[j].z * r;\n    n.w = al.w * sv[j].w + be.w * av[j].w * r;\n    *reinterpret_cast<float4*>(s1_out + (int64_t)t * 8192 + c) = n;\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * ga.x, n.y * r2 * ga.y);\n    __nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * ga.z, n.w * r2 * ga.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(h_out + (int64_t)t * 8192 + c) = o;\n  }\n  cluster_sync();\n}\n\ntemplate <int TPC>\n__global__ void __launch_bounds__(256) ffn_boundary_mt_kernel(\n    const float* __restrict__ branch, const float* __restrict__ stream, const float* __restrict__ post_w,\n    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ next_w,\n    float* __restrict__ stream_out, __nv_bfloat16* __restrict__ hidden_out, int T) {\n  __shared__ float part[TPC * 4 * 8], cells[TPC * 4], gath[8 * TPC * 4], tot[TPC * 4];\n  pdl_trigger();\n  const int tok0 = (blockIdx.x >> 3) * TPC, rank = blockIdx.x & 7;\n  const int c = rank * 1024 + threadIdx.x * 4;\n  const float4 al = *reinterpret_cast<const float4*>(alpha + c);\n  const float4 be = *reinterpret_cast<const float4*>(beta + c);\n  const float4 nw = *reinterpret_cast<const float4*>(next_w + c);\n  const float4 pw = *reinterpret_cast<const float4*>(post_w + c);\n  pdl_wait();\n  float4 sv[TPC], fv[TPC];\n  float p[TPC][4];\n#pragma unroll\n  for (int j = 0; j < TPC; ++j) {\n    const bool ok = tok0 + j < T;\n    sv[j] = ok ? *reinterpret_cast<const float4*>(stream + (int64_t)(tok0 + j) * 8192 + c) : make_float4(0.f, 0.f, 0.f, 0.f);\n    const float4 b = ok ? *reinterpret_cast<const float4*>(branch + (int64_t)(tok0 + j) * 8192 + c) : make_float4(0.f, 0.f, 0.f, 0.f);\n    fv[j].x = __bfloat162float(__float2bfloat16(b.x * pw.x));\n    fv[j].y = __bfloat162float(__float2bfloat16(b.y * pw.y));\n    fv[j].z = __bfloat162float(__float2bfloat16(b.z * pw.z));\n    fv[j].w = __bfloat162float(__float2bfloat16(b.w * pw.w));\n    const float as0 = al.x * sv[j].x, as1 = al.y * sv[j].y, as2 = al.z * sv[j].z, as3 = al.w * sv[j].w;\n    const float b0 = be.x * fv[j].x, b1 = be.y * fv[j].y, b2 = be.z * fv[j].z, b3 = be.w * fv[j].w;\n    p[j][0] = fv[j].x * fv[j].x + fv[j].y * fv[j].y + fv[j].z * fv[j].z + fv[j].w * fv[j].w;\n    p[j][1] = as0 * as0 + as1 * as1 + as2 * as2 + as3 * as3;\n    p[j][2] = as0 * b0 + as1 * b1 + as2 * b2 + as3 * b3;\n    p[j][3] = b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;\n  }\n  cluster_sum_mt<TPC>(p, part, cells, gath, tot);\n#pragma unroll\n  for (int j = 0; j < TPC; ++j) {\n    const int t = tok0 + j;\n    if (t >= T) break;\n    const float r = rsqrtf(tot[j * 4] * (1.f / 8192.f) + 1e-8f);\n    const float ss2 = tot[j * 4 + 1] + 2.f * r * tot[j * 4 + 2] + r * r * tot[j * 4 + 3];\n    const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + 1e-5f);\n    float4 n;\n    n.x = al.x * sv[j].x + be.x * fv[j].x * r;\n    n.y = al.y * sv[j].y + be.y * fv[j].y * r;\n    n.z = al.z * sv[j].z + be.z * fv[j].z * r;\n    n.w = al.w * sv[j].w + be.w * fv[j].w * r;\n    *reinterpret_cast<float4*>(stream_out + (int64_t)t * 8192 + c) = n;\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(n.x * r2 * nw.x, n.y * r2 * nw.y);\n    __nv_bfloat162 o1 = __floats2bfloat162_rn(n.z * r2 * nw.z, n.w * r2 * nw.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(hidden_out + (int64_t)t * 8192 + c) = o;\n  }\n  cluster_sync();\n}\n\ntemplate <int MODE>\nstatic void gemv_launch(const GemvArgs& a, int U) {\n  const int klen = a.K / a.KS;\n  const int smem = 8 * (klen + 8) * 2;\n  const int grid = (a.N / a.RG) * a.KS;\n  auto go = [&](auto kern) {\n    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    TORCH_CHECK(e == cudaSuccess, "gemv smem attribute: ", cudaGetErrorString(e), " smem=", smem);\n    launch_pdl(kern, dim3(grid), dim3(256), smem, a);\n  };\n  if constexpr (MODE == 0) {\n    if (U == 8) go(gemv_kernel<8, MODE>);\n    else if (U == 16) go(gemv_kernel<16, MODE>);\n    else TORCH_CHECK(false, "gemv: this build has U 8/16 for mode 0");\n  } else if constexpr (MODE == 4) {\n    TORCH_CHECK(U == 8, "gemv_moe: this build has U 8");\n    go(gemv_kernel<8, MODE>);\n  } else {\n    TORCH_CHECK(false, "gemv: mode not built");\n  }\n}\n\nstatic const long long* g_gemv_pf_tab = nullptr;\nstatic int g_gemv_pf_n = 0;\n\nvoid gemv(torch::Tensor w, torch::Tensor x, torch::Tensor gate, torch::Tensor acc, torch::Tensor zero_buf,\n          int64_t zero_n, int64_t T, int64_t N, int64_t K, int64_t RG, int64_t KS, int64_t U, int64_t mode,\n          int64_t prefetch) {\n  GemvArgs a;\n  a.zero_ptr = zero_buf.data_ptr<float>();\n  a.zero_n = (int)zero_n;\n  a.Y = nullptr;\n  a.ssq = nullptr;\n  a.pos = nullptr;\n  a.tw = nullptr;\n  a.w = reinterpret_cast<const uint4*>(w.data_ptr());\n  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());\n  a.gate = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());\n  a.acc = acc.data_ptr<float>();\n  a.T = T; a.N = N; a.K = K; a.RG = RG; a.KS = KS; a.prefetch = prefetch;\n  a.pf_tab = g_gemv_pf_tab; a.pf_n = g_gemv_pf_n;\n  g_gemv_pf_tab = nullptr; g_gemv_pf_n = 0;\n  TORCH_CHECK(mode == 0, "gemv: this build has mode 0");\n  gemv_launch<0>(a, U);\n}\n\n__global__ void __launch_bounds__(256) bp_fin_kernel(float* __restrict__ acc, void* __restrict__ out, int n4, int bf16,\n                                                     int zero) {\n  pdl_wait();\n  for (int i = blockIdx.x * 256 + threadIdx.x; i < n4; i += gridDim.x * 256) {\n    const float4 v = __ldcg(reinterpret_cast<const float4*>(acc) + i);\n    if (zero) __stcg(reinterpret_cast<float4*>(acc) + i, make_float4(0.f, 0.f, 0.f, 0.f));\n    if (bf16) {\n      __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y), h1 = __floats2bfloat162_rn(v.z, v.w);\n      uint2 o;\n      o.x = *reinterpret_cast<uint32_t*>(&h0);\n      o.y = *reinterpret_cast<uint32_t*>(&h1);\n      reinterpret_cast<uint2*>(out)[i] = o;\n    } else {\n      reinterpret_cast<float4*>(out)[i] = v;\n    }\n  }\n}\n\nvoid bp_fin(torch::Tensor acc, torch::Tensor out, int64_t n, int64_t zero) {\n  TORCH_CHECK(n % 4 == 0 && acc.scalar_type() == torch::kFloat32 && out.is_contiguous(), "bp_fin: n % 4, fp32 acc");\n  const int bf16 = out.scalar_type() == torch::kBFloat16;\n  TORCH_CHECK(bf16 || out.scalar_type() == torch::kFloat32, "bp_fin: out bf16 / fp32");\n  const int n4 = (int)(n / 4);\n  int grid = (n4 + 255) / 256;\n  if (grid > 264) grid = 264;\n  launch_pdl(bp_fin_kernel, dim3(grid), dim3(256), 0, acc.data_ptr<float>(), out.data_ptr(), n4, bf16, (int)zero);\n}\n'
MINI_CPP = '\nvoid gemv(torch::Tensor w, torch::Tensor x, torch::Tensor gate, torch::Tensor acc, torch::Tensor zero_buf,\n          int64_t zero_n, int64_t T, int64_t N, int64_t K, int64_t RG, int64_t KS, int64_t U, int64_t mode,\n          int64_t prefetch);\nvoid router_f32(torch::Tensor w, torch::Tensor h, torch::Tensor out, int64_t T);\nvoid bp_fin(torch::Tensor acc, torch::Tensor out, int64_t n, int64_t zero);\n'
_MINI = None


def _mini_ext():
    global _MINI
    if _MINI is None:
        _MINI = load_inline(name="bp4_mini_gemv_fin_v1", cpp_sources=MINI_CPP, cuda_sources=MINI_CUDA,
                            functions=["gemv", "router_f32", "bp_fin"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
                            verbose=False)
    return _MINI


def _build_all():
    fns = (_rows_ext, _proj_ext, _proj_fast_ext, _proj_q8_ext, _mini_ext, _pk_ext, _t256ltp_ext)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(fns)) as ex:
        for f in [ex.submit(fn) for fn in fns]:
            f.result()


def _bucket(m):
    for b in (1, 8, 16, 32):
        if m <= b:
            return b
    return None


def _A_prepare(weights):
    _build_all()
    dev = weights["qkv_gate"].device
    f32 = dict(device=dev, dtype=torch.float32)
    qkv = weights["qkv_gate"].contiguous()
    o = weights["o"].contiguous()
    pool = weights["pooler"].contiguous()
    unpool = weights["unpooler"].contiguous()
    router = weights["router"].float().contiguous()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state = {"w": {"qkv_gate": qkv, "o": o, "pooler": pool, "unpooler": unpool}, "router32": router,
             "router_hi_t": hi.t().contiguous(), "router_lo_t": lo.t().contiguous(),
             "gsk_rt": pack_hilo(router).reshape(N_EXPERTS // 16, HIDDEN // 64, 4096).contiguous()}
    proj = {}
    for name, key, w, bs in (("qkv", "qkv_gate", qkv, (8, 16, 32)), ("pool", "pooler", pool, (8, 16, 32)),
                             ("unpool", "unpooler", unpool, (16, 32)), ("o", "o", o, (16,))):
        c12 = pack_c12(w)
        if c12 is None or not _c12_check(w, c12):
            continue
        nexc = int(c12["exc_ptr"][-1].item())
        for b in bs:
            cfg = ACCUM_CFG.get((key, b))
            if cfg is not None:
                P = proj_prepare(w, cfg, c12)
                if P is not None and _region_exc_check(P, nexc) and _exc_cap_ok(P["exc_ptr"]):
                    proj[(name, b)] = P
        del c12
    state["proj"] = proj
    rows = {}
    rp = rows_prepare(pool, 32, 2, 0)
    if rp is not None:
        rows["pool"] = rp
    state["rows"] = rows
    state["frags"] = {"o": _frag_layout(o, *GEMV_CFG["o"][:2]),
                      "unpool": _frag_layout(unpool[:UNPOOL_SLICE].contiguous(), *GEMV_CFG["unpool"][:2])}
    state["pk"] = _pk_prepare({"qkv": qkv}, dev)
    state["ltp"] = _ltp_prepare(dev)
    state["ltp_ok"] = {}
    state["ltp_ws"] = torch.empty(_LTP_WS, dtype=torch.uint8, device=dev)
    state["acc"] = {"qkv_gate": torch.zeros(32 * QKV, **f32), "o": torch.zeros(32 * HIDDEN, **f32),
                    "pooler": torch.zeros(32 * D_EXPERT, **f32), "unpooler": torch.zeros(32 * HIDDEN, **f32),
                    "router": torch.zeros(32 * N_EXPERTS, **f32)}
    state["h32"] = torch.zeros((8, HIDDEN), **f32)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return state


def _fin(acc, m, n, dtype, dev):
    out = torch.empty((m, n), dtype=dtype, device=dev)
    _MINI.bp_fin(acc, out, m * n, 1)
    return out


def _cast(y):
    out = torch.empty(y.shape, dtype=torch.bfloat16, device=y.device)
    _MINI.bp_fin(y, out, y.numel(), 0)
    return out


def _A_run(layer, x, m, n, k, state):
    proj, dev = state["proj"], x.device
    bkt = _bucket(m)
    if x.stride(1) != 1 or x.stride(0) != k or x.data_ptr() % 16:
        return None
    if layer == "qkv_gate":
        if bkt is not None:
            P = proj.get(("qkv", 8 if m <= 8 else bkt))
            if P is None:
                return None
            if m <= 8:
                pd = _QKV1_PD
            else:
                pd = (3 | _T2_EVF.get(("qkv", bkt), 0) | (_T2_QW.get(("qkv", bkt), 0) << 4) | _T2_QE.get(("qkv", bkt), 0)
                      | _T2_EX.get(("qkv", bkt), 0))
            acc = state["acc"][layer]
            proj_run(P, x, acc[:m * n].view(m, n), pd)
            return _fin(acc, m, n, torch.bfloat16, dev)
        if 64 <= m <= 128:
            y = _pk_try(state, "qkv", x, m)
            if y is not None:
                return _cast(y)
        if 128 < m <= 256:
            return _cast(_ltp_mm(state, "qkv", x, state["w"]["qkv_gate"], m))
        return None
    if layer == "o":
        acc = state["acc"][layer]
        if m <= 8:
            rg, ks, u = GEMV_CFG["o"]
            _MINI.gemv(state["frags"]["o"], x, x, acc, acc, 0, m, n, k, rg, ks, u, 0, 0)
            return _fin(acc, m, n, torch.bfloat16, dev)
        if bkt == 16 and ("o", 16) in proj:
            proj_run(proj[("o", 16)], x, acc[:m * n].view(m, n), 1 | _T2_EVF.get(("o", 16), 0))
            return _fin(acc, m, n, torch.bfloat16, dev)
        return None
    if layer == "pooler":
        acc = state["acc"][layer]
        if m == 1 and "pool" in state["rows"]:
            rows_run(state["rows"]["pool"], x, acc[:n].view(1, n), "lrows", 2, 1)
            return _fin(acc, m, n, torch.bfloat16, dev)
        if bkt == 8 and ("pool", 8) in proj:
            proj_run(proj[("pool", 8)], x, acc[:m * n].view(m, n), 1)
            return _fin(acc, m, n, torch.bfloat16, dev)
        if bkt in (16, 32) and ("pool", bkt) in proj:
            proj_run(proj[("pool", bkt)], x, acc[:m * n].view(m, n),
                     1 | _T2_EVF.get(("pool", bkt), 0) | (_T2_PRE.get(("pool", bkt), 0) << 4))
            return _fin(acc, m, n, torch.bfloat16, dev)
        return None
    if layer == "unpooler":
        acc = state["acc"][layer]
        if m <= 8 and n == UNPOOL_SLICE:
            rg, ks, u = GEMV_CFG["unpool"]
            _MINI.gemv(state["frags"]["unpool"], x, x, acc, acc, 0, m, n, k, rg, ks, u, 0, 0)
            return _fin(acc, m, n, torch.bfloat16, dev)
        if bkt in (16, 32) and n == HIDDEN and ("unpool", bkt) in proj:
            proj_run(proj[("unpool", bkt)], x, acc[:m * n].view(m, n),
                     1 | _T2_EVF.get(("unpool", bkt), 0) | (_T2_PRE.get(("unpool", bkt), 0) << 4))
            return _fin(acc, m, n, torch.bfloat16, dev)
        return None
    if layer == "router":
        acc = state["acc"][layer]
        if m <= 8:
            h32 = state["h32"]
            h32[:m].copy_(x)
            _MINI.router_f32(state["router32"], h32, acc, m)
            return _fin(acc, m, n, torch.float32, dev)
        if bkt in (16, 32):
            _PROJ.gsk_router2(state["gsk_rt"], x, acc[:m * n].view(m, n), N_EXPERTS, HIDDEN, _GSK_CFG[bkt][0], _GSK_EVF,
                              _GSK_CFG[bkt][1])
            return _fin(acc, m, n, torch.float32, dev)
        return None
    return None


def _A_kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m, k = x.shape
    y = _A_run(layer, x, m, n, k, state)
    if y is not None:
        return y
    if layer == "router":
        y = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        y += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return y
    return F.linear(x, state["w"][layer][:n])


# ---------------------------------------------------------------------------------------------
# v12 kernels (submission.py v12, names prefixed V_)

V_CUDA_SRC = r"""
#define LROWS_NT1_BF16_ONLY

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define FMT_RAW 0
#define FMT_C12 1
#define FMT_HILO 2
template<int FMT> struct UnitInfo;
template<> struct UnitInfo<FMT_RAW>  { static constexpr int BYTES = 2048; };
template<> struct UnitInfo<FMT_C12>  { static constexpr int BYTES = 1536; };
template<> struct UnitInfo<FMT_HILO> { static constexpr int BYTES = 4096; };

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g) : "memory");
}

// Decode k-step ks (0..3) of one 16x64 unit into mma A fragments (4 x bf16x2).
// FMT_C12 lane data: d[0] = low bytes of k-steps 0,1; d[1] = low bytes of k-steps 2,3; d[2] = nibble words.
template<int FMT>
__device__ __forceinline__ void decode_ks(const uint4* d, int ks, uint32_t* A, uint32_t* Alo) {
  if constexpr (FMT == FMT_RAW) {
    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
  } else if constexpr (FMT == FMT_HILO) {
    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
    Alo[0] = d[4 + ks].x; Alo[1] = d[4 + ks].y; Alo[2] = d[4 + ks].z; Alo[3] = d[4 + ks].w;
  } else {
    const uint4 lo = d[ks >> 1];
    uint32_t w0 = (ks & 1) ? lo.z : lo.x;
    uint32_t w1 = (ks & 1) ? lo.w : lo.y;
    uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;
    uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);
    uint32_t R = __funnelshift_l(N, N, 4);
    uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);
    A[0] = __byte_perm(w0, H0, 0x5140);
    A[1] = __byte_perm(w0, H0, 0x7362);
    A[2] = __byte_perm(w1, H1, 0x5140);
    A[3] = __byte_perm(w1, H1, 0x7362);
  }
}

// MMA over one unit's 4 k-steps: A fragments decoded, B fragments from x in shared memory (ldmatrix).
template<int NT, int FMT>
__device__ __forceinline__ void unit_mma(float (*acc)[4], const uint4* d, uint32_t xs_base, const uint32_t* loff, uint32_t kbyte) {
  uint32_t A[4][4], Alo[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ks++) decode_ks<FMT>(d, ks, A[ks], Alo[ks]);
  if constexpr (NT == 1) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint32_t b0, b1, b2, b3;
      ldsm4(xs_base + loff[0] + kbyte + h * 64, b0, b1, b2, b3);
      mma16816(acc[0], A[2 * h], b0, b1);
      mma16816(acc[0], A[2 * h + 1], b2, b3);
      if constexpr (FMT == FMT_HILO) {
        mma16816(acc[0], Alo[2 * h], b0, b1);
        mma16816(acc[0], Alo[2 * h + 1], b2, b3);
      }
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
#pragma unroll
      for (int pp = 0; pp < NT / 2; pp++) {
        uint32_t b0, b1, b2, b3;
        ldsm4(xs_base + loff[pp] + kbyte + ks * 32, b0, b1, b2, b3);
        mma16816(acc[2 * pp], A[ks], b0, b1);
        mma16816(acc[2 * pp + 1], A[ks], b2, b3);
        if constexpr (FMT == FMT_HILO) {
          mma16816(acc[2 * pp], Alo[ks], b0, b1);
          mma16816(acc[2 * pp + 1], Alo[ks], b2, b3);
        }
      }
    }
  }
}

// Per-lane ldmatrix row offsets into x staged as [token][k] rows of XS bytes; tokens >= m alias row 0.
template<int NT>
__device__ __forceinline__ void make_loff(uint32_t* loff, int lane, int m, int XS) {
  const int mi = lane >> 3, r = lane & 7;
  if constexpr (NT == 1) {
    int row = (r < m) ? r : 0;
    loff[0] = row * XS + mi * 16;
  } else {
#pragma unroll
    for (int pp = 0; pp < NT / 2; pp++) {
      int tok = (pp * 2 + (mi >> 1)) * 8 + r;
      int row = (tok < m) ? tok : 0;
      loff[pp] = row * XS + (mi & 1) * 16;
    }
  }
}

#include <algorithm>
// ---------------------------------------------------------------------------------------------
// Partial-tile helpers (lrows): a partial C12 tile holds PR < 16 rows; lanes with g < PR carry a0, a1, a4, a5.
// ---------------------------------------------------------------------------------------------
// Partial C12 unit decode: lane holds 16 low bytes (uint4: ks0..3 x {a0,a1,a4,a5}) and 16 nibbles (uint2).
__device__ __forceinline__ void decode_partial_c12(const uint4& lo, const uint2& nb, int ks, uint32_t* A) {
  uint32_t N = (ks < 2) ? nb.x : nb.y;
  uint32_t H = (ks & 1) ? lop_and_or(__funnelshift_l(N, N, 4), 0x87878787u, 0x38383838u) : lop_and_or(N, 0x87878787u, 0x38383838u);
  uint32_t lw = (ks == 0) ? lo.x : (ks == 1) ? lo.y : (ks == 2) ? lo.z : lo.w;
  A[0] = __byte_perm(lw, H, 0x5140);
  A[1] = 0u;
  A[2] = __byte_perm(lw, H, 0x7362);
  A[3] = 0u;
}

// MMA for k-steps (ks, ks+1) of one unit given A fragments A0 (ks) and A1 (ks+1); x via ldmatrix.
template<int NT>
__device__ __forceinline__ void mma_2ks(float (*acc)[4], const uint32_t* A0, const uint32_t* A1, uint32_t xs_base,
                                        const uint32_t* loff, uint32_t kbyte) {
  if constexpr (NT == 1) {
    uint32_t b0, b1, b2, b3;
    ldsm4(xs_base + loff[0] + kbyte, b0, b1, b2, b3);
    mma16816(acc[0], A0, b0, b1);
    mma16816(acc[0], A1, b2, b3);
  } else {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t* A = h ? A1 : A0;
#pragma unroll
      for (int pp = 0; pp < NT / 2; pp++) {
        uint32_t b0, b1, b2, b3;
        ldsm4(xs_base + loff[pp] + kbyte + h * 32, b0, b1, b2, b3);
        mma16816(acc[2 * pp], A, b0, b1);
        mma16816(acc[2 * pp + 1], A, b2, b3);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Global split-K kernel ("gsk"): one block = one 16-row tile x one k-chunk of 4*UPW units. All weight loads
// are issued at entry straight into registers; x chunk -> smem via cp.async; mma.sync; partials summed in
// smem (+ exception corrections), then red.global.add.v4.f32 into an FP32 workspace ws[m][n]; the last of
// the nkc blocks of a row tile (atomic counter) writes the output and re-zeroes ws/cnt for the next call.
// ws must be zero and cnt zero before the first call (allocated in prepare); every call leaves them zero.
// ---------------------------------------------------------------------------------------------
struct GParams {
  const uint8_t* w;
  const __nv_bfloat16* x;
  void* out;
  float* ws;
  int* cnt;
  const int* exc_ptr;
  const int4* exc;
  int ldx, ldo;
  int m, n, k;
  int kutot;
  int nkc;
  float scale;
  int accum;    // 1: out is FP32 (zeroed by the caller) and receives red.add partials directly; no ws/cnt
  int pdlw;     // accum mode: griddepcontrol.wait before the red.add (out zeroed by the preceding kernel)
};

template<int NT, int FMT, bool OUTF32, int NW, int UPW, int CL = 0>
__global__ void __launch_bounds__(NW * 32) gsk_kernel(const GParams p) {
  constexpr int UB = UnitInfo<FMT>::BYTES;
  constexpr int NPART = UB / 512;
  constexpr int KCH = NW * UPW * 64;
  constexpr int XS = KCH * 2 + 16;
  constexpr int MT = NT * 8;
  __shared__ __align__(16) uint8_t xs[MT * XS];
  __shared__ float slot[NW][MT][16];
  __shared__ float tot[MT][17];
  __shared__ int is_last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rt = blockIdx.x / p.nkc, kc = blockIdx.x - rt * p.nkc;
  const int m = p.m;
  const int kbase = kc * KCH;

  uint4 buf[UPW][NPART];
  {
    const uint8_t* q = p.w + ((size_t)rt * p.kutot + (size_t)kc * NW * UPW + warp * UPW) * UB + lane * 16;
#pragma unroll
    for (int u = 0; u < UPW; u++)
#pragma unroll
      for (int j = 0; j < NPART; j++) buf[u][j] = ldg_stream(q + u * UB + j * 512);
  }
  {
    const uint32_t xb = smem_u32(xs);
    constexpr int CPR = KCH / 8;
#ifndef GSK_STAGGER
    const int rot = 0;
#else
    const int rot = (int)((blockIdx.x * 37u) % (unsigned)CPR);
#endif
    for (int idx = tid; idx < m * CPR; idx += NW * 32) {
      int t = idx / CPR, c = idx - t * CPR;
      c += rot; if (c >= CPR) c -= CPR;
      cp_async16(xb + t * XS + c * 16, p.x + (size_t)t * p.ldx + kbase + c * 8);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
  }
  const int e0 = p.exc_ptr[rt], e1 = p.exc_ptr[rt + 1];
  int4 rec0 = make_int4(0, -1, 0, 0);
  if (warp == 0 && e0 + lane < e1) rec0 = p.exc[e0 + lane];
  __syncthreads();

  float acc[NT][4];
#pragma unroll
  for (int a = 0; a < NT; a++) { acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f; }
  const uint32_t xs_base = smem_u32(xs);
  uint32_t loff[(NT + 1) / 2];
  make_loff<NT>(loff, lane, m, XS);
#pragma unroll
  for (int u = 0; u < UPW; u++) unit_mma<NT, FMT>(acc, buf[u], xs_base, loff, (warp * UPW + u) * 128);
  {
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int a = 0; a < NT; a++) {
      int tok = a * 8 + 2 * t4;
      slot[warp][tok][g] = acc[a][0];
      slot[warp][tok + 1][g] = acc[a][1];
      slot[warp][tok][g + 8] = acc[a][2];
      slot[warp][tok + 1][g + 8] = acc[a][3];
    }
  }
  __syncthreads();
  for (int idx = tid; idx < m * 16; idx += NW * 32) {
    int t = idx >> 4, r = idx & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) v += slot[w][t][r];
    tot[t][r] = v;
  }
  __syncthreads();
  if (warp == 0 && e1 > e0) {
    for (int eb = e0; eb < e1; eb += 32) {
      int4 rec = rec0;
      if (eb != e0) { rec = make_int4(0, -1, 0, 0); if (eb + lane < e1) rec = p.exc[eb + lane]; }
      const int cnt = min(32, e1 - eb);
      for (int j = 0; j < cnt; j++) {
        int rx = __shfl_sync(0xffffffffu, rec.x, j);
        int ry = __shfl_sync(0xffffffffu, rec.y, j);
        int rz = __shfl_sync(0xffffffffu, rec.z, j);
        int rw = __shfl_sync(0xffffffffu, rec.w, j);
        int col = ry - kbase;
        if (col >= 0 && col < KCH) {
          const float v1 = __int_as_float(rz), v2 = __int_as_float(rw);
          for (int t = lane; t < m; t += 32) {
            float xv = __bfloat162float(*(const __nv_bfloat16*)(xs + t * XS + col * 2));
            float c = tot[t][rx - rt * 16];
            c = fmaf(xv, v1, c);
            tot[t][rx - rt * 16] = fmaf(xv, v2, c);
          }
        }
      }
    }
    __syncwarp();
  }
  __syncthreads();
  const int nrow0 = rt * 16;
  if constexpr (CL > 0) {
    // the nkc == CL k-chunks of this row tile form a cluster: every rank writes its partial into rank 0's smem,
    // one cluster barrier, rank 0 sums and stores (no zeroing, no global atomics)
    __shared__ __align__(16) float recv[CL][MT][16];
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    for (int idx = tid; idx < m * 4; idx += NW * 32) {
      const int t = idx >> 2, r4 = (idx & 3) * 4;
      const uint32_t la = smem_u32(&recv[rank][t][r4]);
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(0u));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(ra), "f"(tot[t][r4]), "f"(tot[t][r4 + 1]),
                   "f"(tot[t][r4 + 2]), "f"(tot[t][r4 + 3]) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0) {
      for (int idx = tid; idx < m * 16; idx += NW * 32) {
        const int t = idx >> 4, r = idx & 15;
        float v = 0.f;
#pragma unroll
        for (int c = 0; c < CL; c++) v += recv[c][t][r];
        if (nrow0 + r < p.n) {
          v *= p.scale;
          if constexpr (OUTF32) ((float*)p.out)[(size_t)t * p.ldo + nrow0 + r] = v;
          else ((__nv_bfloat16*)p.out)[(size_t)t * p.ldo + nrow0 + r] = __float2bfloat16_rn(v);
        }
      }
    }
    return;
  }
  if (p.nkc == 1) {
    for (int idx = tid; idx < m * 16; idx += NW * 32) {
      int t = idx >> 4, r = idx & 15;
      if (nrow0 + r < p.n) {
        float v = tot[t][r] * p.scale;
        if constexpr (OUTF32) ((float*)p.out)[(size_t)t * p.ldo + nrow0 + r] = v;
        else ((__nv_bfloat16*)p.out)[(size_t)t * p.ldo + nrow0 + r] = __float2bfloat16_rn(v);
      }
    }
    return;
  }
  if (p.accum) {
    if (p.pdlw) asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int idx = tid; idx < m * 4; idx += NW * 32) {
      int t = idx >> 2, r4 = (idx & 3) * 4;
      float* dst = (float*)p.out + (size_t)t * p.ldo + nrow0 + r4;
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(tot[t][r4] * p.scale), "f"(tot[t][r4 + 1] * p.scale), "f"(tot[t][r4 + 2] * p.scale), "f"(tot[t][r4 + 3] * p.scale) : "memory");
    }
    return;
  }
  for (int idx = tid; idx < m * 4; idx += NW * 32) {
    int t = idx >> 2, r4 = (idx & 3) * 4;
    float* dst = p.ws + (size_t)t * p.n + nrow0 + r4;
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(tot[t][r4]), "f"(tot[t][r4 + 1]), "f"(tot[t][r4 + 2]), "f"(tot[t][r4 + 3]) : "memory");
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    int old = atomicAdd(&p.cnt[rt], 1);
    is_last = (old == p.nkc - 1);
  }
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  for (int idx = tid; idx < m * 16; idx += NW * 32) {
    int t = idx >> 4, r = idx & 15;
    float* src = p.ws + (size_t)t * p.n + nrow0 + r;
    float v = __ldcg(src) * p.scale;
    __stcg(src, 0.f);
    if (nrow0 + r < p.n) {
      if constexpr (OUTF32) ((float*)p.out)[(size_t)t * p.ldo + nrow0 + r] = v;
      else ((__nv_bfloat16*)p.out)[(size_t)t * p.ldo + nrow0 + r] = __float2bfloat16_rn(v);
    }
  }
  if (tid == 0) p.cnt[rt] = 0;
}

template<int NT, int FMT, bool OUTF32, int UPW, int CL>
void launch_gsk_cl(const GParams& p, int grid, cudaStream_t st) {
  auto kern = gsk_kernel<NT, FMT, OUTF32, 4, UPW, CL>;
  if (CL > 8) {
    cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    TORCH_CHECK(e0 == cudaSuccess, "gsk cluster attr: ", cudaGetErrorString(e0));
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
  TORCH_CHECK(e == cudaSuccess, "gsk cluster launch: ", cudaGetErrorString(e));
}

template<int NT, int FMT, bool OUTF32, int UPW>
void launch_gsk(const GParams& p, int grid, cudaStream_t st) {
  if (p.accum == 3) {
    // cluster-reduce mode (zero-free store): built for C12 weights with UPW 2 only
    if constexpr (FMT == FMT_C12 && UPW == 2) {
      if (p.nkc == 8) launch_gsk_cl<NT, FMT, OUTF32, UPW, 8>(p, grid, st);
      else if (p.nkc == 16) launch_gsk_cl<NT, FMT, OUTF32, UPW, 16>(p, grid, st);
      else if (p.nkc == 4) launch_gsk_cl<NT, FMT, OUTF32, UPW, 4>(p, grid, st);
      else if (p.nkc == 2) launch_gsk_cl<NT, FMT, OUTF32, UPW, 2>(p, grid, st);
      else TORCH_CHECK(false, "gsk cluster mode needs nkc in {2, 4, 8, 16}");
    } else {
      TORCH_CHECK(false, "gsk cluster mode: C12 weights, upw 2 only");
    }
    return;
  }
  if (p.pdlw) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, gsk_kernel<NT, FMT, OUTF32, 4, UPW>, p);
    TORCH_CHECK(e == cudaSuccess, "gsk launch: ", cudaGetErrorString(e));
    return;
  }
  gsk_kernel<NT, FMT, OUTF32, 4, UPW><<<grid, 128, 0, st>>>(p);
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "gsk launch: ", cudaGetErrorString(e));
}

void gsk(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
         torch::Tensor exc_ptr, torch::Tensor exc, int64_t n, int64_t k, int64_t fmt, double scale, int64_t upw, int64_t accum) {
  GParams p;
  p.accum = accum == 3 ? 3 : accum ? 1 : 0;
  p.pdlw = accum == 2 ? 1 : 0;
  p.w = (const uint8_t*)w.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.out = out.data_ptr();
  p.ws = ws.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.exc_ptr = exc_ptr.data_ptr<int>();
  p.exc = (const int4*)exc.data_ptr();
  p.ldx = x.stride(0); p.ldo = out.stride(0);
  p.m = x.size(0); p.n = n; p.k = k;
  p.kutot = (k + 63) / 64;
  TORCH_CHECK(p.kutot % (4 * upw) == 0, "gsk: k units not divisible");
  p.nkc = p.kutot / (4 * upw);
  p.scale = (float)scale;
  TORCH_CHECK(p.m <= 32, "gsk: m > 32");
  TORCH_CHECK(ws.numel() >= (int64_t)p.m * n, "gsk: ws too small");
  const int grid = ((n + 15) / 16) * p.nkc;
  const int nt = p.m <= 8 ? 1 : p.m <= 16 ? 2 : 4;
  auto st = c10::cuda::getCurrentCUDAStream();
  const bool f32 = out.scalar_type() == torch::kFloat32;
  if (fmt == FMT_HILO && f32) {
    if (upw == 2) {
      if (nt == 1) launch_gsk<1, FMT_HILO, true, 2>(p, grid, st);
      else if (nt == 2) launch_gsk<2, FMT_HILO, true, 2>(p, grid, st);
      else launch_gsk<4, FMT_HILO, true, 2>(p, grid, st);
    } else {
      TORCH_CHECK(upw == 4, "gsk hilo: upw 2 or 4");
      if (nt == 1) launch_gsk<1, FMT_HILO, true, 4>(p, grid, st);
      else if (nt == 2) launch_gsk<2, FMT_HILO, true, 4>(p, grid, st);
      else launch_gsk<4, FMT_HILO, true, 4>(p, grid, st);
    }
  } else if (fmt == FMT_C12 && !f32) {
    #define GSK_C12(UPWV) \
      if (nt == 1) launch_gsk<1, FMT_C12, false, UPWV>(p, grid, st); \
      else if (nt == 2) launch_gsk<2, FMT_C12, false, UPWV>(p, grid, st); \
      else launch_gsk<4, FMT_C12, false, UPWV>(p, grid, st);
    if (upw == 1) { GSK_C12(1) } else if (upw == 2) { GSK_C12(2) } else { TORCH_CHECK(upw == 4, "gsk c12 upw"); GSK_C12(4) }
  } else {
    TORCH_CHECK(false, "gsk: unsupported fmt/out");
  }
}

// ---------------------------------------------------------------------------------------------
// "lrows": LDG-streamed rows kernel. Same packing as kern_rows (CTA b owns RB rows = FT full 16-row tiles +
// a PR-row partial tile over the full k range, region order [k-unit][tile]). 16 warps; warp w streams a fixed
// (tile, k-unit range) assignment with a register prefetch pipeline of LP units (all issued at entry); x is
// staged once with cp.async (issued before the weight loads); warp 16 prefetches exception records and
// accumulates corrections; epilogue sums warp partials (plain smem stores, no atomics) and stores.
// ---------------------------------------------------------------------------------------------
#define LR_NW 16
#define LR_LP 4
#define LR_EXC 256
struct LrParams {
  const uint8_t* w;
  const __nv_bfloat16* x;
  void* out;
  const int* exc_ptr;
  const int4* exc;
  const int* wmap;          // [16][4]: tile, k-unit begin, k-unit end, slot (per warp)
  int ldx, ldo, m, n, k;
  int RB, FT, PR, kutot;
  long long region_bytes;
  int ku_bytes;
  float scale;
  int accum;
};

// FT full tiles + PT (0/1) partial tile per CTA; every warp takes an equal k-unit range and processes all tiles
// of each k-unit; LP k-units of prefetch in registers.
template<int NT, bool OUTF32, int FT, int PT, int LP, int MC = 0>
__global__ void __launch_bounds__((LR_NW + 1) * 32, 1) lrows_kernel(const LrParams p) {
  constexpr int T = FT + PT;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int m = p.m, RB = p.RB, PR = p.PR;
  const int XS = p.k * 2 + 16;
  uint8_t* xs = smem;
  float* slot = (float*)(smem + (((size_t)m * XS + 127) & ~(size_t)127));      // [LR_NW][T][NT*8][16]
  float* corr = slot + LR_NW * T * NT * 8 * 16;
  float* corr2 = corr + ((m * RB + 3) & ~3);
  int4* excs = (int4*)(corr2 + ((m * RB + 3) & ~3));
  __shared__ __align__(8) uint64_t xall;
  __shared__ __align__(8) uint64_t xbar[MC ? LR_NW : 1];
  const int r0 = blockIdx.x * RB;
  const uint8_t* region = p.w + (size_t)blockIdx.x * (size_t)p.region_bytes;
  const size_t ku_bytes = (size_t)p.ku_bytes;
  if (tid == 0) {
    mbar_init(&xall, LR_NW);
    if constexpr (MC) {
      // MC: the CTA pair (2i, 2i+1) shares x: warp w's slice is loaded once, by rank (w & 1), multicast to both
      for (int w = 0; w < LR_NW; w++) {
        mbar_init(&xbar[w], 1);
        const int b0 = p.kutot * w / LR_NW, b1 = p.kutot * (w + 1) / LR_NW;
        mbar_expect(&xbar[w], (uint32_t)(m * (b1 - b0) * 128));
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  float e_scale; int e_ldo, e_n, e_accum; unsigned long long e_out;
  asm volatile("mov.b32 %0, %1;" : "=f"(e_scale) : "f"(p.scale));
  asm volatile("mov.b32 %0, %1;" : "=r"(e_ldo) : "r"(p.ldo));
  asm volatile("mov.b32 %0, %1;" : "=r"(e_n) : "r"(p.n));
  asm volatile("mov.b32 %0, %1;" : "=r"(e_accum) : "r"(p.accum));
  asm volatile("mov.b64 %0, %1;" : "=l"(e_out) : "l"((unsigned long long)p.out));
#ifndef LR_STAGGER
  const int wr = warp;
#else
  const int wr = (warp + blockIdx.x) % LR_NW;     // optional stagger (measured neutral)
#endif
  const int kb = p.kutot * wr / LR_NW, ke = p.kutot * (wr + 1) / LR_NW;
  if (!MC && warp < LR_NW) {
    // this warp's x slice: tokens [0, m) x k-units [kb, ke)
    const uint32_t xb = smem_u32(xs);
    const int cpr = (ke - kb) * 8;              // 16-byte chunks per token row
    for (int idx = lane; idx < m * cpr; idx += 32) {
      const int t = idx / cpr, c = idx - t * cpr;
      cp_async16(xb + t * XS + kb * 128 + c * 16, p.x + (size_t)t * p.ldx + kb * 64 + c * 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  const bool act = (lane >> 2) < PR;
  // prefetch buffers: per k-unit, FT full units (3 uint4) + partial (uint4 + uint2)
  uint4 fb[LP][FT > 0 ? FT : 1][3];
  uint4 pb[LP][2];
  auto load_ku = [&](int slot_i, int ku) {
    const uint8_t* base = region + (size_t)ku * ku_bytes;
#pragma unroll
    for (int t = 0; t < FT; t++) {
      const uint4* s = (const uint4*)(base + (size_t)t * 1536) + lane;
      fb[slot_i][t][0] = ldg_stream(s); fb[slot_i][t][1] = ldg_stream(s + 32); fb[slot_i][t][2] = ldg_stream(s + 64);
    }
    if constexpr (PT) {
      if (act) {
        const uint8_t* ub = base + (size_t)FT * 1536;
        pb[slot_i][0] = ldg_stream((const uint4*)ub + lane);
        const uint2 nb = *(const uint2*)(ub + PR * 64 + lane * 8);
        pb[slot_i][1] = make_uint4(nb.x, nb.y, 0u, 0u);
      } else {
        pb[slot_i][0] = make_uint4(0, 0, 0, 0); pb[slot_i][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  if (warp < LR_NW) {
#pragma unroll
    for (int j = 0; j < LP; j++) if (kb + j < ke) load_ku(j, kb + j);
  }
  if constexpr (MC) {
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    // all threads of both CTAs: the partner's barriers are initialised before any multicast signals them
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp < LR_NW && (uint32_t)(warp & 1) == rank && lane == 0) {
      const uint32_t xb = smem_u32(xs), mb = smem_u32(&xbar[warp]);
      const uint16_t mask = 3;
      for (int t = 0; t < m; t++) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                     :: "r"(xb + t * XS + kb * 128), "l"(p.x + (size_t)t * p.ldx + kb * 64), "r"((ke - kb) * 128), "r"(mb), "h"(mask)
                     : "memory");
      }
    }
  }
  const int e0 = p.exc_ptr[blockIdx.x], e1 = p.exc_ptr[blockIdx.x + 1];
  if (warp == LR_NW) {
    for (int e = e0 + lane; e < min(e1, e0 + LR_EXC); e += 32) excs[e - e0] = p.exc[e];
    for (int idx = lane; idx < m * RB; idx += 32) { corr[idx] = 0.f; corr2[idx] = 0.f; }
    __syncwarp();
    if constexpr (MC) { for (int w = 0; w < LR_NW; w++) mbar_wait(&xbar[w], 0); }
    else mbar_wait(&xall, 0);
    for (int eb = e0; eb < e1; eb += 32) {
      int4 rec = make_int4(0, 0, 0, 0);
      if (eb + lane < e1) rec = (eb + lane - e0 < LR_EXC) ? excs[eb + lane - e0] : p.exc[eb + lane];
      const int cnt = min(32, e1 - eb);
      for (int j = 0; j < cnt; j++) {
        const int rx = __shfl_sync(0xffffffffu, rec.x, j), ry = __shfl_sync(0xffffffffu, rec.y, j);
        const float v1 = __int_as_float(__shfl_sync(0xffffffffu, rec.z, j)), v2 = __int_as_float(__shfl_sync(0xffffffffu, rec.w, j));
        const int row = rx - r0;
        for (int t = lane; t < m; t += 32) {
          const float xv = __bfloat162float(*(const __nv_bfloat16*)(xs + t * XS + ry * 2));
          corr[t * RB + row] = fmaf(xv, v1, corr[t * RB + row]);
          if (v2 != 0.f) corr2[t * RB + row] = fmaf(xv, v2, corr2[t * RB + row]);
        }
      }
    }
  } else {
    if constexpr (MC) {
      mbar_wait(&xbar[warp], 0);
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncwarp();
      if (lane == 0) mbar_arrive(&xall);
    }
    const uint32_t xs_base = smem_u32(xs);
    uint32_t loff[(NT + 1) / 2];
    make_loff<NT>(loff, lane, m, XS);
    float acc[T][NT][4];
#pragma unroll
    for (int t = 0; t < T; t++)
#pragma unroll
      for (int a = 0; a < NT; a++) { acc[t][a][0] = acc[t][a][1] = acc[t][a][2] = acc[t][a][3] = 0.f; }
    for (int ku = kb; ku < ke; ku += LP) {
#pragma unroll
      for (int j = 0; j < LP; j++) {
        const int u = ku + j;
        if (u < ke) {
          uint4 cf[FT > 0 ? FT : 1][3];
          uint4 cp0 = pb[j][0], cp1 = pb[j][1];
#pragma unroll
          for (int t = 0; t < FT; t++) { cf[t][0] = fb[j][t][0]; cf[t][1] = fb[j][t][1]; cf[t][2] = fb[j][t][2]; }
          if (u + LP < ke) load_ku(j, u + LP);
#pragma unroll
          for (int t = 0; t < FT; t++) unit_mma<NT, FMT_C12>(acc[t], cf[t], xs_base, loff, u * 128);
          if constexpr (PT) {
            const uint2 nb = make_uint2(cp1.x, cp1.y);
#pragma unroll
            for (int h = 0; h < 2; h++) {
              uint32_t A0[4], A1[4];
              decode_partial_c12(cp0, nb, 2 * h, A0);
              decode_partial_c12(cp0, nb, 2 * h + 1, A1);
              if (!act) { A0[0] = A0[2] = A1[0] = A1[2] = 0u; }
              mma_2ks<NT>(acc[FT], A0, A1, xs_base, loff, u * 128 + h * 64);
            }
          }
        }
      }
    }
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int t = 0; t < T; t++) {
      float* sp = slot + (warp * T + t) * (NT * 8 * 16);
#pragma unroll
      for (int a = 0; a < NT; a++) {
        const int tok = a * 8 + 2 * t4;
        sp[tok * 16 + g] = acc[t][a][0];
        sp[(tok + 1) * 16 + g] = acc[t][a][1];
        sp[tok * 16 + g + 8] = acc[t][a][2];
        sp[(tok + 1) * 16 + g + 8] = acc[t][a][3];
      }
    }
  }
  __syncthreads();
  const int nq = (RB + 3) >> 2;
  void* const outp = (void*)e_out;
  for (int idx = tid; idx < m * nq; idx += (LR_NW + 1) * 32) {
    const int t = idx / nq, r = (idx - t * nq) * 4;
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int rc = min(r + e, RB - 1);
      const int tl = rc >> 4, ri = rc & 15;
      const float* sp = slot + tl * (NT * 8 * 16) + t * 16 + ri;
      float s0 = corr[t * RB + rc], s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
      for (int w = 0; w < LR_NW; w += 4) {
        s0 += sp[(w + 0) * T * (NT * 8 * 16)];
        s1 += sp[(w + 1) * T * (NT * 8 * 16)];
        s2 += sp[(w + 2) * T * (NT * 8 * 16)];
        s3 += sp[(w + 3) * T * (NT * 8 * 16)];
      }
      v[e] = (((s0 + s1) + (s2 + s3)) + corr2[t * RB + rc]) * e_scale;
    }
    const int ncol = r0 + r;
    if (ncol + 3 < e_n && r + 3 < RB && (ncol & 3) == 0 && (e_ldo & 3) == 0) {
      if (e_accum) {
        float* dst = (float*)outp + (size_t)t * e_ldo + ncol;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
      } else if constexpr (OUTF32) {
        *(float4*)((float*)outp + (size_t)t * e_ldo + ncol) = make_float4(v[0], v[1], v[2], v[3]);
      } else {
        __nv_bfloat162 a2 = __floats2bfloat162_rn(v[0], v[1]), b2 = __floats2bfloat162_rn(v[2], v[3]);
        uint2 pk; pk.x = *(uint32_t*)&a2; pk.y = *(uint32_t*)&b2;
        *(uint2*)((__nv_bfloat16*)outp + (size_t)t * e_ldo + ncol) = pk;
      }
    } else {
#pragma unroll
      for (int e = 0; e < 4; e++) {
        if (r + e < RB && ncol + e < e_n) {
          if (e_accum) atomicAdd((float*)outp + (size_t)t * e_ldo + ncol + e, v[e]);
          else if constexpr (OUTF32) ((float*)outp)[(size_t)t * e_ldo + ncol + e] = v[e];
          else ((__nv_bfloat16*)outp)[(size_t)t * e_ldo + ncol + e] = __float2bfloat16_rn(v[e]);
        }
      }
    }
  }
}

template<int NT, bool OUTF32, int FT, int PT, int LP, int MC = 0>
void launch_lrows(const LrParams& p, int grid, size_t smem, cudaStream_t st) {
  auto kern = lrows_kernel<NT, OUTF32, FT, PT, LP, MC>;
  cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  TORCH_CHECK(e0 == cudaSuccess, "lrows smem attr: ", cudaGetErrorString(e0), " smem=", smem);
  if constexpr (MC) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3((LR_NW + 1) * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kern, p);
    TORCH_CHECK(e == cudaSuccess, "lrows mc launch: ", cudaGetErrorString(e));
    return;
  }
  kern<<<grid, (LR_NW + 1) * 32, smem, st>>>(p);
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "lrows launch: ", cudaGetErrorString(e));
}

// lp: weight units in flight per warp (0 = default for the layout); LP variants exist per layout as listed.
template<int NT, bool OUTF32>
void lrows_dispatch(const LrParams& p, int grid, size_t smem, cudaStream_t st, int lp) {
  const int FT = p.FT, PT = p.PR > 0;
  if (lp == 100) {     // multicast pair (x loaded once per CTA pair), default LP per layout
    TORCH_CHECK(grid % 2 == 0, "lrows mc: even grid");
    if (FT == 1 && PT) launch_lrows<NT, OUTF32, 1, 1, 2, 1>(p, grid, smem, st);
    else if (FT == 2 && !PT) launch_lrows<NT, OUTF32, 2, 0, 2, 1>(p, grid, smem, st);
    else if (FT == 0 && PT) launch_lrows<NT, OUTF32, 0, 1, 4, 1>(p, grid, smem, st);
    else TORCH_CHECK(false, "lrows mc: unsupported tile layout");
    return;
  }
  if (FT == 1 && PT) { if (lp == 4) launch_lrows<NT, OUTF32, 1, 1, 4>(p, grid, smem, st); else launch_lrows<NT, OUTF32, 1, 1, 2>(p, grid, smem, st); }
  else if (FT == 2 && !PT) { if (lp == 3) launch_lrows<NT, OUTF32, 2, 0, 3>(p, grid, smem, st); else launch_lrows<NT, OUTF32, 2, 0, 2>(p, grid, smem, st); }
  else if (FT == 4 && !PT) launch_lrows<NT, OUTF32, 4, 0, 1>(p, grid, smem, st);
  else if (FT == 0 && PT) { if (lp == 8) launch_lrows<NT, OUTF32, 0, 1, 8>(p, grid, smem, st); else launch_lrows<NT, OUTF32, 0, 1, 4>(p, grid, smem, st); }
  else TORCH_CHECK(false, "lrows: unsupported tile layout");
}

void skinny_lrows(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc, torch::Tensor wmap,
                  int64_t n, int64_t k, int64_t RB, int64_t FT, int64_t PR, double scale, int64_t accum, int64_t lp) {
  LrParams p;
  p.w = (const uint8_t*)w.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.out = out.data_ptr();
  p.exc_ptr = exc_ptr.data_ptr<int>();
  p.exc = (const int4*)exc.data_ptr();
  p.wmap = wmap.data_ptr<int>();
  p.ldx = x.stride(0); p.ldo = out.stride(0); p.m = x.size(0); p.n = n; p.k = k;
  p.RB = RB; p.FT = FT; p.PR = PR; p.kutot = k / 64;
  p.ku_bytes = (int)(FT * 1536 + PR * 96);
  p.region_bytes = (long long)p.kutot * p.ku_bytes;
  p.scale = (float)scale; p.accum = accum;
  TORCH_CHECK(p.m <= 32, "lrows: m <= 32");
  TORCH_CHECK(lp != 100 || ((((uintptr_t)x.data_ptr()) & 15) == 0 && (p.ldx % 8) == 0), "lrows mc: x must be 16-byte aligned");
  const int nt = p.m <= 8 ? 1 : p.m <= 16 ? 2 : 4;
  const int T = (int)FT + (PR > 0);
  const size_t smem = (((size_t)p.m * (k * 2 + 16) + 127) & ~(size_t)127) + (size_t)LR_NW * T * nt * 8 * 16 * 4 +
                      (((size_t)p.m * RB + 3) & ~(size_t)3) * 8 + LR_EXC * 16;
  const int grid = (n + RB - 1) / RB;
  auto st = c10::cuda::getCurrentCUDAStream();
  const bool f32 = out.scalar_type() == torch::kFloat32;
#ifndef LROWS_NT1_BF16_ONLY
  if (nt == 1) { if (f32) lrows_dispatch<1, true>(p, grid, smem, st, (int)lp); else lrows_dispatch<1, false>(p, grid, smem, st, (int)lp); }
  else if (nt == 2) { if (f32) lrows_dispatch<2, true>(p, grid, smem, st, (int)lp); else lrows_dispatch<2, false>(p, grid, smem, st, (int)lp); }
  else { if (f32) lrows_dispatch<4, true>(p, grid, smem, st, (int)lp); else lrows_dispatch<4, false>(p, grid, smem, st, (int)lp); }
#else
  TORCH_CHECK(nt == 1 && !f32, "lrows: this build has m <= 8 BF16 only");
  lrows_dispatch<1, false>(p, grid, smem, st, (int)lp);
#endif
}

// generated: wgmma SS (A and B from shared memory descriptors), bf16 -> f32, K-major both
__device__ __forceinline__ void wgmma_ss_n64(float* d, uint64_t adesc, uint64_t bdesc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_ss_n128(float* d, uint64_t adesc, uint64_t bdesc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_ss_n256(float* d, uint64_t adesc, uint64_t bdesc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(adesc), "l"(bdesc), "r"(scale_d));
}

#include <algorithm>
// ---------------------------------------------------------------------------------------------
// "rtk": router split-K GEMM on wgmma for m > 32 tokens. FP32 out[m, n] += x[m, k] @ (Whi + Wlo)[n, k]^T over
// the CTA's k range; the caller zeroes out (memset node). Grid (n/64 row blocks * P k-splits, token blocks).
// CTA = one consumer warpgroup (64 W rows x N tokens, N in {64,128,256}) + one TMA producer warp. The CTA's whole
// k range (KU k-units) is loaded at once: W hi/lo tiles are pre-swizzled 8 KB images (1D bulk copies, 16 KB per
// k-unit, contiguous per CTA), x tiles come by a 2D tensor map with 128B swizzle (rows >= m are zero-filled).
// wgmma m64nNk16 SS mode, two wgmmas (hi, lo) per k16 step into one FP32 accumulator; the epilogue stages the
// partial in shared memory and red.add.v4's it into out.
// pdl=1: W copies are issued before griddepcontrol.wait, x copies after it.
// ---------------------------------------------------------------------------------------------
#include <cudaTypedefs.h>
#include <cuda.h>
#ifndef WG_HELPERS
#define WG_HELPERS
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_regs(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ uint64_t gmma_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t swz) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFFu) >> 4);
  d |= (uint64_t)((lbo & 0x3FFFFu) >> 4) << 16;
  d |= (uint64_t)((sbo & 0x3FFFFu) >> 4) << 32;
  d |= (uint64_t)swz << 62;
  return d;
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(smem_u32(dst)), "l"((unsigned long long)tmap), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
#endif

struct RtkParams {
  const uint8_t* w;     // [n/64][k/64][hi 8 KB | lo 8 KB], pre-swizzled
  float* out;
  int ldo, m, n, kutot, KU, P, tb, pdl;
  int dbg;
};
// v3: one token block of NH tokens per CTA (token blocks on grid.y), NS-stage ring over the CTA's KU k-units,
// staged (XOR-swizzled) epilogue. CL = 2: CTAs (rb, 2i) and (rb, 2i+1) form a cluster; each pushes the half of its
// partial that the other reduces (bulk smem -> DSMEM copy, mbarrier complete_tx), so each pair red.adds one partial.
__device__ __forceinline__ uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa_shared(uint32_t a, uint32_t rank) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d;
}
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

template<int NH, int NS, int CL>
__global__ void __launch_bounds__(160, 1) rtk3_kernel(const __grid_constant__ CUtensorMap tmx, const RtkParams p) {
  constexpr int WB = 64 * 128;
  constexpr int XB = NH * 128;
  constexpr int STAGE = 2 * WB + XB;
  constexpr int HALF = NH / 2 * 256;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const int KU = p.KU;
  uint8_t* recv = smem + (size_t)NS * STAGE;
  uint64_t* full = (uint64_t*)(recv + (CL == 2 ? HALF : 0));
  uint64_t* empty = full + NS;
  uint64_t* rbar = empty + NS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x / p.P, sp = blockIdx.x - rb * p.P;
  const int row0 = rb * 64, ku0 = sp * KU, tok0 = blockIdx.y * NH;
  if (tid == 0) {
    for (int s = 0; s < NS; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }
    mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (CL == 2) mbar_expect(rbar, (uint32_t)HALF);
  }
  __syncthreads();
  if (CL == 2) cluster_arrive_relaxed();
  if (warp == 4) {
    if (lane == 0) {
      const uint8_t* wsrc = p.w + ((size_t)rb * p.kutot + ku0) * (2 * WB);
      if (p.pdl == 1) {
        const int pre = KU < NS ? KU : NS;
        for (int s = 0; s < pre; s++) {
          mbar_expect(&full[s], (uint32_t)STAGE);
          tma_load(smem + (size_t)s * STAGE, wsrc + (size_t)s * (2 * WB), 2 * WB, &full[s]);
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int s = 0; s < pre; s++) tma_load_2d(smem + (size_t)s * STAGE + 2 * WB, &tmx, (ku0 + s) * 64, tok0, &full[s]);
        for (int s = pre; s < KU; s++) {
          const int sl = s % NS;
          mbar_wait(&empty[sl], ((s / NS) - 1) & 1);
          mbar_expect(&full[sl], (uint32_t)STAGE);
          tma_load(smem + (size_t)sl * STAGE, wsrc + (size_t)s * (2 * WB), 2 * WB, &full[sl]);
          tma_load_2d(smem + (size_t)sl * STAGE + 2 * WB, &tmx, (ku0 + s) * 64, tok0, &full[sl]);
        }
      } else {
        for (int s = 0; s < KU; s++) {
          const int sl = s % NS;
          if (s >= NS) mbar_wait(&empty[sl], ((s / NS) - 1) & 1);
          mbar_expect(&full[sl], (uint32_t)STAGE);
          tma_load(smem + (size_t)sl * STAGE, wsrc + (size_t)s * (2 * WB), 2 * WB, &full[sl]);
          tma_load_2d(smem + (size_t)sl * STAGE + 2 * WB, &tmx, (ku0 + s) * 64, tok0, &full[sl]);
        }
      }
    }
    if (CL == 2) cluster_wait();
    return;
  }
  float acc[NH / 2];
#pragma unroll
  for (int i = 0; i < NH / 2; i++) acc[i] = 0.f;
  for (int s = 0; s < KU; s++) {
    const int sl = s % NS;
    mbar_wait(&full[sl], (s / NS) & 1);
    const uint32_t sa = smem_u32(smem + (size_t)sl * STAGE);
    const uint32_t sb = sa + 2 * WB;
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      const uint64_t bd = gmma_desc(sb + ks * 32, 16, 1024, 1);
      const uint64_t ah = gmma_desc(sa + ks * 32, 16, 1024, 1);
      const uint64_t al = gmma_desc(sa + WB + ks * 32, 16, 1024, 1);
      if constexpr (NH == 64) { wgmma_ss_n64(acc, ah, bd, 1); wgmma_ss_n64(acc, al, bd, 1); }
      else { wgmma_ss_n128(acc, ah, bd, 1); wgmma_ss_n128(acc, al, bd, 1); }
    }
    wg_commit();
    if (KU > NS) {
      wg_wait<1>();
      if (s > 0 && lane == 0) mbar_arrive(&empty[(s - 1) % NS]);
    }
  }
  wg_wait<0>();
  fence_regs<NH / 2>(acc);
  if (p.pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("bar.sync 1, 128;" ::: "memory");
  float* tile = (float*)smem;
  const int g = lane >> 2, t4 = lane & 3;
  const int ra = 16 * warp + g, rbb = ra + 8;
  const int sw = t4 << 3;
#pragma unroll
  for (int j = 0; j < NH / 8; j++) {
    const int tok = 8 * j + 2 * t4;
    tile[tok * 64 + (ra ^ sw)] = acc[4 * j];
    tile[(tok + 1) * 64 + (ra ^ sw)] = acc[4 * j + 1];
    tile[tok * 64 + (rbb ^ sw)] = acc[4 * j + 2];
    tile[(tok + 1) * 64 + (rbb ^ sw)] = acc[4 * j + 3];
  }
  if (CL == 2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, 128;" ::: "memory");
  const int mloc = min(p.m - tok0, NH);
  int tb0 = 0, tb1 = mloc;
  const float* rv = nullptr;
  if constexpr (CL == 2) {
    const uint32_t rank = cluster_rank(), other = rank ^ 1u;
    cluster_wait();
    if (tid == 0) {
      const uint32_t src = smem_u32(smem) + other * HALF;
      const uint32_t dst = mapa_shared(smem_u32(recv), other);
      const uint32_t mb = mapa_shared(smem_u32(rbar), other);
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(dst), "r"(src), "r"((uint32_t)HALF), "r"(mb) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
    mbar_wait(rbar, 0);
    tb0 = rank * (NH / 2);
    tb1 = min(mloc, tb0 + NH / 2);
    rv = (const float*)recv - tb0 * 64;
  }
  if (p.pdl == 2) asm volatile("griddepcontrol.wait;" ::: "memory");
  for (int idx = tid + tb0 * 16; idx < tb1 * 16; idx += 128) {
    const int t = idx >> 4, r = (idx & 15) * 4;
    const int c = t * 64 + (r ^ (((t >> 1) & 3) << 3));
    float4 v = *(const float4*)&tile[c];
    if constexpr (CL == 2) {
      const float4 u = *(const float4*)&rv[c];
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    float* dst = p.out + (size_t)(tok0 + t) * p.ldo + row0 + r;
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
  }
  if constexpr (CL == 2) {
    if (tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode_rtk = nullptr;
static void rtk_make_tmap(CUtensorMap* tm, const void* ptr, int rows, int cols, int ld, int boxRows) {
  if (!g_encode_rtk) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode_rtk, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode_rtk != nullptr, "no cuTensorMapEncodeTiled");
  }
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)ld * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)boxRows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode_rtk(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
}

int64_t rtk3_smem_bytes(int64_t NH, int64_t NS, int64_t CL) {
  const size_t stage = 2 * 64 * 128 + NH * 128;
  return (int64_t)(NS * stage + (CL == 2 ? NH / 2 * 256 : 0) + (2 * NS + 1) * 8 + 1024 + 64);
}

template<int NH, int NS, int CL>
void launch_rtk3(const CUtensorMap& tx, const RtkParams& p, int grid, int gy, cudaStream_t st) {
  const size_t smem = (size_t)rtk3_smem_bytes(NH, NS, CL);
  auto kern = rtk3_kernel<NH, NS, CL>;
  cudaError_t e0 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  TORCH_CHECK(e0 == cudaSuccess, "rtk3 smem attr: ", cudaGetErrorString(e0), " smem=", smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, gy);
  cfg.blockDim = dim3(160);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (CL == 2) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = 2; attr[na].val.clusterDim.y = 1; attr[na].val.clusterDim.z = 1;
    na++;
  }
  if (p.pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = attr; cfg.numAttrs = na;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tx, p);
  TORCH_CHECK(e == cudaSuccess, "rtk3 launch: ", cudaGetErrorString(e));
}

// NH tokens per CTA (64 or 128; token blocks on grid.y), NS ring stages (2..6), CL 1 or 2 (cluster pair along k).
void rtk3(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t n, int64_t k, int64_t P, int64_t NH, int64_t NS,
          int64_t CL, int64_t pdl) {
  const int m = x.size(0);
  TORCH_CHECK(k % 64 == 0 && n % 64 == 0 && (k / 64) % P == 0, "rtk3: bad shape");
  TORCH_CHECK(CL == 1 || P % 2 == 0, "rtk3: cluster pairs need even P");
  TORCH_CHECK(out.stride(0) % 4 == 0 && x.stride(0) % 8 == 0, "rtk3: strides");
  RtkParams p;
  p.w = (const uint8_t*)w.data_ptr(); p.out = out.data_ptr<float>();
  p.ldo = out.stride(0); p.m = m; p.n = n; p.kutot = k / 64; p.P = P; p.KU = (k / 64) / P; p.tb = NH; p.pdl = pdl; p.dbg = 0;
  TORCH_CHECK(rtk3_smem_bytes(NH, NS, CL) <= 232448, "rtk3: too much smem");
  TORCH_CHECK(NS * (2 * 64 * 128 + NH * 128) >= NH * 256, "rtk3: staging does not fit the ring");
  CUtensorMap tx;
  rtk_make_tmap(&tx, x.data_ptr(), m, k, x.stride(0), NH);
  const int grid = (n / 64) * P, gy = (m + NH - 1) / NH;
  auto st = c10::cuda::getCurrentCUDAStream();
  #define RTK3_L(a, b, c) if (NH == a && NS == b && CL == c) { launch_rtk3<a, b, c>(tx, p, grid, gy, st); return; }
  RTK3_L(64, 4, 1) RTK3_L(64, 4, 2) RTK3_L(128, 4, 1) RTK3_L(128, 4, 2) RTK3_L(64, 2, 1) RTK3_L(128, 2, 1)
  TORCH_CHECK(false, "rtk3: unsupported NH/NS/CL");
}

// Zeroes n floats (n % 4 == 0, 16 B aligned) and lets a PDL-launched dependent start immediately.
__global__ void zero_pdl_kernel(float4* p, int n4) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) p[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
void zero_pdl(torch::Tensor t) {
  TORCH_CHECK(t.is_contiguous() && t.numel() % 4 == 0 && t.scalar_type() == torch::kFloat32, "zero_pdl: contiguous fp32, numel % 4");
  const int n4 = t.numel() / 4;
  const int blocks = std::min(132, (n4 + 255) / 256);
  zero_pdl_kernel<<<blocks, 256, 0, c10::cuda::getCurrentCUDAStream()>>>((float4*)t.data_ptr(), n4);
}

"""

V_CPP_SRC = r"""
void skinny_lrows(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc, torch::Tensor wmap,
                  int64_t n, int64_t k, int64_t RB, int64_t FT, int64_t PR, double scale, int64_t accum, int64_t lp);
void gsk(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
         torch::Tensor exc_ptr, torch::Tensor exc, int64_t n, int64_t k, int64_t fmt, double scale, int64_t upw, int64_t accum);
void rtk3(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t n, int64_t k, int64_t P, int64_t NH, int64_t NS,
          int64_t CL, int64_t pdl);
void zero_pdl(torch::Tensor t);
"""

V_LT_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <vector>
#include <cstring>
// cuBLASLt algorithm search: out[m, n] = x[m, k] @ W[n, k]^T (+ beta * out), bf16 inputs, fp32 compute,
// bf16 or fp32 output. Column-major view: D(n x m) = op(A = W: k x n col-major, transposed) * (B = x: k x m).
#include <cublasLt.h>
#include <cuda_bf16.h>
static cublasLtHandle_t g_lt = nullptr;
static cublasLtHandle_t lt_handle() {
  if (!g_lt) TORCH_CHECK(cublasLtCreate(&g_lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
  return g_lt;
}
struct LtDescs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  ~LtDescs() {
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};
static void lt_make(LtDescs& d, int m, int n, int k, int ldw, int ldx, int ldo, bool f32out) {
  TORCH_CHECK(cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS, "desc");
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  TORCH_CHECK(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, ldw) == CUBLAS_STATUS_SUCCESS, "A");
  TORCH_CHECK(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, ldx) == CUBLAS_STATUS_SUCCESS, "B");
  TORCH_CHECK(cublasLtMatrixLayoutCreate(&d.c, f32out ? CUDA_R_32F : CUDA_R_16BF, n, m, ldo) == CUBLAS_STATUS_SUCCESS, "C");
}
// returns [count, 64] uint8 tensor of algo structs (heuristic order)
torch::Tensor lt_algos(int64_t m, int64_t n, int64_t k, int64_t f32out, int64_t maxn, int64_t ws_bytes) {
  LtDescs d;
  lt_make(d, m, n, k, k, k, n, f32out);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t wsb = (size_t)ws_bytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
  std::vector<cublasLtMatmulHeuristicResult_t> res(maxn);
  int got = 0;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt_handle(), d.op, d.a, d.b, d.c, d.c, pref, (int)maxn, res.data(), &got);
  cublasLtMatmulPreferenceDestroy(pref);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "heuristic failed ", (int)st);
  auto out = torch::zeros({got, 64}, torch::dtype(torch::kUInt8));
  for (int i = 0; i < got; i++) memcpy(out.data_ptr<uint8_t>() + i * 64, &res[i].algo, 64);
  return out;
}
// variants: copy algo, set split-K count (if supported by the algo config) -> returns 64-byte algo or empty
torch::Tensor lt_algo_splitk(torch::Tensor algo, int64_t splitk) {
  cublasLtMatmulAlgo_t a;
  memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  int s = (int)splitk;
  if (cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &s, sizeof(s)) != CUBLAS_STATUS_SUCCESS)
    return torch::zeros({0}, torch::dtype(torch::kUInt8));
  auto out = torch::zeros({64}, torch::dtype(torch::kUInt8));
  memcpy(out.data_ptr<uint8_t>(), &a, 64);
  return out;
}
void lt_matmul(torch::Tensor algo, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, double beta) {
  const int m = x.size(0), k = x.size(1), n = w.size(0);
  const bool f32 = out.scalar_type() == torch::kFloat32;
  LtDescs d;
  lt_make(d, m, n, k, w.stride(0), x.stride(0), out.stride(0), f32);
  cublasLtMatmulAlgo_t a;
  memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  const float alpha = 1.f, bt = (float)beta;
  cublasStatus_t st = cublasLtMatmul(lt_handle(), d.op, &alpha, w.data_ptr(), d.a, x.data_ptr(), d.b, &bt, out.data_ptr(), d.c,
                                     out.data_ptr(), d.c, &a, ws.data_ptr(), ws.numel(), c10::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed ", (int)st);
}

// host-side validation of an algo for one problem size (no GPU work): 1 if cublasLtMatmulAlgoCheck accepts it
int64_t lt_check(torch::Tensor algo, int64_t m, int64_t n, int64_t k, int64_t f32out, int64_t ws_bytes) {
  LtDescs d;
  lt_make(d, m, n, k, k, k, n, f32out);
  cublasLtMatmulAlgo_t a;
  memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  cublasLtMatmulHeuristicResult_t r;
  cublasStatus_t st = cublasLtMatmulAlgoCheck(lt_handle(), d.op, d.a, d.b, d.c, d.c, &a, &r);
  return (st == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= (size_t)ws_bytes) ? 1 : 0;
}

"""

V__LT = None


def V__lt():
    global V__LT
    if V__LT is None:
        V__LT = load_inline(name="mbp_lt_v12", cpp_sources=V_LT_SRC, functions=["lt_algos", "lt_algo_splitk", "lt_matmul", "lt_check"],
                          with_cuda=True, extra_cflags=["-O2", "-std=c++20"], extra_ldflags=["-lcublasLt"], verbose=False)
    return V__LT


V__EXT = None


def V__ext():
    global V__EXT
    if V__EXT is None:
        V__EXT = load_inline(name="mbp_v12", cpp_sources=V_CPP_SRC, cuda_sources=V_CUDA_SRC,
                           functions=["gsk", "skinny_lrows", "rtk3", "zero_pdl"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"],
                           verbose=False)
    return V__EXT


V_SK_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define FMT_RAW 0
#define FMT_C12 1
#define FMT_HILO 2
template<int FMT> struct UnitInfo;
template<> struct UnitInfo<FMT_RAW>  { static constexpr int BYTES = 2048; };
template<> struct UnitInfo<FMT_C12>  { static constexpr int BYTES = 1536; };
template<> struct UnitInfo<FMT_HILO> { static constexpr int BYTES = 4096; };

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c)); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
    :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g) : "memory");
}

// Decode k-step ks (0..3) of one 16x64 unit into mma A fragments (4 x bf16x2).
// FMT_C12 lane data: d[0] = low bytes of k-steps 0,1; d[1] = low bytes of k-steps 2,3; d[2] = nibble words.
template<int FMT>
__device__ __forceinline__ void decode_ks(const uint4* d, int ks, uint32_t* A, uint32_t* Alo) {
  if constexpr (FMT == FMT_RAW) {
    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
  } else if constexpr (FMT == FMT_HILO) {
    A[0] = d[ks].x; A[1] = d[ks].y; A[2] = d[ks].z; A[3] = d[ks].w;
    Alo[0] = d[4 + ks].x; Alo[1] = d[4 + ks].y; Alo[2] = d[4 + ks].z; Alo[3] = d[4 + ks].w;
  } else {
    const uint4 lo = d[ks >> 1];
    uint32_t w0 = (ks & 1) ? lo.z : lo.x;
    uint32_t w1 = (ks & 1) ? lo.w : lo.y;
    uint32_t N = (ks == 0) ? d[2].x : (ks == 1) ? d[2].y : (ks == 2) ? d[2].z : d[2].w;
    uint32_t H0 = lop_and_or(N, 0x87878787u, 0x38383838u);
    uint32_t R = __funnelshift_l(N, N, 4);
    uint32_t H1 = lop_and_or(R, 0x87878787u, 0x38383838u);
    A[0] = __byte_perm(w0, H0, 0x5140);
    A[1] = __byte_perm(w0, H0, 0x7362);
    A[2] = __byte_perm(w1, H1, 0x5140);
    A[3] = __byte_perm(w1, H1, 0x7362);
  }
}

// MMA over one unit's 4 k-steps: A fragments decoded, B fragments from x in shared memory (ldmatrix).
template<int NT, int FMT>
__device__ __forceinline__ void unit_mma(float (*acc)[4], const uint4* d, uint32_t xs_base, const uint32_t* loff, uint32_t kbyte) {
  uint32_t A[4][4], Alo[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ks++) decode_ks<FMT>(d, ks, A[ks], Alo[ks]);
  if constexpr (NT == 1) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint32_t b0, b1, b2, b3;
      ldsm4(xs_base + loff[0] + kbyte + h * 64, b0, b1, b2, b3);
      mma16816(acc[0], A[2 * h], b0, b1);
      mma16816(acc[0], A[2 * h + 1], b2, b3);
      if constexpr (FMT == FMT_HILO) {
        mma16816(acc[0], Alo[2 * h], b0, b1);
        mma16816(acc[0], Alo[2 * h + 1], b2, b3);
      }
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
#pragma unroll
      for (int pp = 0; pp < NT / 2; pp++) {
        uint32_t b0, b1, b2, b3;
        ldsm4(xs_base + loff[pp] + kbyte + ks * 32, b0, b1, b2, b3);
        mma16816(acc[2 * pp], A[ks], b0, b1);
        mma16816(acc[2 * pp + 1], A[ks], b2, b3);
        if constexpr (FMT == FMT_HILO) {
          mma16816(acc[2 * pp], Alo[ks], b0, b1);
          mma16816(acc[2 * pp + 1], Alo[ks], b2, b3);
        }
      }
    }
  }
}

// Per-lane ldmatrix row offsets into x staged as [token][k] rows of XS bytes; tokens >= m alias row 0.
template<int NT>
__device__ __forceinline__ void make_loff(uint32_t* loff, int lane, int m, int XS) {
  const int mi = lane >> 3, r = lane & 7;
  if constexpr (NT == 1) {
    int row = (r < m) ? r : 0;
    loff[0] = row * XS + mi * 16;
  } else {
#pragma unroll
    for (int pp = 0; pp < NT / 2; pp++) {
      int tok = (pp * 2 + (mi >> 1)) * 8 + r;
      int row = (tok < m) ? tok : 0;
      loff[pp] = row * XS + (mi & 1) * 16;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// sk: C12 skinny GEMM (m <= 32) fed by one TMA ring per CTA, with the k range split over a cluster.
// Grid = G row groups x P cluster ranks (cluster dims P). CTA (g, q) owns row tiles [g*RT, g*RT + rtv) and
// k-units [q*KC, (q+1)*KC). Stage s of a CTA = UPS k-units x rtv tiles of C12 units ([ku][rt], 1536 B each,
// one bulk copy) + the matching x columns (UPS boxes of MP tokens x 64 k, 2D tensor map, 128B swizzle,
// rows >= m zero-filled), one full barrier per slot. Consumer warps form a WK x WR grid: warp (wk, wr)
// takes k-units wk, wk+WK, ... of every stage and tiles [wr*TPW, (wr+1)*TPW), so each B fragment feeds TPW
// tiles. Exceptions (sorted by column) are added by the owning warp from the x in its slot. Epilogue: warp
// partials -> smem -> sum over wk; P > 1: rows split into P slices, every CTA pushes the slices it does not
// own to the owner's receive buffer (st.shared::cluster + remote mbarrier arrive), the owner adds them and
// stores BF16.
// ---------------------------------------------------------------------------------------------
#include <cudaTypedefs.h>
#include <cuda.h>
#ifndef SK_TMA2D
#define SK_TMA2D
__device__ __forceinline__ void sk_tma_3d(uint32_t dst, const CUtensorMap* tmap, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"((unsigned long long)tmap), "r"(0), "r"(0), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void sk_tma_3d_mc(uint32_t dst, const CUtensorMap* tmap, int c2, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(dst), "l"((unsigned long long)tmap), "r"(0), "r"(0), "r"(c2), "r"(bar), "h"(mask) : "memory");
}
#endif
#define SK_EXC 512
__device__ __forceinline__ unsigned long long sk_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define SKT(i) do { if (p.dbg) p.dbg[blockIdx.x * 8 + (i)] = sk_gt(); } while (0)
struct SkParams {
  const uint8_t* w;
  const int* exc_ptr;
  const int4* exc;
  const __nv_bfloat16* x;
  int ldx;
  void* out;
  int m, n, ldo;
  int RT, G, P, KC, UPS, nst, NS, WK, WR, MP, NSX, MC;
  int rt_last;
  long long stage_stride, cta_stride;
  int stage_max, slot_bytes, xbox, xoff, chmax;
  float scale;
  int pdl;
  int nox;
  int ecap;
  unsigned long long* dbg;
};

template<int NT, int TPW>
__global__ void __launch_bounds__(608, 1) sk_kernel(const __grid_constant__ CUtensorMap tmx, const SkParams p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) SKT(0);
  const int NW = p.WK * p.WR;
  const int c = blockIdx.x;
  const int g = c / p.P, rank = c % p.P;
  const int rtv = (g == p.G - 1) ? p.rt_last : p.RT;
  const int R = p.RT * 16, MP = p.MP;
  const int NS = p.NS, UPS = p.UPS, nst = p.nst;
  uint8_t* ring = smem;
  const int NSX = p.NSX;
  uint8_t* xring = smem + (size_t)NS * p.slot_bytes;
  const size_t ring_bytes = (size_t)NS * p.slot_bytes + (size_t)NSX * UPS * p.xbox;
  float* recv = (float*)(smem + ring_bytes);                         // [src rank][tok][chmax][8]
  uint64_t* bars = (uint64_t*)(recv + (size_t)p.P * MP * p.chmax * 8);
  uint64_t* full = bars;
  uint64_t* empty = bars + NS;
  uint64_t* rbar = bars + 2 * NS;
  uint64_t* ebar = bars + 2 * NS + 1;
  uint64_t* xfull = bars + 2 * NS + 2;
  uint64_t* xempty = xfull + NSX;
  int4* excs = (int4*)(bars + 2 * NS + 2 + 2 * NSX);
  float* corr = (float*)(excs + SK_EXC);
  float* corr2 = corr + 32 * (R + 4);
  uint8_t* xg = (uint8_t*)(corr2 + 32 * (R + 4));
  for (int i = tid; i < 64 * (R + 4); i += blockDim.x) corr[i] = 0.f;
  if (tid == 0) {
    for (int s = 0; s < NS; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); }
    mbar_init(ebar, 1);
    for (int s = 0; s < NSX; s++) { mbar_init(&xfull[s], 1); mbar_init(&xempty[s], (p.nox & 64) ? NW : NW * p.MC); }
    mbar_init(rbar, (p.P - 1) * NW * 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (p.P > 1 || p.MC > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const uint32_t wbytes = (uint32_t)(UPS * rtv * 1536);
  const uint32_t xbytes = (p.nox & 1) ? 0u : (uint32_t)(UPS * p.xbox);
  if (warp == NW) {
    if (lane == 0) {
      const uint8_t* wsrc = p.w + (size_t)c * p.cta_stride;
      const uint32_t eb = (uint32_t)p.ecap * 16;
      mbar_expect(ebar, eb);
      tma_load(excs, p.exc + (size_t)c * p.ecap, eb, ebar);
      for (int s = 0; s < nst; s++) {
        const int slot = s % NS;
        if (s >= NS) mbar_wait(&empty[slot], ((s / NS) - 1) & 1);
        mbar_expect(&full[slot], wbytes);
        tma_load(ring + (size_t)slot * p.slot_bytes, wsrc + (size_t)s * p.stage_stride, wbytes, &full[slot]);
      }
    }
  }
  if (warp == NW + 2) {
    if (p.MC > 1 && !(p.nox & 128)) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (lane == 0) {
      if (p.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
      const uint32_t xr_u = smem_u32(xring);
      const int hu = UPS / p.MC, crank = c % p.MC;
      for (int s = 0; s < nst; s++) {
        const int slot = s % NSX;
        if (s >= NSX) mbar_wait(&xempty[slot], ((s / NSX) - 1) & 1);
        mbar_expect(&xfull[slot], xbytes);
        if (p.nox & 1) continue;
        if (p.MC > 1 && (p.nox & 8)) {
          for (int h = 0; h < p.MC; h++)
            sk_tma_3d(xr_u + (slot * UPS + h * hu) * p.xbox, &tmx, s * UPS + h * hu, smem_u32(&xfull[slot]));
        } else if (p.MC > 1)
          sk_tma_3d_mc(xr_u + (slot * UPS + crank * hu) * p.xbox, &tmx, s * UPS + crank * hu, smem_u32(&xfull[slot]),
                       (uint16_t)((1u << p.MC) - 1));
        else
          sk_tma_3d(xr_u + slot * UPS * p.xbox, &tmx, rank * p.KC + s * UPS, smem_u32(&xfull[slot]));
      }
    }
  }
  float acc[TPW][NT][4];
#pragma unroll
  for (int t = 0; t < TPW; t++)
#pragma unroll
    for (int a = 0; a < NT; a++) { acc[t][a][0] = acc[t][a][1] = acc[t][a][2] = acc[t][a][3] = 0.f; }
  const int wk = warp % p.WK, wr = warp / p.WK;
  const int gq = lane >> 2, t4 = lane & 3;
  if (warp < NW) {
    const int r = lane & 7, mi = lane >> 3;
    uint32_t loff[NT == 1 ? 1 : NT / 2];
    if constexpr (NT == 1) {
      loff[0] = r * 128;
    } else {
#pragma unroll
      for (int pp = 0; pp < NT / 2; pp++) loff[pp] = ((pp * 2 + (mi >> 1)) * 8 + r) * 128;
    }
    for (int s = 0; s < nst; s++) {
      const int slot = s % NS;
      const int xslot = s % NSX;
      mbar_wait(&full[slot], (s / NS) & 1);
      mbar_wait(&xfull[xslot], (s / NSX) & 1);
      if (s == 0 && tid == 0) SKT(1);
      const uint8_t* wb = ring + (size_t)slot * p.slot_bytes;
      const uint32_t xb0 = smem_u32(xring + (size_t)xslot * UPS * p.xbox);
      for (int kk = wk; kk < ((p.nox & 2) ? 0 : UPS); kk += p.WK) {
        const uint32_t xb = xb0 + kk * p.xbox;
        uint32_t B[4][NT][2];
        if constexpr (NT == 1) {
#pragma unroll
          for (int h = 0; h < 2; h++) {
            uint32_t b0, b1, b2, b3;
            ldsm4(xb + loff[0] + ((((h * 4 + mi) ^ r)) << 4), b0, b1, b2, b3);
            B[2 * h][0][0] = b0; B[2 * h][0][1] = b1; B[2 * h + 1][0][0] = b2; B[2 * h + 1][0][1] = b3;
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < 4; ks++)
#pragma unroll
            for (int pp = 0; pp < NT / 2; pp++) {
              uint32_t b0, b1, b2, b3;
              ldsm4(xb + loff[pp] + (((ks * 2 + (mi & 1)) ^ r) << 4), b0, b1, b2, b3);
              B[ks][2 * pp][0] = b0; B[ks][2 * pp][1] = b1; B[ks][2 * pp + 1][0] = b2; B[ks][2 * pp + 1][1] = b3;
            }
        }
#pragma unroll
        for (int t = 0; t < TPW; t++) {
          const int rt = wr * TPW + t;
          if (rt < rtv) {
            const uint4* src = (const uint4*)(wb + (size_t)(kk * rtv + rt) * 1536) + lane;
            uint4 d[3];
            d[0] = src[0]; d[1] = src[32]; d[2] = src[64];
#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
              uint32_t A[4], Alo[4];
              decode_ks<FMT_C12>(d, ks, A, Alo);
#pragma unroll
              for (int a = 0; a < NT; a++) mma16816(acc[t][a], A, B[ks][a][0], B[ks][a][1]);
            }
          }
        }
      }
      // exceptions whose column falls in this stage (records sorted by column, local to the CTA)
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(&empty[slot]);
        mbar_arrive(&xempty[xslot]);
        if (p.MC > 1 && !(p.nox & 64) && s + NSX < nst) {
          const uint32_t prt = (uint32_t)((c % p.MC) ^ 1);
          uint32_t rem;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(smem_u32(&xempty[xslot])), "r"(prt));
          asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(rem) : "memory");
        }
      }
    }
  }
  if (warp == NW + 1) {
    mbar_wait(ebar, 0);
    if (p.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    const int cnt = excs[0].x;
    const int nsub = 32 / MP, sub = lane / MP, tk = lane % MP;
    {
      // gather x[t][col] pairs for every record into smem with cp.async (no registers held), then apply
      const __nv_bfloat16* xb = p.x + (size_t)rank * p.KC * 64;
      const uint32_t gb = smem_u32(xg);
      for (int it = lane; it < cnt * MP; it += 32) {
        const int r = 1 + it / MP, t = it % MP;
        const int col = excs[r].y;
        const int tt = t < p.m ? t : 0;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(gb + it * 4), "l"(xb + (size_t)tt * p.ldx + (col & ~1)) : "memory");
      }
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
      __syncwarp();
      if (lane == 0) SKT(3);
      if (sub < nsub) {
        for (int r = 1 + sub; r <= cnt; r += nsub) {
          const int4 rec = excs[r];
          const uint32_t pr = *(const uint32_t*)(xg + ((r - 1) * MP + tk) * 4);
          const float xf = __uint_as_float((rec.y & 1) ? (pr & 0xFFFF0000u) : (pr << 16));
          corr[lane * (R + 4) + rec.x] = fmaf(xf, __int_as_float(rec.z), corr[lane * (R + 4) + rec.x]);
          corr2[lane * (R + 4) + rec.x] = fmaf(xf, __int_as_float(rec.w), corr2[lane * (R + 4) + rec.x]);
        }
      }
    }
  }
  if (warp == NW + 1 && lane == 0) SKT(4);
  if (warp == 0 && lane == 0) SKT(2);
  if (p.pdl && tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // ---- epilogue: warp partials -> red[wk][tok][R] (reusing the ring; every stage has been consumed)
  if (p.nox & 4) { if (acc[0][0][0] == 123.f && warp < NW) ((float*)p.out)[tid] = acc[0][0][1]; return; }
  __syncthreads();
  const int RS = R + 4;
  float* red = (float*)ring;
  if (warp < NW) {
#pragma unroll
    for (int t = 0; t < TPW; t++) {
      const int row = (wr * TPW + t) * 16 + gq;
      if (wr * TPW + t < rtv) {
#pragma unroll
        for (int a = 0; a < NT; a++) {
          const int tok = a * 8 + 2 * t4;
          float* b = red + (size_t)wk * MP * RS;
          b[tok * RS + row] = acc[t][a][0];
          b[(tok + 1) * RS + row] = acc[t][a][1];
          b[tok * RS + row + 8] = acc[t][a][2];
          b[(tok + 1) * RS + row + 8] = acc[t][a][3];
        }
      }
    }
  }
  __syncthreads();
  // sum over wk for row chunks of 8 rows: item = (tok, chunk)
  const int nchunk = rtv * 2;
  const int m = p.m;
  const int WKn = p.WK;
  const int Pn = p.P;
  auto chunk_lo = [&](int q) { return (nchunk * q) / Pn; };
  if (Pn > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (Pn > 1) {
    // push the slices owned by other ranks
    for (int it = tid; it < m * nchunk; it += blockDim.x) {
      const int tok = it / nchunk, ch = it - tok * nchunk;
      int q = 0;
      while (q + 1 < Pn && ch >= chunk_lo(q + 1)) q++;
      if (q == rank) continue;
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = 0.f;
      for (int sb = 0; sb < 32 / MP; sb++) {
        const float4* s4 = (const float4*)(corr + (sb * MP + tok) * (R + 4) + ch * 8);
        const float4 a0 = s4[0], a1 = s4[1];
        v[0] += a0.x; v[1] += a0.y; v[2] += a0.z; v[3] += a0.w; v[4] += a1.x; v[5] += a1.y; v[6] += a1.z; v[7] += a1.w;
      }
      for (int w2 = 0; w2 < WKn; w2++) {
        const float4* s4 = (const float4*)(red + (size_t)w2 * MP * RS + tok * RS + ch * 8);
        const float4 a0 = s4[0], a1 = s4[1];
        v[0] += a0.x; v[1] += a0.y; v[2] += a0.z; v[3] += a0.w; v[4] += a1.x; v[5] += a1.y; v[6] += a1.z; v[7] += a1.w;
      }
      for (int sb = 0; sb < 32 / MP; sb++) {
        const float4* s4 = (const float4*)(corr2 + (sb * MP + tok) * (R + 4) + ch * 8);
        const float4 a0 = s4[0], a1 = s4[1];
        v[0] += a0.x; v[1] += a0.y; v[2] += a0.z; v[3] += a0.w; v[4] += a1.x; v[5] += a1.y; v[6] += a1.z; v[7] += a1.w;
      }
      // remote slot: recv[(rank) * ...] laid out as [src rank][tok][chunk] of 8 floats
      const uint32_t loc = smem_u32(recv + ((size_t)(rank * MP + tok) * p.chmax + (ch - chunk_lo(q))) * 8);
      uint32_t rem;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(q));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rem), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rem + 16), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]) : "memory");
    }
    // one release-arrive per consumer-warp lane on every other rank's barrier
    if (warp < NW) {
      for (int q = 0; q < Pn; q++) {
        if (q == rank) continue;
        uint32_t rem;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(smem_u32(rbar)), "r"(q));
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rem) : "memory");
      }
    }
    // wait for the other ranks' pushes into our receive buffer
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}"
                 :: "r"(smem_u32(rbar)) : "memory");
  }
  {
    const int clo = (Pn > 1) ? chunk_lo(rank) : 0, chi = (Pn > 1) ? chunk_lo(rank + 1) : nchunk;
    const int nc = chi - clo;
    const float sc = p.scale;
    __nv_bfloat16* out = (__nv_bfloat16*)p.out;
    const int row0 = g * R;
    for (int it = tid; it < m * nc; it += blockDim.x) {
      const int tok = it / nc, ch = clo + (it - tok * nc);
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = 0.f;
      for (int sb = 0; sb < 32 / MP; sb++) {
        const float4* s4 = (const float4*)(corr + (sb * MP + tok) * (R + 4) + ch * 8);
        const float4 a0 = s4[0], a1 = s4[1];
        v[0] += a0.x; v[1] += a0.y; v[2] += a0.z; v[3] += a0.w; v[4] += a1.x; v[5] += a1.y; v[6] += a1.z; v[7] += a1.w;
      }
      for (int w2 = 0; w2 < WKn; w2++) {
        const float4* s4 = (const float4*)(red + (size_t)w2 * MP * RS + tok * RS + ch * 8);
        const float4 a0 = s4[0], a1 = s4[1];
        v[0] += a0.x; v[1] += a0.y; v[2] += a0.z; v[3] += a0.w; v[4] += a1.x; v[5] += a1.y; v[6] += a1.z; v[7] += a1.w;
      }
      for (int q = 0; q < Pn; q++) {
        if (q == rank) continue;
        const float4* s4 = (const float4*)(recv + ((size_t)(q * MP + tok) * p.chmax + (ch - clo)) * 8);
        const float4 a0 = s4[0], a1 = s4[1];
        v[0] += a0.x; v[1] += a0.y; v[2] += a0.z; v[3] += a0.w; v[4] += a1.x; v[5] += a1.y; v[6] += a1.z; v[7] += a1.w;
      }
      for (int sb = 0; sb < 32 / MP; sb++) {
        const float4* s4 = (const float4*)(corr2 + (sb * MP + tok) * (R + 4) + ch * 8);
        const float4 a0 = s4[0], a1 = s4[1];
        v[0] += a0.x; v[1] += a0.y; v[2] += a0.z; v[3] += a0.w; v[4] += a1.x; v[5] += a1.y; v[6] += a1.z; v[7] += a1.w;
      }
      uint4 o;
      __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0] * sc, v[1] * sc), h1 = __floats2bfloat162_rn(v[2] * sc, v[3] * sc);
      __nv_bfloat162 h2 = __floats2bfloat162_rn(v[4] * sc, v[5] * sc), h3 = __floats2bfloat162_rn(v[6] * sc, v[7] * sc);
      o.x = *(uint32_t*)&h0; o.y = *(uint32_t*)&h1; o.z = *(uint32_t*)&h2; o.w = *(uint32_t*)&h3;
      *(uint4*)(out + (size_t)tok * p.ldo + row0 + ch * 8) = o;
    }
  }
  __syncthreads();
  if (tid == 0) SKT(5);
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode_sk = nullptr;
static void sk_make_tmap(CUtensorMap* tm, const void* ptr, int rows, int cols, int ld, int boxRows, int boxKU) {
  if (!g_encode_sk) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode_sk, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode_sk != nullptr, "no cuTensorMapEncodeTiled");
  }
  cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)(cols / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)ld * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)boxRows, (cuuint32_t)boxKU};
  cuuint32_t es[3] = {1, 1, 1};
  CUresult r = g_encode_sk(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
}

static int sk_smem(int NS, int slot_bytes, int NSX, int xst, int P, int MP, int chmax, int R, int ecap) {
  return 1024 + NS * slot_bytes + NSX * xst + P * MP * chmax * 32 + (2 * NS + 2 + 2 * NSX) * 8 + SK_EXC * 16 + 64 * (R + 4) * 4 + ecap * MP * 4;
}

// cfg: [RT, G, P, KC, UPS, NS, WK, WR, TPW, rt_last, interleave]
void sk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,
            int64_t n, int64_t k, std::vector<int64_t> cfg, double scale, int64_t pdl) {
  const int m = x.size(0);
  SkParams p;
  p.RT = cfg[0]; p.G = cfg[1]; p.P = cfg[2]; p.KC = cfg[3]; p.UPS = cfg[4]; p.NS = cfg[5]; p.WK = cfg[6]; p.WR = cfg[7];
  const int TPW = cfg[8]; p.rt_last = cfg[9]; const int il = cfg[10];
  TORCH_CHECK(m >= 1 && m <= 32, "sk: m");
  const int NT = m <= 8 ? 1 : (m <= 16 ? 2 : 4);
  p.MP = NT * 8;
  p.nst = p.KC / p.UPS;
  p.xbox = p.MP * 128;
  p.stage_max = p.UPS * p.RT * 1536;
  p.xoff = 0;
  p.slot_bytes = (p.stage_max + 1023) & ~1023;
  p.NSX = cfg.size() > 14 ? cfg[14] : 2;
  p.MC = cfg.size() > 15 ? cfg[15] : 1;
  TORCH_CHECK(p.MC == 1 || (p.MC == 2 && p.P == 1 && p.G % 2 == 0 && p.UPS % 2 == 0), "sk: MC");
  p.chmax = (2 * p.RT + p.P - 1) / p.P + 1;
  const int ncta = p.G * p.P;
  if (il) { p.stage_stride = (long long)ncta * p.stage_max; p.cta_stride = p.stage_max; }
  else { p.stage_stride = p.stage_max; p.cta_stride = (long long)p.nst * p.stage_max; }
  p.w = (const uint8_t*)w.data_ptr(); p.exc_ptr = exc_ptr.data_ptr<int>(); p.exc = (const int4*)exc.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.ldx = x.stride(0); p.out = out.data_ptr(); p.m = m; p.n = n; p.ldo = out.stride(0); p.scale = (float)scale; p.pdl = pdl; p.nox = cfg[11]; p.ecap = cfg[12]; p.dbg = cfg.size() > 13 ? (unsigned long long*)cfg[13] : nullptr;
  TORCH_CHECK(p.ecap >= 1 && p.ecap <= SK_EXC, "sk: ecap");
  TORCH_CHECK(TPW * p.WR >= p.RT, "sk: TPW*WR < RT");
  CUtensorMap tm;
  sk_make_tmap(&tm, x.data_ptr(), m, k, x.stride(0), p.MP, p.UPS / p.MC);
  const int R = p.RT * 16;
  const int smem = sk_smem(p.NS, p.slot_bytes, p.NSX, p.UPS * p.xbox, p.P, p.MP, p.chmax, R, p.ecap);
  TORCH_CHECK(smem <= 232448, "sk: smem ", smem);
  TORCH_CHECK((size_t)p.WK * p.MP * (R + 4) * 4 <= (size_t)p.NS * p.slot_bytes + (size_t)p.NSX * p.UPS * p.xbox, "sk: epilogue does not fit the ring");
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(ncta); lc.blockDim = dim3((p.WK * p.WR + 3) * 32); lc.dynamicSmemBytes = smem;
  lc.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2]; int na = 0;
  attr[na].id = cudaLaunchAttributeClusterDimension;
  const int CLX = cfg.size() > 16 && cfg[16] > 0 ? (int)cfg[16] : p.P * p.MC;
  attr[na].val.clusterDim.x = CLX; attr[na].val.clusterDim.y = 1; attr[na].val.clusterDim.z = 1; na++;
  if (pdl) { attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; attr[na].val.programmaticStreamSerializationAllowed = 1; na++; }
  lc.attrs = attr; lc.numAttrs = na;
#define SK_L(NT_, TPW_) if (NT == NT_ && TPW == TPW_) { auto kf = sk_kernel<NT_, TPW_>; \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
    if (p.nox & 32) { int ncl = 0; cudaOccupancyMaxActiveClusters(&ncl, (void*)kf, &lc); printf("maxActiveClusters(cl=%d, smem=%d) = %d\n", CLX, smem, ncl); } \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, tm, p); TORCH_CHECK(e == cudaSuccess, "sk launch: ", cudaGetErrorString(e)); return; }
  SK_L(1, 1) SK_L(1, 2) SK_L(1, 4) SK_L(1, 8) SK_L(2, 1) SK_L(2, 2) SK_L(2, 4) SK_L(2, 8) SK_L(4, 1) SK_L(4, 2) SK_L(4, 4)
  TORCH_CHECK(false, "sk: unsupported NT/TPW");
}

"""
V_SK_CPP = r"""
void sk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor exc_ptr, torch::Tensor exc,
            int64_t n, int64_t k, std::vector<int64_t> cfg, double scale, int64_t pdl);
"""
V__SK = None


def V__sk():
    global V__SK
    if V__SK is None:
        V__SK = load_inline(name="mbp_sk_v12", cpp_sources=V_SK_CPP, cuda_sources=V_SK_SRC, functions=["sk_run"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
    return V__SK


V_FMT_RAW, V_FMT_C12, V_FMT_HILO = 0, 1, 2
V_WIN0 = 56


def V__bits_to_bf16(bits):
    b = bits & 0xFFFF
    b = (b ^ 0x8000) - 0x8000
    return b.to(torch.int16).view(torch.bfloat16)


def V__frag_order(device):
    ks = torch.arange(4, device=device).view(4, 1, 1)
    lane = torch.arange(32, device=device).view(1, 32, 1)
    i = torch.arange(8, device=device).view(1, 1, 8)
    g, t4 = lane >> 2, lane & 3
    row = g + 8 * ((i >> 1) & 1)
    col = ks * 16 + 2 * t4 + (i & 1) + 8 * (i >> 2)
    return (row * 64 + col).reshape(-1)


def V_to_units(w):
    """[n, k] -> [n/16, k/64, 1024] in mma A-fragment order ([k-step][lane][elem]); pads with zeros."""
    n, k = w.shape
    n_rt, n_ku = (n + 15) // 16, (k + 63) // 64
    if n_rt * 16 != n or n_ku * 64 != k:
        wp = torch.zeros((n_rt * 16, n_ku * 64), dtype=w.dtype, device=w.device)
        wp[:n, :k] = w
        w = wp
    u = w.view(n_rt, 16, n_ku, 64).permute(0, 2, 1, 3).reshape(n_rt, n_ku, 1024)
    return u[:, :, V__frag_order(w.device)].contiguous()


def V_pack_hilo(w32):
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)
    return torch.stack([V_to_units(hi), V_to_units(lo)], dim=2).view(torch.uint8)  # [n_rt, n_ku, 4096]



def V__swz_tiles(w16):
    """[n, k] bf16 -> [n/64][k/64][64 rows][8 chunks][8] with the 128B TMA swizzle applied (chunk c of row r at c ^ (r % 8))."""
    n, k = w16.shape
    t = w16.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4).contiguous()
    r = torch.arange(64, device=w16.device)
    c = torch.arange(8, device=w16.device)
    idx = (c[None, :] ^ (r[:, None] % 8))[None, None, :, :, None].expand(t.shape[0], t.shape[1], 64, 8, 8)
    return torch.gather(t, 3, idx)


def V_rtk_pack(w32):
    """Router FP32 [n, k] -> hi/lo BF16 tiles for rtk3: [n/64][k/64][hi 8 KB | lo 8 KB], pre-swizzled."""
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)
    return torch.stack([V__swz_tiles(hi), V__swz_tiles(lo)], dim=2).contiguous().view(torch.uint8).reshape(-1)

def V__two_sum_err(a, b):
    """s = a + b in float64 and its exact rounding error (TwoSum): err == 0 iff s is exact."""
    s = a + b
    ap = s - b
    bp = s - ap
    return s, (a - ap) + (b - bp)


def V_c12_codes(w, max_exc_frac=0.01):
    """Per-weight 12-bit code of a BF16 matrix: code [n, k] int32 (sign<<3 | window index), low [n, k] int32
    (exponent bit 0 + mantissa), exc [E, 4] int32 (row, col, v1, v2) sorted by (row, col), scale = 2^-shift.
    A weight is coded when it is normal and w * 2^shift has its exponent in the 16-exponent window. Every other
    weight (zeros, subnormals, values outside the window) is a record, with dec = the value its code decodes to:
    one term (w * 2^shift = dec + v1 exactly, v2 = 0) or two terms (v1 = -dec, v2 = w * 2^shift exactly in FP32;
    a zero keeps its sign in v2). Kernels add x * v1 and x * v2 as two FMAs. Returns None for non-finite
    matrices, more than max_exc_frac records, a record FP32 cannot hold exactly, or a failed decode check."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (bits >> 7) & 0xFF
    if bool((e == 0xFF).any()):
        return None
    normal = e > 0
    hist = torch.bincount((e >> 1)[normal], minlength=128).double()
    win = torch.stack([hist[p:p + 8].sum() for p in range(121)])
    p0 = int(win.argmax())
    shift = 2 * (V_WIN0 - p0)
    if abs(shift) > 100:
        return None
    es = e + shift
    inwin = normal & (es >= 2 * V_WIN0) & (es < 2 * V_WIN0 + 16)
    n_exc = int((~inwin).sum())
    if n_exc > max_exc_frac * n * k:
        return None
    s = bits >> 15
    big = normal & (es >= 2 * V_WIN0 + 16)
    idx = torch.where(inwin, (es >> 1) - V_WIN0, torch.where(big, 7, 0))
    low = torch.where(inwin, ((es & 1) << 7) | (bits & 0x7F), torch.where(big, 0xFF, 0x00))
    code = (s << 3) | idx
    er, ec = (~inwin).nonzero(as_tuple=True)
    dec = V__bits_to_bf16((s[er, ec] << 15) | ((idx[er, ec] + V_WIN0) << 8) | low[er, ec]).double()
    vt = w[er, ec].double() * (2.0 ** shift)
    delta, err = V__two_sum_err(vt, -dec)
    single = (vt != 0) & (err == 0) & (delta.float().double() == delta)
    v2f = vt.float()
    if not bool((single | (v2f.double() == vt)).all()):
        return None
    val1 = torch.where(single, delta, -dec).float()
    val2 = torch.where(single, torch.zeros_like(v2f), v2f)
    order = torch.argsort(er.long() * (k + 1) + ec.long())
    er, ec, val1, val2 = er[order], ec[order], val1[order], val2[order]
    exc = torch.stack([er.to(torch.int32), ec.to(torch.int32), val1.view(torch.int32), val2.view(torch.int32)], dim=1).contiguous()
    c = dict(code=code, low=low, exc=exc, scale=2.0 ** (-shift), shift=shift)
    if not V_c12_check(w, c):
        return None
    return c


def V_c12_check(w, c):
    """Bit-exact decode of a c12_codes result (code -> dec; record: v2 if v1 == -dec, else dec + v1, which must be
    exact; times 2^-shift). True when every weight comes back, -0.0 included."""
    code, low, exc, shift = c["code"], c["low"], c["exc"], c["shift"]
    d = V__bits_to_bf16(V__c12_bits(code, low)).double()
    if exc.shape[0]:
        er, ec = exc[:, 0].long(), exc[:, 1].long()
        de = d[er, ec]
        v1 = exc[:, 2].contiguous().view(torch.float32).double()
        v2 = exc[:, 3].contiguous().view(torch.float32).double()
        two = v1 == -de
        sm, err = V__two_sum_err(de, v1)
        if not bool((two | (err == 0)).all()):
            return False
        d[er, ec] = torch.where(two, v2, sm)
    d = d * (2.0 ** (-shift))
    wd = w.double()
    return bool(((d == wd) & (torch.signbit(d) == torch.signbit(wd))).all())


def V__c12_bits(code, low):
    """BF16 bits a (code, low) pair decodes to (window scale applied, i.e. the bits of w * 2^shift)."""
    return ((code >> 3) << 15) | (((code & 7) + V_WIN0) << 8) | low


def V__c12_hi(nb):
    """Nibble bytes [..., 4] -> the high bytes the kernels form: element b from byte b (h0), element 4 + b from
    bit 3 of byte b and bits 4..6 of byte b - 1 (h1, funnel shift by 4)."""
    prev = nb.roll(1, dims=-1)
    h0 = (nb & 0x87) | 0x38
    h1 = ((((nb << 4) | (prev >> 4)) & 0xFF) & 0x87) | 0x38
    return h0, h1


def V_c12_units_decode(units):
    """Emulates decode_ks<FMT_C12>: full units [..., 1536] uint8 -> BF16 bits [U, 1024] in fragment order."""
    u = units.reshape(-1, 1536).to(torch.int32)
    nu = u.shape[0]
    lo = u[:, :1024].reshape(nu, 2, 32, 2, 8).permute(0, 1, 3, 2, 4).reshape(nu, 4, 32, 8)
    nb = u[:, 1024:].reshape(nu, 32, 4, 4).permute(0, 2, 1, 3)
    h0, h1 = V__c12_hi(nb)
    return ((torch.cat([h0, h1], -1) << 8) | lo).reshape(nu, 1024)


def V_c12_partial_decode(pu, PR):
    """Emulates decode_partial_c12: partial units [nku, PR * 96] uint8 -> BF16 bits [nku, 4PR, 4 ks, 4]."""
    nku = pu.shape[0]
    L = 4 * PR
    u = pu.to(torch.int32)
    lo = u[:, :L * 16].reshape(nku, L, 4, 4)
    nb = u[:, L * 16:].reshape(nku, L, 2, 4)
    h0, h1 = V__c12_hi(nb)
    hi = torch.stack([h0, h1], dim=3).reshape(nku, L, 4, 4)
    return (hi << 8) | lo


def V__c12_unit_bits(code, low):
    """Expected decode of units_full_c12(code, low): [U, 1024] BF16 bits."""
    cu = V_to_units(code.to(torch.int16)).to(torch.int32)
    lu = V_to_units(low.to(torch.int16)).to(torch.int32)
    return V__c12_bits(cu, lu).reshape(-1, 1024)


def V__nibble_bytes(c):
    """c [..., 8] codes -> [..., 4] bytes: byte b = s(c_b)<<7 | i(c_b) | s(c_{4+b})<<3 | i(c_{4+((b+1)%4)})<<4."""
    sgn, ix = c >> 3, c & 7
    b = torch.arange(4, device=c.device)
    return (sgn[..., b] << 7) | ix[..., b] | (sgn[..., 4 + b] << 3) | (ix[..., 4 + ((b + 1) % 4)] << 4)


def V_units_full_c12(code, low):
    """code/low [16T, k] -> [T, k/64, 1536] uint8 full C12 units."""
    codes = V_to_units(code.to(torch.int16)).to(torch.int32)
    lows = V_to_units(low.to(torch.int16)).to(torch.int32)
    T, nku = codes.shape[0], codes.shape[1]
    codes = codes.view(-1, 4, 32, 8)
    lows = lows.view(-1, 4, 32, 8)
    nu = codes.shape[0]
    lo_parts = lows.view(nu, 2, 2, 32, 8).permute(0, 1, 3, 2, 4).reshape(nu, 1024).to(torch.uint8)
    nib = V__nibble_bytes(codes).permute(0, 2, 1, 3).reshape(nu, 512).to(torch.uint8)
    return torch.cat([lo_parts, nib], dim=1).view(T, nku, 1536).contiguous()


def V__partial_elems(a, PR):
    """a [PR, k] -> [k/64, 4PR lanes, 4 ks, 4] elements (a0, a1, a4, a5) per lane per k-step (lane = 4g + t4)."""
    PRr, k = a.shape
    nku = k // 64
    g = torch.arange(PR, device=a.device).view(PR, 1, 1, 1)
    t4 = torch.arange(4, device=a.device).view(1, 4, 1, 1)
    ks = torch.arange(4, device=a.device).view(1, 1, 4, 1)
    e = torch.tensor([0, 1, 8, 9], device=a.device).view(1, 1, 1, 4)
    col = ks * 16 + 2 * t4 + e                     # [1, 4, 4, 4] within a k-unit
    u = torch.arange(nku, device=a.device).view(nku, 1, 1, 1, 1)
    cols = u * 64 + col.unsqueeze(0)               # [nku, 1, 4, 4, 4]
    rows = g.unsqueeze(0).expand(nku, PR, 4, 4, 4)
    vals = a[rows, cols.expand(nku, PR, 4, 4, 4)]  # [nku, PR, 4(t4), 4(ks), 4]
    return vals.reshape(nku, PR * 4, 4, 4)


def V_units_partial_c12(code, low):
    """code/low [PR, k] -> [k/64, PR*96] uint8: lo part (4PR lanes x 16 B: ks0..3 x a0,a1,a4,a5), then nibble
    part (4PR lanes x 8 B: two words, word j covers k-steps 2j (bits 7,2..0) and 2j+1 (rotated))."""
    PR = code.shape[0]
    c = V__partial_elems(code, PR)           # [nku, L, 4ks, 4]
    l = V__partial_elems(low, PR)
    nku, L = c.shape[0], c.shape[1]
    lo = l.reshape(nku, L, 16).to(torch.uint8).reshape(nku, L * 16)
    c8 = c.reshape(nku, L, 2, 8)           # word j: ks 2j (4) + ks 2j+1 (4)
    nb = V__nibble_bytes(c8).reshape(nku, L, 8).to(torch.uint8).reshape(nku, L * 8)
    return torch.cat([lo, nb], dim=1).contiguous()


V_EXC_PER_ROW_CAP = 4   # exception records per weight row of a CTA (generator weights: <= 2.2 per row); more -> cuBLAS


def V_rows_pack(n, k, RB, FT, PR, codes):
    """Pack C12 weights for the lrows kernel: CTA b owns rows [b*RB, b*RB+RB) = FT full tiles + a PR-row partial
    tile, region order [k-unit][tile]. Every packed unit is decoded back (kernel decode emulation) and compared
    with the codes. Returns None when a CTA has more than EXC_PER_ROW_CAP * RB records or a unit differs.
    Returns dict(w, exc_ptr [G+1], exc, scale)."""
    G = (n + RB - 1) // RB
    nku = k // 64
    code, low = codes["code"], codes["low"]
    dev = code.device
    e = codes["exc"]
    if e.shape[0]:
        bidx = (e[:, 0] // RB).long()
        counts = torch.bincount(bidx, minlength=G)
        if int(counts.max()) > V_EXC_PER_ROW_CAP * RB:
            return None
        e = e[torch.argsort(bidx, stable=True)].contiguous()
    else:
        e = torch.zeros((1, 4), dtype=torch.int32, device=dev)
        counts = torch.zeros(G, dtype=torch.long, device=dev)
    chunks = []
    for b in range(G):
        parts = []
        r0 = b * RB
        if FT:
            rows = torch.arange(r0, r0 + 16 * FT, device=dev).clamp(max=n - 1)
            u = V_units_full_c12(code[rows], low[rows])
            if not torch.equal(V_c12_units_decode(u), V__c12_unit_bits(code[rows], low[rows])):
                return None
            parts.append(u.permute(1, 0, 2).reshape(nku, FT * 1536))
        if PR:
            rows = torch.arange(r0 + 16 * FT, r0 + 16 * FT + PR, device=dev).clamp(max=n - 1)
            pu = V_units_partial_c12(code[rows], low[rows])
            want = V__c12_bits(V__partial_elems(code[rows], PR), V__partial_elems(low[rows], PR))
            if not torch.equal(V_c12_partial_decode(pu, PR), want):
                return None
            parts.append(pu)
        chunks.append(torch.cat(parts, dim=1).reshape(-1))
    w = torch.cat(chunks).contiguous()
    ptr = torch.zeros(G + 1, dtype=torch.int32, device=dev)
    ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
    return dict(w=w, exc_ptr=ptr, exc=e, scale=codes["scale"], RB=RB, FT=FT, PR=PR, n=n, k=k)


def V_pack_c12(w, max_exc_frac=0.01):
    """Natural-order C12 units [n/16, k/64, 1536] (decoded back and checked) + exceptions CSR by 16-row tile."""
    c = V_c12_codes(w, max_exc_frac)
    if c is None:
        return None
    n, k = w.shape
    units = V_units_full_c12(c["code"], c["low"]) if n % 16 == 0 else None
    if units is not None and not torch.equal(V_c12_units_decode(units), V__c12_unit_bits(c["code"], c["low"])):
        return None
    n_rt = (n + 15) // 16
    er = c["exc"][:, 0]
    counts = torch.bincount((er // 16).long(), minlength=n_rt)
    exc_ptr = torch.zeros(n_rt + 1, dtype=torch.int32, device=w.device)
    exc_ptr[1:] = torch.cumsum(counts, 0).to(torch.int32)
    return dict(units=units, exc=c["exc"], exc_ptr=exc_ptr, scale=c["scale"], codes=c, tile_max=int(counts.max()) if n_rt else 0)


# ---------------------------------------------------------------------------------------------------------------
# Kernel choice: fixed rules per (layer, m bucket), m buckets 1, 2-8, 9-16, 17-32, 33-64, 65-128, 129-256, > 256.
# The rules were set from judge (H200) measurements of every candidate at several m per bucket (see NOTES.md).
# prepare() packs weights and picks cuBLASLt algorithms per bucket: timed at the bucket's lowest, middle and top m,
# kept only when faster than F.linear at all three and valid (cublasLtMatmulAlgoCheck) for every m of the bucket.
# ---------------------------------------------------------------------------------------------------------------
V_ROWS_CFGS = {
    "slice": dict(RB=8, FT=0, PR=8, n=1024),            # unpooler first 1024 rows (m <= 8)
    "pooler": dict(RB=32, FT=2, PR=0, n=4096),
}
V_RTK_CFGS = {"rtk64": (64, 32, 4, 1), "rtk128b": (128, 32, 4, 2), "rtk256a": (128, 16, 4, 2)}   # (NH, P, NS, CL)
V_M_BUCKETS = ((1, 1), (2, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256))
V_LT_TUNE = {        # buckets (by largest m) whose cuBLASLt algorithm is tuned (rule "lt")
    "pooler": (128, 256, 32),
    "unpooler": (128, 256, 16, 32),
    "qkv_gate": (128, 256, 16, 32),
    "o": (128, 256),
}
V_LT_BUDGET_S = 90.0
V_LT_KEEP = 0.97     # keep a pick only if it is >= 3% faster than F.linear at the bucket's lowest, middle and top m


V_SK_CFGS = {}


def V_sk_pack(units, exc, RT, P, UPS):
    """C12 units [n/16, k/64, 1536] -> sk layout: stage s of CTA c (group g, k-split q) at (s * ncta + c) * slot,
    slot = UPS k-units x RT row tiles ([ku][rt]); exceptions as per-CTA blocks [ncta][ecap] of int4 (record 0 =
    count; records (local row, local col, v1 bits, v2 bits) sorted by column)."""
    nrt, nku, UB = units.shape
    dev = units.device
    KC = nku // P
    if KC * P != nku or KC % UPS:
        return None
    nst = KC // UPS
    G = (nrt + RT - 1) // RT
    rt_last = nrt - (G - 1) * RT
    slot = UPS * RT * UB
    buf = torch.zeros((G, P, nst, slot), dtype=torch.uint8, device=dev)
    for g in range(G):
        rtv = RT if g < G - 1 else rt_last
        blk = units[g * RT: g * RT + rtv].reshape(rtv, P, nst, UPS, UB).permute(1, 2, 3, 0, 4).reshape(P, nst, UPS * rtv * UB)
        buf[g, :, :, :UPS * rtv * UB] = blk
    buf = buf.permute(2, 0, 1, 3).contiguous()
    ncta = G * P
    if exc.shape[0] > 0:
        row, col = exc[:, 0].long(), exc[:, 1].long()
        g = row // (RT * 16)
        q = col // (KC * 64)
        cta = g * P + q
        lr = row - g * RT * 16
        lc = col - q * KC * 64
        order = torch.argsort(cta * (1 << 24) + lc)
        recs = torch.stack([lr.int(), lc.int(), exc[:, 2], exc[:, 3]], 1)[order]
        cta = cta[order]
        cnt = torch.bincount(cta, minlength=ncta)
    else:
        recs = torch.zeros((0, 4), dtype=torch.int32, device=dev)
        cta = torch.zeros(0, dtype=torch.long, device=dev)
        cnt = torch.zeros(ncta, dtype=torch.long, device=dev)
    if int(cnt.max()) > V_EXC_PER_ROW_CAP * RT * 16:
        return None
    ecap = (int(cnt.max()) + 1 + 7) // 8 * 8
    eb = torch.zeros((ncta, ecap, 4), dtype=torch.int32, device=dev)
    eb[:, 0, 0] = cnt.int()
    if recs.shape[0] > 0:
        start = torch.zeros(ncta, dtype=torch.long, device=dev)
        start[1:] = torch.cumsum(cnt, 0)[:-1]
        pos = torch.arange(recs.shape[0], device=dev) - start[cta] + 1
        eb[cta, pos] = recs
    return dict(w=buf.reshape(-1).contiguous(), exc=eb.reshape(-1, 4).contiguous(),
                cfg=[RT, G, P, KC, UPS, rt_last, ecap])


def V__bucket(m):
    """(lo, hi) of the m bucket, or None above 256."""
    for lo, hi in V_M_BUCKETS:
        if m <= hi:
            return lo, hi
    return None


def V__rule(layer, m, n):
    """The kernel used for (layer, m): depends on m only through its bucket."""
    bk = V__bucket(m)
    hb = bk[1] if bk is not None else 0
    if layer == "router":
        if hb in (1, 8, 16):
            return "gsk2"
        if hb == 32:
            return "gsk4"
        if hb == 64:
            return "rtk64"
        if hb == 128:
            return "rtk128b"
        return "rtk256a"
    if layer == "qkv_gate":
        return {1: "lrows2", 8: "lrowsmc"}.get(hb, "lt")
    if layer == "pooler":
        return {1: "lrows2", 8: "lrowsmc", 16: "skpa"}.get(hb, "lt")
    if layer == "unpooler":
        if n == 1024 and hb in (1, 8):
            return "lrows4" if hb == 1 else "gskc"
        return "lt"
    if layer == "o":
        return "gsko" if hb == 1 else "lt"
    return "lt"


def V__lt_tune(state, weights):
    """Per (layer, m bucket): time F.linear and every cuBLASLt candidate (heuristic list at the bucket's top m plus
    split-K variants of the first four) at the bucket's lowest, middle and highest m (cold-L2 graph timing). Only
    candidates that cublasLtMatmulAlgoCheck accepts for every m of the bucket are timed; the one with the best
    worst-case ratio to F.linear over the three m is kept if that ratio is below LT_KEEP."""
    lt = V__lt()
    dev = weights["qkv_gate"].device
    ws = state["lt_ws"]
    table = {}
    import time as _time
    t_start = _time.time()
    for layer, hbs in V_LT_TUNE.items():
        for hb in hbs:
            if _time.time() - t_start > V_LT_BUDGET_S:
                break
            lo_b = [lo for lo, hi in V_M_BUCKETS if hi == hb][0]
            n_full, k = weights[layer].shape
            n = 1024 if (layer == "unpooler" and hb <= 8) else n_full
            wt = state[layer][:n]
            ms = sorted({lo_b, (lo_b + hb) // 2, hb})
            algos = lt.lt_algos(hb, n, k, 0, 16, ws.numel())
            cands = [algos[i].clone() for i in range(algos.shape[0])]
            for i in range(min(4, algos.shape[0])):
                for sk in (2, 4):
                    a2 = lt.lt_algo_splitk(algos[i], sk)
                    if a2.numel():
                        cands.append(a2)
            cands = [a for a in cands if all(lt.lt_check(a, mm, n, k, 0, ws.numel()) for mm in range(lo_b, hb + 1))]
            xs = {m: torch.randn(m, k, device=dev).to(torch.bfloat16) for m in ms}
            outs = {m: torch.empty((m, n), dtype=torch.bfloat16, device=dev) for m in ms}
            refs = {m: F.linear(xs[m], wt).float() for m in ms}
            tdef = {m: V__gtime(lambda m=m: F.linear(xs[m], wt), 7) for m in ms}
            best = None
            for a in cands:
                ratios = []
                try:
                    for m in ms:
                        def fn(a=a, m=m):
                            lt.lt_matmul(a, xs[m], wt, outs[m], ws, 0.0)
                        fn()
                        torch.cuda.synchronize()
                        err = float((outs[m].float() - refs[m]).norm() / refs[m].norm().clamp(min=1e-30))
                        if not err < 5e-3:
                            raise RuntimeError("inexact")
                        ratios.append(V__gtime(fn, 7) / tdef[m])
                except Exception:
                    continue
                if best is None or max(ratios) < best[0]:
                    best = (max(ratios), a, ratios)
            if best is not None:
                print(f"lt-tune {layer} m={lo_b}-{hb}: F.linear " + " ".join(f"{tdef[m]:.2f}" for m in ms) + " us at m="
                      + ",".join(str(m) for m in ms) + "; best of " + str(len(cands)) + " ratios "
                      + " ".join(f"{r:.3f}" for r in best[2]) + (" kept" if best[0] < V_LT_KEEP else ""), flush=True)
                if best[0] < V_LT_KEEP:
                    table[(layer, hb)] = best[1]
    return table


V__FLUSH = None


def V__gtime(fn, reps=9):
    """Median time (us) of a CUDA-graph replay of fn after a read-only L2 flush (includes the replay overhead)."""
    global V__FLUSH
    dev = torch.device("cuda")
    if V__FLUSH is None:
        V__FLUSH = (torch.ones(64 << 20, dtype=torch.float32, device=dev), torch.empty((), dtype=torch.float32, device=dev))
    flush, sink = V__FLUSH
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        torch.sum(flush, dim=0, out=sink)
        st.record()
        g.replay()
        en.record()
        en.synchronize()
        times.append(st.elapsed_time(en) * 1000.0)
    times.sort()
    del g
    return times[reps // 2]


def V__pc12_get(cache, weights, layer, n):
    key = (layer, n)
    if key not in cache:
        cache[key] = V_pack_c12(weights[layer][:n].contiguous())
    return cache[key]


def V_prepare(weights):
    V__ext()
    dev = weights["qkv_gate"].device
    state = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    state["router_hilo"] = V_pack_hilo(router).reshape(-1).contiguous()
    state["router_eptr"] = torch.zeros(router.shape[0] // 16 + 1, dtype=torch.int32, device=dev)
    state["router_exc"] = torch.zeros((1, 4), dtype=torch.int32, device=dev)
    if router.shape[0] % 64 == 0 and router.shape[1] % 64 == 0:
        state["router_rtk"] = V_rtk_pack(router)
    state["lrows_wmap"] = torch.zeros((16, 4), dtype=torch.int32, device=dev)
    state["ws"] = torch.zeros(64 * 8192, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
    state["lt_ws"] = torch.zeros(64 << 20, dtype=torch.uint8, device=dev)
    # lrows kernels
    for key, cfg in V_ROWS_CFGS.items():
        layer = "unpooler" if key == "slice" else key
        n = cfg["n"]
        codes = V_c12_codes(weights[layer][:n])
        if codes is None:
            continue
        P = V_rows_pack(n, weights[layer].shape[1], cfg["RB"], cfg["FT"], cfg["PR"], codes)
        del codes
        if P is None:
            continue
        state["rows_" + key + "_w"] = P["w"]
        state["rows_" + key + "_eptr"] = P["exc_ptr"]
        state["rows_" + key + "_exc"] = P["exc"]
        state["rows_" + key + "_scale"] = torch.tensor(P["scale"], dtype=torch.float64)
    pcache = {}
    for layer, n in (("o", weights["o"].shape[0]), ("unpooler", 1024)):
        pc = V__pc12_get(pcache, weights, layer, n)
        if pc is None or pc["units"] is None or pc["tile_max"] > V_EXC_PER_ROW_CAP * 16:
            continue
        tag = f"gsk_{layer}_{n}"
        state[tag + "_w"] = pc["units"].reshape(-1).contiguous()
        state[tag + "_eptr"] = pc["exc_ptr"]
        state[tag + "_exc"] = pc["exc"] if pc["exc"].shape[0] else torch.zeros((1, 4), dtype=torch.int32, device=dev)
        state[tag + "_scale"] = torch.tensor(pc["scale"], dtype=torch.float64)
    for nm, (layer, RT, P_, UPS, NS, WK, WR, TPW, NSX, MC) in V_SK_CFGS.items():
        tag = f"sk_{layer}_{RT}_{P_}_{UPS}"
        if tag + "_w" in state:
            continue
        pc = V__pc12_get(pcache, weights, layer, weights[layer].shape[0])
        if pc is None or pc["units"] is None:
            continue
        S = V_sk_pack(pc["units"], pc["exc"], RT, P_, UPS)
        if S is None:
            continue
        state[tag + "_w"], state[tag + "_exc"] = S["w"], S["exc"]
        state[tag + "_cfg"] = S["cfg"]
        state[f"{layer}_c12scale"] = torch.tensor(pc["scale"], dtype=torch.float64)
    state["sk_eptr"] = torch.zeros(2, dtype=torch.int32, device=dev)
    del pcache
    torch.cuda.empty_cache()
    try:
        tbl = {}
    except Exception as e:
        print("lt tune failed:", e, flush=True)
        tbl = {}
    for (layer, m), a in tbl.items():
        state[f"lt_{layer}_{m}"] = a.cpu()
    return state


def V__run_lt(layer, x, n, state):
    m = x.shape[0]
    bk = V__bucket(m)
    hb = bk[1] if bk is not None else 0
    if layer == "router":
        key = f"lt_router_{hb}"
        if key in state:
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            lt = V__lt()
            lt.lt_matmul(state[key], x, state["router_hi"], out, state["lt_ws"], 0.0)
            lt.lt_matmul(state[key], x, state["router_lo"], out, state["lt_ws"], 1.0)
            return out
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    key = f"lt_{layer}_{hb}"
    if key in state:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        try:
            V__lt().lt_matmul(state[key], x, state[layer][:n], out, state["lt_ws"], 0.0)
            return out
        except RuntimeError:
            pass
    return F.linear(x, state[layer][:n])


def V__run(name, layer, x, n, k, state):
    ext = V__ext()
    m = x.shape[0]
    if name == "lt":
        return V__run_lt(layer, x, n, state)
    if layer == "router":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        if name in ("gsk2", "gsk4"):
            if m > 32:
                return None
            ext.zero_pdl(out)
            ext.gsk(state["router_hilo"], x, out, state["ws"], state["cnt"], state["router_eptr"], state["router_exc"],
                    n, k, V_FMT_HILO, 1.0, 2 if name == "gsk2" else 4, 2)
            return out
        if name in V_RTK_CFGS:
            NH, P, NS, CL = V_RTK_CFGS[name]
            if ("router_rtk" not in state or x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16 or (k // 64) % P
                    or n % 64 or out.numel() % 4):
                return None
            ext.zero_pdl(out)
            ext.rtk3(state["router_rtk"], x, out, n, k, P, NH, NS, CL, 2)
            return out
        return None
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if name.startswith("lrows"):
        key = "slice" if layer == "unpooler" else layer
        if "rows_" + key + "_w" not in state or n != V_ROWS_CFGS[key]["n"]:
            return None
        cfg = V_ROWS_CFGS[key]
        sc = float(state["rows_" + key + "_scale"])
        if m > 8 or m * (k * 2 + 16) > 140 * 1024:
            return None
        lp = 100 if name == "lrowsmc" else int(name[5:])
        if lp == 100 and (((n + cfg["RB"] - 1) // cfg["RB"]) % 2 or x.data_ptr() % 16 or x.stride(0) % 8):
            return None
        ext.skinny_lrows(state["rows_" + key + "_w"], x, out, state["rows_" + key + "_eptr"], state["rows_" + key + "_exc"],
                         state["lrows_wmap"], n, k, cfg["RB"], cfg["FT"], cfg["PR"], sc, 0, lp)
        return out
    if name in ("gsko", "gskc"):
        tag = f"gsk_{layer}_{n}"
        if tag + "_w" not in state or m > 32:
            return None
        upw, mode = (4, 0) if name == "gsko" else (2, 3)
        kutot = k // 64
        if kutot % (4 * upw):
            return None
        nkc = kutot // (4 * upw)
        if (mode == 0 and nkc != 1) or (mode == 3 and nkc not in (2, 4, 8, 16)):
            return None
        ext.gsk(state[tag + "_w"], x, out, state["ws"], state["cnt"], state[tag + "_eptr"], state[tag + "_exc"], n, k,
                V_FMT_C12, float(state[tag + "_scale"]), upw, mode)
        return out
    if name in V_SK_CFGS:
        lay, RT, P, UPS, NS, WK, WR, TPW, NSX, MC = V_SK_CFGS[name]
        tag = f"sk_{layer}_{RT}_{P}_{UPS}"
        if (lay != layer or tag + "_w" not in state or m > 32 or n != state[layer].shape[0] or x.stride(1) != 1
                or x.stride(0) % 8 or x.data_ptr() % 16):
            return None
        RT_, G, P_, KC, UPS_, rt_last, ecap = state[tag + "_cfg"]
        V__sk().sk_run(state[tag + "_w"], x, out, state["sk_eptr"], state[tag + "_exc"], n, k,
                     [RT, G, P, KC, UPS, NS, WK, WR, TPW, rt_last, 1, 0, ecap, 0, NSX, MC],
                     float(state[f"{layer}_c12scale"]), 0)
        return out
    return None


def V_kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m, k = x.shape
    out = V__run(V__rule(layer, m, n), layer, x, n, k, state)
    if out is None:
        out = V__run_lt(layer, x, n, state)
    return out



def prepare(weights):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fb = ex.submit(V__ext)
        _build_all()
        fb.result()
    sa = _A_prepare(weights)
    sb = V_prepare(weights)
    torch.cuda.synchronize()
    return {"a": sa, "b": sb}


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m, k = x.shape
    sa, sb = state["a"], state["b"]
    y = None
    if layer == "router":
        y = V__run(V__rule(layer, m, n), layer, x, n, k, sb)
    elif layer == "o":
        if m == 1:
            y = V__run("gsko", layer, x, n, k, sb)
    elif layer == "pooler":
        if m == 1:
            y = V__run("lrows2", layer, x, n, k, sb)
        elif m <= 8:
            y = V__run("lrowsmc", layer, x, n, k, sb)
        elif m <= 32:
            y = _A_run(layer, x, m, n, k, sa)
    elif layer == "unpooler":
        if n == UNPOOL_SLICE and m <= 8:
            y = V__run("lrows4" if m == 1 else "gskc", layer, x, n, k, sb)
        elif 8 < m <= 16:
            y = _A_run(layer, x, m, n, k, sa)
    elif layer == "qkv_gate":
        if m <= 128:
            y = _A_run(layer, x, m, n, k, sa)
    if y is None:
        if layer == "router":
            y = torch.mm(x, sb["router_hi_t"], out_dtype=torch.float32)
            y += torch.mm(x, sb["router_lo_t"], out_dtype=torch.float32)
        else:
            y = F.linear(x, sb[layer][:n])
    return y
