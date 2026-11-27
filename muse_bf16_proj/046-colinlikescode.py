# okc: problem=muse_bf16_proj
"""Dense projections for Muse Spark Open on H200.

Skinny GEMMs (m <= 32): one CUDA kernel (compiled in-process with NVRTC) streams the
weights from HBM straight into mma.sync A-fragments. prepare() repacks every weight
matrix into fragment order so each lane issues one coalesced 16-byte load per MMA; the
CTA keeps its slice of x in shared memory; K is split across the CTAs of a thread-block
cluster and the partial sums are reduced through distributed shared memory. The router
(wgr_gemm) multiplies a BF16 hi + lo split of its FP32 weights with FP32 accumulation.
Larger m falls back to cuBLAS for the BF16 layers.
"""

import ctypes
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from cuda.bindings import driver, nvrtc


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


_WG_NS = tuple(range(8, 257, 8))


def _wgmma_src(n):
    nreg = n // 2
    regs = ", ".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"template <> DEV void wgmma_ss<{n}>(float* d, u64 da, u64 db) {{\n"
            f"  asm volatile(\"{{\\n wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, "
            f"%{nreg}, %{nreg + 1}, 1, 1, 1, 0, 0;\\n}}\"\n               : {outs} : \"l\"(da), \"l\"(db));\n}}\n")


_WGC_NS = tuple(range(8, 129, 8))


def _wgmma_rs4_src(n):
    """fence + 4 register-A wgmma (one 64-wide k block) + commit in one asm statement, so no instruction
    can be scheduled inside the group."""
    nreg = n // 2
    dregs = ", ".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    body = "wgmma.fence.sync.aligned;\\n"
    for j in range(4):
        a = ", ".join(f"%{nreg + 4 * j + q}" for q in range(4))
        body += f" wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dregs}}}, {{{a}}}, %{nreg + 16 + j}, 1, 1, 1, 0;\\n"
    body += " wgmma.commit_group.sync.aligned;"
    ins = ", ".join([f'"r"(A[{j}][{q}])' for j in range(4) for q in range(4)] + [f'"l"(db{j})' for j in range(4)])
    return (f"template <> DEV void wgmma_rs4<{n}>(float* d, const u32 (&A)[4][4], u64 db0, u64 db1, u64 db2, u64 db3) {{\n"
            f"  asm volatile(\"{{\\n{body}\\n}}\" : {outs} : {ins} : \"memory\");\n}}\n")


_CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define DEV __device__ __forceinline__
struct __align__(64) TmapT { u64 opaque[16]; };

DEV uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEV u32 smem_u32(const void* p) {
  u32 r;
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
  return r;
}

DEV void cp_async16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

DEV void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}

DEV void cp_async_mbar_arrive(u32 bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}

DEV void mbar_wait(u32 bar, u32 parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n }"
      :: "r"(bar), "r"(parity) : "memory");
}

DEV void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

DEV void mbar_expect_tx(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}

DEV void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }

DEV void tma_bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

DEV uint4 lds128(const unsigned char* p) { return *(const uint4*)p; }

DEV void st_dsmem_f4(u32 addr, u32 rank, float4 v) {
  u32 remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(addr), "r"(rank));
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};"
               :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

DEV void mma16816(float* c, const uint4& a, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

DEV void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

DEV u32 pack_bf16x2(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

template <int FP32OUT>
DEV void store_out(void* out, size_t o, float4 s) {
  if (FP32OUT) {
    *(float4*)((float*)out + o) = s;
  } else {
    uint2 pk;
    pk.x = pack_bf16x2(s.x, s.y);
    pk.y = pack_bf16x2(s.z, s.w);
    *(uint2*)((u16*)out + o) = pk;
  }
}

// out[m, N] = x[m, K] @ W[N, K]^T.
// W is packed as [N/R row blocks][K/64 k blocks][R/16 row tiles][4 k-steps][HL][32 lanes] of
// uint4 (the lane's A fragment; HL = 2 interleaves the hi and lo halves of the router's split
// weights), so each warp loads a contiguous 2 KB x RTW x HL run per k block and a CTA's warps
// together read one contiguous run. Within every 64-wide k block, lane (g, t) of k-step j
// covers k = 16t + 4j + {0..3}, so the matching B fragment is x[tok][16t + 4j .. +4] and one
// 32-byte smem read serves the block's 4 k-steps.
// CTA = cluster rank (k split) x row block. Warps: WR row groups x WK k groups; each warp owns
// RTW row tiles and streams its k range through a ring of D blocks held in registers, each
// slot reloaded as soon as it is consumed.
template <int NT, int RTW, int WR, int WK, int S, int D, int HILO, int MINB>
__global__ void __cluster_dims__(S, 1, 1) __launch_bounds__(WR * WK * 32, MINB)
skinny_gemm(const uint4* __restrict__ wp, const u16* __restrict__ x, void* __restrict__ out,
            int m, int N, int K) {
  constexpr int NTHR = WR * WK * 32;
  constexpr int NTOK = NT * 8;
  constexpr int R = WR * RTW * 16;
  constexpr int RSTR = R + 4;
  constexpr int HL = HILO ? 2 : 1;
  extern __shared__ __align__(16) unsigned char smem[];

  const int KS = K / S;
  const int KW = KS / WK;
  const int cr = blockIdx.x;
  const int rb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int g = lane >> 2, t = lane & 3;
  const int kcta = cr * KS;
  const int xstride = KS * 2 + 16;  // bytes per token row of the x tile
  const u32 smem_base = smem_u32(smem);
  __shared__ __align__(8) unsigned long long xbar;
  const u32 bar = smem_u32(&xbar);
  if (threadIdx.x == 0) mbar_init(bar, NTHR);
  __syncthreads();
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // this CTA has started

  // x[0:m, kcta:kcta+KS] -> smem, tracked by an mbarrier so the weight loads below are issued
  // before anyone waits for x (token rows >= m stay garbage: MMA columns are independent and
  // those outputs are never stored).
  {
    const int cpr = KS / 8;
    const int total = m * cpr;
    for (int i = threadIdx.x; i < total; i += NTHR) {
      const int r = i / cpr, c = i - r * cpr;
      cp_async16(smem_base + r * xstride + c * 16, x + (size_t)r * K + kcta + c * 8);
    }
    cp_async_mbar_arrive(bar);
  }

  constexpr int RB = WR * RTW;
  const int KBLKS = K >> 6;
  const int kb0w = (kcta + wk * KW) >> 6;
  const int nblk = KW >> 6;
  const uint4* wb = wp + (((size_t)rb * KBLKS + kb0w) * RB + wr * RTW) * (4 * HL * 32) + lane;

  float acc[RTW][HL][NT][4];
#pragma unroll
  for (int i = 0; i < RTW; i++)
#pragma unroll
    for (int h = 0; h < HL; h++)
#pragma unroll
      for (int n = 0; n < NT; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[i][h][n][e] = 0.f;

  uint4 ring[D][4][RTW][HL];

#define LOAD_BLOCK(slot, kb)                                                        \
  {                                                                                 \
    _Pragma("unroll") for (int j = 0; j < 4; j++)                                   \
    _Pragma("unroll") for (int i = 0; i < RTW; i++)                                 \
    _Pragma("unroll") for (int h = 0; h < HL; h++)                                  \
      ring[slot][j][i][h] = ldg_stream(wb + (size_t)((((kb) * RB + i) * 4 + j) * HL + h) * 32); \
  }

#pragma unroll
  for (int d = 0; d < D; d++)
    if (d < nblk) LOAD_BLOCK(d, d);
  mbar_wait(bar, 0);

  for (int kb0 = 0; kb0 < nblk; kb0 += D) {
#pragma unroll
    for (int d = 0; d < D; d++) {
      const int kb = kb0 + d;
      if (kb < nblk) {
        const int kl = wk * KW + kb * 64;
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const unsigned char* xp = smem + (n * 8 + g) * xstride + kl * 2 + t * 32;
          const uint4 x0 = *(const uint4*)xp;
          const uint4 x1 = *(const uint4*)(xp + 16);
          const u32 bw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int j = 0; j < 4; j++)
#pragma unroll
            for (int i = 0; i < RTW; i++)
#pragma unroll
              for (int h = 0; h < HL; h++) mma16816(acc[i][h][n], ring[d][j][i][h], bw[2 * j], bw[2 * j + 1]);
        }
        if (kb + D < nblk) LOAD_BLOCK(d, kb + D);
      }
    }
  }

  // Partials -> smem over the x tile: part[wk][tok][row], row stride RSTR floats. The cluster
  // receive slots get their own region: peers may push into them while this CTA still reads x.
  constexpr int PS = WK * NTOK * RSTR * 4;
  const int XS = NTOK * xstride;
  const u32 recv = smem_base + (XS > PS ? XS : PS);
  float* part = (float*)smem;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < RTW; i++) {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const int row = (wr * RTW + i) * 16 + g;
      const int tok = n * 8 + 2 * t;
      float* p = part + (wk * NTOK + tok) * RSTR + row;
      float c[4];
#pragma unroll
      for (int e = 0; e < 4; e++) c[e] = HILO ? acc[i][0][n][e] + acc[i][HL - 1][n][e] : acc[i][0][n][e];
      p[0] = c[0];
      p[RSTR] = c[1];
      p[8] = c[2];
      p[RSTR + 8] = c[3];
    }
  }
  __syncthreads();

  // Sum the WK warp groups for each 4-row vector of the (tok < m, row < R) tile. Without a
  // cluster, write it out; otherwise push it into its owner rank's receive slots (owner =
  // v / per), then after one cluster barrier every rank sums its S slots locally.
  if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer has started
  const int nvec = m * (R / 4);
  const int per = (nvec + S - 1) / S;
  for (int v = threadIdx.x; v < nvec; v += NTHR) {
    const int tok = v / (R / 4);
    const int row = (v - tok * (R / 4)) * 4;
    float4 q[WK];
#pragma unroll
    for (int w = 0; w < WK; w++) q[w] = *(const float4*)(part + (w * NTOK + tok) * RSTR + row);
    float4 s = q[0];
#pragma unroll
    for (int w = 1; w < WK; w++) { s.x += q[w].x; s.y += q[w].y; s.z += q[w].z; s.w += q[w].w; }
    if (S == 1) {
      store_out<HILO>(out, (size_t)tok * N + rb * R + row, s);
    } else {
      const int owner = v / per;
      st_dsmem_f4(recv + (cr * per + v - owner * per) * 16, owner, s);
    }
  }
  if (S > 1) {
    cluster_sync_all();
    for (int i = threadIdx.x; i < per; i += NTHR) {
      const int v = cr * per + i;
      if (v >= nvec) break;
      const int tok = v / (R / 4);
      const int row = (v - tok * (R / 4)) * 4;
      float4 q[S];
#pragma unroll
      for (int r = 0; r < S; r++) q[r] = *(const float4*)(smem + (recv - smem_base) + (r * per + i) * 16);
      float4 s = q[0];
#pragma unroll
      for (int r = 1; r < S; r++) { s.x += q[r].x; s.y += q[r].y; s.z += q[r].z; s.w += q[r].w; }
      store_out<HILO>(out, (size_t)tok * N + rb * R + row, s);
    }
  }
}

// Same math and packing as skinny_gemm, but the weights and x stream through a shared-memory
// ring of ST stages filled by TMA bulk copies from one producer warp (warp CW). A stage holds KB
// k blocks: the CTA's packed weight chunk (one contiguous copy) and x[0:m, stage k range] (one
// copy per token row, rows padded to XSTR bytes so the B-fragment reads are conflict-free).
// Consumer warp (wr, wk) owns RTW row tiles and the stage's k blocks kb = wk, wk + WK, ...
template <int NT, int RTW, int WR, int WK, int S, int KB, int ST, int HILO>
__global__ void __cluster_dims__(S, 1, 1) __launch_bounds__((WR * WK + 1) * 32, 1)
skinny_tma(const unsigned char* __restrict__ wp, const u16* __restrict__ x, void* __restrict__ out,
           int m, int N, int K) {
  constexpr int CW = WR * WK;
  constexpr int NTHR = (CW + 1) * 32;
  constexpr int NTOK = NT * 8;
  constexpr int RB = WR * RTW;
  constexpr int R = RB * 16;
  constexpr int RSTR = R + 4;
  constexpr int HL = HILO ? 2 : 1;
  constexpr int WCH = KB * RB * HL * 2048;
  constexpr int XSTR = KB * 128 + 16;
  constexpr int STG = WCH + NTOK * XSTR;
  constexpr int PS = WK * NTOK * RSTR * 4;
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) unsigned long long full[ST], empty[ST];

  const int KS = K / S;
  const int cr = blockIdx.x;
  const int rb = blockIdx.y;
  const int kcta = cr * KS;
  const int nstage = KS / (KB * 64);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const u32 smem_base = smem_u32(smem);
  if (threadIdx.x == 0) {
    for (int s = 0; s < ST; s++) {
      mbar_init(smem_u32(&full[s]), 33);  // producer lane 0's expect_tx + 32 lanes' cp.async arrivals
      mbar_init(smem_u32(&empty[s]), CW);
    }
    mbar_init_fence();
  }
  __syncthreads();
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // this CTA has started

  float acc[RTW][HL][NT][4];
#pragma unroll
  for (int i = 0; i < RTW; i++)
#pragma unroll
    for (int h = 0; h < HL; h++)
#pragma unroll
      for (int n = 0; n < NT; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[i][h][n][e] = 0.f;
  const int wr = warp % WR, wk = warp / WR;
  const int g = lane >> 2, t = lane & 3;

  if (warp == CW) {
    // Lane 0 streams the weight chunk with one TMA bulk copy; all 32 lanes copy the stage's
    // x rows with 16-byte cp.async, tracked on the same mbarrier.
    const unsigned char* wsrc = wp + ((size_t)rb * (K >> 6) + (kcta >> 6)) * (RB * HL * 2048);
    const u16* xsrc = x + kcta;
    constexpr int CPR = KB * 8;
    const int nx = m * CPR;
    for (int i = 0; i < nstage; i++) {
      const int s = i % ST;
      mbar_wait(smem_u32(&empty[s]), ((i / ST) & 1) ^ 1);
      const u32 fb = smem_u32(&full[s]);
      const u32 dst = smem_base + s * STG;
      if (lane == 0) {
        mbar_expect_tx(fb, WCH);
        tma_bulk_g2s(dst, wsrc + (size_t)i * WCH, WCH, fb);
      }
      for (int c = lane; c < nx; c += 32) {
        const int r = c / CPR, q = c - r * CPR;
        cp_async16(dst + WCH + r * XSTR + q * 16, xsrc + (size_t)r * K + i * (KB * 64) + q * 8);
      }
      cp_async_mbar_arrive(fb);
    }
  } else {
    for (int i = 0; i < nstage; i++) {
      const int s = i % ST;
      mbar_wait(smem_u32(&full[s]), (i / ST) & 1);
      const unsigned char* ws = smem + s * STG;
      const unsigned char* xs = ws + WCH;
#pragma unroll
      for (int kb = wk; kb < KB; kb += WK) {
        uint4 a[4][RTW][HL];
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int ii = 0; ii < RTW; ii++)
#pragma unroll
            for (int h = 0; h < HL; h++)
              a[j][ii][h] = lds128(ws + ((((kb * RB + wr * RTW + ii) * 4 + j) * HL + h) * 32 + lane) * 16);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const unsigned char* xp = xs + (n * 8 + g) * XSTR + kb * 128 + t * 32;
          const uint4 x0 = lds128(xp);
          const uint4 x1 = lds128(xp + 16);
          const u32 bw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int j = 0; j < 4; j++)
#pragma unroll
            for (int ii = 0; ii < RTW; ii++)
#pragma unroll
              for (int h = 0; h < HL; h++) mma16816(acc[ii][h][n], a[j][ii][h], bw[2 * j], bw[2 * j + 1]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&empty[s]));
    }
  }

  // Epilogue as in skinny_gemm. Partials go over the idle stage buffers; the cluster receive
  // slots sit after them because peers may push while this CTA still streams.
  const u32 recv = smem_base + (ST * STG > PS ? ST * STG : PS);
  float* part = (float*)smem;
  __syncthreads();
  if (warp < CW) {
#pragma unroll
    for (int ii = 0; ii < RTW; ii++) {
#pragma unroll
      for (int n = 0; n < NT; n++) {
        const int row = (wr * RTW + ii) * 16 + g;
        const int tok = n * 8 + 2 * t;
        float* p = part + (wk * NTOK + tok) * RSTR + row;
        float c[4];
#pragma unroll
        for (int e = 0; e < 4; e++) c[e] = HILO ? acc[ii][0][n][e] + acc[ii][HL - 1][n][e] : acc[ii][0][n][e];
        p[0] = c[0];
        p[RSTR] = c[1];
        p[8] = c[2];
        p[RSTR + 8] = c[3];
      }
    }
  }
  __syncthreads();
  if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer has started
  const int nvec = m * (R / 4);
  const int per = (nvec + S - 1) / S;
  for (int v = threadIdx.x; v < nvec; v += NTHR) {
    const int tok = v / (R / 4);
    const int row = (v - tok * (R / 4)) * 4;
    float4 q[WK];
#pragma unroll
    for (int w = 0; w < WK; w++) q[w] = *(const float4*)(part + (w * NTOK + tok) * RSTR + row);
    float4 sum = q[0];
#pragma unroll
    for (int w = 1; w < WK; w++) { sum.x += q[w].x; sum.y += q[w].y; sum.z += q[w].z; sum.w += q[w].w; }
    if (S == 1) {
      store_out<HILO>(out, (size_t)tok * N + rb * R + row, sum);
    } else {
      const int owner = v / per;
      st_dsmem_f4(recv + (cr * per + v - owner * per) * 16, owner, sum);
    }
  }
  if (S > 1) {
    cluster_sync_all();
    for (int i = threadIdx.x; i < per; i += NTHR) {
      const int v = cr * per + i;
      if (v >= nvec) break;
      const int tok = v / (R / 4);
      const int row = (v - tok * (R / 4)) * 4;
      float4 q[S];
#pragma unroll
      for (int r = 0; r < S; r++) q[r] = *(const float4*)(smem + (recv - smem_base) + (r * per + i) * 16);
      float4 sum = q[0];
#pragma unroll
      for (int r = 1; r < S; r++) { sum.x += q[r].x; sum.y += q[r].y; sum.z += q[r].z; sum.w += q[r].w; }
      store_out<HILO>(out, (size_t)tok * N + rb * R + row, sum);
    }
  }
}

DEV void tma2d(u32 dst, const TmapT* tm, int c0, int c1, u32 bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((u64)tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma2d_mcast(u32 dst, const TmapT* tm, int c0, int c1, u32 bar, u16 mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((u64)tm), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DEV void mbar_arrive_cluster_pred(u32 bar, u32 rank, int pred) {
  asm volatile("{\n .reg .pred p;\n .reg .u32 ra;\n setp.ne.b32 p, %2, 0;\n @p mapa.shared::cluster.u32 ra, %0, %1;\n @p mbarrier.arrive.shared::cluster.b64 _, [ra];\n}"
               :: "r"(bar), "r"(rank), "r"(pred) : "memory");
}
DEV u64 sw128_desc(u32 addr) {
  return (u64)((addr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEV void wgmma_ss(float* d, u64 da, u64 db);
template <int N> DEV void wgmma_rs4(float* d, const u32 (&A)[4][4], u64 db0, u64 db1, u64 db2, u64 db3);
""" + "".join(_wgmma_src(n) for n in _WG_NS) + "".join(_wgmma_rs4_src(n) for n in _WGC_NS) + r"""
DEV void mbar_arrive_pred(u32 bar, int pred) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
               :: "r"(bar), "r"(pred) : "memory");
}
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
// Asynchronous store into rank `rank`'s copy of a shared-memory address, completing `bytes` on that
// rank's copy of mbarrier `bar`.
DEV u32 mapa_u32(u32 addr, u32 rank) {
  u32 r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV void st_async_f4_ra(u32 ra, u32 rb, float4 v) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
}
DEV void st_async_u4_ra(u32 ra, u32 rb, uint4 v) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rb) : "memory");
}
DEV void st_async_u2_ra(u32 ra, u32 rb, u32 x, u32 y) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
               :: "r"(ra), "r"(x), "r"(y), "r"(rb) : "memory");
}
DEV void st_async_u2(u32 addr, u32 bar, u32 rank, u32 x, u32 y) {
  u32 ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
               :: "r"(ra), "r"(x), "r"(y), "r"(rb) : "memory");
}
DEV void st_async_u4(u32 addr, u32 bar, u32 rank, uint4 v) {
  u32 ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rb) : "memory");
}
DEV u32 add_bf16x2(u32 a, u32 b) {
  u32 r;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DEV void st_async_f4(u32 addr, u32 bar, u32 rank, float4 v) {
  u32 ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(addr), "r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
}
DEV void stsm_x4_t(u32 addr, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEV void stsm_x2_t(u32 addr, u32 a, u32 b) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(addr), "r"(a), "r"(b) : "memory");
}
DEV void stg128_pred(void* ptr, uint4 v, int pred) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %5, 0;\n @p st.global.v4.u32 [%0], {%1,%2,%3,%4};\n}"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(pred) : "memory");
}
DEV void red_add_f4_pred(float* p, uint4 v, int pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n @q red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n}"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(pred) : "memory");
}
DEV void red_add_bf16x8_pred(void* p, uint4 v, int pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %5, 0;\n @q red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n}"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(pred) : "memory");
}
DEV int atom_add_acqrel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
DEV int ld_acquire(const int* p) {
  int r;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
  return r;
}
DEV void st_relaxed(int* p, int v) { asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV void red_add_f4(float* p, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}


// ---- Losslessly compressed weights (12 bits per value) for m <= 32 -------------------------------------------
// Per 64-row tile a base eb2 is chosen so that the top 7 exponent bits e_hi of almost every value lie in
// [eb2, eb2 + 7]. A value is stored as its low byte L8 (exponent LSB + mantissa) and a 4-bit code
// (sign << 3 | e_hi - eb2); decoding is bf16 = [sign, eb2 + delta | L8]. Values outside the window (escapes,
// ~0.01% for these weights; zeros and subnormals included) are stored as code 0 / L8 0, i.e. decoded as
// v' = bf16(eb2 << 8), and listed per tile with their exact bf16 bits; the kernel adds x[tok][k] * (w - v')
// for each, so the product uses exactly the original weights. Stream per (tile, k block): 3 planes x 128
// threads x 16 B = 6144 B in register-A wgmma fragment order (L8 of values 0..15, L8 of 16..31, codes).
DEV void cp_async4(u32 dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
DEV float selp_f32(int p, float a, float b) {
  float r;
  asm("{\n .reg .pred q;\n setp.ne.s32 q, %3, 0;\n selp.f32 %0, %1, %2, q;\n}" : "=f"(r) : "f"(a), "f"(b), "r"(p));
  return r;
}
DEV uint4 lds128u(u32 addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
// decode the thread's 32 values of one k block into A[4][4] (bf16x2 registers). eb = eb2 * 0x01010101.
// k16 step j: L bytes lw[2j] (values 8j..8j+3), lw[2j+1] (8j+4..8j+7); nibble word nw[j]: byte i low nibble =
// code of value 8j+i, high nibble = code of value 8j+4+i; code = sign << 3 | delta; bf16 = [sign, eb2+delta | L8].
DEV void decode_kb(u32 ws, int t, u32 eb, u32 (&A)[4][4], u32 emp_bar, int emp_pred) {
  const uint4 nb = lds128u(ws + 4096 + t * 16);
  const uint4 l0 = lds128u(ws + t * 16);
  const uint4 l1 = lds128u(ws + 2048 + t * 16);
  asm volatile("wgmma.wait_group.sync.aligned 1;" :: "r"(nb.x), "r"(l0.x), "r"(l1.x) : "memory");
  mbar_arrive_pred(emp_bar, emp_pred);
  const u32 lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  const u32 nw[4] = {nb.x, nb.y, nb.z, nb.w};
  asm("" : "+r"(eb));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const u32 w = nw[j];
    const u32 hlo = ((w & 0x07070707u) + eb) | ((w << 4) & 0x80808080u);
    const u32 hhi = (((w >> 4) & 0x07070707u) + eb) | (w & 0x80808080u);
    A[j][0] = __byte_perm(lw[2 * j], hlo, 0x5140u);
    A[j][1] = __byte_perm(lw[2 * j], hlo, 0x7362u);
    A[j][2] = __byte_perm(lw[2 * j + 1], hhi, 0x5140u);
    A[j][3] = __byte_perm(lw[2 * j + 1], hhi, 0x7362u);
  }
}

template <int BT, int ST, int S, int HC, int ROT>
__global__ void __cluster_dims__(1, S, 1) __launch_bounds__(320, 1)
wgc_gemm(const unsigned char* __restrict__ wpk, u64 eb2_arg, const __grid_constant__ TmapT tmX,
         u16* __restrict__ out, int m, int N, int K, const u16* __restrict__ xg, const int* __restrict__ pe_blk) {
  constexpr int WKB = 6144;
  constexpr int XKB = BT * 128;
  constexpr int XOFF = (WKB + 1023) / 1024 * 1024;  // x tile must stay 1024-aligned for the swizzle
  constexpr int STG = (XOFF + XKB + 1023) / 1024 * 1024;
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int MAXF = (NF + S - 1) / S;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);   // stays a shared pointer
  __shared__ __align__(8) u64 full[ST], empty[ST], rbar;
  constexpr int ESC_MAX = 128;
  constexpr int EBLK = 36 * 4 + ESC_MAX * 8 + 112;  // = WGC_EBLK: row-pair ranges, pad, entries, pad to 128 B
  __shared__ __align__(128) int eblk[EBLK / 4];
  __shared__ __align__(8) u64 hbar;
  int* erng = eblk;
  int2* esm = (int2*)(eblk + 36);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, split = blockIdx.y;
  const int nkb = K >> 6;
  const int rot = (ROT == 1) ? ((tile * 7) % nkb) : ((ROT == 2) ? (((tile & 7) * 8) % nkb) : 0);
  const int kb0 = split * nkb / S, kb1 = (split + 1) * nkb / S;
  const int kk0 = kb0 + rot < nkb ? kb0 + rot : kb0 + rot - nkb;
  const int nst = kb1 - kb0;
  const int f0 = split * NF / S, f1 = (split + 1) * NF / S;
  const u32 sbase = smem_u32(smem);
  const u32 rbase = sbase + ST * STG;
  constexpr int RECVB = S > 1 ? (S - 1) * MAXF * 128 * 16 : 0;
  constexpr int MAXT = 8 * MAXF;
  u32* XC = (u32*)(smem + ST * STG + RECVB);
  float* DL = (float*)(XC + 128 * MAXT);     // HC: escape corrections of the owned slots, [slot][thread] float4
  float d[NACC];
  if (warp == 8) {
    const unsigned char* wsrc = wpk + (size_t)tile * nkb * WKB;
    auto issue = [&](int i) {
      const int s = i % ST;
      const u32 fb = smem_u32(&full[s]);
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, WKB + XKB);
      int kk = kb0 + i + rot;
      if constexpr (ROT) if (kk >= nkb) kk -= nkb;
      tma_bulk_g2s(base, wsrc + (size_t)kk * WKB, WKB, fb);
      tma2d(base + XOFF, &tmX, kk * 64, 0, fb);
    };
    constexpr int P0 = ST < 4 ? ST : 4;           // stages issued before the remaining barrier inits
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(smem_u32(&full[s]), 1);
      mbar_init_fence();
      // stage 0's weight copy needs no tensor map: issue it before prefetching the descriptor
      mbar_expect_tx(smem_u32(&full[0]), WKB + XKB);
      tma_bulk_g2s(sbase, wsrc + (size_t)kk0 * WKB, WKB, smem_u32(&full[0]));
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      tma2d(sbase + XOFF, &tmX, kk0 * 64, 0, smem_u32(&full[0]));
      for (int i = 1; i < P0 && i < nst; i++) issue(i);
      for (int s = P0; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
      for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), 1);
      mbar_init(smem_u32(&rbar), 1);
      mbar_init_fence();
      if (S > 1 && f0 < f1) mbar_expect_tx(smem_u32(&rbar), (S - 1) * (f1 - f0) * 128 * 8);
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 320;" ::: "memory");
    constexpr int IFILL = (BT <= 16) ? (ST < 10 ? ST : 10) : (S == 3 ? (ST < 6 ? ST : 6) : P0);
    if (lane == 0) {
      for (int i = P0; i < IFILL && i < nst; i++) issue(i);
    }
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (lane == 0) {
      for (int i = IFILL; i < nst; i++) {
        if (i >= ST) mbar_wait(smem_u32(&empty[i % ST]), ((i / ST) & 1) ^ 1);
        issue(i);
      }
    }
    __syncwarp();
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else if (warp == 9) {
    // Escape helper: load this tile's escape list, cp.async the x words needed for the corrections of the tokens
    // this CTA stores (x[tok][k] for every escape (row, k) of the tile) into XC and, with HC, turn them into the
    // owned outputs' corrections x[tok][k] * (w - v') in DL, all off the main loop.
    if (lane == 0) {                           // the tile's escape block, before the start barrier
      mbar_init(smem_u32(&hbar), 1);
      mbar_init_fence();
      mbar_expect_tx(smem_u32(&hbar), EBLK);
      tma_bulk_g2s(smem_u32(eblk), pe_blk + (size_t)tile * (EBLK / 4), EBLK, smem_u32(&hbar));
    }
    asm volatile("bar.sync 2, 320;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    mbar_wait(smem_u32(&hbar), 0);
    const int ne = erng[32];                   // host: ne <= WGC_ESC_MAX
    const int t0 = 8 * f0, nt = max(0, min(8 * f1, m) - t0);
    for (int p = lane; p < ne * nt; p += 32) {
      const int e = p / nt, tk = p - e * nt;
      const int kk = esm[e].x >> 2;
      cp_async4(smem_u32(XC + e * MAXT + tk), xg + (size_t)(t0 + tk) * K + (kk & ~1));
    }
    // without HC the consumers' unrolled tail reads up to 3 rows past the list (times dv = 0): stale smem could be NaN
    if (!HC && lane < MAXT)
      XC[ne * MAXT + lane] = 0u;
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    if constexpr (HC) {
      // lane = row pair (rows rp%8 + 16(rp/8), +8): it owns those rows' corrections, so no two lanes share an output
      const int rp = lane;
      const int er0 = erng[rp], er1 = erng[rp + 1];
      const float vp = __uint_as_float((u32)eb2_arg << 24);
      float a0[MAXT], a1[MAXT];
#pragma unroll
      for (int tk = 0; tk < MAXT; tk++) { a0[tk] = 0.f; a1[tk] = 0.f; }
      for (int e = er0; e < er1; e++) {
        const int2 E = esm[e];
        const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
        const float dv = __uint_as_float((u32)E.y << 16) - vp;
        const float d0 = hi ? 0.f : dv, d1 = hi ? dv : 0.f;
        const u32 sh = (kk & 1) ? 0u : 16u;
#pragma unroll
        for (int q = 0; q < MAXT; q += 4) {
          const uint4 w4 = *(const uint4*)(XC + e * MAXT + q);
          const u32 wv[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float xv = q + i < nt ? __uint_as_float((wv[i] << sh) & 0xFFFF0000u) : 0.f;
            a0[q + i] += xv * d0;
            a1[q + i] += xv * d1;
          }
        }
      }
      // fragment order: token pair (tk, tk + 1) of slot tk / 8 is thread 32(rp/8) + 4(rp%8) + (tk%8)/2,
      // components (row, tk), (row, tk + 1), (row + 8, tk), (row + 8, tk + 1)
      const int tb = 32 * (rp >> 3) + 4 * (rp & 7);
#pragma unroll
      for (int tk = 0; tk < MAXT; tk += 2)
        *(float4*)(DL + ((tk >> 3) * 128 + tb + ((tk & 7) >> 1)) * 4) = make_float4(a0[tk], a0[tk + 1], a1[tk], a1[tk + 1]);
    }
    asm volatile("bar.arrive 4, 160;" ::: "memory");
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else {
    asm volatile("bar.sync 2, 320;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x & 127;
    const int wgi = __shfl_sync(0xffffffffu, threadIdx.x >> 7, 0);
    const u32 eb2 = (u32)eb2_arg;
    const u32 eb = eb2 * 0x01010101u;
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
#define WGC_STEP(AB, II, PREV)                                                                \
    {                                                                                           \
      const int s_ = (II) % ST;                                                                 \
      mbar_wait(smem_u32(&full[s_]), ((II) / ST) & 1);                                          \
      const u32 base_ = sbase + s_ * STG;                                                       \
      decode_kb(base_, t, eb, AB, smem_u32(&empty[((PREV) + ST) % ST]), (PREV) >= 0 && t == 0); \
      const u32 xb_ = base_ + XOFF;                                                             \
      const u64 db_ = sw128_desc(xb_); \
      wgmma_rs4<BT>(d, AB, db_, db_ + 2, db_ + 4, db_ + 6); \
    }
    int i = wgi;
#pragma unroll 1
    for (; i + 2 < nst; i += 4) {
      WGC_STEP(A0, i, i - 2)
      WGC_STEP(A1, i + 2, i)
    }
    if (i < nst) { WGC_STEP(A0, i, i - 2) i += 2; }
    wgmma_wait<0>();
#pragma unroll
    for (int q = 0; q < NACC; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    named_bar(3, 256);                        // both consumer groups are done with the stage buffers
    if constexpr (S == 2 && (NF % 2 == 0)) {
      constexpr int F1 = NF / 2;
      if (wgi == 1) {
#pragma unroll
        for (int j = 0; j < F1; j++) {
          *(float4*)(smem + (j * 128 + t) * 16) = make_float4(
              selp_f32(split, d[4 * (F1 + j)], d[4 * j]),
              selp_f32(split, d[4 * (F1 + j) + 1], d[4 * j + 1]),
              selp_f32(split, d[4 * (F1 + j) + 2], d[4 * j + 2]),
              selp_f32(split, d[4 * (F1 + j) + 3], d[4 * j + 3]));
        }
      } else {
#pragma unroll
        for (int j = 0; j < F1; j++) {
          *(float4*)(smem + ((F1 + j) * 128 + t) * 16) = make_float4(
              selp_f32(split, d[4 * j], d[4 * (F1 + j)]),
              selp_f32(split, d[4 * j + 1], d[4 * (F1 + j) + 1]),
              selp_f32(split, d[4 * j + 2], d[4 * (F1 + j) + 2]),
              selp_f32(split, d[4 * j + 3], d[4 * (F1 + j) + 3]));
        }
      }
      named_bar(3, 256);
      if (wgi == 1) {
        float4 p_send[F1];
#pragma unroll
        for (int j = 0; j < F1; j++) {
          const float4 v = *(const float4*)(smem + ((F1 + j) * 128 + t) * 16);
          p_send[j] = make_float4(
              selp_f32(split, d[4 * j], d[4 * (F1 + j)]) + v.x,
              selp_f32(split, d[4 * j + 1], d[4 * (F1 + j) + 1]) + v.y,
              selp_f32(split, d[4 * j + 2], d[4 * (F1 + j) + 2]) + v.z,
              selp_f32(split, d[4 * j + 3], d[4 * (F1 + j) + 3]) + v.w);
        }
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        const u32 peer = split ^ 1;
        const u32 rb = mapa_u32(smem_u32(&rbar), peer);
        if constexpr (MAXF == 2) {
          const u32 ra0 = mapa_u32(rbase + t * 16, peer);
          st_async_u4_ra(ra0, rb, make_uint4(
              pack_bf16x2(p_send[0].x, p_send[0].y), pack_bf16x2(p_send[0].z, p_send[0].w),
              pack_bf16x2(p_send[1].x, p_send[1].y), pack_bf16x2(p_send[1].z, p_send[1].w)));
        } else {
          const u32 ra0 = mapa_u32(rbase + t * 8, peer);
#pragma unroll
          for (int j = 0; j < F1; j++) {
            st_async_u2_ra(ra0 + j * 1024, rb,
                           pack_bf16x2(p_send[j].x, p_send[j].y),
                           pack_bf16x2(p_send[j].z, p_send[j].w));
          }
        }
        cluster_sync_all();
      }
    } else {
      if (wgi == 1) {
#pragma unroll
        for (int f = 0; f < NF; f++) *(float4*)(smem + (f * 128 + t) * 16) = make_float4(d[4 * f], d[4 * f + 1], d[4 * f + 2], d[4 * f + 3]);
      }
      named_bar(3, 256);
      if (wgi == 1 && S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
    }
    if (wgi == 0) {
    if constexpr (!(S == 2 && (NF % 2 == 0))) {
#pragma unroll
    for (int f = 0; f < NF; f++) {
      const float4 v = *(const float4*)(smem + (f * 128 + t) * 16);
      d[4 * f] += v.x; d[4 * f + 1] += v.y; d[4 * f + 2] += v.z; d[4 * f + 3] += v.w;
    }
    if (S > 1) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      if constexpr (S == 3 && NF == 4) {
        const u32 peer0 = (split == 0) ? 1u : 0u;
        const int pslot0 = (split == 2) ? 1 : 0;
        const u32 q0 = pack_bf16x2(selp_f32(split == 0, d[4], d[0]), selp_f32(split == 0, d[5], d[1]));
        const u32 q1 = pack_bf16x2(selp_f32(split == 0, d[6], d[2]), selp_f32(split == 0, d[7], d[3]));
        st_async_u2_ra(mapa_u32(rbase + (pslot0 * MAXF * 128 + t) * 8, peer0), mapa_u32(smem_u32(&rbar), peer0), q0, q1);
        if (split < 2) {
          st_async_u4_ra(mapa_u32(rbase + (split * 128 + t) * 16, 2u), mapa_u32(smem_u32(&rbar), 2u),
                         make_uint4(pack_bf16x2(d[8], d[9]), pack_bf16x2(d[10], d[11]),
                                    pack_bf16x2(d[12], d[13]), pack_bf16x2(d[14], d[15])));
        } else {
          st_async_u2_ra(mapa_u32(rbase + (MAXF * 128 + t) * 8, 1u), mapa_u32(smem_u32(&rbar), 1u),
                         pack_bf16x2(d[4], d[5]), pack_bf16x2(d[6], d[7]));
        }
      } else {
#pragma unroll
        for (int f = 0; f < NF; f++) {
          int o = 0;
#pragma unroll
          for (int j = 1; j < S; j++) o += (f >= j * NF / S);
          int o_next = -1;
          if (f + 1 < NF) {
            o_next = 0;
#pragma unroll
            for (int j = 1; j < S; j++) o_next += (f + 1 >= j * NF / S);
          }
          if (o != split) {
            const int pslot = (S == 2) ? 0 : (split < o ? split : split - 1);
            const u32 p0 = pack_bf16x2(d[4 * f], d[4 * f + 1]);
            const u32 p1 = pack_bf16x2(d[4 * f + 2], d[4 * f + 3]);
            if (o_next == o) {
              const u32 p2 = pack_bf16x2(d[4 * f + 4], d[4 * f + 5]);
              const u32 p3 = pack_bf16x2(d[4 * f + 6], d[4 * f + 7]);
              st_async_u4(rbase + (pslot * 128 + t) * 16, smem_u32(&rbar), o, make_uint4(p0, p1, p2, p3));
            } else if (f == 0 || o != (([&](){ int op = 0; for (int j = 1; j < S; j++) op += (f - 1 >= j * NF / S); return op; })())) {
              st_async_u2(rbase + ((pslot * MAXF + f - o * NF / S) * 128 + t) * 8, smem_u32(&rbar), o, p0, p1);
            }
          }
        }
      }
    }
    }
    constexpr int SR = 64 + 8;
    float4 av[MAXF];
    if constexpr (S == 2 && (NF % 2 == 0)) {
      constexpr int F1 = NF / 2;
#pragma unroll
      for (int j = 0; j < F1; j++) {
        const float4 v = *(const float4*)(smem + (j * 128 + t) * 16);
        av[j] = make_float4(
            selp_f32(split, d[4 * (F1 + j)], d[4 * j]) + v.x,
            selp_f32(split, d[4 * (F1 + j) + 1], d[4 * j + 1]) + v.y,
            selp_f32(split, d[4 * (F1 + j) + 2], d[4 * j + 2]) + v.z,
            selp_f32(split, d[4 * (F1 + j) + 3], d[4 * j + 3]) + v.w);
      }
      asm volatile("bar.sync 4, 160;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
    asm volatile("bar.sync 4, 160;" ::: "memory");     // the escape corrections (HC) or the x words are in smem
#pragma unroll
    for (int j = 0; j < MAXF; j++) {
      if constexpr (S == 1 || NF == 1) {
        av[j] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
      } else if constexpr (S == 2) {
        constexpr int F1 = NF / 2;
        const int idx1 = (F1 + j < NF) ? (F1 + j) : 0;
        av[j] = make_float4(selp_f32(split, d[4 * idx1], d[4 * j]),
                            selp_f32(split, d[4 * idx1 + 1], d[4 * j + 1]),
                            selp_f32(split, d[4 * idx1 + 2], d[4 * j + 2]),
                            selp_f32(split, d[4 * idx1 + 3], d[4 * j + 3]));
      } else if constexpr (S == 3) {
        constexpr int F1 = NF / 3, F2 = (2 * NF) / 3;
        const int idx1 = (F1 + j < NF) ? (F1 + j) : 0;
        const int idx2 = (F2 + j < NF) ? (F2 + j) : 0;
        const float4 a0 = make_float4(selp_f32(split == 1, d[4 * idx1], d[4 * j]),
                                      selp_f32(split == 1, d[4 * idx1 + 1], d[4 * j + 1]),
                                      selp_f32(split == 1, d[4 * idx1 + 2], d[4 * j + 2]),
                                      selp_f32(split == 1, d[4 * idx1 + 3], d[4 * j + 3]));
        av[j] = make_float4(selp_f32(split == 2, d[4 * idx2], a0.x),
                            selp_f32(split == 2, d[4 * idx2 + 1], a0.y),
                            selp_f32(split == 2, d[4 * idx2 + 2], a0.z),
                            selp_f32(split == 2, d[4 * idx2 + 3], a0.w));
      } else {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int f = 0; f < NF; f++) {
          const int q = f == f0 + j;
          a.x = selp_f32(q, d[4 * f], a.x); a.y = selp_f32(q, d[4 * f + 1], a.y);
          a.z = selp_f32(q, d[4 * f + 2], a.z); a.w = selp_f32(q, d[4 * f + 3], a.w);
        }
        av[j] = a;
      }
    }
    }
    if constexpr (HC) {
#pragma unroll
      for (int j = 0; j < MAXF; j++) {
        const float4 c = *(const float4*)(DL + (j * 128 + t) * 4);
        av[j].x += c.x; av[j].y += c.y; av[j].z += c.z; av[j].w += c.w;
      }
    }
    if constexpr (!HC) {
      if (f0 < f1) {
        const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
        const int er0 = erng[rpi], er1 = erng[rpi + 1];
        const float vp = __uint_as_float(eb2 << 24);
        constexpr int EU = 2;
        for (int eb = er0; eb < er1; eb += EU) {
          int2 E[EU];
#pragma unroll
          for (int i = 0; i < EU; i++) E[i] = (eb + i < er1) ? esm[eb + i] : make_int2(0, 0);
          uint2 xw[EU][MAXF];
#pragma unroll
          for (int i = 0; i < EU; i++)
#pragma unroll
            for (int j = 0; j < MAXF; j++) xw[i][j] = *(const uint2*)(XC + (eb + i) * MAXT + 8 * j + 2 * (t & 3));
#pragma unroll
          for (int i = 0; i < EU; i++) {
            const int kk = E[i].x >> 2, hi = (E[i].x >> 1) & 1;
            const float dv = (eb + i < er1) ? __uint_as_float((u32)E[i].y << 16) - vp : 0.f;
            const u32 sh = (kk & 1) ? 0u : 16u;
#pragma unroll
            for (int j = 0; j < MAXF; j++) {
              const float x0 = __uint_as_float((xw[i][j].x << sh) & 0xFFFF0000u) * dv;
              const float x1 = __uint_as_float((xw[i][j].y << sh) & 0xFFFF0000u) * dv;
              if (hi) { av[j].z += x0; av[j].w += x1; } else { av[j].x += x0; av[j].y += x1; }
            }
          }
        }
      }
    }
    u32 pk[MAXF][2];
#pragma unroll
    for (int j = 0; j < MAXF; j++) {
      pk[j][0] = pack_bf16x2(av[j].x, av[j].y);
      pk[j][1] = pack_bf16x2(av[j].z, av[j].w);
    }
    if (S > 1) {
      if (f0 < f1) mbar_wait(smem_u32(&rbar), 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    }
    if (f0 < f1) {
      if constexpr (S > 1 && MAXF == 2) {
#pragma unroll
        for (int p = 0; p + 1 < S; p++) {
          if (f1 - f0 == 2) {
            const uint4 rv = lds128u(rbase + (p * 128 + t) * 16);
            pk[0][0] = add_bf16x2(pk[0][0], rv.x);
            pk[0][1] = add_bf16x2(pk[0][1], rv.y);
            pk[1][0] = add_bf16x2(pk[1][0], rv.z);
            pk[1][1] = add_bf16x2(pk[1][1], rv.w);
          } else {
            const uint2 rv = *(const uint2*)(smem + ST * STG + (p * MAXF * 128 + t) * 8);
            pk[0][0] = add_bf16x2(pk[0][0], rv.x);
            pk[0][1] = add_bf16x2(pk[0][1], rv.y);
          }
        }
      } else if constexpr (S > 1) {
#pragma unroll
        for (int p = 0; p + 1 < S; p++)
#pragma unroll
          for (int j = 0; j < MAXF; j++) {
            const uint2 rv = *(const uint2*)(smem + ST * STG + ((p * MAXF + j) * 128 + t) * 8);
            pk[j][0] = add_bf16x2(pk[j][0], rv.x);
            pk[j][1] = add_bf16x2(pk[j][1], rv.y);
          }
      }
      if constexpr (MAXF == 1 && S == 1) {
        const int row = tile * 64 + (t >> 5) * 16 + ((t & 31) >> 2);
        const int tok = 8 * f0 + 2 * (t & 3);
        const u32 lo = pk[0][0];
        const u32 hi = pk[0][1];
        if (tok < m) {
          out[(size_t)tok * N + row] = (u16)lo;
          out[(size_t)tok * N + row + 8] = (u16)hi;
        }
        if (tok + 1 < m) {
          out[(size_t)(tok + 1) * N + row] = (u16)(lo >> 16);
          out[(size_t)(tok + 1) * N + row + 8] = (u16)(hi >> 16);
        }
      } else {
        const int l = t & 31, mi = l >> 3, r8 = l & 7;
        const int wrow = (t >> 5) * 16 + (mi & 1) * 8;
        const u32 sb0 = sbase + ((8 * (mi >> 1) + r8) * SR + wrow) * 2;
#pragma unroll
        for (int j = 0; j < MAXF; j += 2) {
          if (j + 1 < MAXF) {
            stsm_x4_t(sb0 + j * (8 * SR * 2), pk[j][0], pk[j][1], pk[j + 1][0], pk[j + 1][1]);
          } else {
            stsm_x2_t(sbase + ((8 * j + r8) * SR + wrow) * 2, pk[j][0], pk[j][1]);
          }
        }
        named_bar(1, 128);
        constexpr int NWV = (MAXF + 1) / 2;
        const int tl0 = t >> 3, c = t & 7;
        const u32 st_addr = sbase + (tl0 * SR + c * 8) * 2;
        const int ntok = min(8 * f1, m) - 8 * f0;
        const u32 stride16 = (u32)N * 16u;
        u16* out_base = out + (u64)(u32)(8 * f0 + tl0) * (u32)N + tile * 64 + c * 8;
        uint4 sv[NWV];
#pragma unroll
        for (int u = 0; u < NWV; u++) sv[u] = lds128u(st_addr + u * (16 * SR * 2));
#pragma unroll
        for (int u = 0; u < NWV; u++) {
          stg128_pred(out_base + (u64)(u * stride16), sv[u], u * 16 + tl0 < ntok);
        }
      }
    }
    if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
}

DEV u32 lds32u(u32 addr) {
  u32 v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}

template <bool WAIT1>
DEV void decode_kb13(u32 ws, int t, u32 eb, u32 (&A)[4][4], u32 emp_bar, int emp_pred) {
  const uint4 nb = lds128u(ws + 4096 + t * 16);
  const u32 sb = lds32u(ws + 6144 + t * 4);
  const uint4 l0 = lds128u(ws + t * 16);
  const uint4 l1 = lds128u(ws + 2048 + t * 16);
  if constexpr (WAIT1) {
    asm volatile("wgmma.wait_group.sync.aligned 1;" :: "r"(nb.x), "r"(sb), "r"(l0.x), "r"(l1.x) : "memory");
    mbar_arrive_pred(emp_bar, emp_pred);
  }
  const u32 lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  const u32 nw[4] = {nb.x, nb.y, nb.z, nb.w};
  asm("" : "+r"(eb));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const u32 w = nw[j];
    const u32 hlo = ((w & 0x0f0f0f0fu) + eb) | ((sb << (2 * j)) & 0x80808080u);
    const u32 hhi = (((w >> 4) & 0x0f0f0f0fu) + eb) | ((sb << (2 * j + 1)) & 0x80808080u);
    A[j][0] = __byte_perm(lw[2 * j], hlo, 0x5140u);
    A[j][1] = __byte_perm(lw[2 * j], hlo, 0x7362u);
    A[j][2] = __byte_perm(lw[2 * j + 1], hhi, 0x5140u);
    A[j][3] = __byte_perm(lw[2 * j + 1], hhi, 0x7362u);
  }
}

template <int BT, int ST, int S>
__global__ void __cluster_dims__(1, S, 1) __launch_bounds__(288, 1)
wgc13_u8_gemm(const unsigned char* __restrict__ wpk, u64 eb_arg, const __grid_constant__ TmapT tmX,
              u16* __restrict__ out, int m, int N, int K, const u16* __restrict__ xg, const int* __restrict__ pe_blk) {
  constexpr int WKB = 6656;
  constexpr int XOFF = 7168;
  constexpr int XKB = BT * 128;
  constexpr int STG = XOFF + XKB;
  constexpr int NACC = BT / 2;
  constexpr int RECVB = 2 * S * 16 * 16;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 rbase = sbase + ST * STG;
  const u32 full_b = rbase + RECVB;
  const u32 rbar_b = full_b + ST * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, split = blockIdx.y;
  const int nkb = K >> 6;
  const int kb0 = split * ST;
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * WKB;
    auto issue = [&](int i) {
      const u32 fb = full_b + i * 8;
      const u32 base = sbase + i * STG;
      mbar_expect_tx(fb, WKB + XKB);
      tma_bulk_g2s(base, wsrc + (size_t)i * WKB, WKB, fb);
      tma2d(base + XOFF, &tmX, (kb0 + i) * 64, 0, fb);
    };
    constexpr int P0 = 4;
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(full_b + s * 8, 1);
      mbar_init_fence();
      mbar_expect_tx(full_b, WKB + XKB);
      tma_bulk_g2s(sbase, wsrc, WKB, full_b);
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      tma2d(sbase + XOFF, &tmX, kb0 * 64, 0, full_b);
      for (int i = 1; i < P0; i++) issue(i);
      for (int s = P0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      mbar_init(rbar_b, 1);
      mbar_init_fence();
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (lane == 0) {
#pragma unroll
      for (int i = P0; i < ST; i++) issue(i);
    }
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x & 127;
    const int wgi = __shfl_sync(0xffffffffu, threadIdx.x >> 7, 0);
    const u32 eb = (u32)eb_arg * 0x01010101u;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
    {
      const int i0 = wgi, i1 = wgi + 2, i2 = wgi + 4, i3 = wgi + 6;
      {
        mbar_wait(full_b + i0 * 8, 0);
        const u32 base_ = sbase + i0 * STG;
        decode_kb13<false>(base_, t, eb, A0, 0, 0);
        const u64 db_ = sw128_desc(base_ + XOFF);
        wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
      }
      {
        mbar_wait(full_b + i1 * 8, 0);
        const u32 base_ = sbase + i1 * STG;
        decode_kb13<false>(base_, t, eb, A1, 0, 0);
        const u64 db_ = sw128_desc(base_ + XOFF);
        wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
      }
      {
        mbar_wait(full_b + i2 * 8, 0);
        const u32 base_ = sbase + i2 * STG;
        decode_kb13<true>(base_, t, eb, A0, 0, 0);
        const u64 db_ = sw128_desc(base_ + XOFF);
        wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
      }
      {
        mbar_wait(full_b + i3 * 8, 0);
        const u32 base_ = sbase + i3 * STG;
        decode_kb13<true>(base_, t, eb, A1, 0, 0);
        const u64 db_ = sw128_desc(base_ + XOFF);
        wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    if (threadIdx.x == 0) mbar_expect_tx(rbar_b, (2 * S - 1) * 16 * 16);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int o = t >> 4, idx = t & 15;
    const float4 v = make_float4(d[0], d[1], d[2], d[3]);
    if (o != split) {
      const int pslot = wgi * (S - 1) + (split < o ? split : split - 1);
      st_async_f4(rbase + (pslot * 16 + idx) * 16, rbar_b, o, v);
    } else if (wgi == 1) {
      st_async_f4(rbase + (2 * (S - 1) * 16 + idx) * 16, rbar_b, split, v);
    } else {
      const int* erng = pe_blk + (size_t)tile * 64;
      if (__builtin_expect(erng[32] > 0, 0)) {
        const int2* esm = (const int2*)(erng + 36);
        const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
        const int er0 = erng[rpi], er1 = erng[rpi + 1];
        const float vp = __uint_as_float((u32)eb_arg << 24);
        const int tk0 = 2 * (t & 3);
        for (int e = er0; e < er1; e++) {
          const int2 E = esm[e];
          const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
          const float dv = __uint_as_float((u32)E.y << 16) - vp;
          const float x0 = (tk0 < m) ? (__uint_as_float((u32)xg[(size_t)tk0 * K + kk] << 16) * dv) : 0.f;
          const float x1 = (tk0 + 1 < m) ? (__uint_as_float((u32)xg[(size_t)(tk0 + 1) * K + kk] << 16) * dv) : 0.f;
          if (hi) { d[2] += x0; d[3] += x1; } else { d[0] += x0; d[1] += x1; }
        }
      }
      mbar_wait(rbar_b, 0);
#pragma unroll
      for (int p = 0; p < 2 * S - 1; p++) {
        const uint4 rv = lds128u(rbase + (p * 16 + idx) * 16);
        d[0] += __uint_as_float(rv.x);
        d[1] += __uint_as_float(rv.y);
        d[2] += __uint_as_float(rv.z);
        d[3] += __uint_as_float(rv.w);
      }
      const int g0 = idx >> 2, tq = idx & 3;
      const u32 lo = pack_bf16x2(d[0], d[1]);
      const u32 hi = pack_bf16x2(d[2], d[3]);
      const u16 lo0 = (u16)lo, lo1 = (u16)(lo >> 16), hi0 = (u16)hi, hi1 = (u16)(hi >> 16);
      asm volatile("st.shared.u16 [%0], %1;" :: "r"(sbase + ((2 * tq) * 8 + g0) * 2), "h"(lo0) : "memory");
      asm volatile("st.shared.u16 [%0], %1;" :: "r"(sbase + ((2 * tq) * 8 + 4 + g0) * 2), "h"(hi0) : "memory");
      asm volatile("st.shared.u16 [%0], %1;" :: "r"(sbase + ((2 * tq + 1) * 8 + g0) * 2), "h"(lo1) : "memory");
      asm volatile("st.shared.u16 [%0], %1;" :: "r"(sbase + ((2 * tq + 1) * 8 + 4 + g0) * 2), "h"(hi1) : "memory");
      __syncwarp((split & 1) ? 0xffff0000u : 0x0000ffffu);
      const int tok = idx >> 1, half = idx & 1;
      const int row0 = tile * 64 + (split >> 1) * 16 + (split & 1) * 4 + half * 8;
      if (tok < m) {
        uint2 sv;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(sv.x), "=r"(sv.y) : "r"(sbase + idx * 8));
        *(uint2*)(out + (size_t)tok * N + row0) = sv;
      }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}

DEV u32 selp_u32(int p, u32 a, u32 b) {
  u32 r;
  asm("{\n .reg .pred q;\n setp.ne.s32 q, %3, 0;\n selp.b32 %0, %1, %2, q;\n}" : "=r"(r) : "r"(a), "r"(b), "r"(p));
  return r;
}
DEV uint2 lds_u64(u32 addr) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr)); return v; }
DEV float4 lds_f4(u32 a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
DEV void sts_f4(u32 a, float4 v) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEV void tma2d_s2g(const void* tmap, int c0, int c1, u32 src) {
  asm volatile(
    "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n\t"
    "cp.async.bulk.commit_group;"
    :: "l"((u64)tmap), "r"(c0), "r"(c1), "r"(src) : "memory");
}
DEV void step_ring(int& s, int& par, int st) {
  s++;
  if (s == st) {
    s = 0;
    par ^= 1;
  }
}

template <int BT, int ST, int S>
__global__ void __cluster_dims__(1, S, 1) __launch_bounds__(288, 1)
wgc13_t2(const unsigned char* __restrict__ wpk, u64 eb2_arg, const __grid_constant__ TmapT tmX,
         const __grid_constant__ TmapT tmOut, u16* __restrict__ out, int m, int N, int K,
         const u16* __restrict__ xg, const int* __restrict__ pe_blk) {
  constexpr int WKB = 6656;
  constexpr int XOFF = 7168;
  constexpr int XKB = BT * 128;
  constexpr int STG = XOFF + 2 * XKB;
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int MAXF = (((NF + S - 1) / S + 1) & ~1);
  constexpr int RECV_WG = (S == 2) ? (NF * 128 * 8) : (S > 2 ? (S - 1) * MAXF * 128 * 8 : 0);
  constexpr int RECVB = (S == 2) ? RECV_WG : (2 * RECV_WG);
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 rbase = sbase + ST * STG;
  const u32 full_b = rbase + RECVB;
  const u32 empty_b = full_b + ST * 8;
  const u32 rbar_b = empty_b + ST * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, split = blockIdx.y;
  const int nkb = K >> 6;
  const int kb0 = split * nkb / S, kb1 = (split + 1) * nkb / S;
  const int nst = kb1 - kb0;

  if (warp == 8) {
    const bool INTERLEAVED = (K >= 4096);
    const int wstride = INTERLEAVED ? (2 * WKB) : WKB;
    const unsigned char* wsrc = INTERLEAVED
        ? (wpk + (((size_t)(tile >> 1) * nkb + kb0) * 2 + (tile & 1)) * WKB)
        : (wpk + ((size_t)tile * nkb + kb0) * WKB);
    auto issue = [&](int i, int s) {
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, WKB + 2 * XKB);
      tma_bulk_g2s(base, wsrc + (size_t)i * wstride, WKB, fb);
      tma2d(base + XOFF, &tmX, (kb0 + i) * 64, 0, fb);
      tma2d(base + XOFF + XKB, &tmX, (kb0 + i) * 64, BT, fb);
    };
    constexpr int P0 = ST < 2 ? ST : 2;
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(full_b + s * 8, 1);
      mbar_init_fence();
      mbar_expect_tx(full_b, WKB + 2 * XKB);
      tma_bulk_g2s(sbase, wsrc, WKB, full_b);
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      if constexpr (S <= 2) asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmOut) : "memory");
      tma2d(sbase + XOFF, &tmX, kb0 * 64, 0, full_b);
      tma2d(sbase + XOFF + XKB, &tmX, kb0 * 64, BT, full_b);
      for (int i = 1; i < P0 && i < nst; i++) issue(i, i);
      for (int s = P0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 2);
      if constexpr (S > 1) {
        mbar_init(rbar_b, 1);
        mbar_init(rbar_b + 8, 1);
      }
      mbar_init_fence();
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (lane == 0) {
      int s = P0 % ST, par = P0 >= ST ? 0 : 1;
      for (int i = P0; i < nst; i++) {
        if (i >= ST) mbar_wait(empty_b + s * 8, par);
        issue(i, s);
        step_ring(s, par, ST);
      }
    }
    __syncwarp();
    if constexpr (S > 1) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    if constexpr (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x & 127;
    const int wgi = __shfl_sync(0xffffffffu, threadIdx.x >> 7, 0);
    const u32 eb2 = (u32)eb2_arg;
    const u32 eb = eb2 * 0x01010101u;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
    const u32 xoff = XOFF + wgi * XKB;
    int s = 0, par = 0, prev_s = 0;
#define WGC13_T2_STEP(AB, II) \
    { \
      mbar_wait(full_b + s * 8, par); \
      const u32 base_ = sbase + s * STG; \
      decode_kb13<false>(base_, t, eb, AB, 0, 0); \
      const u64 db_ = sw128_desc(base_ + xoff); \
      wgmma_rs4<BT>(d, AB, db_, db_ + 2, db_ + 4, db_ + 6); \
      wgmma_wait<1>(); \
      mbar_arrive_pred(empty_b + prev_s * 8, (II) > 0 && t == 0); \
      prev_s = s; \
      step_ring(s, par, ST); \
    }
    int i = 0;
#pragma unroll 1
    for (; i + 1 < nst; i += 2) {
      WGC13_T2_STEP(A0, i)
      WGC13_T2_STEP(A1, i + 1)
    }
    if (i < nst) { WGC13_T2_STEP(A0, i) }
#undef WGC13_T2_STEP
    wgmma_wait<0>();
#pragma unroll
    for (int q = 0; q < NACC; q++) asm volatile("" : "+f"(d[q]) :: "memory");

    const int* erng = pe_blk + (size_t)tile * 64;
    const bool do_esc = (S == 1) || (S == 2 && wgi == split) || (S == 3 && split == 0);
    if (do_esc && __builtin_expect(erng[32] > 0, 0)) {
      const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
      const int er0 = erng[rpi], er1 = erng[rpi + 1];
      if (er0 < er1) {
        const u16* xg_ = xg + (size_t)(wgi * BT + 2 * (t & 3)) * K;
        const int2* esm_ = (const int2*)(erng + 36);
        u32 eb2_ = eb2;
        asm volatile("" : "+l"(xg_), "+l"(esm_), "+r"(eb2_));
        const float vp = __uint_as_float(eb2_ << 24);
        for (int e = er0; e < er1; e++) {
          const int2 E = esm_[e];
          const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
          const float dv = __uint_as_float((u32)E.y << 16) - vp;
          const float d0 = hi ? 0.f : dv, d1 = hi ? dv : 0.f;
#pragma unroll
          for (int j = 0; j < NF; j++) {
            const int tk0 = wgi * BT + 8 * j + 2 * (t & 3);
            const float x0 = (tk0 < m) ? __uint_as_float((u32)xg_[(size_t)(8 * j) * K + kk] << 16) : 0.f;
            const float x1 = (tk0 + 1 < m) ? __uint_as_float((u32)xg_[(size_t)(8 * j + 1) * K + kk] << 16) : 0.f;
            d[4 * j + 0] += x0 * d0; d[4 * j + 1] += x1 * d0;
            d[4 * j + 2] += x0 * d1; d[4 * j + 3] += x1 * d1;
          }
        }
      }
    }

    if constexpr (S == 1) {
      named_bar(3, 256);
      const int l = t & 31, mi = l >> 3, j8 = l & 7;
      const int wrow = ((t >> 5) * 16 + (mi & 1) * 8) ^ (j8 << 3);
      const u32 my_sbase = sbase + wgi * (BT * 64 * 2);
#pragma unroll
      for (int f = 0; f < NF; f += 2) {
        const u32 p00 = pack_bf16x2(d[4 * f], d[4 * f + 1]);
        const u32 p01 = pack_bf16x2(d[4 * f + 2], d[4 * f + 3]);
        if (f + 1 < NF) {
          const u32 p10 = pack_bf16x2(d[4 * f + 4], d[4 * f + 5]);
          const u32 p11 = pack_bf16x2(d[4 * f + 6], d[4 * f + 7]);
          stsm_x4_t(my_sbase + ((8 * (f + (mi >> 1)) + j8) * 64 + wrow) * 2, p00, p01, p10, p11);
        } else {
          stsm_x2_t(my_sbase + ((8 * f + j8) * 64 + wrow) * 2, p00, p01);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (wgi == 0) {
        named_bar(1, 128);
        if (t == 0) tma2d_s2g(&tmOut, tile * 64, 0, sbase);
      } else {
        named_bar(4, 128);
        if (t == 0) tma2d_s2g(&tmOut, tile * 64, BT, my_sbase);
      }
    } else if constexpr (S == 2) {
      if (threadIdx.x == 0) mbar_expect_tx(rbar_b, NF * 128 * 8);
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (wgi != split) {
        const u32 peer = split ^ 1;
        const u32 ra0 = mapa_u32(rbase + t * 8, peer);
        const u32 rb = mapa_u32(rbar_b, peer);
#pragma unroll
        for (int f = 0; f < NF; f++) {
          st_async_u2_ra(ra0 + f * 1024, rb, pack_bf16x2(d[4 * f], d[4 * f + 1]), pack_bf16x2(d[4 * f + 2], d[4 * f + 3]));
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      } else {
        u32 pk[NF][2];
#pragma unroll
        for (int f = 0; f < NF; f++) {
          pk[f][0] = pack_bf16x2(d[4 * f], d[4 * f + 1]);
          pk[f][1] = pack_bf16x2(d[4 * f + 2], d[4 * f + 3]);
        }
        mbar_wait(rbar_b, 0);
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#pragma unroll
        for (int f = 0; f < NF; f++) {
          const uint2 rv = lds_u64(rbase + (f * 128 + t) * 8);
          pk[f][0] = add_bf16x2(pk[f][0], rv.x);
          pk[f][1] = add_bf16x2(pk[f][1], rv.y);
        }
        const int l = t & 31, mi = l >> 3, j8 = l & 7;
        const int wrow = ((t >> 5) * 16 + (mi & 1) * 8) ^ (j8 << 3);
#pragma unroll
        for (int f = 0; f < NF; f += 2) {
          if (f + 1 < NF) {
            stsm_x4_t(sbase + ((8 * (f + (mi >> 1)) + j8) * 64 + wrow) * 2, pk[f][0], pk[f][1], pk[f + 1][0], pk[f + 1][1]);
          } else {
            stsm_x2_t(sbase + ((8 * f + j8) * 64 + wrow) * 2, pk[f][0], pk[f][1]);
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        named_bar(1, 128);
        if (t == 0) tma2d_s2g(&tmOut, tile * 64, split * BT, sbase);
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      }
    } else {
      const int f0 = split * MAXF, f1 = min(NF, (split + 1) * MAXF);
      const int nown = max(0, f1 - f0);
      const u32 my_rbase = rbase + wgi * RECV_WG;
      const u32 my_rbar = rbar_b + wgi * 8;
      u32 pk_all[NF][2];
#pragma unroll
      for (int f = 0; f < NF; f++) {
        pk_all[f][0] = pack_bf16x2(d[4 * f], d[4 * f + 1]);
        pk_all[f][1] = pack_bf16x2(d[4 * f + 2], d[4 * f + 3]);
      }
      if (t == 0 && nown > 0) mbar_expect_tx(my_rbar, (S - 1) * nown * 128 * 8);
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
      for (int f = 0; f < NF; f++) {
        const int o = f / MAXF;
        if (o != split) {
          const int pslot = split < o ? split : split - 1;
          st_async_u2(my_rbase + ((pslot * MAXF + (f % MAXF)) * 128 + t) * 8, my_rbar, o, pk_all[f][0], pk_all[f][1]);
        }
      }
      if (nown > 0) mbar_wait(my_rbar, 0);
      named_bar(3, 256);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      constexpr int SR = 64 + 8;
      const u32 my_sbase = sbase + wgi * (8 * MAXF * SR * 2);
      const int l = t & 31, mi = l >> 3, r8 = l & 7;
      const int wrow = (t >> 5) * 16 + (mi & 1) * 8;
      const u32 sb0 = my_sbase + ((8 * (mi >> 1) + r8) * SR + wrow) * 2;
      u32 pk[MAXF][2];
#pragma unroll
      for (int jj = 0; jj < MAXF; jj++) {
        u32 p0 = pk_all[jj][0], p1 = pk_all[jj][1];
        if (MAXF + jj < NF) {
          p0 = selp_u32(split == 1, pk_all[MAXF + jj][0], p0);
          p1 = selp_u32(split == 1, pk_all[MAXF + jj][1], p1);
        }
        if (2 * MAXF + jj < NF) {
          p0 = selp_u32(split == 2, pk_all[2 * MAXF + jj][0], p0);
          p1 = selp_u32(split == 2, pk_all[2 * MAXF + jj][1], p1);
        }
#pragma unroll
        for (int p = 0; p < S - 1; p++) {
          const uint2 rv = lds_u64(my_rbase + ((p * MAXF + jj) * 128 + t) * 8);
          p0 = add_bf16x2(p0, rv.x);
          p1 = add_bf16x2(p1, rv.y);
        }
        pk[jj][0] = p0;
        pk[jj][1] = p1;
      }
#pragma unroll
      for (int jj = 0; jj < MAXF; jj += 2) {
        if (jj + 1 < MAXF) {
          stsm_x4_t(sb0 + jj * (8 * SR * 2), pk[jj][0], pk[jj][1], pk[jj + 1][0], pk[jj + 1][1]);
        } else {
          stsm_x2_t(my_sbase + ((8 * jj + r8) * SR + wrow) * 2, pk[jj][0], pk[jj][1]);
        }
      }
      if (wgi == 0) named_bar(1, 128);
      else named_bar(4, 128);
      constexpr int NWV = (MAXF + 1) / 2;
      const int tl0 = t >> 3, c = t & 7;
      const u32 st_addr = my_sbase + (tl0 * SR + c * 8) * 2;
      const int tok_base = wgi * BT + 8 * f0;
      const int ntok = max(0, min(8 * f1, m - wgi * BT) - 8 * f0);
      const u32 stride16 = (u32)N * 16u;
      u16* out_base = out + (u64)(u32)(tok_base + tl0) * (u32)N + tile * 64 + c * 8;
      uint4 sv[NWV];
#pragma unroll
      for (int u = 0; u < NWV; u++) sv[u] = lds128u(st_addr + u * (16 * SR * 2));
#pragma unroll
      for (int u = 0; u < NWV; u++) {
        stg128_pred(out_base + (u64)(u * stride16), sv[u], u * 16 + tl0 < ntok);
      }
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
}

template <int BT, int ST>
__global__ void __launch_bounds__(160, 1)
wgc13_o160(const unsigned char* __restrict__ wpk, u64 eb2_arg, const __grid_constant__ TmapT tmX,
           const __grid_constant__ TmapT tmOut, u16* __restrict__ out, int m, int N, int K,
           const u16* __restrict__ xg, const int* __restrict__ pe_blk) {
  constexpr int WKB = 6656;
  constexpr int XKB = BT * 128;
  constexpr int STG_TOTAL = ST * (XKB + WKB);
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = smem_u32(smem_raw);
  const u32 wbase = sbase + ST * XKB;
  const u32 full_b = sbase + STG_TOTAL;
  const u32 empty_b = full_b + ST * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x;
  const int nkb = 16;
  if (warp == 4) {
    const unsigned char* wsrc = wpk + (size_t)tile * nkb * WKB;
    auto issue = [&](int i) {
      const int s = i % ST;
      const u32 fb = full_b + s * 8;
      mbar_expect_tx(fb, WKB + XKB);
      tma_bulk_g2s(wbase + s * WKB, wsrc + (size_t)i * WKB, WKB, fb);
      tma2d(sbase + s * XKB, &tmX, i * 64, 0, fb);
    };
    constexpr int P0 = 4;
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(full_b + s * 8, 1);
      mbar_init_fence();
      mbar_expect_tx(full_b, WKB + XKB);
      tma_bulk_g2s(wbase, wsrc, WKB, full_b);
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmOut) : "memory");
      tma2d(sbase, &tmX, 0, 0, full_b);
      for (int i = 1; i < P0; i++) issue(i);
      for (int s = P0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 1);
      mbar_init_fence();
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 160;" ::: "memory");
    if (lane == 0) {
#pragma unroll
      for (int i = P0; i < ST; i++) issue(i);
#pragma unroll
      for (int i = ST; i < 16; i++) {
        mbar_wait(empty_b + (i % ST) * 8, ((i / ST) & 1) ^ 1);
        issue(i);
      }
    }
  } else {
    asm volatile("bar.sync 2, 160;" ::: "memory");
    const int t = threadIdx.x;
    const u32 eb2 = (u32)eb2_arg;
    const u32 eb = eb2 * 0x01010101u;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
#define WGC13_O160_STEP(AB, II, PREV) \
    { \
      const int s_ = (II) % ST; \
      mbar_wait(full_b + s_ * 8, ((II) / ST) & 1); \
      decode_kb13<BT <= 96>(wbase + s_ * WKB, t, eb, AB, empty_b + (((PREV) + ST) % ST) * 8, (PREV) >= 0 && t == 0); \
      const u64 db_ = sw128_desc(sbase + s_ * XKB); \
      wgmma_rs4<BT>(d, AB, db_, db_ + 2, db_ + 4, db_ + 6); \
      if constexpr (BT > 96) { \
        wgmma_wait<1>(); \
        mbar_arrive_pred(empty_b + (((PREV) + ST) % ST) * 8, (PREV) >= 0 && t == 0); \
      } \
    }
#pragma unroll 1
    for (int i = 0; i < 16; i += 2) {
      WGC13_O160_STEP(A0, i, i - 1)
      WGC13_O160_STEP(A1, i + 1, i)
    }
#undef WGC13_O160_STEP
    wgmma_wait<0>();
#pragma unroll
    for (int q = 0; q < NACC; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    const int* erng = pe_blk + (size_t)tile * 64;
    if (__builtin_expect(erng[32] > 0, 0)) {
      const int2* esm = (const int2*)(erng + 36);
      const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
      const int er0 = erng[rpi], er1 = erng[rpi + 1];
      const float vp = __uint_as_float(eb2 << 24);
      for (int e = er0; e < er1; e++) {
        const int2 E = esm[e];
        const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
        const float dv = __uint_as_float((u32)E.y << 16) - vp;
#pragma unroll
        for (int j = 0; j < NF; j++) {
          const int tk0 = 8 * j + 2 * (t & 3);
          const float x0 = (tk0 < m) ? (__uint_as_float((u32)xg[(size_t)tk0 * K + kk] << 16) * dv) : 0.f;
          const float x1 = (tk0 + 1 < m) ? (__uint_as_float((u32)xg[(size_t)(tk0 + 1) * K + kk] << 16) * dv) : 0.f;
          if (hi) { d[4 * j + 2] += x0; d[4 * j + 3] += x1; } else { d[4 * j] += x0; d[4 * j + 1] += x1; }
        }
      }
    }
    named_bar(1, 128);
    {
      const int l = t & 31, mi = l >> 3, j8 = l & 7;
      const int wrow = ((t >> 5) * 16 + (mi & 1) * 8) ^ (j8 << 3);
#pragma unroll
      for (int f = 0; f < NF; f += 2) {
        const u32 p00 = pack_bf16x2(d[4 * f], d[4 * f + 1]);
        const u32 p01 = pack_bf16x2(d[4 * f + 2], d[4 * f + 3]);
        if (f + 1 < NF) {
          const u32 p10 = pack_bf16x2(d[4 * f + 4], d[4 * f + 5]);
          const u32 p11 = pack_bf16x2(d[4 * f + 6], d[4 * f + 7]);
          stsm_x4_t(sbase + ((8 * (f + (mi >> 1)) + j8) * 64 + wrow) * 2, p00, p01, p10, p11);
        } else {
          stsm_x2_t(sbase + ((8 * f + j8) * 64 + wrow) * 2, p00, p01);
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, 128);
    if (t == 0) tma2d_s2g(&tmOut, tile * 64, 0, sbase);
  }
}

template <int BT, int ST>
__global__ void __launch_bounds__(288, 1)
wgc13_o288(const unsigned char* __restrict__ wpk, u64 eb2_arg, const __grid_constant__ TmapT tmX,
           const __grid_constant__ TmapT tmOut, u16* __restrict__ out, int m, int N, int K,
           const u16* __restrict__ xg, const int* __restrict__ pe_blk) {
  constexpr int WKB = 6656;
  constexpr int XOFF = 7168;
  constexpr int XKB = BT * 128;
  constexpr int STG = XOFF + XKB;
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int HF = NF / 2;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = smem_u32(smem_raw);
  const u32 full_b = sbase + ST * STG;
  const u32 empty_b = full_b + ST * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x;
  const int nkb = 16;
  if (warp == 8) {
    const unsigned char* wsrc = wpk + (size_t)tile * nkb * WKB;
    auto issue = [&](int i, int s) {
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, WKB + XKB);
      tma_bulk_g2s(base, wsrc + (size_t)i * WKB, WKB, fb);
      tma2d(base + XOFF, &tmX, i * 64, 0, fb);
    };
    constexpr int P0 = 4;
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(full_b + s * 8, 1);
      mbar_init_fence();
      mbar_expect_tx(full_b, WKB + XKB);
      tma_bulk_g2s(sbase, wsrc, WKB, full_b);
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmOut) : "memory");
      tma2d(sbase + XOFF, &tmX, 0, 0, full_b);
      for (int i = 1; i < P0; i++) issue(i, i);
      for (int s = P0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 1);
      mbar_init_fence();
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    if (lane == 0) {
#pragma unroll
      for (int i = P0; i < ST; i++) issue(i, i);
#pragma unroll
      for (int i = ST; i < 16; i++) {
        const int s = i - ST;
        mbar_wait(empty_b + s * 8, 0);
        issue(i, s);
      }
    }
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    const int t = threadIdx.x & 127;
    const int wgi = __shfl_sync(0xffffffffu, threadIdx.x >> 7, 0);
    const u32 eb2 = (u32)eb2_arg;
    const u32 eb = eb2 * 0x01010101u;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
#pragma unroll 1
    for (int k = 0; k < 8; k += 2) {
      {
        const int s0 = ((k & 3) << 1) + wgi;
        mbar_wait(full_b + s0 * 8, k >> 2);
        const u32 base0 = sbase + s0 * STG;
        decode_kb13<false>(base0, t, eb, A0, 0, 0);
        const u64 db0 = sw128_desc(base0 + XOFF);
        wgmma_rs4<BT>(d, A0, db0, db0 + 2, db0 + 4, db0 + 6);
        wgmma_wait<1>();
        mbar_arrive_pred(empty_b + (((s0 + 6) & 7) * 8), k > 0 && t == 0);
      }
      {
        const int s1 = (((k + 1) & 3) << 1) + wgi;
        mbar_wait(full_b + s1 * 8, (k + 1) >> 2);
        const u32 base1 = sbase + s1 * STG;
        decode_kb13<false>(base1, t, eb, A1, 0, 0);
        const u64 db1 = sw128_desc(base1 + XOFF);
        wgmma_rs4<BT>(d, A1, db1, db1 + 2, db1 + 4, db1 + 6);
        wgmma_wait<1>();
        mbar_arrive_pred(empty_b + (((s1 + 6) & 7) * 8), t == 0);
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int q = 0; q < NACC; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    const u32 ex_base = sbase + 32768;
    const u32 send_b = ex_base + wgi * (HF * 128 * 16);
    const u32 recv_b = ex_base + (wgi ^ 1) * (HF * 128 * 16);
#pragma unroll
    for (int j = 0; j < HF; j++) {
      const float s0 = selp_f32(wgi, d[4 * j], d[4 * (HF + j)]);
      const float s1 = selp_f32(wgi, d[4 * j + 1], d[4 * (HF + j) + 1]);
      const float s2 = selp_f32(wgi, d[4 * j + 2], d[4 * (HF + j) + 2]);
      const float s3 = selp_f32(wgi, d[4 * j + 3], d[4 * (HF + j) + 3]);
      sts_f4(send_b + (j * 128 + t) * 16, make_float4(s0, s1, s2, s3));
    }
    named_bar(3, 256);
    float4 av[HF];
#pragma unroll
    for (int j = 0; j < HF; j++) {
      const float o0 = selp_f32(wgi, d[4 * (HF + j)], d[4 * j]);
      const float o1 = selp_f32(wgi, d[4 * (HF + j) + 1], d[4 * j + 1]);
      const float o2 = selp_f32(wgi, d[4 * (HF + j) + 2], d[4 * j + 2]);
      const float o3 = selp_f32(wgi, d[4 * (HF + j) + 3], d[4 * j + 3]);
      const float4 rv = lds_f4(recv_b + (j * 128 + t) * 16);
      av[j] = make_float4(o0 + rv.x, o1 + rv.y, o2 + rv.z, o3 + rv.w);
    }
    const int* erng = pe_blk + (size_t)tile * 64;
    if (__builtin_expect(erng[32] > 0, 0)) {
      const int2* esm = (const int2*)(erng + 36);
      const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
      const int er0 = erng[rpi], er1 = erng[rpi + 1];
      const float vp = __uint_as_float(eb2 << 24);
      for (int e = er0; e < er1; e++) {
        const int2 E = esm[e];
        const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
        const float dv = __uint_as_float((u32)E.y << 16) - vp;
#pragma unroll
        for (int j = 0; j < HF; j++) {
          const int tk0 = 8 * (wgi * HF + j) + 2 * (t & 3);
          const float x0 = (tk0 < m) ? (__uint_as_float((u32)xg[(size_t)tk0 * K + kk] << 16) * dv) : 0.f;
          const float x1 = (tk0 + 1 < m) ? (__uint_as_float((u32)xg[(size_t)(tk0 + 1) * K + kk] << 16) * dv) : 0.f;
          if (hi) { av[j].z += x0; av[j].w += x1; } else { av[j].x += x0; av[j].y += x1; }
        }
      }
    }
    const int l = t & 31, mi = l >> 3, j8 = l & 7;
    const int wrow = ((t >> 5) * 16 + (mi & 1) * 8) ^ (j8 << 3);
    const u32 my_sbase = sbase + wgi * (8 * HF * 64 * 2);
#pragma unroll
    for (int j = 0; j < HF; j += 2) {
      const u32 p00 = pack_bf16x2(av[j].x, av[j].y);
      const u32 p01 = pack_bf16x2(av[j].z, av[j].w);
      if (j + 1 < HF) {
        const u32 p10 = pack_bf16x2(av[j + 1].x, av[j + 1].y);
        const u32 p11 = pack_bf16x2(av[j + 1].z, av[j + 1].w);
        stsm_x4_t(my_sbase + ((8 * (j + (mi >> 1)) + j8) * 64 + wrow) * 2, p00, p01, p10, p11);
      } else {
        stsm_x2_t(my_sbase + ((8 * j + j8) * 64 + wrow) * 2, p00, p01);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(3, 256);
    if (threadIdx.x == 0) tma2d_s2g(&tmOut, tile * 64, 0, sbase);
  }
}

template <int BT, int ST, int S>
__global__ void __cluster_dims__(1, S, 1) __launch_bounds__(192, 1)
wgc13_gemm(const unsigned char* __restrict__ wpk, u64 eb2_arg, const __grid_constant__ TmapT tmX,
           u16* __restrict__ out, int m, int N, int K, const u16* __restrict__ xg, const int* __restrict__ pe_blk) {
  constexpr int WKB = 6656;
  constexpr int XKB = BT * 128;
  constexpr int STG_TOTAL = ST * (XKB + WKB);
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int MAXF = (NF + S - 1) / S;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  __shared__ __align__(8) u64 full[ST], empty[ST], rbar;
  constexpr int ESC_MAX = 14;
  constexpr int EBLK = 256;
  __shared__ __align__(128) int eblk[EBLK / 4];
  __shared__ __align__(8) u64 hbar;
  int* erng = eblk;
  int2* esm = (int2*)(eblk + 36);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, split = blockIdx.y;
  const int nkb = K >> 6;
  const int kb0 = split * nkb / S, kb1 = (split + 1) * nkb / S;
  const int nst = kb1 - kb0;
  const int f0 = split * NF / S, f1 = (split + 1) * NF / S;
  const u32 sbase = smem_u32(smem);
  const u32 wbase = sbase + ST * XKB;
  const u32 rbase = sbase + STG_TOTAL;
  constexpr int RECVB = S > 1 ? (S - 1) * MAXF * 128 * 8 : 0;
  constexpr int MAXT = 8 * MAXF;
  u32* XC = (u32*)(smem + STG_TOTAL + RECVB);
  float d[NACC];
  if (warp == 4) {
    const bool INTERLEAVED = (K >= 4096);
    const int wstride = INTERLEAVED ? (2 * WKB) : WKB;
    const unsigned char* wsrc = INTERLEAVED
        ? (wpk + (((size_t)(tile >> 1) * nkb + kb0) * 2 + (tile & 1)) * WKB)
        : (wpk + ((size_t)tile * nkb + kb0) * WKB);
    auto issue = [&](int i) {
      const int s = i % ST;
      const u32 fb = smem_u32(&full[s]);
      mbar_expect_tx(fb, WKB + XKB);
      tma_bulk_g2s(wbase + s * WKB, wsrc + (size_t)i * wstride, WKB, fb);
      tma2d(sbase + s * XKB, &tmX, (kb0 + i) * 64, 0, fb);
    };
    constexpr int P0 = ST < 2 ? ST : 2;
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(smem_u32(&full[s]), 1);
      mbar_init_fence();
      mbar_expect_tx(smem_u32(&full[0]), WKB + XKB);
      tma_bulk_g2s(wbase, wsrc, WKB, smem_u32(&full[0]));
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      tma2d(sbase, &tmX, kb0 * 64, 0, smem_u32(&full[0]));
      for (int i = 1; i < P0 && i < nst; i++) issue(i);
      for (int s = P0; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
      for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), 1);
      mbar_init(smem_u32(&rbar), 1);
      mbar_init_fence();
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 192;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (lane == 0) {
      for (int i = P0; i < nst; i++) {
        if (i >= ST) mbar_wait(smem_u32(&empty[i % ST]), ((i / ST) & 1) ^ 1);
        issue(i);
      }
    }
    __syncwarp();
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else if (warp == 5) {
    if (lane == 0) {
      mbar_init(smem_u32(&hbar), 1);
      mbar_init_fence();
      mbar_expect_tx(smem_u32(&hbar), EBLK);
      tma_bulk_g2s(smem_u32(eblk), pe_blk + (size_t)tile * (EBLK / 4), EBLK, smem_u32(&hbar));
    }
    asm volatile("bar.sync 2, 192;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    mbar_wait(smem_u32(&hbar), 0);
    const int ne = erng[32];
    if (ne > 0) {
      const int t0 = 8 * f0, nt = max(0, min(8 * f1, m) - t0);
      for (int p = lane; p < ne * MAXT; p += 32) {
        const int e = p / MAXT, tk = p % MAXT;
        if (tk < nt) {
          const int kk = esm[e].x >> 2;
          cp_async4(smem_u32(XC + e * MAXT + tk), xg + (size_t)(t0 + tk) * K + (kk & ~1));
        }
      }
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 4, 160;" ::: "memory");
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else {
    asm volatile("bar.sync 2, 192;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x;
    const u32 eb2 = (u32)eb2_arg;
    const u32 eb = eb2 * 0x01010101u;
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
#define WGC13_STEP(AB, II) \
    { \
      const int s_ = (II) % ST; \
      mbar_wait(smem_u32(&full[s_]), ((II) / ST) & 1); \
      decode_kb13<true>(wbase + s_ * WKB, t, eb, AB, smem_u32(&empty[((II) + ST - 2) % ST]), (II) >= 2 && t == 0); \
      const u64 db_ = sw128_desc(sbase + s_ * XKB); \
      wgmma_rs4<BT>(d, AB, db_, db_ + 2, db_ + 4, db_ + 6); \
    }
    int i = 0;
#pragma unroll 1
    for (; i + 1 < nst; i += 2) {
      WGC13_STEP(A0, i)
      WGC13_STEP(A1, i + 1)
    }
    if (i < nst) { WGC13_STEP(A0, i) }
    wgmma_wait<0>();
#pragma unroll
    for (int q = 0; q < NACC; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    if (S > 1) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (t == 0) mbar_expect_tx(smem_u32(&rbar), (S - 1) * (f1 - f0) * 128 * 8);
      if constexpr (S == 2 && (NF % 2 == 0)) {
        const u32 peer = split ^ 1;
        const u32 ra0 = mapa_u32(rbase + t * 8, peer);
        const u32 rb = mapa_u32(smem_u32(&rbar), peer);
        constexpr int F1 = NF / 2;
#pragma unroll
        for (int j = 0; j < MAXF; j++) {
          const u32 p0 = pack_bf16x2(selp_f32(split, d[4 * j], d[4 * (F1 + j)]),
                                     selp_f32(split, d[4 * j + 1], d[4 * (F1 + j) + 1]));
          const u32 p1 = pack_bf16x2(selp_f32(split, d[4 * j + 2], d[4 * (F1 + j) + 2]),
                                     selp_f32(split, d[4 * j + 3], d[4 * (F1 + j) + 3]));
          st_async_u2_ra(ra0 + j * 1024, rb, p0, p1);
        }
      } else {
#pragma unroll
        for (int f = 0; f < NF; f++) {
          int o = 0;
#pragma unroll
          for (int j = 1; j < S; j++) o += (f >= j * NF / S);
          if (o != split) {
            const int pslot = (S == 2) ? 0 : (split < o ? split : split - 1);
            st_async_u2(rbase + ((pslot * MAXF + f - o * NF / S) * 128 + t) * 8, smem_u32(&rbar), o,
                        pack_bf16x2(d[4 * f], d[4 * f + 1]), pack_bf16x2(d[4 * f + 2], d[4 * f + 3]));
          }
        }
      }
    }
    constexpr int SR = 64 + 8;
    named_bar(1, 128);
    asm volatile("bar.sync 4, 160;" ::: "memory");
    float4 av[MAXF];
#pragma unroll
    for (int j = 0; j < MAXF; j++) {
      if constexpr (S == 1 || NF == 1) {
        av[j] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
      } else if constexpr (S == 2) {
        constexpr int F1 = NF / 2;
        const int idx1 = (F1 + j < NF) ? (F1 + j) : 0;
        av[j] = make_float4(selp_f32(split, d[4 * idx1], d[4 * j]),
                            selp_f32(split, d[4 * idx1 + 1], d[4 * j + 1]),
                            selp_f32(split, d[4 * idx1 + 2], d[4 * j + 2]),
                            selp_f32(split, d[4 * idx1 + 3], d[4 * j + 3]));
      } else if constexpr (S == 3) {
        constexpr int F1 = NF / 3, F2 = (2 * NF) / 3;
        const int idx1 = (F1 + j < NF) ? (F1 + j) : 0;
        const int idx2 = (F2 + j < NF) ? (F2 + j) : 0;
        const float4 a0 = make_float4(selp_f32(split == 1, d[4 * idx1], d[4 * j]),
                                      selp_f32(split == 1, d[4 * idx1 + 1], d[4 * j + 1]),
                                      selp_f32(split == 1, d[4 * idx1 + 2], d[4 * j + 2]),
                                      selp_f32(split == 1, d[4 * idx1 + 3], d[4 * j + 3]));
        av[j] = make_float4(selp_f32(split == 2, d[4 * idx2], a0.x),
                            selp_f32(split == 2, d[4 * idx2 + 1], a0.y),
                            selp_f32(split == 2, d[4 * idx2 + 2], a0.z),
                            selp_f32(split == 2, d[4 * idx2 + 3], a0.w));
      } else {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int f = 0; f < NF; f++) {
          const int q = f == f0 + j;
          a.x = selp_f32(q, d[4 * f], a.x); a.y = selp_f32(q, d[4 * f + 1], a.y);
          a.z = selp_f32(q, d[4 * f + 2], a.z); a.w = selp_f32(q, d[4 * f + 3], a.w);
        }
        av[j] = a;
      }
      if constexpr (S > 1) asm volatile("" : "+f"(av[j].x), "+f"(av[j].y), "+f"(av[j].z), "+f"(av[j].w));
    }
    if (erng[32] > 0) {
      const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
      const int er0 = erng[rpi], er1 = erng[rpi + 1];
      const float vp = __uint_as_float(eb2 << 24);
      for (int eb_ = er0; eb_ < er1; eb_++) {
        const int2 E = esm[eb_];
        const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
        const float dv = __uint_as_float((u32)E.y << 16) - vp;
        const u32 sh = (kk & 1) ? 0u : 16u;
#pragma unroll
        for (int j = 0; j < MAXF; j++) {
          const uint2 xw = *(const uint2*)(XC + eb_ * MAXT + 8 * j + 2 * (t & 3));
          const float x0 = __uint_as_float((xw.x << sh) & 0xFFFF0000u) * dv;
          const float x1 = __uint_as_float((xw.y << sh) & 0xFFFF0000u) * dv;
          if (hi) { av[j].z += x0; av[j].w += x1; } else { av[j].x += x0; av[j].y += x1; }
        }
      }
    }
    u32 pk[MAXF][2];
#pragma unroll
    for (int j = 0; j < MAXF; j++) {
      pk[j][0] = pack_bf16x2(av[j].x, av[j].y);
      pk[j][1] = pack_bf16x2(av[j].z, av[j].w);
    }
    if (S > 1) {
      mbar_wait(smem_u32(&rbar), 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#pragma unroll
      for (int p = 0; p + 1 < S; p++)
#pragma unroll
        for (int j = 0; j < MAXF; j++) {
          const uint2 rv = *(const uint2*)(smem + STG_TOTAL + ((p * MAXF + j) * 128 + t) * 8);
          pk[j][0] = add_bf16x2(pk[j][0], rv.x);
          pk[j][1] = add_bf16x2(pk[j][1], rv.y);
        }
    }
    {
      const int l = t & 31, mi = l >> 3, r8 = l & 7;
      const int wrow = (t >> 5) * 16 + (mi & 1) * 8;
      const u32 sb0 = sbase + ((8 * (mi >> 1) + r8) * SR + wrow) * 2;
#pragma unroll
      for (int j = 0; j < MAXF; j += 2) {
        if (j + 1 < MAXF) {
          stsm_x4_t(sb0 + j * (8 * SR * 2), pk[j][0], pk[j][1], pk[j + 1][0], pk[j + 1][1]);
        } else {
          stsm_x2_t(sbase + ((8 * j + r8) * SR + wrow) * 2, pk[j][0], pk[j][1]);
        }
      }
    }
    named_bar(1, 128);
    {
      constexpr int NWV = (MAXF + 1) / 2;
      const int tl0 = t >> 3, c = t & 7;
      const u32 st_addr = sbase + (tl0 * SR + c * 8) * 2;
      const int ntok = min(8 * f1, m) - 8 * f0;
      const u32 stride16 = (u32)N * 16u;
      u16* out_base = out + (u64)(u32)(8 * f0 + tl0) * (u32)N + tile * 64 + c * 8;
      uint4 sv[NWV];
#pragma unroll
      for (int u = 0; u < NWV; u++) sv[u] = lds128u(st_addr + u * (16 * SR * 2));
#pragma unroll
      for (int u = 0; u < NWV; u++) {
        stg128_pred(out_base + (u64)(u * stride16), sv[u], u * 16 + tl0 < ntok);
      }
    }
    if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
}

template <int BT, int ST, int S>
__global__ void __cluster_dims__(1, 2, 1) __launch_bounds__(320, 1)
wgc13_gemm_r2(const unsigned char* __restrict__ wpk, u64 eb2_arg, const __grid_constant__ TmapT tmX,
              u16* __restrict__ out, int m, int N, int K, const u16* __restrict__ xg,
              const int* __restrict__ pe_blk, int* __restrict__ cnt) {
  constexpr int G = S / 2;
  constexpr int BIG = 1 << 20;
  constexpr int WKB = 6656;
  constexpr int WKB2 = 2 * WKB;
  constexpr int XKB = BT * 128;
  constexpr int STG_TOTAL = ST * (WKB2 + XKB);
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int NPAIR = (NF + 1) / 2;
  constexpr int HPAIR = NPAIR / 2;
  constexpr int HT = HPAIR * 16;
  constexpr int ZROWS = HT > (BT - HT) ? HT : (BT - HT);
  constexpr int EBLK = 256;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  __shared__ __align__(8) u64 full[ST], empty[ST], rbar0, rbar1, hbar, zbar;
  __shared__ __align__(16) int eblk[EBLK / 4];
  const int* erng = eblk;
  const int2* esm = (const int2*)(eblk + 36);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pair_tile = blockIdx.x, split = blockIdx.y;
  const int c_rank = (G > 1) ? (split & 1) : split;
  const int g = (G > 1) ? (split >> 1) : 0;
  const int own_tile = 2 * pair_tile + c_rank;
  int* const cp = cnt + own_tile;
  const int nkb = K >> 6;
  const int kb0 = split * nkb / S, kb1 = (split + 1) * nkb / S;
  const int nst = kb1 - kb0;
  const u32 sbase = smem_u32(smem);
  const u32 wbase = sbase + ST * XKB;
  const u32 rbase = sbase + STG_TOTAL;
  constexpr int RECVB = NPAIR * 128 * 16;
  constexpr int MAXT = 8 * NF;
  u32* XC = (u32*)(smem + STG_TOTAL + RECVB);
  float d[NACC];
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)pair_tile * nkb + kb0) * WKB2;
    auto issue = [&](int i) {
      const int s = i % ST;
      const u32 fb = smem_u32(&full[s]);
      mbar_expect_tx(fb, WKB2 + XKB);
      tma_bulk_g2s(wbase + s * WKB2, wsrc + (size_t)i * WKB2, WKB2, fb);
      tma2d(sbase + s * XKB, &tmX, (kb0 + i) * 64, 0, fb);
    };
    constexpr int P0 = ST < 2 ? ST : 2;
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(smem_u32(&full[s]), 1);
      mbar_init_fence();
      mbar_expect_tx(smem_u32(&full[0]), WKB2 + XKB);
      tma_bulk_g2s(wbase, wsrc, WKB2, smem_u32(&full[0]));
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      tma2d(sbase, &tmX, kb0 * 64, 0, smem_u32(&full[0]));
      for (int i = 1; i < P0 && i < nst; i++) issue(i);
      for (int s = P0; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
      for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), 2);
      mbar_init(smem_u32(&rbar0), 1);
      mbar_init(smem_u32(&rbar1), 1);
      if constexpr (G > 1) mbar_init(smem_u32(&zbar), 1);
      mbar_init_fence();
      mbar_expect_tx(smem_u32(&rbar0), HPAIR * 128 * 16);
      mbar_expect_tx(smem_u32(&rbar1), (NPAIR - HPAIR) * 128 * 16);
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 320;" ::: "memory");
    if (lane == 0) {
      for (int i = P0; i < ST && i < nst; i++) issue(i);
    }
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (lane == 0) {
      int s = 0, par = 0;
      for (int i = ST; i < nst; i++) {
        mbar_wait(smem_u32(&empty[s]), par);
        const u32 fb = smem_u32(&full[s]);
        mbar_expect_tx(fb, WKB2 + XKB);
        tma_bulk_g2s(wbase + s * WKB2, wsrc + (size_t)i * WKB2, WKB2, fb);
        tma2d(sbase + s * XKB, &tmX, (kb0 + i) * 64, 0, fb);
        if (++s == ST) { s = 0; par ^= 1; }
      }
    }
    __syncwarp();
    if constexpr (G == 2) {
      asm volatile("bar.sync 3, 64;" ::: "memory");
      constexpr int NWV_Z = (ZROWS + 7) / 8;
      const int tid64 = lane;
      const int tlz = (g ? HT : 0) + (tid64 >> 3), cz = tid64 & 7;
      const int lim = min(g ? BT : HT, m);
      u16* zbase = out + (u64)(u32)tlz * (u32)N + own_tile * 64 + cz * 8;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int u = 0; u < NWV_Z; u++) {
        stg128_pred(zbase + (u64)(u * 8 * (u32)N), z4, tlz + u * 8 < lim);
      }
      asm volatile("bar.sync 3, 64;" ::: "memory");
      if (lane == 0) {
        __threadfence();
        const int old = atom_add_acqrel(cp, BIG + 1);
        if (old < BIG) {
          int c;
          do { c = ld_acquire(cp); } while (c < 2 * BIG && c != 0);
        }
        if (old == BIG + 1) st_relaxed(cp, 0);
        mbar_arrive(smem_u32(&zbar));
      }
    } else if constexpr (G > 2) {
      if (g == 0) {
        asm volatile("bar.sync 3, 288;" ::: "memory");
        if (lane == 0) {
          __threadfence();
          if (atom_add_acqrel(cp, BIG) == G - 1) st_relaxed(cp, 0);
        }
      } else if (lane == 0) {
        const int old = atom_add_acqrel(cp, 1);
        if (old < BIG) {
          int c;
          do { c = ld_acquire(cp); } while (c < BIG && c != 0);
        }
        if (old == BIG + G - 2) st_relaxed(cp, 0);
        mbar_arrive(smem_u32(&zbar));
      }
    }
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else if (warp == 9) {
    if ((G == 1 || g == 0) && lane == 0) {
      mbar_init(smem_u32(&hbar), 1);
      mbar_init_fence();
      mbar_expect_tx(smem_u32(&hbar), EBLK);
      tma_bulk_g2s(smem_u32(eblk), pe_blk + (size_t)own_tile * (EBLK / 4), EBLK, smem_u32(&hbar));
    }
    asm volatile("bar.sync 2, 320;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (G == 1 || g == 0) {
      mbar_wait(smem_u32(&hbar), 0);
      const int ne = erng[32];
      if (ne > 0) {
        const int nt = min(BT, m);
        for (int p = lane; p < ne * MAXT; p += 32) {
          const int e = p / MAXT, tk = p % MAXT;
          if (tk < nt) {
            const int kk = esm[e].x >> 2;
            cp_async4(smem_u32(XC + e * MAXT + tk), xg + (size_t)tk * K + (kk & ~1));
          }
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
      }
      __syncwarp();
      asm volatile("bar.arrive 4, 160;" ::: "memory");
    }
    if constexpr (G == 2) {
      asm volatile("bar.sync 3, 64;" ::: "memory");
      constexpr int NWV_Z = (ZROWS + 7) / 8;
      const int tid64 = 32 + lane;
      const int tlz = (g ? HT : 0) + (tid64 >> 3), cz = tid64 & 7;
      const int lim = min(g ? BT : HT, m);
      u16* zbase = out + (u64)(u32)tlz * (u32)N + own_tile * 64 + cz * 8;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int u = 0; u < NWV_Z; u++) {
        stg128_pred(zbase + (u64)(u * 8 * (u32)N), z4, tlz + u * 8 < lim);
      }
      asm volatile("bar.arrive 3, 64;" ::: "memory");
    }
    if (S > 1) { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); cluster_sync_all(); }
  } else {
    asm volatile("bar.sync 2, 320;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x & 127;
    const int wgi = __shfl_sync(0xffffffffu, threadIdx.x >> 7, 0);
    if constexpr (G > 2) {
      if (g == 0) {
        constexpr int NWV_Z = (BT + 31) / 32;
        const int tlz = threadIdx.x >> 3, cz = threadIdx.x & 7;
        const int ntok = min(BT, m);
        u16* zbase = out + (u64)(u32)tlz * (u32)N + own_tile * 64 + cz * 8;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int u = 0; u < NWV_Z; u++) {
          stg128_pred(zbase + (u64)(u * 32 * (u32)N), z4, u * 32 + tlz < ntok);
        }
        asm volatile("bar.arrive 3, 288;" ::: "memory");
      }
    }
    const u32 eb2 = (u32)eb2_arg;
    const u32 eb = eb2 * 0x01010101u;
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
    const u32 my_wbase = wbase + wgi * WKB;
#define WGC13_R2_G_STEP(AB, S_CUR, PAR_CUR, S_EMP, HAS_PREV) \
    { \
      mbar_wait(smem_u32(&full[S_CUR]), PAR_CUR); \
      decode_kb13<true>(my_wbase + (S_CUR) * WKB2, t, eb, AB, smem_u32(&empty[S_EMP]), (HAS_PREV) && t == 0); \
      const u64 db_ = sw128_desc(sbase + (S_CUR) * XKB); \
      wgmma_rs4<BT>(d, AB, db_, db_ + 2, db_ + 4, db_ + 6); \
    }
    {
      int i = 0, s = 0, par = 0, prev2_s = ST - 2, prev1_s = ST - 1;
#pragma unroll 1
      for (; i + 1 < nst; i += 2) {
        WGC13_R2_G_STEP(A0, s, par, prev2_s, i >= 2)
        WGC13_R2_G_STEP(A1, s + 1, par, prev1_s, i >= 1)
        prev2_s = s;
        prev1_s = s + 1;
        s += 2;
        if (s == ST) { s = 0; par ^= 1; }
      }
      if (i < nst) { WGC13_R2_G_STEP(A0, s, par, prev2_s, i >= 2) }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int q = 0; q < NACC; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (wgi != c_rank) {
      const u32 peer = c_rank ^ 1;
      const u32 ra0 = mapa_u32(rbase + t * 16, peer);
      const u32 rb0 = mapa_u32(smem_u32(&rbar0), peer);
      const u32 rb1 = mapa_u32(smem_u32(&rbar1), peer);
#pragma unroll
      for (int p = 0; p < HPAIR; p++) {
        const int f = 2 * p;
        st_async_u4_ra(ra0 + p * 2048, rb0, make_uint4(
            pack_bf16x2(d[4 * f], d[4 * f + 1]), pack_bf16x2(d[4 * f + 2], d[4 * f + 3]),
            pack_bf16x2(d[4 * f + 4], d[4 * f + 5]), pack_bf16x2(d[4 * f + 6], d[4 * f + 7])));
      }
#pragma unroll
      for (int p = HPAIR; p < NPAIR; p++) {
        const int f = 2 * p;
        const u32 p2 = (f + 1 < NF) ? pack_bf16x2(d[4 * f + 4], d[4 * f + 5]) : 0u;
        const u32 p3 = (f + 1 < NF) ? pack_bf16x2(d[4 * f + 6], d[4 * f + 7]) : 0u;
        st_async_u4_ra(ra0 + p * 2048, rb1, make_uint4(
            pack_bf16x2(d[4 * f], d[4 * f + 1]), pack_bf16x2(d[4 * f + 2], d[4 * f + 3]), p2, p3));
      }
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
      constexpr int SR = 64 + 8;
      if (G == 1 || g == 0) asm volatile("bar.sync 4, 160;" ::: "memory");
      float4 av[NF];
#pragma unroll
      for (int f = 0; f < NF; f++) av[f] = make_float4(d[4 * f], d[4 * f + 1], d[4 * f + 2], d[4 * f + 3]);
      if ((G == 1 || g == 0) && erng[32] > 0) {
        const int rpi = (t >> 5) * 8 + ((t & 31) >> 2);
        const int er0 = erng[rpi], er1 = erng[rpi + 1];
        const float vp = __uint_as_float(eb2 << 24);
        for (int eb_ = er0; eb_ < er1; eb_++) {
          const int2 E = esm[eb_];
          const int kk = E.x >> 2, hi = (E.x >> 1) & 1;
          const float dv = __uint_as_float((u32)E.y << 16) - vp;
          const u32 sh = (kk & 1) ? 0u : 16u;
#pragma unroll
          for (int f = 0; f < NF; f++) {
            const uint2 xw = *(const uint2*)(XC + eb_ * MAXT + 8 * f + 2 * (t & 3));
            const float x0 = __uint_as_float((xw.x << sh) & 0xFFFF0000u) * dv;
            const float x1 = __uint_as_float((xw.y << sh) & 0xFFFF0000u) * dv;
            if (hi) { av[f].z += x0; av[f].w += x1; } else { av[f].x += x0; av[f].y += x1; }
          }
        }
      }
      u32 my_pk[NF][2];
#pragma unroll
      for (int f = 0; f < NF; f++) {
        my_pk[f][0] = pack_bf16x2(av[f].x, av[f].y);
        my_pk[f][1] = pack_bf16x2(av[f].z, av[f].w);
      }
      const int l = t & 31, mi = l >> 3, r8 = l & 7;
      const int wrow = (t >> 5) * 16 + (mi & 1) * 8;
      const u32 sb0 = sbase + ((8 * (mi >> 1) + r8) * SR + wrow) * 2;
      const int tl0 = t >> 3, c = t & 7;
      const u32 st_addr = sbase + (tl0 * SR + c * 8) * 2;
      const int ntok = min(BT, m);
      const u32 stride16 = (u32)N * 16u;
      u16* out_base = out + (u64)(u32)tl0 * (u32)N + own_tile * 64 + c * 8;

      mbar_wait(smem_u32(&rbar0), 0);
      uint4 rv0[HPAIR];
#pragma unroll
      for (int p = 0; p < HPAIR; p++) rv0[p] = lds128u(rbase + (p * 128 + t) * 16);
#pragma unroll
      for (int p = 0; p < HPAIR; p++) {
        const int f = 2 * p;
        stsm_x4_t(sb0 + f * (8 * SR * 2),
                  add_bf16x2(my_pk[f][0], rv0[p].x), add_bf16x2(my_pk[f][1], rv0[p].y),
                  add_bf16x2(my_pk[f + 1][0], rv0[p].z), add_bf16x2(my_pk[f + 1][1], rv0[p].w));
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      constexpr int NWV0 = HPAIR;
      uint4 sv0[NWV0];
#pragma unroll
      for (int u = 0; u < NWV0; u++) sv0[u] = lds128u(st_addr + u * (16 * SR * 2));
      if constexpr (G > 1) {
        if (g != 0) mbar_wait(smem_u32(&zbar), 0);
#pragma unroll
        for (int u = 0; u < NWV0; u++) {
          red_add_bf16x8_pred(out_base + (u64)(u * stride16), sv0[u], u * 16 + tl0 < ntok);
        }
      } else {
#pragma unroll
        for (int u = 0; u < NWV0; u++) {
          stg128_pred(out_base + (u64)(u * stride16), sv0[u], u * 16 + tl0 < ntok);
        }
      }

      mbar_wait(smem_u32(&rbar1), 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      uint4 rv1[NPAIR - HPAIR];
#pragma unroll
      for (int p = HPAIR; p < NPAIR; p++) rv1[p - HPAIR] = lds128u(rbase + (p * 128 + t) * 16);
#pragma unroll
      for (int p = HPAIR; p < NPAIR; p++) {
        const int f = 2 * p;
        const u32 p0 = add_bf16x2(my_pk[f][0], rv1[p - HPAIR].x);
        const u32 p1 = add_bf16x2(my_pk[f][1], rv1[p - HPAIR].y);
        if (f + 1 < NF) {
          stsm_x4_t(sb0 + f * (8 * SR * 2), p0, p1,
                    add_bf16x2(my_pk[f + 1][0], rv1[p - HPAIR].z), add_bf16x2(my_pk[f + 1][1], rv1[p - HPAIR].w));
        } else {
          stsm_x2_t(sbase + ((8 * f + r8) * SR + wrow) * 2, p0, p1);
        }
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      constexpr int NWV = NPAIR;
      uint4 sv1[NWV - NWV0];
#pragma unroll
      for (int u = NWV0; u < NWV; u++) sv1[u - NWV0] = lds128u(st_addr + u * (16 * SR * 2));
      if constexpr (G > 1) {
        if (G == 2 && g == 0) mbar_wait(smem_u32(&zbar), 0);
#pragma unroll
        for (int u = NWV0; u < NWV; u++) {
          red_add_bf16x8_pred(out_base + (u64)(u * stride16), sv1[u - NWV0], u * 16 + tl0 < ntok);
        }
      } else {
#pragma unroll
        for (int u = NWV0; u < NWV; u++) {
          stg128_pred(out_base + (u64)(u * stride16), sv1[u - NWV0], u * 16 + tl0 < ntok);
        }
      }
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
}

// out[m, N] = x[m, K] @ W[N, K]^T for m up to BT (16..128) with wgmma: M = W rows (64 per CTA),
// N = tokens. W is packed as [N/64][K/64][64 rows x 128 B] with the 128-byte swizzle applied, so a
// stage's weights are one contiguous bulk copy; the x tile [BT x 64] comes through a 2D tensor map
// (rows >= m zero-filled). Grid (N/64, S) with clusters (1, S, 1): the S CTAs of a cluster split K
// (uneven k-block ranges). Each CTA pushes the accumulator fragments it does not own straight into
// the owner's receive buffer with st.async (which completes on the owner's mbarrier), so no cluster
// barrier sits on the critical path; owners add, convert, and store through stmatrix staging.
// One producer warp streams ST stages of KB k-blocks; one consumer warpgroup issues the wgmmas.
template <int BT, int KB, int ST, int S>
__global__ void __cluster_dims__(1, S, 1) __launch_bounds__(160, 1)
wg_gemm(const unsigned char* __restrict__ wpk, const __grid_constant__ TmapT tmX,
        const __grid_constant__ TmapT tmOut, u16* __restrict__ out, int m, int N, int K) {
  constexpr int WKB = 64 * 128;
  constexpr int XKB = BT * 128;
  constexpr int STG = KB * (WKB + XKB);
  constexpr int NACC = BT / 2;
  constexpr int NF = NACC / 4;
  constexpr int MAXF = (((NF + S - 1) / S + 1) & ~1);
  constexpr int RECVB = (BT == 8 && S == 8) ? (S * 16 * 16) : (S > 1 ? (S - 1) * MAXF * 128 * 8 : 0);
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, split = blockIdx.y;
  const int nkb = K >> 6;
  const int kb0 = split * nkb / S, kb1 = (split + 1) * nkb / S;
  const int nst = (kb1 - kb0) / KB;
  const int f0 = split * MAXF, f1 = min(NF, (split + 1) * MAXF);
  const int nown = max(0, f1 - f0);
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 rbase = sbase + ST * STG;
  const u32 full_b = rbase + RECVB;
  const u32 empty_b = full_b + ST * 8;
  const u32 rbar_b = empty_b + ST * 8;

  if (warp == 4) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * WKB;
    auto issue = [&](int i, int s) {
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, STG);
      tma_bulk_g2s(base, wsrc + (size_t)i * KB * WKB, KB * WKB, fb);
#pragma unroll
      for (int q = 0; q < KB; q++) tma2d(base + KB * WKB + q * XKB, &tmX, (kb0 + i * KB + q) * 64, 0, fb);
    };
    constexpr int P0 = (S == 1 || (BT == 8 && S == 8)) ? (ST < 4 ? ST : 4) : (ST < 2 ? ST : 2);
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(full_b + s * 8, 1);
      mbar_init_fence();
      mbar_expect_tx(full_b, STG);
      tma_bulk_g2s(sbase, wsrc, KB * WKB, full_b);
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      if constexpr (!(BT == 8 && S == 8)) asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmOut) : "memory");
#pragma unroll
      for (int q = 0; q < KB; q++) tma2d(sbase + KB * WKB + q * XKB, &tmX, (kb0 + q) * 64, 0, full_b);
      for (int i = 1; i < P0 && i < nst; i++) issue(i, i);
      for (int s = P0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      if constexpr (!(BT == 8 && S == 8 || (S == 1 && ST == 16))) {
        for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 1);
      }
      if (S > 1) mbar_init(rbar_b, 1);
      mbar_init_fence();
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 160;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (lane == 0) {
      if constexpr (BT == 8 && S == 8 || (S == 1 && ST == 16)) {
#pragma unroll
        for (int i = P0; i < ST; i++) issue(i, i);
      } else if constexpr (S != 2 && (ST & (ST - 1)) != 0) {
        int s = P0 % ST, par = P0 >= ST ? 0 : 1;
        for (int i = P0; i < nst; i++) {
          if (i >= ST) mbar_wait(empty_b + s * 8, par);
          issue(i, s);
          step_ring(s, par, ST);
        }
      } else {
        for (int i = P0; i < nst; i++) {
          if (i >= ST) mbar_wait(empty_b + (i % ST) * 8, ((i / ST) & 1) ^ 1);
          issue(i, i % ST);
        }
      }
    }
    __syncwarp();
    if (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 160;" ::: "memory");
    if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    const int t = threadIdx.x;
    if constexpr (BT == 8 && S == 8 || (S == 1 && ST == 16)) {
#pragma unroll
      for (int i = 0; i < ST; i++) {
        mbar_wait(full_b + i * 8, 0);
        const u32 base = sbase + i * STG;
        wgmma_fence();
        const u64 da = sw128_desc(base), db = sw128_desc(base + KB * WKB);
#pragma unroll
        for (int q = 0; q < KB; q++)
#pragma unroll
          for (int j = 0; j < 4; j++)
            wgmma_ss<BT>(d, da + q * (WKB / 16) + j * 2, db + q * (XKB / 16) + j * 2);
        wgmma_commit();
        wgmma_wait<1>();
      }
    } else if constexpr (S != 2 && (ST & (ST - 1)) != 0) {
      int s = 0, par = 0, prev_s = ST - 1;
#pragma unroll 1
      for (int i = 0; i < nst; i++) {
        mbar_wait(full_b + s * 8, par);
        const u32 base = sbase + s * STG;
        wgmma_fence();
        const u64 da = sw128_desc(base), db = sw128_desc(base + KB * WKB);
#pragma unroll
        for (int q = 0; q < KB; q++)
#pragma unroll
          for (int j = 0; j < 4; j++)
            wgmma_ss<BT>(d, da + q * (WKB / 16) + j * 2, db + q * (XKB / 16) + j * 2);
        wgmma_commit();
        wgmma_wait<1>();
        mbar_arrive_pred(empty_b + prev_s * 8, i > 0 && t == 0);
        prev_s = s;
        step_ring(s, par, ST);
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < nst; i++) {
        const int s = i % ST;
        mbar_wait(full_b + s * 8, (i / ST) & 1);
        const u32 base = sbase + s * STG;
        wgmma_fence();
        const u64 da = sw128_desc(base), db = sw128_desc(base + KB * WKB);
#pragma unroll
        for (int q = 0; q < KB; q++)
#pragma unroll
          for (int j = 0; j < 4; j++)
            wgmma_ss<BT>(d, da + q * (WKB / 16) + j * 2, db + q * (XKB / 16) + j * 2);
        wgmma_commit();
        wgmma_wait<1>();
        mbar_arrive_pred(empty_b + ((i + ST - 1) % ST) * 8, i > 0 && t == 0);
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");

    if constexpr (BT == 8 && S == 8) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (t == 0) mbar_expect_tx(rbar_b, (S - 1) * 16 * 16);
      const int o = t >> 4, idx = t & 15;
      const float4 v = make_float4(d[0], d[1], d[2], d[3]);
      if (o != split) {
        const int pslot = split < o ? split : split - 1;
        st_async_f4(rbase + (pslot * 16 + idx) * 16, rbar_b, o, v);
      } else {
        mbar_wait(rbar_b, 0);
#pragma unroll
        for (int r = 0; r < S - 1; r++) {
          const float4 rv = lds_f4(rbase + (r * 16 + idx) * 16);
          d[0] += rv.x; d[1] += rv.y; d[2] += rv.z; d[3] += rv.w;
        }
        const int g0 = idx >> 2, tq = idx & 3;
        const u32 lo = pack_bf16x2(d[0], d[1]);
        const u32 hi = pack_bf16x2(d[2], d[3]);
        const u16 lo0 = (u16)lo, lo1 = (u16)(lo >> 16), hi0 = (u16)hi, hi1 = (u16)(hi >> 16);
        asm volatile("st.shared.u16 [%0], %1;" :: "r"(sbase + ((2 * tq) * 8 + g0) * 2), "h"(lo0) : "memory");
        asm volatile("st.shared.u16 [%0], %1;" :: "r"(sbase + ((2 * tq) * 8 + 4 + g0) * 2), "h"(hi0) : "memory");
        asm volatile("st.shared.u16 [%0], %1;" :: "r"(sbase + ((2 * tq + 1) * 8 + g0) * 2), "h"(lo1) : "memory");
        asm volatile("st.shared.u16 [%0], %1;" :: "r"(sbase + ((2 * tq + 1) * 8 + 4 + g0) * 2), "h"(hi1) : "memory");
        __syncwarp((split & 1) ? 0xffff0000u : 0x0000ffffu);
        const int tok = idx >> 1, half = idx & 1;
        const int row0 = tile * 64 + (split >> 1) * 16 + (split & 1) * 4 + half * 8;
        if (tok < m) {
          uint2 sv;
          asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(sv.x), "=r"(sv.y) : "r"(sbase + idx * 8));
          *(uint2*)(out + (size_t)tok * N + row0) = sv;
        }
      }
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else if constexpr (S > 1) {
      u32 pk_all[NF][2];
#pragma unroll
      for (int f = 0; f < NF; f++) {
        pk_all[f][0] = pack_bf16x2(d[4 * f], d[4 * f + 1]);
        pk_all[f][1] = pack_bf16x2(d[4 * f + 2], d[4 * f + 3]);
      }
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (t == 0 && nown > 0) mbar_expect_tx(rbar_b, (S - 1) * nown * 128 * 8);
#pragma unroll
      for (int f = 0; f < NF; f++) {
        const int o = f / MAXF;
        if (o != split) {
          const int peer_slot = split < o ? split : split - 1;
          const u32 slot = rbase + ((peer_slot * MAXF + (f % MAXF)) * 128 + t) * 8;
          st_async_u2(slot, rbar_b, o, pk_all[f][0], pk_all[f][1]);
        }
      }
      if (nown > 0) mbar_wait(rbar_b, 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

      {
        const int l = t & 31, mi = l >> 3, j = l & 7;
        const int wrow = ((t >> 5) * 16 + (mi & 1) * 8) ^ (j << 3);
        u32 pk[MAXF][2];
#pragma unroll
        for (int jj = 0; jj < MAXF; jj++) {
          u32 p0 = pk_all[jj][0], p1 = pk_all[jj][1];
          if constexpr (S >= 2) {
            if (MAXF + jj < NF) {
              p0 = selp_u32(split == 1, pk_all[MAXF + jj][0], p0);
              p1 = selp_u32(split == 1, pk_all[MAXF + jj][1], p1);
            }
          }
          if constexpr (S >= 3) {
            if (2 * MAXF + jj < NF) {
              p0 = selp_u32(split == 2, pk_all[2 * MAXF + jj][0], p0);
              p1 = selp_u32(split == 2, pk_all[2 * MAXF + jj][1], p1);
            }
          }
#pragma unroll
          for (int p = 0; p < S - 1; p++) {
            const uint2 rv = lds_u64(rbase + ((p * MAXF + jj) * 128 + t) * 8);
            p0 = add_bf16x2(p0, rv.x);
            p1 = add_bf16x2(p1, rv.y);
          }
          pk[jj][0] = p0;
          pk[jj][1] = p1;
        }
#pragma unroll
        for (int jj = 0; jj < MAXF; jj += 2) {
          stsm_x4_t(sbase + ((8 * (jj + (mi >> 1)) + j) * 64 + wrow) * 2,
                    pk[jj][0], pk[jj][1], pk[jj + 1][0], pk[jj + 1][1]);
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar(1, 128);
      if (t == 0 && nown > 0) {
        tma2d_s2g(&tmOut, tile * 64, 8 * f0, sbase);
      }
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
      {
        const int l = t & 31, mi = l >> 3, j = l & 7;
        const int wrow = ((t >> 5) * 16 + (mi & 1) * 8) ^ (j << 3);
#pragma unroll
        for (int f = 0; f < NF; f += 2) {
          const u32 p00 = pack_bf16x2(d[4 * f], d[4 * f + 1]);
          const u32 p01 = pack_bf16x2(d[4 * f + 2], d[4 * f + 3]);
          if (f + 1 < NF) {
            const u32 p10 = pack_bf16x2(d[4 * f + 4], d[4 * f + 5]);
            const u32 p11 = pack_bf16x2(d[4 * f + 6], d[4 * f + 7]);
            stsm_x4_t(sbase + ((8 * (f + (mi >> 1)) + j) * 64 + wrow) * 2, p00, p01, p10, p11);
          } else {
            stsm_x2_t(sbase + ((8 * f + j) * 64 + wrow) * 2, p00, p01);
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_bar(1, 128);
      if (t == 0) {
        tma2d_s2g(&tmOut, tile * 64, 0, sbase);
      }
    }
  }
}

template <int NW, int ST, int STG, int NST>
DEV void wgr_loop(float* d, u32 full_b, u32 empty_b, u32 sbase, u32 xoff, int t) {
  if constexpr (ST >= NST) {
#pragma unroll
    for (int i = 0; i < NST; i++) {
      mbar_wait(full_b + i * 8, 0);
      const u32 base = sbase + i * STG;
      const u64 da0 = sw128_desc(base), da1 = sw128_desc(base + 8192), db = sw128_desc(base + xoff);
      wgmma_fence();
#pragma unroll
      for (int j = 0; j < 4; j++) wgmma_ss<NW>(d, da0 + j * 2, db + j * 2);
#pragma unroll
      for (int j = 0; j < 4; j++) wgmma_ss<NW>(d, da1 + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
    }
  } else {
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      const int s = i % ST;
      mbar_wait(full_b + s * 8, (i / ST) & 1);
      const u32 base = sbase + s * STG;
      const u64 da0 = sw128_desc(base), da1 = sw128_desc(base + 8192), db = sw128_desc(base + xoff);
      wgmma_fence();
#pragma unroll
      for (int j = 0; j < 4; j++) wgmma_ss<NW>(d, da0 + j * 2, db + j * 2);
#pragma unroll
      for (int j = 0; j < 4; j++) wgmma_ss<NW>(d, da1 + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
      mbar_arrive_pred(empty_b + ((i + ST - 1) % ST) * 8, i > 0 && t == 0);
    }
  }
  wgmma_wait<0>();
}

template <int BT, int ST, int STG, int NST>
DEV void wgr_loop_plane(float* d, u32 full_b, u32 empty_b, u32 sbase, u32 woff, u32 xoff, int t) {
  if constexpr (ST >= NST && BT >= 64) {
#pragma unroll
    for (int i = 0; i < NST; i++) {
      mbar_wait(full_b + i * 8, 0);
      const u32 base = sbase + i * STG;
      const u64 da = sw128_desc(base + woff), db = sw128_desc(base + xoff);
      wgmma_fence();
#pragma unroll
      for (int j = 0; j < 4; j++)
        wgmma_ss<BT>(d, da + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
    }
  } else if constexpr (ST >= NST) {
    wgmma_fence();
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      mbar_wait(full_b + i * 8, 0);
      const u32 base = sbase + i * STG;
      const u64 da = sw128_desc(base + woff), db = sw128_desc(base + xoff);
#pragma unroll
      for (int j = 0; j < 4; j++)
        wgmma_ss<BT>(d, da + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
    }
  } else {
    int s = 0, par = 0, prev_s = ST - 1;
    wgmma_fence();
#pragma unroll 1
    for (int i = 0; i < NST; i++) {
      mbar_wait(full_b + s * 8, par);
      const u32 base = sbase + s * STG;
      const u64 da = sw128_desc(base + woff), db = sw128_desc(base + xoff);
#pragma unroll
      for (int j = 0; j < 4; j++)
        wgmma_ss<BT>(d, da + j * 2, db + j * 2);
      wgmma_commit();
      wgmma_wait<1>();
      mbar_arrive_pred(empty_b + prev_s * 8, i > 0 && t == 0);
      prev_s = s;
      step_ring(s, par, ST);
    }
  }
  wgmma_wait<0>();
}

template <int BT, int ST, int NST, bool PLANE_SPLIT>
__global__ void __launch_bounds__(288, 1)
wgr_gemm(const unsigned char* __restrict__ wpk, const __grid_constant__ TmapT tmX, float* __restrict__ out,
         int* __restrict__ cnt, int m, int N, int K) {
  constexpr int WKB = 2 * 64 * 128;
  constexpr int XKB = BT * 128;
  constexpr int STG = WKB + XKB;
  constexpr int NW0 = PLANE_SPLIT ? BT : ((BT / 8 + 1) / 2 * 8);
  constexpr int NW1 = PLANE_SPLIT ? BT : (BT - NW0);
  constexpr int NACC = NW0 / 2;
  constexpr int BIG = 1 << 20;
  constexpr int SR = 64 + 4;                 // staging row (floats): token-major [BT][64 W rows], padded
  constexpr bool W8_ZERO = (ST >= NST && BT <= 64);
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 full_b = sbase + ST * STG;
  const u32 empty_b = full_b + ST * 8;
  const u32 zbar_b = empty_b + ST * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, tt = blockIdx.y, split = blockIdx.z, S = gridDim.z;
  const int nkb = K >> 6;
  const int kb0 = split * NST;
  const int tok0 = tt * BT;
  int* const cp = cnt + tile * gridDim.y + tt;
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * WKB;
    auto issue = [&](int i, int s) {
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, STG);
      tma_bulk_g2s(base, wsrc + (size_t)i * WKB, WKB, fb);
      tma2d(base + WKB, &tmX, (kb0 + i) * 64, tok0, fb);
    };
    constexpr int P0 = (ST >= NST && BT > 64) ? 4 : (ST < 2 ? ST : 2);
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(full_b + s * 8, 1);
      mbar_init_fence();
      mbar_expect_tx(full_b, STG);
      tma_bulk_g2s(sbase, wsrc, WKB, full_b);
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      tma2d(sbase + WKB, &tmX, kb0 * 64, tok0, full_b);
      for (int i = 1; i < P0 && i < NST; i++) issue(i, i);
      for (int s = P0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      if constexpr (ST < NST) {
        for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, NW1 > 0 ? 2 : 1);
      }
      mbar_init(zbar_b, 1);
      mbar_init_fence();
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    if (lane == 0) {
      if constexpr (ST >= NST) {
#pragma unroll
        for (int i = P0; i < NST; i++) issue(i, i);
      } else {
        int s = P0 % ST, par = P0 >= ST ? 0 : 1;
        for (int i = P0; i < NST; i++) {
          if (i >= ST) mbar_wait(empty_b + s * 8, par);
          issue(i, s);
          step_ring(s, par, ST);
        }
      }
    }
    __syncwarp();
    if (split == 0) {
      if constexpr (W8_ZERO) {
        for (int v = lane; v < BT * 16; v += 32) {
          const int tok = tok0 + (v >> 4);
          if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + (v & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(zbar_b);
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == S - 1) st_relaxed(cp, 0);
        }
      } else {
        asm volatile("bar.sync 4, 288;" ::: "memory");
        if (lane == 0) {
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == S - 1) st_relaxed(cp, 0);
        }
      }
    } else if (lane == 0) {
      const int old = atom_add_acqrel(cp, 1);
      if (old < BIG) {
        int c;
        do { c = ld_acquire(cp); } while (c < BIG && c != 0);
      }
      if (old == BIG + S - 2) st_relaxed(cp, 0);
      mbar_arrive(zbar_b);
    }
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    const int t = threadIdx.x & 127, wgi = threadIdx.x >> 7;
    constexpr int NWV = (BT + 15) / 16;
    const int tl0 = threadIdx.x >> 4, c = threadIdx.x & 15;
    const int ntok = min(BT, m - tok0);
    float* out_base = out + (u64)(u32)(tok0 + tl0) * 256u + tile * 64 + c * 4;
    if constexpr (!W8_ZERO) {
      if (split == 0) {
        if constexpr (NWV <= 4) {
          const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int u = 0; u < NWV; u++) {
            stg128_pred(out_base + u * 4096, z4, u * 16 + tl0 < ntok);
          }
        } else {
          for (int v = threadIdx.x; v < BT * 16; v += 256) {
            const int tok = tok0 + (v >> 4);
            if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + (v & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        asm volatile("bar.arrive 4, 288;" ::: "memory");
      }
    }
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    if constexpr (PLANE_SPLIT) {
      const int wgi_u = __shfl_sync(0xffffffffu, wgi, 0);
      wgr_loop_plane<BT, ST, STG, NST>(d, full_b, empty_b, sbase, wgi_u * 8192, WKB, t);
#pragma unroll
      for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
      constexpr u32 EOFF = (ST < NST && ((NST - 1) % ST <= 2 || (NST - 2) % ST <= 2)) ? (3 * STG) : 0u;
      constexpr int SR32 = 32 + 4;
      const u32 my_sbase = sbase + EOFF + wgi_u * (BT * SR32 * 4);
      {
        const int col = t >> 2;
#pragma unroll
        for (int g = 0; g < BT / 8; g++) {
          const int tl = 8 * g + 2 * (t & 3);
          const float s0 = d[4 * g] + d[4 * g + 2];
          const float s1 = d[4 * g + 1] + d[4 * g + 3];
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(my_sbase + (tl * SR32 + col) * 4), "f"(s0) : "memory");
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(my_sbase + ((tl + 1) * SR32 + col) * 4), "f"(s1) : "memory");
        }
      }
      if (wgi_u == 0) named_bar(1, 128);
      else named_bar(3, 128);
      const int tl32 = t >> 3, c32 = t & 7;
      const u32 st_addr = my_sbase + (tl32 * SR32 + c32 * 4) * 4;
      float* out_wgi = out + (u64)(u32)(tok0 + tl32) * 256u + tile * 64 + wgi_u * 32 + c32 * 4;
      uint4 rv[NWV];
#pragma unroll
      for (int u = 0; u < NWV; u++) rv[u] = lds128u(st_addr + u * (16 * SR32 * 4));
      if (W8_ZERO || split != 0) mbar_wait(zbar_b, 0);
#pragma unroll
      for (int u = 0; u < NWV; u++) {
        int p = u * 16 + tl32 < ntok;
        asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; @q red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4}; }"
                     :: "l"(out_wgi + u * 4096), "f"(__uint_as_float(rv[u].x)), "f"(__uint_as_float(rv[u].y)),
                        "f"(__uint_as_float(rv[u].z)), "f"(__uint_as_float(rv[u].w)), "r"(p) : "memory");
      }
    } else {
      if (wgi == 0) wgr_loop<NW0, ST, STG, NST>(d, full_b, empty_b, sbase, WKB, t);
      else if constexpr (NW1 > 0) wgr_loop<NW1, ST, STG, NST>(d, full_b, empty_b, sbase, WKB + NW0 * 128, t);
#pragma unroll
      for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
      constexpr u32 EOFF = (ST < NST && ((NST - 1) % ST <= 2 || (NST - 2) % ST <= 2)) ? (3 * STG) : 0u;
      const u32 ebase = sbase + EOFF;
      {
        const int nfw = (wgi ? NW1 : NW0) / 8;
        const int r = (t >> 5) * 16 + ((t & 31) >> 2);
#pragma unroll
        for (int g = 0; g < NW0 / 8; g++) {
          if (g < nfw) {
            const int tl = wgi * NW0 + 8 * g + 2 * (t & 3);
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ebase + (tl * SR + r) * 4), "f"(d[4 * g]) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ebase + ((tl + 1) * SR + r) * 4), "f"(d[4 * g + 1]) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ebase + (tl * SR + r + 8) * 4), "f"(d[4 * g + 2]) : "memory");
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(ebase + ((tl + 1) * SR + r + 8) * 4), "f"(d[4 * g + 3]) : "memory");
          }
        }
      }
      named_bar(3, 256);
      if constexpr (NWV <= 4) {
        const u32 st_addr = ebase + (tl0 * SR + c * 4) * 4;
        uint4 rv[NWV];
#pragma unroll
        for (int u = 0; u < NWV; u++) rv[u] = lds128u(st_addr + u * (16 * SR * 4));
        if (W8_ZERO || split != 0) mbar_wait(zbar_b, 0);
#pragma unroll
        for (int u = 0; u < NWV; u++) {
          int p = u * 16 + tl0 < ntok;
          asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; @q red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4}; }"
                       :: "l"(out_base + u * 4096), "f"(__uint_as_float(rv[u].x)), "f"(__uint_as_float(rv[u].y)),
                          "f"(__uint_as_float(rv[u].z)), "f"(__uint_as_float(rv[u].w)), "r"(p) : "memory");
        }
      } else {
        if (W8_ZERO || split != 0) mbar_wait(zbar_b, 0);
        for (int v = threadIdx.x; v < BT * 16; v += 256) {
          const int tl = v >> 4, tok = tok0 + tl;
          if (tok < m) {
            const uint4 rv = lds128u(ebase + (tl * SR + (v & 15) * 4) * 4);
            red_add_f4(out + (size_t)tok * N + tile * 64 + (v & 15) * 4,
                       make_float4(__uint_as_float(rv.x), __uint_as_float(rv.y), __uint_as_float(rv.z), __uint_as_float(rv.w)));
          }
        }
      }
    }
  }
}

template <int BT, int ST, int NST>
__global__ void __launch_bounds__(288, 1)
wgr13_gemm(const unsigned char* __restrict__ wpk, u64 eb_arg, const __grid_constant__ TmapT tmX,
           float* __restrict__ out, int* __restrict__ cnt, int m, int N, int K) {
  constexpr int WKB = 6656;
  constexpr int W2KB = 2 * WKB;
  constexpr int XKB = BT * 128;
  constexpr int STG = W2KB + XKB;
  constexpr int NACC = BT / 2;
  constexpr int BIG = 1 << 20;
  constexpr int SR = 64 + 4;
  constexpr bool W8_ZERO = (ST >= NST && BT <= 64);
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 full_b = sbase + ST * STG;
  const u32 empty_b = full_b + ST * 8;
  const u32 zbar_b = empty_b + ST * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, tt = blockIdx.y, split = blockIdx.z, S = gridDim.z;
  const int nkb = K >> 6;
  const int kb0 = split * NST;
  const int tok0 = tt * BT;
  int* const cp = cnt + tile * gridDim.y + tt;
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * W2KB;
    auto issue = [&](int i) {
      const int s = (ST >= NST) ? i : (i % ST);
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, STG);
      tma_bulk_g2s(base, wsrc + (size_t)i * W2KB, W2KB, fb);
      tma2d(base + W2KB, &tmX, (kb0 + i) * 64, tok0, fb);
    };
    constexpr int P0 = (ST >= NST && BT > 64) ? 4 : (ST < 2 ? ST : 2);
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(full_b + s * 8, 1);
      mbar_init_fence();
      mbar_expect_tx(full_b, STG);
      tma_bulk_g2s(sbase, wsrc, W2KB, full_b);
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      tma2d(sbase + W2KB, &tmX, kb0 * 64, tok0, full_b);
      for (int i = 1; i < P0 && i < NST; i++) issue(i);
      for (int s = P0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      if constexpr (ST < NST) {
        for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 2);
      }
      mbar_init(zbar_b, 1);
      mbar_init_fence();
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    if (lane == 0) {
      if constexpr (ST >= NST) {
#pragma unroll
        for (int i = P0; i < NST; i++) issue(i);
      } else {
        for (int i = P0; i < NST; i++) {
          if (i >= ST) mbar_wait(empty_b + (i % ST) * 8, ((i / ST) & 1) ^ 1);
          issue(i);
        }
      }
    }
    __syncwarp();
    if (split == 0) {
      if constexpr (W8_ZERO) {
        for (int v = lane; v < BT * 16; v += 32) {
          const int tok = tok0 + (v >> 4);
          if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + (v & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(zbar_b);
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == S - 1) st_relaxed(cp, 0);
        }
      } else {
        asm volatile("bar.sync 4, 288;" ::: "memory");
        if (lane == 0) {
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == S - 1) st_relaxed(cp, 0);
        }
      }
    } else if (lane == 0) {
      const int old = atom_add_acqrel(cp, 1);
      if (old < BIG) {
        int c;
        do { c = ld_acquire(cp); } while (c < BIG && c != 0);
      }
      if (old == BIG + S - 2) st_relaxed(cp, 0);
      mbar_arrive(zbar_b);
    }
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    const int t = threadIdx.x & 127, wgi = threadIdx.x >> 7;
    const int wgi_u = __shfl_sync(0xffffffffu, wgi, 0);
    constexpr int NWV = (BT + 15) / 16;
    const int tl0 = threadIdx.x >> 4, c = threadIdx.x & 15;
    const int ntok = min(BT, m - tok0);
    float* out_base = out + (u64)(u32)(tok0 + tl0) * 256u + tile * 64 + c * 4;
    if constexpr (!W8_ZERO) {
      if (split == 0) {
        for (int v = threadIdx.x; v < BT * 16; v += 256) {
          const int tok = tok0 + (v >> 4);
          if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + (v & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        asm volatile("bar.arrive 4, 288;" ::: "memory");
      }
    }
    const u32 eb = (u32)eb_arg;
    const u32 woff = wgi_u * WKB;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
    if constexpr (ST >= NST) {
#pragma unroll 1
      for (int i = 0; i < NST; i += 2) {
        {
          mbar_wait(full_b + i * 8, 0);
          const u32 base_ = sbase + i * STG;
          decode_kb13<false>(base_ + woff, t, eb, A0, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
        }
        {
          mbar_wait(full_b + (i + 1) * 8, 0);
          const u32 base_ = sbase + (i + 1) * STG;
          decode_kb13<false>(base_ + woff, t, eb, A1, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
        }
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < NST; i += 2) {
        {
          const int s_ = i % ST;
          mbar_wait(full_b + s_ * 8, (i / ST) & 1);
          const u32 base_ = sbase + s_ * STG;
          decode_kb13<false>(base_ + woff, t, eb, A0, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
          mbar_arrive_pred(empty_b + ((i + ST - 1) % ST) * 8, i > 0 && t == 0);
        }
        {
          const int s_ = (i + 1) % ST;
          mbar_wait(full_b + s_ * 8, ((i + 1) / ST) & 1);
          const u32 base_ = sbase + s_ * STG;
          decode_kb13<false>(base_ + woff, t, eb, A1, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
          mbar_arrive_pred(empty_b + ((i + 1 + ST - 1) % ST) * 8, t == 0);
        }
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    constexpr int SR32 = 32 + 4;
    const u32 my_sbase = sbase + wgi_u * (BT * SR32 * 4);
    {
      const int col = t >> 2;
#pragma unroll
      for (int g = 0; g < BT / 8; g++) {
        const int tl = 8 * g + 2 * (t & 3);
        const float s0 = d[4 * g] + d[4 * g + 2];
        const float s1 = d[4 * g + 1] + d[4 * g + 3];
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(my_sbase + (tl * SR32 + col) * 4), "f"(s0) : "memory");
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(my_sbase + ((tl + 1) * SR32 + col) * 4), "f"(s1) : "memory");
      }
    }
    if (wgi_u == 0) named_bar(1, 128);
    else named_bar(3, 128);
    const int tl32 = t >> 3, c32 = t & 7;
    const u32 st_addr = my_sbase + (tl32 * SR32 + c32 * 4) * 4;
    float* out_wgi = out + (u64)(u32)(tok0 + tl32) * 256u + tile * 64 + wgi_u * 32 + c32 * 4;
    uint4 rv[NWV];
#pragma unroll
    for (int u = 0; u < NWV; u++) rv[u] = lds128u(st_addr + u * (16 * SR32 * 4));
    if (W8_ZERO || split != 0) mbar_wait(zbar_b, 0);
#pragma unroll
    for (int u = 0; u < NWV; u++) {
      int p = u * 16 + tl32 < ntok;
      asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; @q red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4}; }"
                   :: "l"(out_wgi + u * 4096), "f"(__uint_as_float(rv[u].x)), "f"(__uint_as_float(rv[u].y)),
                      "f"(__uint_as_float(rv[u].z)), "f"(__uint_as_float(rv[u].w)), "r"(p) : "memory");
    }
  }
}

template <int BT, int ST, int NST>
__global__ void __cluster_dims__(1, 1, 2) __launch_bounds__(288, 1)
wgr13_c2_gemm(const unsigned char* __restrict__ wpk, u64 eb_arg, const __grid_constant__ TmapT tmX,
              float* __restrict__ out, int* __restrict__ cnt, int m, int N, int K) {
  constexpr int WKB = 6656;
  constexpr int W2KB = 2 * WKB;
  constexpr int XKB = BT * 128;
  constexpr int STG = W2KB + XKB;
  constexpr int NACC = BT / 2;
  constexpr int BIG = 1 << 20;
  constexpr int RECVB = BT * 128;
  constexpr bool W8_ZERO = (ST >= NST && BT <= 64);
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const u32 rbase = sbase + ST * STG;
  const u32 full_b = rbase + RECVB;
  const u32 empty_b = full_b + ST * 8;
  const u32 zbar_b = empty_b + ST * 8;
  const u32 rbar_b = zbar_b + 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, tt = blockIdx.y, split = blockIdx.z;
  const int c_rank = split & 1, g_split = split >> 1, G = gridDim.z >> 1;
  const int nkb = K >> 6;
  const int kb0 = split * NST;
  const int tok0 = tt * BT;
  int* const cp = cnt + (tile * gridDim.y + tt) * 2 + c_rank;
  if (warp == 8) {
    const unsigned char* wsrc = wpk + ((size_t)tile * nkb + kb0) * W2KB;
    auto issue = [&](int i) {
      const int s = (ST >= NST) ? i : (i % ST);
      const u32 fb = full_b + s * 8;
      const u32 base = sbase + s * STG;
      mbar_expect_tx(fb, STG);
      tma_bulk_g2s(base, wsrc + (size_t)i * W2KB, W2KB, fb);
      tma2d(base + W2KB, &tmX, (kb0 + i) * 64, tok0, fb);
    };
    constexpr int P0 = (ST >= NST && BT > 64) ? 4 : (ST < 2 ? ST : 2);
    if (lane == 0) {
      for (int s = 0; s < P0; s++) mbar_init(full_b + s * 8, 1);
      mbar_init_fence();
      mbar_expect_tx(full_b, STG);
      tma_bulk_g2s(sbase, wsrc, W2KB, full_b);
      asm volatile("prefetch.tensormap [%0];" :: "l"((u64)&tmX) : "memory");
      tma2d(sbase + W2KB, &tmX, kb0 * 64, tok0, full_b);
      for (int i = 1; i < P0 && i < NST; i++) issue(i);
      for (int s = P0; s < ST; s++) mbar_init(full_b + s * 8, 1);
      if constexpr (ST < NST) {
        for (int s = 0; s < ST; s++) mbar_init(empty_b + s * 8, 2);
      }
      mbar_init(zbar_b, 1);
      mbar_init(rbar_b, 1);
      mbar_init_fence();
      mbar_expect_tx(rbar_b, RECVB);
    }
    __syncwarp();
    asm volatile("bar.arrive 2, 288;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (lane == 0) {
      if constexpr (ST >= NST) {
#pragma unroll
        for (int i = P0; i < NST; i++) issue(i);
      } else {
        for (int i = P0; i < NST; i++) {
          if (i >= ST) mbar_wait(empty_b + (i % ST) * 8, ((i / ST) & 1) ^ 1);
          issue(i);
        }
      }
    }
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (g_split == 0) {
      if constexpr (W8_ZERO) {
        for (int v = lane; v < BT * 8; v += 32) {
          const int tok = tok0 + (v >> 3);
          if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + c_rank * 32 + (v & 7) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(zbar_b);
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == G - 1) st_relaxed(cp, 0);
        }
      } else {
        asm volatile("bar.sync 4, 288;" ::: "memory");
        if (lane == 0) {
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          if (atom_add_acqrel(cp, BIG) == G - 1) st_relaxed(cp, 0);
        }
      }
    } else if (lane == 0) {
      const int old = atom_add_acqrel(cp, 1);
      if (old < BIG) {
        int c;
        do { c = ld_acquire(cp); } while (c < BIG && c != 0);
      }
      if (old == BIG + G - 2) st_relaxed(cp, 0);
      mbar_arrive(zbar_b);
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 288;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int t = threadIdx.x & 127, wgi = threadIdx.x >> 7;
    const int wgi_u = __shfl_sync(0xffffffffu, wgi, 0);
    constexpr int NWV = (BT + 15) / 16;
    const int ntok = min(BT, m - tok0);
    if constexpr (!W8_ZERO) {
      if (g_split == 0) {
        for (int v = threadIdx.x; v < BT * 8; v += 256) {
          const int tok = tok0 + (v >> 3);
          if (tok < m) *(float4*)(out + (size_t)tok * N + tile * 64 + c_rank * 32 + (v & 7) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        asm volatile("bar.arrive 4, 288;" ::: "memory");
      }
    }
    const u32 eb = (u32)eb_arg;
    const u32 woff = wgi_u * WKB;
    float d[NACC];
#pragma unroll
    for (int i = 0; i < NACC; i++) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    u32 A0[4][4], A1[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int r = 0; r < 4; r++) { A0[j][r] = 0; A1[j][r] = 0; }
    if constexpr (ST >= NST) {
#pragma unroll 1
      for (int i = 0; i < NST; i += 2) {
        {
          mbar_wait(full_b + i * 8, 0);
          const u32 base_ = sbase + i * STG;
          decode_kb13<false>(base_ + woff, t, eb, A0, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
        }
        {
          mbar_wait(full_b + (i + 1) * 8, 0);
          const u32 base_ = sbase + (i + 1) * STG;
          decode_kb13<false>(base_ + woff, t, eb, A1, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
        }
      }
    } else {
#pragma unroll 1
      for (int i = 0; i < NST; i += 2) {
        {
          const int s_ = i % ST;
          mbar_wait(full_b + s_ * 8, (i / ST) & 1);
          const u32 base_ = sbase + s_ * STG;
          decode_kb13<false>(base_ + woff, t, eb, A0, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A0, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
          mbar_arrive_pred(empty_b + ((i + ST - 1) % ST) * 8, i > 0 && t == 0);
        }
        {
          const int s_ = (i + 1) % ST;
          mbar_wait(full_b + s_ * 8, ((i + 1) / ST) & 1);
          const u32 base_ = sbase + s_ * STG;
          decode_kb13<false>(base_ + woff, t, eb, A1, 0, 0);
          const u64 db_ = sw128_desc(base_ + W2KB);
          wgmma_rs4<BT>(d, A1, db_, db_ + 2, db_ + 4, db_ + 6);
          wgmma_wait<1>();
          mbar_arrive_pred(empty_b + ((i + 1 + ST - 1) % ST) * 8, t == 0);
        }
      }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < NACC; i++) asm volatile("" : "+f"(d[i]) :: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (wgi_u != c_rank) {
      const u32 peer = c_rank ^ 1;
      const u32 ra0 = mapa_u32(rbase + t * 8, peer);
      const u32 rb = mapa_u32(rbar_b, peer);
#pragma unroll
      for (int g = 0; g < BT / 8; g++) {
        const float s0 = d[4 * g] + d[4 * g + 2];
        const float s1 = d[4 * g + 1] + d[4 * g + 3];
        st_async_u2_ra(ra0 + g * 1024, rb, __float_as_uint(s0), __float_as_uint(s1));
      }
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {
      float s0[BT / 8], s1[BT / 8];
#pragma unroll
      for (int g = 0; g < BT / 8; g++) {
        s0[g] = d[4 * g] + d[4 * g + 2];
        s1[g] = d[4 * g + 1] + d[4 * g + 3];
      }
      mbar_wait(rbar_b, 0);
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      constexpr int SR32 = 32 + 4;
      const int col = t >> 2;
#pragma unroll
      for (int g = 0; g < BT / 8; g++) {
        const uint2 pv = lds_u64(rbase + g * 1024 + t * 8);
        const float v0 = s0[g] + __uint_as_float(pv.x);
        const float v1 = s1[g] + __uint_as_float(pv.y);
        const int tl = 8 * g + 2 * (t & 3);
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(sbase + (tl * SR32 + col) * 4), "f"(v0) : "memory");
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(sbase + ((tl + 1) * SR32 + col) * 4), "f"(v1) : "memory");
      }
      named_bar(1, 128);
      const int tl32 = t >> 3, c32 = t & 7;
      const u32 st_addr = sbase + (tl32 * SR32 + c32 * 4) * 4;
      float* out_wgi = out + (u64)(u32)(tok0 + tl32) * 256u + tile * 64 + c_rank * 32 + c32 * 4;
      uint4 rv[NWV];
#pragma unroll
      for (int u = 0; u < NWV; u++) rv[u] = lds128u(st_addr + u * (16 * SR32 * 4));
      if (W8_ZERO || g_split != 0) mbar_wait(zbar_b, 0);
#pragma unroll
      for (int u = 0; u < NWV; u++) {
        int p = u * 16 + tl32 < ntok;
        asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; @q red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4}; }"
                     :: "l"(out_wgi + u * 4096), "f"(__uint_as_float(rv[u].x)), "f"(__uint_as_float(rv[u].y)),
                        "f"(__uint_as_float(rv[u].z)), "f"(__uint_as_float(rv[u].w)), "r"(p) : "memory");
      }
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
}
// ---- m = 1 GEMV on branch B's 12-bit weights (cgemv1) ----
DEV u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
DEV u32 hibytes(u32 c4, u32 eb4) { return ((c4 & 0x08080808u) << 4) | ((c4 & 0x07070707u) + eb4); }

// Lossless 12-bit weights (see _compress): bf16 = H:L with L stored raw and H coded in 4 bits as
// sign << 3 | (H & 0x7f) - eb for the 8 most frequent exponent pairs; weights outside get an exact
// correction entry. A 256-weight block is 384 bytes: lane l's 8 low bytes (even weights, then odd),
// then lane l's 32-bit word of 8 codes.

// m = 1 on compressed weights: out[0, n] = sum_k x[k] W[n, k]. CTA = R rows (HL planes per row) over
// K. Compressed rows stream through a ring of ST stages of SR rows (bulk copies); x stays in fp32
// registers (a warp always touches the same block positions: blocks w, w + 8, ... of every row, or
// with fewer than 8 blocks per row, warps share a position and interleave rows). Each warp sums 8 rows
// at a time and reduces them with one halving butterfly; escapes are added in shared memory.
template <int R, int HL, int K, int SR, int ST, int NW, int EC, int MINB = 1>
__global__ void __launch_bounds__((NW + 2) * 32, MINB)
cgemv1(const unsigned char* __restrict__ wc, const u16* __restrict__ x, void* __restrict__ out,
       const uint2* __restrict__ esc, int eb0, int eb1) {
  constexpr int NB = K / 256;                // blocks per row
  constexpr int ROWB = NB * 384;             // compressed bytes per data row
  constexpr int DR = R * HL;                 // data rows per CTA
  constexpr int NSTG = DR / SR;              // stages
  constexpr int STGB = SR * ROWB;
  constexpr int BPW = NB >= NW ? NB / NW : 1;   // block positions per warp
  constexpr int WPB = NB >= NW ? 1 : NW / NB;   // warps sharing a block position (they interleave rows)
  constexpr int NSLOT = NB >= NW ? NW : NB;
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) u64 full[ST], empty[ST];
  __shared__ float red[DR][NW];
  __shared__ float corr[R];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (warp == NW && lane == 0) {
    mbar_init(smem_u32(&full[0]), 1);
    mbar_init_fence();
    mbar_expect_tx(smem_u32(&full[0]), STGB);
    tma_bulk_g2s(smem_u32(smem), wc + (size_t)blockIdx.x * DR * ROWB, STGB, smem_u32(&full[0]));
    for (int s = 1; s < ST; s++) mbar_init(smem_u32(&full[s]), 1);
    if constexpr (ST < NSTG) {
      for (int s = 0; s < ST; s++) mbar_init(smem_u32(&empty[s]), NW);
    }
    mbar_init_fence();
  }
  __syncthreads();
  if (warp == NW) {
    if (lane == 0) {
      const unsigned char* src = wc + (size_t)blockIdx.x * DR * ROWB;
      for (int i = 1; i < NSTG; i++) {
        const int s = ST >= NSTG ? i : i % ST;
        if constexpr (ST < NSTG) {
          if (i >= ST) mbar_wait(smem_u32(&empty[s]), ((i / ST) & 1) ^ 1);
        }
        mbar_expect_tx(smem_u32(&full[s]), STGB);
        tma_bulk_g2s(smem_u32(smem + s * STGB), src + (size_t)i * STGB, STGB, smem_u32(&full[s]));
      }
    }
    return;
  }
  if (warp == NW + 1) {
    // Escape warp: corr[r] = sum over this CTA's escapes of x[k] * (orig - dec), off the consumers' path.
    for (int r = lane; r < R; r += 32) corr[r] = 0.f;
    __syncwarp();
    const uint2* ebase = esc + blockIdx.x * EC;
    uint2 en[EC / 32];
#pragma unroll
    for (int i = 0; i < EC / 32; i++) en[i] = ebase[i * 32 + lane];
#pragma unroll
    for (int i = 0; i < EC / 32; i++) {
      if (en[i].y != 0) {
        const float xv = __uint_as_float((u32)x[en[i].x & 0xffff] << 16);
        atomicAdd(&corr[(int)(en[i].x >> 16) / HL], fmaf(xv, __uint_as_float(en[i].y << 16), -xv * __uint_as_float(en[i].y & 0xffff0000u)));
      }
    }
    asm volatile("bar.sync 1, %0;" :: "n"((NW + 1) * 32) : "memory");
    return;
  }
  // x for this warp's block positions, fp32, in registers
  float xr[BPW][8];
#pragma unroll
  for (int j = 0; j < BPW; j++) {
    const int bpos = NB >= NW ? warp + NW * j : warp % NB;
    const uint4 v = *(const uint4*)(x + bpos * 256 + lane * 8);
    const u32 vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; q++) { xr[j][2 * q] = __uint_as_float(vv[q] << 16); xr[j][2 * q + 1] = __uint_as_float(vv[q] & 0xffff0000u); }
  }
  const u32 eb4a = (u32)eb0 * 0x01010101u, eb4b = (u32)eb1 * 0x01010101u;
  constexpr int NQ = DR / WPB;               // data rows this warp touches
  constexpr int RPS = SR / WPB;              // of which per stage
  const int slot = NB >= NW ? warp : warp % NB;
#pragma unroll
  for (int g = 0; g < (NQ + 7) / 8; g++) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int q = 8 * g + i;
      v[i] = 0.f;
      if (q < NQ) {
        const int drow = WPB == 1 ? q : q * WPB + warp / NB;
        const int stg = drow / SR, s = ST >= NSTG ? stg : stg % ST;
        if (q % RPS == 0) mbar_wait(smem_u32(&full[s]), ST >= NSTG ? 0u : ((stg / ST) & 1));
        const u32 eb4 = (HL == 2 && (drow & 1)) ? eb4b : eb4a;
        const unsigned char* rowp = smem + s * STGB + (drow % SR) * ROWB;
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int j = 0; j < BPW; j++) {
          const unsigned char* bp = rowp + (NB >= NW ? warp + NW * j : warp % NB) * 384;
          const uint2 lv = *(const uint2*)(bp + lane * 8);
          const u32 nv = *(const u32*)(bp + 256 + lane * 4);
          const u32 he = hibytes(nv, eb4), ho = hibytes(nv >> 4, eb4);
          const u32 u0 = prmt(lv.x, he, 0x5140), u1 = prmt(lv.x, he, 0x7362);
          const u32 u2 = prmt(lv.y, ho, 0x5140), u3 = prmt(lv.y, ho, 0x7362);
          a0 = fmaf(__uint_as_float(u0 << 16), xr[j][0], a0);
          a1 = fmaf(__uint_as_float(u2 << 16), xr[j][1], a1);
          a0 = fmaf(__uint_as_float(u0 & 0xffff0000u), xr[j][2], a0);
          a1 = fmaf(__uint_as_float(u2 & 0xffff0000u), xr[j][3], a1);
          a0 = fmaf(__uint_as_float(u1 << 16), xr[j][4], a0);
          a1 = fmaf(__uint_as_float(u3 << 16), xr[j][5], a1);
          a0 = fmaf(__uint_as_float(u1 & 0xffff0000u), xr[j][6], a0);
          a1 = fmaf(__uint_as_float(u3 & 0xffff0000u), xr[j][7], a1);
        }
        v[i] = a0 + a1;
        if constexpr (ST < NSTG) {
          if (stg + ST < NSTG && (q % RPS == RPS - 1 || q == NQ - 1)) {
            __syncwarp();
            if (lane == 0) mbar_arrive(smem_u32(&empty[s]));
          }
        }
      }
    }
    // halving butterfly: after 3 steps lane l holds rows (l>>4&1)*4 + (l>>3&1)*2 + (l>>2&1) summed over 8 lanes
#pragma unroll
    for (int st = 0; st < 3; st++) {
      const int half = 4 >> st, mask = 16 >> st;
      const bool up = lane & mask;
#pragma unroll
      for (int i = 0; i < half; i++) {
        const float send = up ? v[i] : v[i + half];
        const float keep = up ? v[i + half] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, mask);
      }
    }
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
    const int ri = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
    const int q = 8 * g + ri;
    if ((lane & 3) == 0 && q < NQ) red[WPB == 1 ? q : q * WPB + warp / NB][slot] = v[0];
  }
  asm volatile("bar.sync 1, %0;" :: "n"((NW + 1) * 32) : "memory");
  if (threadIdx.x < R) {
    const int r = threadIdx.x;
    float v = 0.f;
#pragma unroll
    for (int h = 0; h < HL; h++)
#pragma unroll
      for (int w = 0; w < NSLOT; w++) v += red[r * HL + h][w];
    v += corr[r];
    const int row = blockIdx.x * R + r;
    if (HL == 2) ((float*)out)[row] = v;
    else ((u16*)out)[row] = (u16)(pack_bf16x2(v, 0.f) & 0xffff);
  }
}

DEV uint4 ldnc_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <int R, int HL, int K, int NW, int EC, int MINB>
__global__ void __launch_bounds__((NW + 1) * 32, MINB)
cgemv_ldg_qkv(const uint4* __restrict__ wc, const u16* __restrict__ x, void* __restrict__ out,
              const uint2* __restrict__ esc, int eb0, int eb1) {
  constexpr int DR = R * HL;
  constexpr int NQ = DR;
  __shared__ __align__(16) float red[DR][NW];
  __shared__ float corr[R];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  if (warp == NW) {
    for (int r = lane; r < R; r += 32) corr[r] = 0.f;
    __syncwarp();
    const uint2* ebase = esc + blockIdx.x * EC;
#pragma unroll
    for (int i = 0; i < EC / 32; i++) {
      const uint2 en = ebase[i * 32 + lane];
      if (en.y != 0) {
        const float xv = __uint_as_float((u32)x[en.x & 0xffff] << 16);
        atomicAdd(&corr[(int)(en.x >> 16) / HL], fmaf(xv, __uint_as_float(en.y << 16), -xv * __uint_as_float(en.y & 0xffff0000u)));
      }
    }
    __syncwarp();
    asm volatile("bar.arrive 1, %0;" :: "n"((NW + 1) * 32) : "memory");
    return;
  }

  const uint4* wbase = wc + ((size_t)blockIdx.x * NQ * NW + warp) * 3 * 32 + lane;
  constexpr int STRIDE_Q = NW * 3 * 32;

  float xr[4][8];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int bpos = warp + NW * j;
    const uint4 v = *(const uint4*)(x + bpos * 256 + lane * 8);
    const u32 vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; q++) { xr[j][2 * q] = __uint_as_float(vv[q] << 16); xr[j][2 * q + 1] = __uint_as_float(vv[q] & 0xffff0000u); }
  }

  const u32 eb4 = (u32)eb0 * 0x01010101u;
  auto decode_row = [&](uint4 l0, uint4 l1, uint4 nb) {
    const u32 lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    const u32 nw[4] = {nb.x, nb.y, nb.z, nb.w};
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const u32 he = hibytes(nw[j], eb4), ho = hibytes(nw[j] >> 4, eb4);
      const u32 u0 = prmt(lw[2 * j], he, 0x5140), u1 = prmt(lw[2 * j], he, 0x7362);
      const u32 u2 = prmt(lw[2 * j + 1], ho, 0x5140), u3 = prmt(lw[2 * j + 1], ho, 0x7362);
      a0 = fmaf(__uint_as_float(u0 << 16), xr[j][0], a0);
      a1 = fmaf(__uint_as_float(u2 << 16), xr[j][1], a1);
      a0 = fmaf(__uint_as_float(u0 & 0xffff0000u), xr[j][2], a0);
      a1 = fmaf(__uint_as_float(u2 & 0xffff0000u), xr[j][3], a1);
      a0 = fmaf(__uint_as_float(u1 << 16), xr[j][4], a0);
      a1 = fmaf(__uint_as_float(u3 << 16), xr[j][5], a1);
      a0 = fmaf(__uint_as_float(u1 & 0xffff0000u), xr[j][6], a0);
      a1 = fmaf(__uint_as_float(u3 & 0xffff0000u), xr[j][7], a1);
    }
    return a0 + a1;
  };

#pragma unroll
  for (int g = 0; g < R / 8; g++) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const uint4* wp = wbase + (size_t)(8 * g + i) * STRIDE_Q;
      const uint4 l0 = ldnc_u4(wp);
      const uint4 l1 = ldnc_u4(wp + 32);
      const uint4 nb = ldnc_u4(wp + 64);
      v[i] = decode_row(l0, l1, nb);
    }
    uint4 l0_8, l1_8, nb_8;
    if constexpr (R % 8 != 0) {
      const uint4* wp8 = wbase + 8 * STRIDE_Q;
      l0_8 = ldnc_u4(wp8);
      l1_8 = ldnc_u4(wp8 + 32);
      nb_8 = ldnc_u4(wp8 + 64);
    }
#pragma unroll
    for (int st = 0; st < 3; st++) {
      const int half = 4 >> st, mask = 16 >> st;
      const bool up = lane & mask;
#pragma unroll
      for (int i = 0; i < half; i++) {
        const float send = up ? v[i] : v[i + half];
        const float keep = up ? v[i + half] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, mask);
      }
    }
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
    const int ri = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
    if ((lane & 3) == 0) red[8 * g + ri][warp] = v[0];
    if constexpr (R % 8 != 0) {
      float v8 = decode_row(l0_8, l1_8, nb_8);
      v8 += __shfl_xor_sync(0xffffffffu, v8, 16);
      v8 += __shfl_xor_sync(0xffffffffu, v8, 8);
      v8 += __shfl_xor_sync(0xffffffffu, v8, 4);
      v8 += __shfl_xor_sync(0xffffffffu, v8, 2);
      v8 += __shfl_xor_sync(0xffffffffu, v8, 1);
      if (lane == 0) red[8][warp] = v8;
    }
  }

  asm volatile("bar.sync 1, %0;" :: "n"((NW + 1) * 32) : "memory");
  if (threadIdx.x < R) {
    const int r = threadIdx.x;
    const float4 r0 = *(const float4*)(&red[r][0]);
    const float4 r1 = *(const float4*)(&red[r][4]);
    float val = corr[r] + (r0.x + r0.y + r0.z + r0.w) + (r1.x + r1.y + r1.z + r1.w);
    ((u16*)out)[blockIdx.x * R + r] = (u16)(pack_bf16x2(val, 0.f) & 0xffff);
  }
}

template <int EC>
__global__ void __launch_bounds__(17 * 32, 2)
cgemv_ldg_router16(const uint4* __restrict__ wc, const u16* __restrict__ x, float* __restrict__ out,
                   const uint2* __restrict__ esc, int eb0, int eb1) {
  __shared__ __align__(16) float red[16];
  __shared__ float corr;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  if (warp == 16) {
    const uint2* ebase = esc + blockIdx.x * EC;
    float c_sum = 0.f;
#pragma unroll
    for (int i = 0; i < EC / 32; i++) {
      const uint2 en = ebase[i * 32 + lane];
      if (en.y != 0) {
        const float xv = __uint_as_float((u32)x[en.x & 0xffff] << 16);
        c_sum += fmaf(xv, __uint_as_float(en.y << 16), -xv * __uint_as_float(en.y & 0xffff0000u));
      }
    }
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 16);
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 8);
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 4);
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 2);
    c_sum += __shfl_xor_sync(0xffffffffu, c_sum, 1);
    if (lane == 0) corr = c_sum;
    asm volatile("bar.arrive 1, 544;" ::: "memory");
    return;
  }

  const uint4* wbase = wc + ((size_t)blockIdx.x * 16 + warp) * 3 * 32 + lane;
  const uint4 l0 = ldnc_u4(wbase);
  const uint4 l1 = ldnc_u4(wbase + 32);
  const uint4 nb = ldnc_u4(wbase + 64);

  float xr[2][8];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const int bpos = warp + 16 * j;
    const uint4 v = *(const uint4*)(x + bpos * 256 + lane * 8);
    const u32 vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; q++) { xr[j][2 * q] = __uint_as_float(vv[q] << 16); xr[j][2 * q + 1] = __uint_as_float(vv[q] & 0xffff0000u); }
  }

  const u32 eb4a = (u32)eb0 * 0x01010101u, eb4b = (u32)eb1 * 0x01010101u;
  const u32 lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  const u32 nw[4] = {nb.x, nb.y, nb.z, nb.w};
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const u32 eb4 = (j < 2) ? eb4a : eb4b;
    const int xj = j & 1;
    const u32 he = hibytes(nw[j], eb4), ho = hibytes(nw[j] >> 4, eb4);
    const u32 u0 = prmt(lw[2 * j], he, 0x5140), u1 = prmt(lw[2 * j], he, 0x7362);
    const u32 u2 = prmt(lw[2 * j + 1], ho, 0x5140), u3 = prmt(lw[2 * j + 1], ho, 0x7362);
    a0 = fmaf(__uint_as_float(u0 << 16), xr[xj][0], a0);
    a1 = fmaf(__uint_as_float(u2 << 16), xr[xj][1], a1);
    a0 = fmaf(__uint_as_float(u0 & 0xffff0000u), xr[xj][2], a0);
    a1 = fmaf(__uint_as_float(u2 & 0xffff0000u), xr[xj][3], a1);
    a0 = fmaf(__uint_as_float(u1 << 16), xr[xj][4], a0);
    a1 = fmaf(__uint_as_float(u3 << 16), xr[xj][5], a1);
    a0 = fmaf(__uint_as_float(u1 & 0xffff0000u), xr[xj][6], a0);
    a1 = fmaf(__uint_as_float(u3 & 0xffff0000u), xr[xj][7], a1);
  }
  float v = a0 + a1;
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  if (lane == 0) red[warp] = v;

  asm volatile("bar.sync 1, 544;" ::: "memory");
  if (threadIdx.x == 0) {
    const float4 r0 = *(const float4*)(&red[0]);
    const float4 r1 = *(const float4*)(&red[4]);
    const float4 r2 = *(const float4*)(&red[8]);
    const float4 r3 = *(const float4*)(&red[12]);
    out[blockIdx.x] = corr + (r0.x + r0.y + r0.z + r0.w) + (r1.x + r1.y + r1.z + r1.w)
                           + (r2.x + r2.y + r2.z + r2.w) + (r3.x + r3.y + r3.z + r3.w);
  }
}

template <int R, int EC>
__global__ void __launch_bounds__(17 * 32, 2)
cgemv_ldg_o16(const uint4* __restrict__ wc, const u16* __restrict__ x, uint4* __restrict__ out4,
              const uint2* __restrict__ esc, int eb0, int eb1) {
  constexpr int RPS = R / 16;
  __shared__ __align__(16) float red[R];
  __shared__ __align__(16) float corr[R];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  if (warp == 16) {
    corr[lane] = 0.f;
    __syncwarp();
    const uint2* ebase = esc + blockIdx.x * EC;
#pragma unroll
    for (int i = 0; i < EC / 32; i++) {
      const uint2 en = ebase[i * 32 + lane];
      if (en.y != 0) {
        const float xv = __uint_as_float((u32)x[en.x & 0xffff] << 16);
        atomicAdd(&corr[en.x >> 16], fmaf(xv, __uint_as_float(en.y << 16), -xv * __uint_as_float(en.y & 0xffff0000u)));
      }
    }
    __syncwarp();
    asm volatile("bar.arrive 1, 544;" ::: "memory");
    return;
  }

  const uint4* wbase = wc + ((size_t)blockIdx.x * R + warp) * 3 * 32 + lane;
  uint4 l0[RPS], l1[RPS], nb[RPS];
#pragma unroll
  for (int s = 0; s < RPS; s++) {
    const uint4* wp = wbase + s * 16 * 3 * 32;
    l0[s] = ldnc_u4(wp);
    l1[s] = ldnc_u4(wp + 32);
    nb[s] = ldnc_u4(wp + 64);
  }

  float xr[4][8];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint4 v = *(const uint4*)(x + j * 256 + lane * 8);
    const u32 vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; q++) { xr[j][2 * q] = __uint_as_float(vv[q] << 16); xr[j][2 * q + 1] = __uint_as_float(vv[q] & 0xffff0000u); }
  }

  const u32 eb4 = (u32)eb0 * 0x01010101u;
#pragma unroll
  for (int s = 0; s < RPS; s++) {
    const u32 lw[8] = {l0[s].x, l0[s].y, l0[s].z, l0[s].w, l1[s].x, l1[s].y, l1[s].z, l1[s].w};
    const u32 nw[4] = {nb[s].x, nb[s].y, nb[s].z, nb[s].w};
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const u32 he = hibytes(nw[j], eb4), ho = hibytes(nw[j] >> 4, eb4);
      const u32 u0 = prmt(lw[2 * j], he, 0x5140), u1 = prmt(lw[2 * j], he, 0x7362);
      const u32 u2 = prmt(lw[2 * j + 1], ho, 0x5140), u3 = prmt(lw[2 * j + 1], ho, 0x7362);
      a0 = fmaf(__uint_as_float(u0 << 16), xr[j][0], a0);
      a1 = fmaf(__uint_as_float(u2 << 16), xr[j][1], a1);
      a0 = fmaf(__uint_as_float(u0 & 0xffff0000u), xr[j][2], a0);
      a1 = fmaf(__uint_as_float(u2 & 0xffff0000u), xr[j][3], a1);
      a0 = fmaf(__uint_as_float(u1 << 16), xr[j][4], a0);
      a1 = fmaf(__uint_as_float(u3 << 16), xr[j][5], a1);
      a0 = fmaf(__uint_as_float(u1 & 0xffff0000u), xr[j][6], a0);
      a1 = fmaf(__uint_as_float(u3 & 0xffff0000u), xr[j][7], a1);
    }
    float v = a0 + a1;
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (lane == 0) red[s * 16 + warp] = v;
  }

  asm volatile("bar.sync 1, 544;" ::: "memory");
  if (threadIdx.x < 4) {
    const int g = threadIdx.x;
    const float4 c0 = *(const float4*)(corr + g * 8);
    const float4 c1 = *(const float4*)(corr + g * 8 + 4);
    const float4 r0 = *(const float4*)(red + g * 8);
    const float4 r1 = *(const float4*)(red + g * 8 + 4);
    out4[blockIdx.x * 4 + g] = make_uint4(
        pack_bf16x2(c0.x + r0.x, c0.y + r0.y),
        pack_bf16x2(c0.z + r0.z, c0.w + r0.w),
        pack_bf16x2(c1.x + r1.x, c1.y + r1.y),
        pack_bf16x2(c1.z + r1.z, c1.w + r1.w));
  }
}


"""


@triton.jit(do_not_specialize=["M"])
def _router_splitk(x_ptr, hi_ptr, lo_ptr, out_ptr, M, K: tl.constexpr, N: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr):
    """out[M, N] += x[M, K-slice] @ (hi + lo)[N, K-slice]^T in FP32; out starts zeroed."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    KS: tl.constexpr = K // SPLIT
    acc = tl.zeros((BM, BN), tl.float32)
    for kk in range(0, KS, BK):
        offs_k = pid_k * KS + kk + tl.arange(0, BK)
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=offs_m[:, None] < M, other=0.0)
        bh = tl.load(hi_ptr + offs_n[None, :] * K + offs_k[:, None])
        bl = tl.load(lo_ptr + offs_n[None, :] * K + offs_k[:, None])
        acc = tl.dot(a, bh, acc)
        acc = tl.dot(a, bl, acc)
    tl.atomic_add(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=offs_m[:, None] < M, sem="relaxed")


def _router_large(x, state):
    m = x.shape[0]
    bm, bn, bk, split, warps, stages = 64, 64, 64, 16, 4, 4
    out = torch.zeros((m, 256), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(m, bm), 256 // bn, split)
    _router_splitk[grid](x, state["router_hi"], state["router_lo"], out, m, 8192, 256,
                         BM=bm, BN=bn, BK=bk, SPLIT=split, num_warps=warps, num_stages=stages)
    return out


def _check(res):
    err = res[0]
    ok = nvrtc.nvrtcResult.NVRTC_SUCCESS if isinstance(err, nvrtc.nvrtcResult) else driver.CUresult.CUDA_SUCCESS
    if err != ok:
        raise RuntimeError(f"CUDA error {err}")
    return res[1] if len(res) == 2 else res[1:]


# m = 1 on losslessly compressed weights (cgemv1): (layer, n) -> (rows per CTA, data rows per stage, stages,
# consumer warps). The router runs its BF16 hi and lo planes, each compressed, as two data rows per row.
_CGEMV_CFG = {("qkv_gate", 2304): (18, 2, 6, 8), ("o", 8192): (16, 2, 4, 4), ("unpooler", 1024): (4, 1, 4, 4),
              ("router", 256): (2, 1, 4, 8)}


def _cg_compress(w):
    """Lossless 12-bit coding of a bf16 [N, K] matrix (K % 256 == 0): returns (packed uint8 [N, K/256, 384],
    eb, (rows, ks, orig, dec) of the weights outside the coded exponent window)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo, hi = bits & 0xFF, bits >> 8
    sgn, pair = hi >> 7, hi & 0x7F
    hist = torch.bincount(pair.flatten(), minlength=128)
    eb = max(range(0, 121), key=lambda e: int(hist[e:e + 8].sum()))
    c = pair - eb
    inwin = (c >= 0) & (c <= 7)
    code = torch.where(inwin, (sgn << 3) | c, sgn << 3)
    dec = (torch.where(inwin, hi, (sgn << 7) | eb) << 8) | lo
    esc = (~inwin).nonzero()
    escapes = (esc[:, 0], esc[:, 1], bits[~inwin], dec[~inwin])
    lo_b = lo.view(n, k // 256, 32, 4, 2).permute(0, 1, 2, 4, 3).reshape(n, k // 256, 256)
    cd = code.view(n, k // 256, 32, 8).to(torch.int64)
    word = sum(cd[..., i] << (4 * i) for i in range(8))
    nib_b = (word.unsqueeze(-1) >> torch.tensor([0, 8, 16, 24], device=w.device)) & 0xFF
    packed = torch.cat([lo_b, nib_b.reshape(n, k // 256, 128)], dim=2).to(torch.uint8).contiguous()
    # Decode the packed form back and require the exact original bits.
    lo_d = packed[:, :, :256].to(torch.int32).view(n, k // 256, 32, 2, 4).permute(0, 1, 2, 4, 3).reshape(n, k)
    wd = packed[:, :, 256:].to(torch.int64).view(n, k // 256, 32, 4)
    wd = wd[..., 0] | (wd[..., 1] << 8) | (wd[..., 2] << 16) | (wd[..., 3] << 24)
    cdd = torch.stack([(wd >> (4 * i)) & 0xF for i in range(8)], -1).view(n, k)
    full = ((((cdd & 8) << 4) | ((cdd & 7) + eb)) << 8) | lo_d
    if not torch.equal(full[esc[:, 0], esc[:, 1]], escapes[3].to(full.dtype)):
        return None
    full[esc[:, 0], esc[:, 1]] = escapes[2].to(full.dtype)
    if not torch.equal(full, bits.to(full.dtype)):
        return None
    return packed, eb, escapes


def _escape_table(escapes, n, r):
    """Per-CTA fixed-stride escape table [n/r, ec, 2] int32 (k | row << 16, orig | dec << 16), padded with zeros."""
    rows, ks, orig, dec = escapes
    cta = rows // r
    order = torch.argsort(cta, stable=True)
    rows, ks, orig, dec, cta = rows[order], ks[order], orig[order], dec[order], cta[order]
    counts = torch.bincount(cta, minlength=n // r)
    max_c = int(counts.max().item()) if len(counts) else 0
    ec = max(32, (max_c + 31) // 32 * 32)
    cs = torch.cumsum(counts, 0)
    starts = torch.cat([torch.zeros(1, dtype=cs.dtype, device=rows.device), cs[:-1]])
    idx = torch.arange(len(cta), device=rows.device) - starts[cta]
    ex = ks.to(torch.int64) | ((rows % r).to(torch.int64) << 16)
    ey = orig.to(torch.int64) | (dec.to(torch.int64) << 16)
    ex = torch.where(ex >= 2**31, ex - 2**32, ex).to(torch.int32)
    ey = torch.where(ey >= 2**31, ey - 2**32, ey).to(torch.int32)
    ents = torch.zeros((n // r, ec, 2), dtype=torch.int32, device=rows.device)
    if len(cta):
        ents[cta, idx, 0] = ex
        ents[cta, idx, 1] = ey
    return ec, ents.view(-1, 2).contiguous()


def _pack_ldg(packed, n_cta, nq, nw):
    p = packed.view(n_cta, nq, 4, nw, 384).permute(0, 1, 3, 2, 4)
    lo = p[..., :256].view(n_cta, nq, nw, 4, 32, 8)
    lo0 = torch.cat([lo[:, :, :, 0], lo[:, :, :, 1]], dim=-1)
    lo1 = torch.cat([lo[:, :, :, 2], lo[:, :, :, 3]], dim=-1)
    nb = p[..., 256:].view(n_cta, nq, nw, 4, 32, 4).permute(0, 1, 2, 4, 3, 5).reshape(n_cta, nq, nw, 32, 16)
    return torch.stack([lo0, lo1, nb], dim=3).contiguous()


def _cgemv_setup(state, variants):
    plans = {}
    for (layer, n), (r, sr, st, nw) in _CGEMV_CFG.items():
        k = _LAYER_SHAPES[layer][1]
        planes = [state["router_hi"], state["router_lo"]] if layer == "router" else [state[layer][:n]]
        comps = [_cg_compress(w) for w in planes]
        if any(c is None for c in comps):
            continue
        hl = len(planes)
        # data row = row * hl + plane
        packed = torch.stack([c[0] for c in comps], 1).reshape(n * hl, k // 256, 384).contiguous()
        escapes = tuple(torch.cat([c[2][0] * hl + h for h, c in enumerate(comps)]) if i == 0 else
                        torch.cat([c[2][i] for c in comps]) for i in range(4))
        if layer == "qkv_gate":
            r_ldg, nw_ldg = 9, 8
            ec, ents = _escape_table(escapes, n * hl, r_ldg * hl)
            name = f"cgemv_ldg_qkv<{r_ldg},{hl},{k},{nw_ldg},{ec},2>"
            variants[name] = max(variants.get(name, 0), 1024)
            pk_ldg = _pack_ldg(packed, n // r_ldg, r_ldg * hl, nw_ldg)
            packed.copy_(pk_ldg.view_as(packed))
            del pk_ldg
            plans[(layer, 1, n)] = (name, n // r_ldg, 1024, packed, (comps[0][1], comps[-1][1]), ents, (nw_ldg + 1) * 32)
            continue
        if layer == "o":
            r_ldg = 32
            ec, ents = _escape_table(escapes, n, r_ldg)
            name = f"cgemv_ldg_o16<{r_ldg},{ec}>"
            variants[name] = max(variants.get(name, 0), 1024)
            pk_ldg = _pack_ldg(packed.view(n // r_ldg, 2, 16, 4, 384).permute(0, 1, 3, 2, 4).contiguous(), n // r_ldg, 2, 16)
            packed.copy_(pk_ldg.view_as(packed))
            del pk_ldg
            plans[(layer, 1, n)] = (name, n // r_ldg, 1024, packed, (comps[0][1], comps[-1][1]), ents, 17 * 32)
            continue
        if layer == "router":
            ec, ents = _escape_table(escapes, n * hl, hl)
            name = f"cgemv_ldg_router16<{ec}>"
            variants[name] = max(variants.get(name, 0), 1024)
            pk_ldg = _pack_ldg(packed.view(n, 64, 384), n, 1, 16)
            packed.copy_(pk_ldg.view_as(packed))
            del pk_ldg
            plans[(layer, 1, n)] = (name, n, 1024, packed, (comps[0][1], comps[-1][1]), ents, 17 * 32)
            continue
        minb = 4 if layer == "o" else 1
        ec, ents = _escape_table(escapes, n * hl, r * hl)
        name = f"cgemv1<{r},{hl},{k},{sr},{st},{nw},{ec},{minb}>"
        smem = st * sr * (k // 256) * 384 + 1024
        variants[name] = max(variants.get(name, 0), smem)
        plans[(layer, 1, n)] = (name, n // r, smem, packed, (comps[0][1], comps[-1][1]), ents, (nw + 2) * 32)
    state["_cgemv_plans"] = plans


def _launch_cgemv(state, layer, x, n):
    name, grid, smem, packed, (eb0, eb1), ents, threads = state["_cgemv_plans"][(layer, 1, n)]
    out = torch.empty((1, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    args = ((packed.data_ptr(), x.data_ptr(), out.data_ptr(), ents.data_ptr(), eb0, eb1),
            (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int))
    _check(driver.cuLaunchKernel(state["_fns"][name], grid, 1, 1, threads, 1, 1, smem,
                                 torch.cuda.current_stream().cuda_stream, args, 0))
    return out


# cuBLASLt candidate configurations (algo id, tile id, stages id, cluster shape id, custom option), the
# winners of an exhaustive algo / tile / stages / split-K / cluster / custom-option search under cold-L2
# graph replay. Their speed depends strongly on m (tile and wave quantization), so prepare() times every
# candidate against F.linear for each m of the layer's range and keeps a plan only where one wins.
_LT_RANGES = {
    "pooler": [(201, 256, (0, 66, 18, 35, 2, 0)), (257, 304, (0, 66, 33, 35, 2, 5))],
    "qkv_gate": [(193, 208, (1, 66, 134, 35, 9, 0)), (241, 256, (1, 66, 124, 35, 2, 0))],
    "unpooler": [(241, 256, (0, 66, 20, 35, 5, 6))],
}
_LT_MAX_M = 304
_LT_WS_BYTES = 4 << 20


def _lt_ok(r, what):
    if r != 0:
        raise RuntimeError(f"cuBLASLt error {r} in {what}")


def _lt_plan(state, layer, m, cfg):
    lt, handle = state["_lt"], state["_lt_handle"]
    transa, algo_id, tile, stages, cluster, custom = cfg
    n, k = _LAYER_SHAPES[layer]
    desc = ctypes.c_void_p()
    _lt_ok(lt.cublasLtMatmulDescCreate(ctypes.byref(desc), 68, 0), "desc")  # compute 32F, scale 32F
    for attr, val in ((3, transa), (4, 0)):
        v = ctypes.c_int32(val)
        _lt_ok(lt.cublasLtMatmulDescSetAttribute(desc, attr, ctypes.byref(v), 4), "desc attr")
    lays = []
    a_shape = (k, n, k) if transa else (n, k, n)
    for rows, cols, ld in (a_shape, (k, m, k), (n, m, n)):
        lay = ctypes.c_void_p()
        _lt_ok(lt.cublasLtMatrixLayoutCreate(ctypes.byref(lay), 14, ctypes.c_uint64(rows), ctypes.c_uint64(cols),
                                             ctypes.c_int64(ld)), "layout")
        lays.append(lay)
    algo = (ctypes.c_uint64 * 8)()
    _lt_ok(lt.cublasLtMatmulAlgoInit(handle, 68, 0, 14, 14, 14, 14, algo_id, algo), "algo init")
    for attr, val, ct in ((1, tile, ctypes.c_uint32), (6, stages, ctypes.c_uint32), (2, 1, ctypes.c_int32),
                          (8, cluster, ctypes.c_uint16), (5, custom, ctypes.c_uint32)):
        v = ct(val)
        _lt_ok(lt.cublasLtMatmulAlgoConfigSetAttribute(algo, attr, ctypes.byref(v), ctypes.sizeof(v)), "algo attr")
    result = (ctypes.c_uint8 * 96)()
    ok = (lt.cublasLtMatmulAlgoCheck(handle, desc, lays[0], lays[1], lays[2], lays[2], algo, result) == 0
          and int.from_bytes(bytes(result[64:72]), "little") <= _LT_WS_BYTES)
    if not ok:
        for lay in lays:
            lt.cublasLtMatrixLayoutDestroy(lay)
        lt.cublasLtMatmulDescDestroy(desc)
        return None
    w_ptr = state[layer].data_ptr() if transa else state[f"{layer}_wt"].data_ptr()
    return (desc, lays, algo, w_ptr)


def _lt_setup(state, lt_min_m):
    lt = ctypes.CDLL("libcublasLt.so.13")
    lt.cublasLtMatmul.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_size_t, ctypes.c_void_p]
    handle = ctypes.c_void_p()
    _lt_ok(lt.cublasLtCreate(ctypes.byref(handle)), "create")
    state["_lt"] = lt
    state["_lt_handle"] = handle
    state["_lt_ws"] = torch.empty(_LT_WS_BYTES, dtype=torch.uint8, device="cuda")
    state["_lt_scalars"] = (ctypes.c_float(1.0), ctypes.c_float(0.0))
    plans = {}
    state["_lt_plans"] = plans
    for layer, ranges in _LT_RANGES.items():
        n, _ = _LAYER_SHAPES[layer]
        if any(cfg[0] == 0 for _, _, cfg in ranges):
            state[f"{layer}_wt"] = state[layer].t().contiguous()
        for m0, m1, cfg in ranges:
            for m in range(max(m0, lt_min_m.get(layer, 1)), m1 + 1):
                p = _lt_plan(state, layer, m, cfg)
                if p is not None:
                    plans[(layer, m, n)] = p


def _launch_lt(state, layer, x, m, n):
    desc, (la, lb, lc), algo, w_ptr = state["_lt_plans"][(layer, m, n)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    alpha, beta = state["_lt_scalars"]
    _lt_ok(state["_lt"].cublasLtMatmul(
        state["_lt_handle"], desc, ctypes.byref(alpha), w_ptr, la, x.data_ptr(), lb,
        ctypes.byref(beta), out.data_ptr(), lc, out.data_ptr(), lc, ctypes.byref(algo), state["_lt_ws"].data_ptr(),
        _LT_WS_BYTES, torch.cuda.current_stream().cuda_stream), "matmul")
    return out



SKINNY_MAX_M = 32
_LAYER_SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192),
                 "unpooler": (8192, 4096), "router": (256, 8192)}


# ("reg", RTW, WR, WK, S, D, MINB): register-ring kernel skinny_gemm.
# ("tma", RTW, WR, WK, S, KB, ST): TMA-ring kernel skinny_tma.
# Grid = (S, N / (WR*RTW*16)); at 1 CTA/SM only 120 CTAs in clusters of 4 or 8 are co-resident.
# None: cuBLAS is faster for this shape. Tuned by sweeping each layer at m = 1, 8, 16, 32.
def _cfg(layer: str, n: int, m: int):
    if layer == "router":
        return None                      # wgr_gemm
    if layer == "qkv_gate":
        if m <= 3:
            return ("tma", 1, 1, 4, 1, 8, 3)
        return ("tma", 4, 2, 2, 4, 2, 3) if m <= 16 else ("tma", 4, 2, 2, 4, 2, 4)
    if layer == "o":
        return ("tma", 1, 4, 2, 1, 4, 4) if m <= 4 else None
    if layer == "pooler":
        if m <= 4:
            return ("tma", 1, 2, 4, 1, 8, 3)
        return ("tma", 4, 1, 4, 2, 4, 3) if m <= 8 else ("tma", 4, 4, 1, 4, 1, 4)
    if layer == "unpooler":
        if n == 1024:
            return ("tma", 1, 1, 4, 2, 8, 3) if m <= 4 else ("tma", 2, 2, 2, 8, 2, 3)
        return None
    raise ValueError(layer)


# wgmma kernel: (BT, KB, ST, S); grid (N/64, S). BT = m rounded up to 8 (TMA zero-fills the rows
# beyond m, which is slow for more than a few rows). None: skinny kernel or cuBLAS.
WG_MAX_M = 256


def _wg_cfg(layer: str, m: int):
    if m > WG_MAX_M:
        return None
    bt = (m + 7) // 8 * 8
    if layer == "qkv_gate" and 1 < m <= 192:
        return (bt, 1, 7 if bt > 96 else 8, 3)
    if layer == "pooler" and 1 < m <= 200:
        return (bt, 1, 6 if bt > 96 else 8, 2)
    if layer == "unpooler" and 8 < m <= 240:
        return (bt, 1, 7 if bt > 96 else 8, 1)
    if layer == "unpooler" and m <= 8:
        return (bt, 1, 8, 8)
    if layer == "o" and m <= 256:
        return (bt, 1, 16 if bt <= 48 else (14 if bt <= 64 else (11 if bt <= 96 else 8)), 1)
    return None


def _wg_plan(layer, m):
    cfg = _wg_cfg(layer, m)
    if cfg is None:
        return None
    bt, kb, st, s = cfg
    n, k = _LAYER_SHAPES[layer]
    if layer == "unpooler" and m <= 8:
        n = 1024
    assert n % 64 == 0 and all(((j + 1) * (k // 64) // s - j * (k // 64) // s) % kb == 0 for j in range(s))
    nf = bt // 8
    maxf = (((nf + s - 1) // s + 1) & ~1)
    recv = (s * 16 * 16) if (bt == 8 and s == 8) else ((s - 1) * maxf * 128 * 8 if s > 1 else 0)
    stg = kb * (64 * 128 + bt * 128)
    st = min(st, (225 * 1024 - recv) // stg)
    assert st * stg >= bt * 64 * 2
    box_h = (8 * maxf) if s > 1 else bt
    return (f"wg_gemm<{bt},{kb},{st},{s}>", (n // 64, s), 160, st * stg + recv + 1280, n, k, bt, box_h)


# Router wgmma kernel (wgr_gemm) for WGR_MIN_M <= m <= WGR_MAX_M: T token tiles of BT = round_up(m / T, 8) tokens,
# K split S = 32 / T ways; grid (N/64, T, S) = 128 CTAs.
WGR_MIN_M, WGR_MAX_M = 1, 512


def _wgr_plan(m, use13=False):
    if not WGR_MIN_M <= m <= WGR_MAX_M:
        return None
    n, k = _LAYER_SHAPES["router"]
    if use13 and m <= 192:
        t = 1 if m <= 16 else 2
        bt = (-(-m // t) + 7) // 8 * 8
        s = 32 // t
        nst = (k // 64) // s
        stg = 2 * 6656 + bt * 128
        st = min(nst, 10, (226 * 1024 - bt * 128) // stg)
        smem = max(120 * 1024, st * stg + bt * 128 + 1024, 2 * bt * 36 * 4 + 1024)
        kname = f"wgr13_c2_gemm<{bt},{st},{nst}>" if 9 <= m <= 16 else f"wgr13_gemm<{bt},{st},{nst}>"
        return (kname, (n // 64, t, s), 288, smem, n, k, bt)
    t = 1 if m <= 16 else (2 if m <= 192 else 4)
    bt = (-(-m // t) + 7) // 8 * 8
    s = 32 // t
    nst = (k // 64) // s
    ps = 1
    stg = 2 * 64 * 128 + bt * 128
    st = min(nst, 12 if bt == 8 else (9 if m <= 256 else 7), (226 * 1024) // stg)
    smem = max(120 * 1024, st * stg + 1024, 2 * bt * 36 * 4 + 1024)
    return (f"wgr_gemm<{bt},{st},{nst},{ps}>", (n // 64, t, s), 288, smem, n, k, bt)



# Compressed-weight wgmma kernel (wgc_gemm) for m <= 32: (BT, ST, S); grid (N/64, S). None: other kernels.
WGC_MAX_M = 32
WGC_ESC_MAX = 125          # escapes per 64-row tile (static smem list of 128; XC keeps 3 zero rows past the list)
WGC_EBLK = 1280            # bytes of a tile's escape block (33 + 3 ints, then 128 int2 entries, padded)


def _wgc_cfg(layer: str, m: int, n: int):
    if m > WGC_MAX_M:
        return None
    bt = (m + 7) // 8 * 8
    if layer == "qkv_gate":
        return (bt, 16, 3)
    if layer == "pooler":
        return (bt, 16, 2)
    if layer == "o":
        return (bt, 16, 1)
    if layer == "unpooler" and n == 1024 and 1 < m <= 8:
        return None
    if layer == "unpooler" and n == 8192 and m > 8:
        return (bt, 16, 1)
    return None


def _wgc_plan(layer, m):
    n_full, k = _LAYER_SHAPES[layer]
    n = 1024 if (layer == "unpooler" and m <= 8) else n_full
    cfg = _wgc_cfg(layer, m, n)
    if cfg is None:
        return None
    bt, st, s = cfg
    nf = bt // 8
    maxf = (nf + s - 1) // s
    stg = (6144 + bt * 128 + 1023) // 1024 * 1024
    recv = s * maxf * 128 * 16 if s > 1 else 0
    xc = 128 * 8 * maxf * 4
    # escape corrections by the helper warp (off the critical path) when its work hides under the main loop
    hc = int(maxf == 1 or (maxf == 2 and (k // 64) // s >= 32) or (k // 64) // s >= 64)
    dl = maxf * 128 * 16 * hc
    smem = st * stg + recv + xc + dl + 1024
    assert smem <= 227 * 1024 and (k // 64) // s >= 2
    if n <= 1024 or layer == "qkv_gate":
        rot = 0
    elif bt <= 16:
        rot = int(not (layer == "o" and bt == 16))
    else:
        rot = 2 if layer != "o" else 0
    return (f"wgc_gemm<{bt},{st},{s},{hc},{rot}>", (n // 64, s), 320, smem, n, k, bt)


def _compress(w: torch.Tensor):
    """Lossless 12-bit packing of a bf16 [N, K] weight for wgc_gemm (format described in _CUDA_SRC).
    Returns (stream uint8 [N/64, K/64, 6144], eb int32 [N/64], escape blocks int32 [N/64, WGC_EBLK / 4], max escapes
    per tile). A tile's block holds its 32 row-pair start offsets + end (33 ints), 3 pad ints, then its escapes as
    (k << 2 | hi << 1, original bf16 bits) pairs sorted by (row pair, k)."""
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ehi = (u >> 8) & 0x7F
    sign = (u >> 15) & 1
    l8 = u & 0xFF
    hist = torch.bincount(ehi.flatten(), minlength=128)
    eb = max(range(0, 121), key=lambda e: int(hist[e:e + 8].sum()))
    delta = ehi - eb
    ok = (delta >= 0) & (delta <= 7)
    nib = torch.where(ok, sign * 8 + delta, torch.zeros_like(delta))
    l8 = torch.where(ok, l8, torch.zeros_like(l8))
    esc = (~ok).nonzero()
    nt_, kb_ = n // 64, k // 64
    # fragment order: row = 16 wi + 8 rh + g, col = 16 j + 8 ch + 2 tq + e; thread = 32 wi + 4 g + tq,
    # value v = 8 j + 2 (2 ch + rh) + e
    lv = l8.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 32)
    cv = nib.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 4, 8)
    codes = (cv[..., :4] | (cv[..., 4:] << 4)).reshape(nt_, kb_, 128, 16)
    stream = torch.stack([lv[..., :16], lv[..., 16:], codes], dim=2).to(torch.uint8).contiguous()
    stream = stream.view(nt_, kb_, 6144)
    rows, cols = esc[:, 0], esc[:, 1]
    tiles = rows // 64
    rl = rows % 64
    rp = (rl // 16) * 8 + (rl % 8)
    hi = ((rl % 16) >= 8).to(torch.int64)
    order = torch.argsort((tiles * 32 + rp) * k + cols)
    rows, cols, tiles, rp, hi = rows[order], cols[order], tiles[order], rp[order], hi[order]
    key = ((cols << 2) | (hi << 1)).to(torch.int32)
    val = u[rows, cols].to(torch.int32)
    pe = torch.cat([torch.stack([key, val], dim=1),
                    torch.zeros(2, 2, dtype=torch.int32, device=w.device)]).contiguous()
    counts = torch.bincount(tiles * 32 + rp, minlength=nt_ * 32)
    cs = torch.cumsum(counts, 0).view(nt_, 32)
    prev_end = torch.cat([torch.zeros(1, dtype=cs.dtype, device=w.device), cs[:-1, -1]]).view(nt_, 1)
    pe_off = torch.cat([prev_end, cs], dim=1).flatten().to(torch.int32).contiguous()
    per_tile = int(torch.bincount(tiles, minlength=nt_).max()) if len(tiles) else 0
    # per-tile escape block for one bulk copy: row-pair ranges (33 ints, relative), 3 pad, then the entries
    po = pe_off.view(nt_, 33).to(torch.int64)
    blk = torch.zeros(nt_, WGC_EBLK // 4, dtype=torch.int32, device=w.device)
    blk[:, :33] = (po - po[:, :1]).to(torch.int32)
    if len(tiles):
        idx = torch.arange(len(tiles), device=w.device) - po[tiles, 0]
        if per_tile <= WGC_ESC_MAX:
            blk[tiles, 36 + 2 * idx] = key
            blk[tiles, 37 + 2 * idx] = val
    return stream, eb, blk.contiguous(), per_tile


WGC13_ESC_MAX = 14
WGC13_EBLK = 256


def _wgc13_cfg(layer: str, m: int, n: int):
    if not 33 <= m <= 128:
        return None
    bt = (m + 7) // 8 * 8
    if layer == "unpooler" and n == 8192 and m >= 81:
        return ("r2", bt, 6, 2)
    if layer == "qkv_gate" and m >= 81:
        return ("r2", bt, 6, 6)
    if layer == "pooler" and m >= 97:
        return ("r2", bt, 6, 4)
    if layer == "o" and m <= 128:
        return ("r1", bt, 8, 1)
    if layer == "pooler":
        return ("r1", bt, 8, 2)
    if layer == "unpooler" and n == 8192:
        return ("r1", bt, 8, 1)
    if layer == "qkv_gate" and m <= 96:
        return ("r1", bt, 8, 3)
    return None


def _wgc13_plan(layer: str, m: int):
    n, k = _LAYER_SHAPES[layer]
    cfg = _wgc13_cfg(layer, m, n)
    if cfg is None:
        return None
    kind, bt, st, s = cfg
    nf = bt // 8
    if kind == "t2":
        maxf = (((nf + s - 1) // s + 1) & ~1)
        recv_wg = (nf * 128 * 8) if s == 2 else ((s - 1) * maxf * 128 * 8 if s > 2 else 0)
        recvb = recv_wg if s == 2 else 2 * recv_wg
        stg = 7168 + 2 * bt * 128
        st = min(st, (225 * 1024 - recvb) // stg)
        smem = st * stg + recvb + 1280
        assert smem <= 227 * 1024
        return (f"wgc13_t2<{bt},{st},{s}>", (n // 64, s), 288, smem, n, k, bt)
    if kind == "o160":
        smem = st * (bt * 128 + 6656) + 1024
        assert smem <= 227 * 1024
        return (f"wgc13_o160<{bt},{st}>", (n // 64, 1), 160, smem, n, k, bt)
    if kind == "o288":
        if nf % 2 != 0:
            bt += 8
            nf = bt // 8
        smem = st * (bt * 128 + 7168) + 1024
        assert smem <= 227 * 1024
        return (f"wgc13_o288<{bt},{st}>", (n // 64, 1), 288, smem, n, k, bt)
    if kind == "r2":
        recv = ((nf + 1) // 2) * 128 * 16
        xc = (WGC13_ESC_MAX + 1) * bt * 4
        smem = st * (bt * 128 + 2 * 6656) + recv + xc + 1024
        assert smem <= 227 * 1024
        return (f"wgc13_gemm_r2<{bt},{st},{s}>", (n // 128, s), 320, smem, n, k, bt)
    maxf = (nf + s - 1) // s
    recv = (s - 1) * maxf * 128 * 8 if s > 1 else 0
    xc = (WGC13_ESC_MAX + 1) * 8 * maxf * 4
    smem = st * (bt * 128 + 6656) + recv + xc + 1024
    assert smem <= 227 * 1024
    return (f"wgc13_gemm<{bt},{st},{s}>", (n // 64, s), 192, smem, n, k, bt)


def _compress13(w: torch.Tensor):
    """Lossless 13-bit packing (6144 B L8+delta4 + 512 B sign bits = 6656 B per (tile, kb)) + exact escape block."""
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ehi = (u >> 8) & 0x7F
    sign = (u >> 15) & 1
    l8 = u & 0xFF
    hist = torch.bincount(ehi.flatten(), minlength=128)
    eb = max(range(0, 113), key=lambda e: int(hist[e:e + 16].sum()))
    delta = ehi - eb
    ok = (delta >= 0) & (delta <= 15)
    nib = torch.where(ok, delta, torch.zeros_like(delta))
    l8 = torch.where(ok, l8, torch.zeros_like(l8))
    sgn = torch.where(ok, sign, torch.zeros_like(sign))
    esc = (~ok).nonzero()
    nt_, kb_ = n // 64, k // 64
    lv = l8.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 32)
    cv = nib.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 4, 8)
    codes = (cv[..., :4] | (cv[..., 4:] << 4)).reshape(nt_, kb_, 128, 16)
    main_stream = torch.stack([lv[..., :16], lv[..., 16:], codes], dim=2).to(torch.uint8).reshape(nt_, kb_, 6144)

    sv = sgn.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 8, 4)
    g_idx = torch.arange(8, device=w.device).view(1, 1, 1, 8, 1)
    b_idx = torch.arange(4, device=w.device).view(1, 1, 1, 1, 4)
    shifts = (7 - g_idx) + 8 * b_idx
    sb = (sv << shifts).sum(dim=(-1, -2)).to(torch.int32)
    sb_bytes = sb.view(torch.uint8).reshape(nt_, kb_, 512)
    stream = torch.cat([main_stream, sb_bytes], dim=-1).contiguous()

    rows, cols = esc[:, 0], esc[:, 1]
    tiles = rows // 64
    rl = rows % 64
    rp = (rl // 16) * 8 + (rl % 8)
    hi = ((rl % 16) >= 8).to(torch.int64)
    order = torch.argsort((tiles * 32 + rp) * k + cols)
    rows, cols, tiles, rp, hi = rows[order], cols[order], tiles[order], rp[order], hi[order]
    key = ((cols << 2) | (hi << 1)).to(torch.int32)
    val = u[rows, cols].to(torch.int32)
    counts = torch.bincount(tiles * 32 + rp, minlength=nt_ * 32)
    cs = torch.cumsum(counts, 0).view(nt_, 32)
    prev_end = torch.cat([torch.zeros(1, dtype=cs.dtype, device=w.device), cs[:-1, -1]]).view(nt_, 1)
    pe_off = torch.cat([prev_end, cs], dim=1).flatten().to(torch.int32).contiguous()
    per_tile = int(torch.bincount(tiles, minlength=nt_).max()) if len(tiles) else 0
    po = pe_off.view(nt_, 33).to(torch.int64)
    blk = torch.zeros(nt_, WGC13_EBLK // 4, dtype=torch.int32, device=w.device)
    blk[:, :33] = (po - po[:, :1]).to(torch.int32)
    if len(tiles) and per_tile <= WGC13_ESC_MAX:
        idx = torch.arange(len(tiles), device=w.device) - po[tiles, 0]
        blk[tiles, 36 + 2 * idx] = key
        blk[tiles, 37 + 2 * idx] = val
    return stream, eb, blk.contiguous(), per_tile

def _compress13_router_rh(hi_w: torch.Tensor, lo_w: torch.Tensor):
    n, k = hi_w.shape
    nt_, kb_ = (n * 2) // 64, k // 64
    ls, ns, ss, ebs = [], [], [], []
    for w in (hi_w, lo_w):
        u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        ehi = (u >> 8) & 0x7F
        sign = (u >> 15) & 1
        l8 = u & 0xFF
        hist = torch.bincount(ehi.flatten(), minlength=128)
        eb = max(range(0, 113), key=lambda e: int(hist[e:e + 16].sum()))
        delta = ehi - eb
        ok = (delta >= 0) & (delta <= 15)
        if not bool(ok.all()):
            return None, 0, False
        ls.append(l8.view(nt_, 4, 1, 8, k))
        ns.append(delta.view(nt_, 4, 1, 8, k))
        ss.append(sign.view(nt_, 4, 1, 8, k))
        ebs.append(int(eb))
    l8 = torch.cat(ls, dim=2)
    nib = torch.cat(ns, dim=2)
    sgn = torch.cat(ss, dim=2)
    lv = l8.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 32)
    cv = nib.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 4, 8)
    codes = (cv[..., :4] | (cv[..., 4:] << 4)).reshape(nt_, kb_, 128, 16)
    main_stream = torch.stack([lv[..., :16], lv[..., 16:], codes], dim=2).to(torch.uint8).reshape(nt_, kb_, 6144)
    sv = sgn.view(nt_, 4, 2, 8, kb_, 4, 2, 4, 2).permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(nt_, kb_, 128, 8, 4)
    g_idx = torch.arange(8, device=hi_w.device).view(1, 1, 1, 8, 1)
    b_idx = torch.arange(4, device=hi_w.device).view(1, 1, 1, 1, 4)
    shifts = (7 - g_idx) + 8 * b_idx
    sb = (sv << shifts).sum(dim=(-1, -2)).to(torch.int32)
    sb_bytes = sb.view(torch.uint8).reshape(nt_, kb_, 512)
    stream = torch.cat([main_stream, sb_bytes], dim=-1).view(n // 64, 2, kb_, 6656).permute(0, 2, 1, 3).contiguous()
    eb_mixed = (ebs[0] * 0x00000101) | (ebs[1] * 0x01010000)
    return stream, eb_mixed, True


def _pack_sw128(w: torch.Tensor) -> torch.Tensor:
    """[N, K] bf16 -> [N/64, K/64, 64 rows, 64] with each 128-byte row's 16-byte chunks XOR-swizzled
    by row % 8 (the TMA/wgmma 128-byte swizzle), so one contiguous copy fills a stage."""
    n, k = w.shape
    v = w.view(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device).view(64, 1)
    c = torch.arange(8, device=w.device).view(1, 8)
    idx = (c ^ (r % 8)).view(1, 1, 64, 8, 1).expand(n // 64, k // 64, 64, 8, 8)
    return torch.gather(v, 3, idx).contiguous()


def _tmap_x(x: torch.Tensor, box_rows: int):
    rows, cols = x.shape
    tm = _check(driver.cuTensorMapEncodeTiled(
        driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, driver.cuuint32_t(2), x.data_ptr(),
        [driver.cuuint64_t(cols), driver.cuuint64_t(rows)], [driver.cuuint64_t(cols * 2)],
        [driver.cuuint32_t(64), driver.cuuint32_t(box_rows)], [driver.cuuint32_t(1), driver.cuuint32_t(1)],
        driver.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        driver.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        driver.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        driver.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE))
    return (ctypes.c_uint64 * 16).from_buffer_copy(bytes((ctypes.c_char * 128).from_address(int(tm.getPtr()))))


def _kernel_name(nt, cfg, hilo):
    kind, rtw, wr, wk, s, p5, p6 = cfg
    if kind == "reg":
        return f"skinny_gemm<{nt},{rtw},{wr},{wk},{s},{p5},{int(hilo)},{p6}>"
    return f"skinny_tma<{nt},{rtw},{wr},{wk},{s},{p5},{p6},{int(hilo)}>"


def _threads(cfg):
    kind, rtw, wr, wk = cfg[:4]
    return wr * wk * 32 + (32 if kind == "tma" else 0)


def _smem_bytes(nt, cfg, k, hilo):
    kind, rtw, wr, wk, s, p5, p6 = cfg
    r = wr * rtw * 16
    part = wk * nt * 8 * (r + 4) * 4
    nvec = nt * 8 * r // 4
    recv = s * ((nvec + s - 1) // s) * 16 if s > 1 else 0
    if kind == "reg":
        xs = nt * 8 * (k // s * 2 + 16)
    else:
        kb, st = p5, p6
        xs = st * (kb * wr * rtw * (2 if hilo else 1) * 2048 + nt * 8 * (kb * 128 + 16))
    return max(xs, part) + recv


def _build(variants):
    names = sorted({v[0] for v in variants})
    prog = _check(nvrtc.nvrtcCreateProgram(_CUDA_SRC.encode(), b"skinny.cu", 0, [], []))
    for nm in names:
        _check(nvrtc.nvrtcAddNameExpression(prog, nm.encode()))
    opts = [b"--gpu-architecture=sm_90a", b"-std=c++17"]
    res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if res[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        size = _check(nvrtc.nvrtcGetProgramLogSize(prog))
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(log.decode(errors="replace"))
    size = _check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * size
    _check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    module = _check(driver.cuModuleLoadData(cubin))
    fns = {}
    for nm in names:
        lowered = _check(nvrtc.nvrtcGetLoweredName(prog, nm.encode()))
        fns[nm] = _check(driver.cuModuleGetFunction(module, lowered))
    for nm, smem in variants:
        _check(driver.cuFuncSetAttribute(
            fns[nm], driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
    return module, fns


def _pack(ws, rb: int) -> torch.Tensor:
    """HL matrices [N, K] BF16 -> [N/16/rb, K/64, rb, 4, HL, 32, 8] BF16 in mma.sync A-fragment
    order (see _CUDA_SRC)."""
    tiles = []
    for w in ws:
        n, k = w.shape
        v = w.reshape(n // 16, 2, 8, k // 64, 4, 4, 2, 2)  # rt, h, g, kb, t, j, p, e
        tiles.append(v.permute(0, 3, 5, 2, 4, 6, 1, 7).reshape(n // 16, k // 64, 4, 32, 8))
    t = torch.stack(tiles, dim=3)  # [N/16, K/64, 4, HL, 32, 8]
    nt16, kbs = t.shape[0], t.shape[1]
    t = t.reshape(nt16 // rb, rb, kbs, 4, len(ws), 32, 8).permute(0, 2, 1, 3, 4, 5, 6)
    return t.contiguous()


def _plan(layer, m):
    n_full, k = _LAYER_SHAPES[layer]
    n = 1024 if (layer == "unpooler" and m <= 8) else n_full
    nt = (m + 7) // 8
    cfg = _cfg(layer, n, m)
    if cfg is None:
        return None
    kind, rtw, wr, wk, s, p5, p6 = cfg
    assert n % (wr * rtw * 16) == 0 and (k // s // wk) % 64 == 0
    if kind == "tma":
        assert (k // s) % (p5 * 64) == 0 and p5 % wk == 0
    hilo = layer == "router"
    grid = (s, n // (wr * rtw * 16))
    return (_kernel_name(nt, cfg, hilo), grid, _threads(cfg), _smem_bytes(nt, cfg, k, hilo), n, k,
            wr * rtw)


def prepare(weights: Weights):
    state = {}
    for name, w in weights.items():
        if name == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["router_hi"] = hi.contiguous()
            state["router_lo"] = lo.contiguous()
            state["router_cnt"] = torch.zeros(64, dtype=torch.int32, device=w.device)
        else:
            state[name] = w.contiguous()
    variants = {}
    plans = {}
    wg_plans = {}
    wgc_plans = {}
    for layer in ("qkv_gate", "pooler", "o", "unpooler"):
        ps = [(m, _wgc_plan(layer, m)) for m in range(1, WGC_MAX_M + 1)]
        ps = [(m, p) for m, p in ps if p is not None]
        if not ps:
            continue
        stream, eb, pe_blk, per_tile = _compress(state[layer])
        if per_tile > WGC_ESC_MAX:
            continue
        state[f"{layer}_wgc"] = (stream, eb, pe_blk)
        for m, p in ps:
            wgc_plans[(layer, m, p[4])] = p
            variants[p[0]] = max(variants.get(p[0], 0), p[3])
        ps13 = [(m, _wgc13_plan(layer, m)) for m in range(33, 129)]
        ps13 = [(m, p) for m, p in ps13 if p is not None]
        if ps13:
            stream13, eb13, pe_blk13, per_tile13 = _compress13(state[layer])
            if layer == "unpooler":
                s13_u8, eb13_u8, pe13_u8, pt13_u8 = _compress13(state[layer][:1024])
                if pt13_u8 == 0:
                    state["unpooler1024_wgc13"] = (s13_u8, eb13_u8, pe13_u8)
                    for m in range(2, 9):
                        smem_u8 = 8 * (7168 + 8 * 128) + 2 * 8 * 16 * 16 + 1024
                        nm_u8 = "wgc13_u8_gemm<8,8,8>"
                        wgc_plans[("unpooler", m, 1024)] = (nm_u8, (16, 8), 288, smem_u8, 1024, 4096, 8)
                        variants[nm_u8] = max(variants.get(nm_u8, 0), smem_u8)
            if per_tile13 <= WGC13_ESC_MAX:
                if layer in ("unpooler", "qkv_gate", "pooler"):
                    n_l, k_l = _LAYER_SHAPES[layer]
                    stream13 = stream13.view(n_l // 128, 2, k_l // 64, 6656).permute(0, 2, 1, 3).contiguous()
                state[f"{layer}_wgc13"] = (stream13, eb13, pe_blk13)
                for m, p in ps13:
                    wgc_plans[(layer, m, p[4])] = p
                    variants[p[0]] = max(variants.get(p[0], 0), p[3])
    for layer in _LAYER_SHAPES:
        for m in range(1, max(SKINNY_MAX_M, WG_MAX_M) + 1):
            p = _wg_plan(layer, m)
            if p is not None:
                if (layer, m, p[4]) in wgc_plans:
                    continue
                wg_plans[(layer, m, p[4])] = p
                variants[p[0]] = max(variants.get(p[0], 0), p[3])
                if f"{layer}_wg" not in state:
                    state[f"{layer}_wg"] = _pack_sw128(state[layer])
                continue
            p = _plan(layer, m) if m <= SKINNY_MAX_M else None
            if p is not None:
                plans[(layer, m, p[4])] = p
                variants[p[0]] = max(variants.get(p[0], 0), p[3])
                key = f"{layer}_p{p[6]}"
                if key not in state:
                    src = [state["router_hi"], state["router_lo"]] if layer == "router" else [state[layer]]
                    state[key] = _pack(src, p[6])
    wgr_plans = {}
    hi_r, lo_r = state["router_hi"], state["router_lo"]
    mask_r = (lo_r == 0) & (hi_r != 0)
    hi_rn = torch.where(mask_r, (hi_r.view(torch.int16) - 1).view(torch.bfloat16), hi_r)
    lo_rn = ((hi_r.float() + lo_r.float()) - hi_rn.float()).to(torch.bfloat16)
    r_stream13, r_eb13, use_wgr13 = _compress13_router_rh(hi_rn, lo_rn)
    if use_wgr13:
        state["router_wgr13"] = r_stream13
        state["router_wgr13_eb"] = r_eb13
    for m in range(WGR_MIN_M, WGR_MAX_M + 1):
        p = _wgr_plan(m, use13=use_wgr13)
        wgr_plans[("router", m, p[4])] = p
        variants[p[0]] = max(variants.get(p[0], 0), p[3])
    w_rh16 = torch.cat([state["router_hi"].view(8, 4, 1, 8, 8192), state["router_lo"].view(8, 4, 1, 8, 8192)], dim=2).reshape(512, 8192)
    state["router_wgr"] = _pack_sw128(w_rh16).view(4, 2, 128, 64, 8, 8).permute(0, 2, 1, 3, 4, 5).contiguous()
    _cgemv_setup(state, variants)
    module, fns = _build(list(variants.items()))
    state["_module"] = module
    state["_fns"] = fns
    state["_plans"] = plans
    state["_wg_plans"] = wg_plans
    state["_wgc_plans"] = wgc_plans
    state["_wgr_plans"] = wgr_plans
    # cuBLASLt takes over each layer from the first m the custom kernels do not cover.
    custom = set(plans) | set(wg_plans) | set(wgc_plans) | set(state["_cgemv_plans"])
    lt_min_m = {}
    for layer in _LT_RANGES:
        n_full, m0 = _LAYER_SHAPES[layer][0], 1
        while (layer, m0, n_full) in custom:
            m0 += 1
        lt_min_m[layer] = m0
    _lt_setup(state, lt_min_m)
    # Warm every variant once (module load, first-launch costs) outside any graph capture.
    for layer in _LAYER_SHAPES:
        for m in (1, 8, 9, 16, 17, 24, 25, 32, 33, 128, 256):
            n_w, k_w = _LAYER_SHAPES[layer]
            n_w = 1024 if (layer == "unpooler" and m <= 8) else n_w
            x = torch.zeros((m, k_w), dtype=torch.bfloat16, device="cuda")
            kernel_fn({"x": x, "config": {"m": m, "n": n_w, "k": k_w, "layer": layer}}, state)
    torch.cuda.synchronize()
    return state


def _launch(state, layer, x, m, key):
    name, grid, threads, smem, n, k, rb = state["_plans"][key]
    hilo = layer == "router"
    out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    wp = state[f"{layer}_p{rb}"]
    args = ((wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k),
            (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int))
    stream = torch.cuda.current_stream().cuda_stream
    _check(driver.cuLaunchKernel(state["_fns"][name], grid[0], grid[1], 1, threads, 1, 1, smem,
                                 stream, args, 0))
    return out


def _launch_wg(state, layer, x, m, key):
    name, grid, threads, smem, n, k, bt, box_h = state["_wg_plans"][key]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    tm = _tmap_x(x, bt)
    tm_out = tm if (bt == 8 and grid[1] == 8) else _tmap_x(out, box_h)
    vals = [ctypes.c_uint64(state[f"{layer}_wg"].data_ptr()), tm, tm_out,
            ctypes.c_uint64(out.data_ptr()), ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k)]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    _check(driver.cuLaunchKernel(state["_fns"][name], grid[0], grid[1], 1, threads, 1, 1, smem, stream,
                                 ctypes.addressof(params), 0))
    return out


def _launch_wgc(state, layer, x, m, key):
    name, grid, threads, smem, n, k, bt = state["_wgc_plans"][key]
    wkey = "unpooler1024_wgc13" if name.startswith("wgc13_u8") else (f"{layer}_wgc13" if name.startswith("wgc13_") else f"{layer}_wgc")
    stream, eb, pe_blk = state[wkey]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    tm = _tmap_x(x, bt)
    if name.startswith("wgc13_o") or name.startswith("wgc13_t2"):
        tm_out = _tmap_x(out, bt)
        vals = [ctypes.c_uint64(stream.data_ptr()), ctypes.c_uint64(eb if isinstance(eb, int) else eb.data_ptr()), tm, tm_out,
                ctypes.c_uint64(out.data_ptr()), ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k),
                ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(pe_blk.data_ptr())]
    else:
        vals = [ctypes.c_uint64(stream.data_ptr()), ctypes.c_uint64(eb if isinstance(eb, int) else eb.data_ptr()), tm,
                ctypes.c_uint64(out.data_ptr()), ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k),
                ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(pe_blk.data_ptr()),
                ctypes.c_uint64(state["router_cnt"].data_ptr())]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    _check(driver.cuLaunchKernel(state["_fns"][name], grid[0], grid[1], 1, threads, 1, 1, smem,
                                 torch.cuda.current_stream().cuda_stream, ctypes.addressof(params), 0))
    return out


def _launch_wgr(state, x, m, key):
    name, grid, threads, smem, n, k, bt = state["_wgr_plans"][key]
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    tm = _tmap_x(x, bt)
    if name.startswith("wgr13_"):
        vals = [ctypes.c_uint64(state["router_wgr13"].data_ptr()), ctypes.c_uint64(state["router_wgr13_eb"]), tm,
                ctypes.c_uint64(out.data_ptr()), ctypes.c_uint64(state["router_cnt"].data_ptr()),
                ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k)]
    else:
        vals = [ctypes.c_uint64(state["router_wgr"].data_ptr()), tm, ctypes.c_uint64(out.data_ptr()),
                ctypes.c_uint64(state["router_cnt"].data_ptr()), ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k)]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    _check(driver.cuLaunchKernel(state["_fns"][name], grid[0], grid[1], grid[2], threads, 1, 1, smem,
                                 torch.cuda.current_stream().cuda_stream, ctypes.addressof(params), 0))
    return out


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer = cfg["layer"]
    m, k = x.shape
    n = int(cfg["n"])
    w = state["router_hi"] if layer == "router" else state[layer]
    if k != w.shape[1] or n > w.shape[0]:
        raise ValueError(f"shape mismatch for {layer}: x {tuple(x.shape)}, n {n}, weight {tuple(w.shape)}")
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = torch.empty_like(x, memory_format=torch.contiguous_format).copy_(x)
    key = (layer, m, n)
    if key in state["_cgemv_plans"]:
        return _launch_cgemv(state, layer, x, n)
    if key in state["_wgc_plans"]:
        return _launch_wgc(state, layer, x, m, key)
    if key in state["_plans"]:
        return _launch(state, layer, x, m, key)
    if key in state["_wg_plans"]:
        return _launch_wg(state, layer, x, m, key)
    if key in state["_wgr_plans"]:
        return _launch_wgr(state, x, m, key)
    if layer == "router":
        out = _router_large(x, state)
        return out if n == out.shape[1] else out[:, :n].contiguous()
    if key in state["_lt_plans"]:
        return _launch_lt(state, layer, x, m, n)
    return F.linear(x, state[layer][:n])
