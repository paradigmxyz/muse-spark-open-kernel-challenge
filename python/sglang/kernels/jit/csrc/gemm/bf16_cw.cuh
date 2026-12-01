// Dense BF16 projections at decode sizes (m <= 32) on Hopper, from a lossless 12-bit re-encoding of the weight.
//
// Derived from adrian's Muse Spark open kernels (Apache-2.0), muse_bf16_proj. Changes: the kernel-track cw kernel
// moved unchanged into an SGLang JIT header; host side takes TVM FFI tensors and the caller's stream.
//
// Each BF16 weight is re-encoded once (ops/gemm/bf16_cw.py): low byte verbatim, sign, and a 3-bit offset of
// exponent >> 1 above a per-row base; the rare values below the window are restored in the decoder from per-warp
// records, so the MMA registers hold the original BF16 bits. Each CTA streams its share with 1-D bulk copies, two
// or four consumer warpgroups decode into wgmma A registers (activations are the B operand, 128B-swizzled TMA),
// and a cluster of CS CTAs splits K, pushing FP32 partials with st.async to the CTA that owns those tokens.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace sglang {
namespace bf16_cw {


constexpr int kChunk = 6144;   // 12-bit bytes per (64-row tile, k64 block)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_release(uint32_t bar) {   // a weight stage: this thread's LDS reads of it
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // ordered before the bulk copy that refills it
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_3d(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void lds128(uint32_t (&v)[4], uint32_t addr) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { return __byte_perm(a, b, sel); }
__device__ __forceinline__ uint32_t rotr4(uint32_t x) { return __funnelshift_r(x, x, 4); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory");
}
template <int R> __device__ __forceinline__ void fence_acc(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0, laneid = 0;
  asm volatile("{\n .reg .b32 rx;\n .reg .pred px;\n elect.sync rx|px, %2;\n @px mov.s32 %1, 1;\n mov.s32 %0, rx;\n}\n"
               : "+r"(laneid), "+r"(pred) : "r"(0xFFFFFFFFu));
  return pred != 0;
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void add4(float4& s, const float* p) {
  const float4 v = *reinterpret_cast<const float4*>(p);
  s.x += v.x;
  s.y += v.y;
  s.z += v.z;
  s.w += v.w;
}
__device__ __forceinline__ void st_async4(uint32_t addr, float4 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra W;\n}" :: "r"(bar), "r"(parity) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int MT> struct Mma;
__device__ __forceinline__ void wg_rs8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
template <> struct Mma<8> { static __device__ __forceinline__ void run(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { wg_rs8(d, a0, a1, a2, a3, db); } };

__device__ __forceinline__ void wg_rs16(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
template <> struct Mma<16> { static __device__ __forceinline__ void run(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { wg_rs16(d, a0, a1, a2, a3, db); } };

__device__ __forceinline__ void wg_rs32(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
template <> struct Mma<32> { static __device__ __forceinline__ void run(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { wg_rs32(d, a0, a1, a2, a3, db); } };


template <int MT, int KPS, int ST, int CS, int G, int NA, int LR, int ILV, int MS>
__global__ void __launch_bounds__(128 * G + 32, 1)
cw_gemm(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wq, const uint8_t* __restrict__ rbase,
        const uint32_t* __restrict__ recs, __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int NACC = MT / 2;
  constexpr int X_SLAB = MT * 128;
  constexpr int X_ST = KPS * X_SLAB;
  constexpr int W_ST = KPS * kChunk;
  constexpr int NTHR = 128 * G + 32;
  constexpr int PITCH = 68;
  constexpr int TPO = (MT + CS - 1) / CS;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = (raw + 1023u) & ~1023u;
  uint8_t* gbase = smem_raw + (sbase - raw);
  const uint32_t bars = sbase;                 // full[s] at 8 s, empty[s] at 8 (ST + s)
  const uint32_t xring = sbase + 1024;
  const uint32_t wring = xring + ST * X_ST;
  float* pbuf = reinterpret_cast<float*>(gbase + 1024 + ST * (X_ST + W_ST));   // [CS][TPO][64]

  const int wi = __shfl_sync(0xFFFFFFFFu, (int)(threadIdx.x >> 5), 0);
  const int tid = threadIdx.x, lane = tid & 31;
  const int tile = blockIdx.x / CS;
  const int rank = CS > 1 ? (int)(blockIdx.x % CS) : 0;
  const int KB = K >> 6;
  const int U = KB / KPS;
  const int u_lo = (rank * U) / CS, u_hi = ((rank + 1) * U) / CS;
  const int nst = u_hi - u_lo;
  const int kb_lo = u_lo * KPS;
  const uint8_t* wsrc = wq + ((size_t)tile * KB + kb_lo) * kChunk;
  const CUtensorMap* xm = &xmap;
  auto issue = [&](int step, int s) {
    mbar_expect(bars + 8 * s, W_ST + KPS * M * 128);
    if constexpr (ILV) {
#pragma unroll
      for (int c = 0; c < KPS; ++c)
        bulk_g2s(wring + s * W_ST + c * kChunk, wq + ((size_t)(step * KPS + c) * gridDim.x + blockIdx.x) * kChunk,
                 kChunk, bars + 8 * s);
    } else {
      bulk_g2s(wring + s * W_ST, wsrc + (size_t)step * W_ST, W_ST, bars + 8 * s);
    }
#pragma unroll
    for (int c = 0; c < KPS; ++c)
      tma_3d(xring + s * X_ST + c * X_SLAB, xm, 0, 0, kb_lo + step * KPS + c, bars + 8 * s);
  };

  if (wi == 4 * G) {
    if (elect_one()) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(xm)) : "memory");
      if constexpr (CS > 1) mbar_init(bars + 8 * (2 * ST), 1);   // incoming pushes (published by the first fence)
#pragma unroll 1
      for (int s = 0; s < ST && s < nst; ++s) {   // init + fence per stage: the first copy leaves sooner (run 14)
        mbar_init(bars + 8 * s, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        issue(s, s);
      }
#pragma unroll 1
      for (int s = 0; s < ST; ++s) mbar_init(bars + 8 * (ST + s), 128);
    }
    __syncwarp();
  }
  __syncwarp();
  if constexpr (CS > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[NA][NACC];
#pragma unroll
  for (int c = 0; c < NA; ++c)
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[c][i] = 0.f;
  const int w4 = wi & 3;
  uint32_t BB = 0, rec0 = 0xFF000000u, rec1 = 0xFF000000u;
  if (wi < 4 * G) {
    const int row = tile * 64 + w4 * 16 + (lane >> 2);
    const uint32_t bg = rbase[row], bg8 = rbase[row + 8];
    BB = bg | (bg << 8) | (bg8 << 16) | (bg8 << 24);
    const uint32_t* rp = recs + (size_t)(tile * 4 + w4) * 64;
    rec0 = rp[lane];
    rec1 = rp[32 + lane];
  }
  __syncthreads();

  if (wi == 4 * G) {
    if (elect_one()) {
#pragma unroll 1
      for (int step = ST; step < nst; ++step) {
        const int s = step % ST;
        mbar_wait(bars + 8 * (ST + s), ((step / ST) - 1) & 1);
        issue(step, s);
      }
    }
    __syncwarp();
  } else {
    const int wg = wi >> 2;
    const int rk0 = (int)(rec0 >> 24), rk1 = (int)(rec1 >> 24);
    bool dirty = false;
    uint32_t adj[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) adj[q] = 0u;
    const uint32_t wlane = (uint32_t)(w4 * 3 * 512 + lane * 16);
    int prev = -1;
#pragma unroll 1
    for (int step = wg; step < nst; step += G) {
      const int s = step % ST;
      mbar_wait(bars + 8 * s, (step / ST) & 1);
      const uint32_t wb = wring + s * W_ST + wlane;
      const uint64_t dx = desc_sw128(xring + s * X_ST);
      uint32_t A[2][16];
#pragma unroll
      for (int kbi = 0; kbi < KPS; ++kbi) {
        const int kb = kb_lo + step * KPS + kbi;
        uint32_t la[4], lb[4], nb[4];
        lds128(la, wb + kbi * kChunk);
        lds128(lb, wb + kbi * kChunk + 512);
        lds128(nb, wb + kbi * kChunk + 1024);
        uint32_t BX[MT / 8][2][4];   // n-tile j, k16 steps 2 h and 2 h + 1: b0, b1, b0, b1
        if constexpr (MS) {
          const uint32_t xr = xring + s * X_ST + kbi * X_SLAB + (lane & 7) * 128;
#pragma unroll
          for (int j = 0; j < MT / 8; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
              ldsm4(BX[j][h], xr + j * 1024 + (((4 * h + (lane >> 3)) ^ (lane & 7)) << 4));
        }
        const bool hit = __any_sync(0xFFFFFFFFu, (rk0 == kb) | (rk1 == kb));
        if (hit | dirty) {   // escapes of this chunk (rare): records -> additive hi-byte corrections
#pragma unroll
          for (int q = 0; q < 8; ++q) adj[q] = 0u;
          uint32_t m0 = __ballot_sync(0xFFFFFFFFu, rk0 == kb), m1 = __ballot_sync(0xFFFFFFFFu, rk1 == kb);
          while (m0 | m1) {
            const bool first = m0 != 0u;
            const int src = __ffs(first ? m0 : m1) - 1;
            const uint32_t r = __shfl_sync(0xFFFFFFFFu, first ? rec0 : rec1, src);
            if (first) m0 &= m0 - 1u; else m1 &= m1 - 1u;
            const uint32_t sh = 8u * ((r >> 14) & 3u), q = (r >> 16) & 7u;
            const uint32_t add = (lane == (int)((r >> 19) & 31u)) ? ((uint32_t)(int)(int8_t)(r & 0xFFu) << sh) : 0u;
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) adj[qq] += (q == (uint32_t)qq) ? add : 0u;
          }
        }
        dirty = hit;
        uint32_t (&a)[16] = A[kbi & 1];
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
          const uint32_t n = nb[s4];
          const uint32_t ha = (n & 0x87878787u) + BB + adj[2 * s4];
          const uint32_t hb = (rotr4(n) & 0x87878787u) + BB + adj[2 * s4 + 1];
          const uint32_t l0 = s4 < 2 ? la[2 * (s4 & 1)] : lb[2 * (s4 & 1)];
          const uint32_t l1 = s4 < 2 ? la[2 * (s4 & 1) + 1] : lb[2 * (s4 & 1) + 1];
          a[4 * s4 + 0] = prmt(l0, ha, 0x5140);
          a[4 * s4 + 1] = prmt(l0, ha, 0x7362);
          a[4 * s4 + 2] = prmt(l1, hb, 0x5140);
          a[4 * s4 + 3] = prmt(l1, hb, 0x7362);
        }
        if constexpr (MS) {
#pragma unroll
          for (int s4 = 0; s4 < 4; ++s4)
#pragma unroll
            for (int j = 0; j < MT / 8; ++j)
              mma16816(acc[s4 % NA] + 4 * j, a + 4 * s4, BX[j][s4 >> 1][2 * (s4 & 1)], BX[j][s4 >> 1][2 * (s4 & 1) + 1]);
        } else {
        wg_fence();
#pragma unroll
        for (int c = 0; c < NA; ++c) fence_acc(acc[c]);
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4)
          Mma<MT>::run(acc[s4 % NA], a[4 * s4], a[4 * s4 + 1], a[4 * s4 + 2], a[4 * s4 + 3],
                       dx + (uint64_t)((kbi * X_SLAB + s4 * 32) >> 4));
        wg_commit();
#pragma unroll
        for (int c = 0; c < NA; ++c) fence_acc(acc[c]);
        if (LR || kbi + 1 < KPS) wg_wait<1>(); else wg_wait<0>();
        }
#pragma unroll
        for (int c = 0; c < NA; ++c) fence_acc(acc[c]);
        if constexpr (LR) {
          if (kbi == 0 && prev >= 0 && step - G + ST < nst) mbar_release(bars + 8 * (ST + prev));
        }
      }
      if constexpr (LR) prev = s;
      else if (step + ST < nst) mbar_release(bars + 8 * (ST + s));
    }
    wg_wait<0>();
#pragma unroll
    for (int c = 0; c < NA; ++c) fence_acc(acc[c]);
  }
  __syncthreads();   // every stage consumed and drained: the ring is free

  float* red = reinterpret_cast<float*>(gbase + 1024);   // [G][MT][PITCH]
#pragma unroll
  for (int c = 1; c < NA; ++c)
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[0][i] += acc[c][i];
  if (wi < 4 * G) {
    float* mine = red + (wi >> 2) * MT * PITCH;
#pragma unroll
    for (int j = 0; j < MT / 8; ++j) {
      const int tok = j * 8 + 2 * (lane & 3), r = w4 * 16 + (lane >> 2);
      mine[tok * PITCH + r] = acc[0][4 * j + 0];
      mine[(tok + 1) * PITCH + r] = acc[0][4 * j + 1];
      mine[tok * PITCH + r + 8] = acc[0][4 * j + 2];
      mine[(tok + 1) * PITCH + r + 8] = acc[0][4 * j + 3];
    }
  }
  __syncthreads();
  const int col0 = tile * 64;
  if constexpr (CS == 1) {
    for (int e = tid; e < M * 32; e += NTHR) {
      const int tok = e >> 5, r2 = (e & 31) * 2;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int c = 0; c < G; ++c) {
        s0 += red[(c * MT + tok) * PITCH + r2];
        s1 += red[(c * MT + tok) * PITCH + r2 + 1];
      }
      *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + col0 + r2) = __floats2bfloat162_rn(s0, s1);
    }
  } else {
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every peer has started
    const uint32_t pb = smem_u32(pbuf);
    const uint32_t rx = bars + 8 * (2 * ST);
    for (int e = tid; e < M * 16; e += NTHR) {
      const int tok = e >> 4, r = (e & 15) * 4, j = tok / CS, owner = tok % CS;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int c = 0; c < G; ++c) add4(sum, red + (c * MT + tok) * PITCH + r);
      const int slot = (rank * TPO + j) * 64 + r;
      if (owner == rank) *reinterpret_cast<float4*>(pbuf + slot) = sum;
      else st_async4(mapa(pb + 4u * (uint32_t)slot, (uint32_t)owner), sum, mapa(rx, (uint32_t)owner));
    }
    // my tokens' partials from the CS - 1 peers, counted in bytes on my barrier (my own were stored locally)
    if (tid == 0) mbar_expect(rx, (uint32_t)((CS - 1) * ((M - rank + CS - 1) / CS) * 256));
    mbar_wait_cluster(rx, 0);
    __syncthreads();
    for (int e = tid; e < TPO * 16; e += NTHR) {
      const int j = e >> 4, r = (e & 15) * 4, tok = j * CS + rank;
      if (tok >= M) continue;
      float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int c = 0; c < CS; ++c) add4(s, pbuf + (c * TPO + j) * 64 + r);
      const __nv_bfloat162 a = __floats2bfloat162_rn(s.x, s.y), b = __floats2bfloat162_rn(s.z, s.w);
      *reinterpret_cast<uint2*>(out + (size_t)tok * N + col0 + r) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static int encode_x(CUtensorMap* map, const void* x, int M, int K) {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q) != cudaSuccess || !f) return 20;
    fn = reinterpret_cast<EncodeTiledFn>(f);
  }
  const cuuint64_t dims[3] = {64u, (cuuint64_t)M, (cuuint64_t)(K / 64)};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
  const cuuint32_t box[3] = {64u, (cuuint32_t)M, 1u};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  if (fn(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, estr,
         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return 21;
  return 0;
}

template <int MT, int KPS, int ST, int CS, int G, int NA, int LR, int ILV, int MS>
int launch(const void* x, const void* wq, const void* rbase, const void* recs, void* out, int M, int N, int K,
           cudaStream_t st) {
  constexpr int NEED = 2048 + ST * (KPS * MT * 128 + KPS * kChunk) + (CS > 1 ? CS * ((MT + CS - 1) / CS) * 64 * 4 : 0);
  constexpr int SMEM = NEED < 118784 ? 118784 : NEED;   // one CTA per SM
  auto kern = cw_gemm<MT, KPS, ST, CS, G, NA, LR, ILV, MS>;
  static bool configured = false;
  if (!configured) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return 10;
    configured = true;
  }
  const int KB = K / 64;
  if (M < 1 || M > MT || N % 64 || K % 64 || KB % KPS || KB / KPS < CS || KB > 254) return 11;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wq) | reinterpret_cast<uintptr_t>(out)) % 16)
    return 14;
  CUtensorMap map;
  if (int rc = encode_x(&map, x, M, K)) return rc;
  (void)cudaGetLastError();
  const dim3 grid((N / 64) * CS), block(128 * G + 32);
  const uint8_t* w8 = static_cast<const uint8_t*>(wq);
  const uint8_t* b8 = static_cast<const uint8_t*>(rbase);
  const uint32_t* r32 = static_cast<const uint32_t*>(recs);
  __nv_bfloat16* o16 = static_cast<__nv_bfloat16*>(out);
  if constexpr (CS == 1) {
    kern<<<grid, block, SMEM, st>>>(map, w8, b8, r32, o16, M, N, K);
  } else {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    if (cudaLaunchKernelEx(&cfg, kern, map, w8, b8, r32, o16, M, N, K) != cudaSuccess) return 12;
  }
  return cudaGetLastError() == cudaSuccess ? 0 : 13;
}
}  // namespace bf16_cw

template <int MT, int KPS, int ST, int CS, int G, int NA, int LR, int ILV, int MS>
struct Bf16CwKernel {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView wq,
      const tvm::ffi::TensorView rbase,
      const tvm::ffi::TensorView recs,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto M = SymbolicSize{"m"}, K = SymbolicSize{"k"}, N = SymbolicSize{"n"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int m = static_cast<int>(M.unwrap()), n = static_cast<int>(N.unwrap()), k = static_cast<int>(K.unwrap());
    CHECK_HOST(wq.numel() >= static_cast<int64_t>(n / 64) * (k / 64) * bf16_cw::kChunk && rbase.numel() >= n &&
               recs.numel() >= static_cast<int64_t>(n / 16) * 64)
        << "bf16_cw: encoded weight does not match [" << n << ", " << k << "]";
    const DLDevice dev = device.unwrap();
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    const int rc = bf16_cw::launch<MT, KPS, ST, CS, G, NA, LR, ILV, MS>(
        x.data_ptr(), wq.data_ptr(), rbase.data_ptr(), recs.data_ptr(), out.data_ptr(), m, n, k, stream);
    CHECK_HOST(rc == 0) << "bf16_cw launch failed, code " << rc;
  }
};

}  // namespace sglang
