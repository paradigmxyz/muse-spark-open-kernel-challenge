// Muse Spark prefill MoE (NVFP4 W4A16, SM90): persistent warp-specialised grouped GEMMs. The producer reads the decode
// kernels' stage-major bank (moe_kernels._repack_codes / _repack_scales, normalized scales) directly, so no per-call
// layout conversion runs.
//   W  int32 [E][R/16][K/64][32 lanes][4 words]   (512 B per (expert, 16-row slab, 64-k chunk))
//   S  uint8 [E][R/16][K/256][32 lanes][8]        (256 B per (expert, slab, 256-k group))
// Per stage the producer (lane 0) issues the token tile copy and one tensor-map copy each for the 16 W and 16 S slabs.
// A consumer lane reads its own decode-lane word group: the decode layout stores, per lane
// (gid, q), the 16 k's of k16-block q as 4 words of 4 k each; used as wgmma A fragments "block T = word s" this
// gives the k-slot permutation slot(s, jhi, qq, jlo) = s*16 + jhi*8 + qq*2 + jlo <- k = qq*16 + s*4 + jhi*2 + jlo
// inside every 64-k chunk (a transpose of the 4 x 8 grid of bf16 pairs). The B tiles are written in that order by
// moe_gather (x) and by the gate/up epilogue (inter), so every MMA multiplies matching elements; only the fp32
// summation grouping inside a chunk differs from a plain K-order GEMM (not bitwise, same tolerance class).
// Dequant: the decode kernels' 9-op word decode (pairs at bit offsets 6, 3, 0 and the split pair D), scales
// expanded in registers from the raw bytes (one row scale per lane per chunk: prmt + imad).
#include <cuda.h>
#include <mutex>
#include <unordered_map>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "sm90_ptx.cuh"
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#define KDIM 4096
#define NCHUNK 64
#define BMAX 128
#ifndef NSTAGE
#define NSTAGE 7
#endif
#define STG_OFF (NSTAGE * STAGE_BYTES + 256)  // epilogue staging: 2 warpgroups x 8 KB
#define RAW_OFF (STG_OFF + 2 * 8192)          // 2-slot ring of raw 256-B scale groups (4 KB each)
#define B_BYTES (BMAX * 128)
#define W_BYTES (16 * 512)
#define S_BYTES (16 * 256)
#define STAGE_BYTES (B_BYTES + W_BYTES + S_BYTES)
#define NTHREADS 384
#define TILE_ELEMS (NCHUNK * BMAX * 64)  // one token tile in the tiled layout: [64 chunks][128 rows][64], 128-B swizzled

__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(a), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(a), "r"(par) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// 3-D tensor-map copy: box (inner block, 1 k-group, 16 slabs) at coordinates (0, c1, c2)
__device__ __forceinline__ void tmap_g2s(uint32_t dst, const CUtensorMap* map, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(dst), "l"((uint64_t)map), "r"(0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
// 4-D copy for the stage-major codes: box (one 512-B kgroup, 1, 16 tiles, 1) at (0, kg & 3, 0, stage row)
__device__ __forceinline__ void tmap4_g2s(uint32_t dst, const CUtensorMap* map, int c1, int c3, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];\n"
               :: "r"(dst), "l"((uint64_t)map), "r"(0), "r"(c1), "r"(0), "r"(c3), "r"(bar) : "memory");
}
__device__ __forceinline__ void expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(a) : "memory"); }

__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
// raw E4M3 scale byte b of w (sign 0, normal) -> bf16x2 broadcast of scale * 2^118 (bits: (s << 4) + 0x7700)
__device__ __forceinline__ uint32_t sc_raw(uint32_t w, uint32_t b) {
  const uint32_t x = prmt(w, 0u, b * 0x0101u + 0x4040u);
  return x * 16u + 0x76007600u;  // normalized scale byte, |s| * 2^119
}
// decode-layout word (moe_kernels._repack_codes; bit layout at moe_kernels' dequant): a[j] = e2m1 * scale * 2^-8 exactly.
__device__ __forceinline__ void dq4(uint32_t w, uint32_t sr, uint32_t sr8, uint32_t* a) {  // decode-layout bit order
  const uint32_t P = 0x81C081C0u;
  a[0] = bmul2(w & P, sr);
  a[1] = bmul2(__funnelshift_l(w, w, 10) & P, sr8);
  a[2] = bmul2(__funnelshift_l(w, w, 13) & P, sr);
  a[3] = bmul2(((w & 0x001B001Bu) * 0x1084u) & P, sr8);
}

__device__ __forceinline__ void mma_n128(float* d, const uint32_t* a, uint64_t desc, uint32_t sd) {
  asm volatile("{\n.reg .pred p;\n"
               "setp.ne.b32 p, %69, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31,"
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47,"
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
               "}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
      : ACC16(d, 0), ACC16(d, 16), ACC16(d, 32), ACC16(d, 48)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}

__device__ __forceinline__ void stsm4t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t pk2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v);
}
#define STG_I(p, v) stg_ef(p, v)
__device__ __forceinline__ void stg_ef(void* p, uint4 v) {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a)); return v;
}
struct TileInfo { int e, start, n, pad; };

// this lane's row scales for chunk kc from its 8 raw bytes (kcl = kc & 3: word kcl >> 1, bytes (kcl & 1) * 2 + h)
__device__ __forceinline__ void lane_scales(uint2 sw, int kcl, uint32_t& sr, uint32_t& sr8) {
  const uint32_t w = (kcl & 2) ? sw.y : sw.x;
  const uint32_t b = (uint32_t)(kcl & 1) * 2u;
  sr = sc_raw(w, b);
  sr8 = sc_raw(w, b + 1u);
}

#ifndef SMALL_N
#define SMALL_N 32
#endif
// warp (cw, warp) consumes slabs cw * 8 + 2 * warp + u (u = 0, 1): the two slabs of one warp are adjacent so the
// gate/up epilogue pass u covers slabs {u, u + 2, u + 4, u + 6} of the warpgroup's 64-feature chunk.
__device__ __forceinline__ void consume_unit(float (&acc)[2][64], uint32_t sbase, uint32_t bar_full,
                                             uint32_t bar_empty, int& stage, uint32_t& phase, int cw, int warp, int lane, int c0) {
  uint32_t a[2][2][4][4];
  int prev = -1;
  const int slab0 = cw * 8 + warp * 2;
#pragma unroll 1
  for (int c = 0; c < NCHUNK; c += 2) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      mbar_wait(bar_full + stage * 8, phase);
      uint4 q[2];
      uint2 sw[2];
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int slab = slab0 + u;
        const uint32_t sa = sbase + stage * STAGE_BYTES;
        q[u] = lds128(sa + B_BYTES + slab * 512 + lane * 16);
        sw[u] = lds64(sa + B_BYTES + W_BYTES + slab * 256 + lane * 8);
      }
      const uint32_t bd = sbase + stage * STAGE_BYTES;
      const int kcl = (c + h + c0) & 3;
      // the whole stage's dequant first (8 independent chains), while the previous stage's MMAs run
#pragma unroll
      for (int u = 0; u < 2; u++) {
        uint32_t sr, sr8;
        lane_scales(sw[u], kcl, sr, sr8);
        dq4(q[u].x, sr, sr8, a[h][u][0]);
        dq4(q[u].y, sr, sr8, a[h][u][1]);
        dq4(q[u].z, sr, sr8, a[h][u][2]);
        dq4(q[u].w, sr, sr8, a[h][u][3]);
      }
      wg_fence();
#pragma unroll
      for (int t = 0; t < 4; t++) {
        const uint64_t desc = make_desc(bd + t * 32);
#pragma unroll
        for (int u = 0; u < 2; u++) mma_n128(acc[u], a[h][u][t], desc, (c + h + t) ? 1u : 0u);
      }
      wg_commit();
      wg_wait<1>();
      if (prev >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(bar_empty + prev * 8); }
      prev = stage;
      if (++stage == NSTAGE) { stage = 0; phase ^= 1; }
    }
  }
  wg_wait<0>();
  __syncwarp();
  if (lane == 0) mbar_arrive(bar_empty + prev * 8);
}

// Token tiles of <= 32 rows: the same dequantized fragments into mma.sync m16n8k16 (no 128-wide wgmma),
// B fragments by ldmatrix from the swizzled tile; results land in acc[u][nb * 4 + i] (the wgmma layout).
__device__ __forceinline__ void consume_small(float (&acc)[2][64], uint32_t sbase, uint32_t bar_full,
                                              uint32_t bar_empty, int& stage, uint32_t& phase, int cw, int warp, int lane, int n, int c0) {
#pragma unroll
  for (int u = 0; u < 2; u++)
#pragma unroll
    for (int i = 0; i < SMALL_N / 2; i++) acc[u][i] = 0.f;
  const int slab0 = cw * 8 + warp * 2;
  const bool two = n > 16;
  const int mrow = (lane & 7) + ((lane >> 4) << 3), mpiece = (lane >> 3) & 1;
  // two chunks per step: all smem reads first, then the (independent) dequant + mma work, for ILP
#pragma unroll 1
  for (int c = 0; c < NCHUNK; c += 2) {
    int stg[2];
    uint4 q[2][2];
    uint2 sw[2][2];
    uint32_t b[2][4][2][4];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      stg[h] = stage;
      mbar_wait(bar_full + stage * 8, phase);
      const uint32_t bd = sbase + stage * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int slab = slab0 + u;
        q[h][u] = lds128(bd + B_BYTES + slab * 512 + lane * 16);
        sw[h][u] = lds64(bd + B_BYTES + W_BYTES + slab * 256 + lane * 8);
      }
#pragma unroll
      for (int t = 0; t < 4; t++)
#pragma unroll
        for (int pr = 0; pr < 2; pr++) {
          if (pr == 0 || two) {
            int nn = pr * 16 + mrow, piece = t * 2 + mpiece;
            uint32_t addr = bd + nn * 128 + ((piece ^ (nn & 7)) << 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b[h][t][pr][0]), "=r"(b[h][t][pr][1]), "=r"(b[h][t][pr][2]), "=r"(b[h][t][pr][3]) : "r"(addr));
          } else {
            b[h][t][pr][0] = b[h][t][pr][1] = b[h][t][pr][2] = b[h][t][pr][3] = 0u;
          }
        }
      if (++stage == NSTAGE) { stage = 0; phase ^= 1; }
    }
    // the smem of both stages has been read into registers: hand them back
    __syncwarp();
    if (lane == 0) { mbar_arrive(bar_empty + stg[0] * 8); mbar_arrive(bar_empty + stg[1] * 8); }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int kcl = (c + h + c0) & 3;
#pragma unroll
      for (int u = 0; u < 2; u++) {
        uint32_t sr, sr8;
        lane_scales(sw[h][u], kcl, sr, sr8);
#pragma unroll
        for (int t = 0; t < 4; t++) {
          uint32_t qt = t == 0 ? q[h][u].x : t == 1 ? q[h][u].y : t == 2 ? q[h][u].z : q[h][u].w;
          uint32_t a[4];
          dq4(qt, sr, sr8, a);
#pragma unroll
          for (int nb = 0; nb < 4; nb++) {
            if (nb >= 2 && !two) continue;
            float* d = &acc[u][nb * 4];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : ACC4(d, 0)
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[h][t][nb >> 1][(nb & 1) * 2]), "r"(b[h][t][nb >> 1][(nb & 1) * 2 + 1]));
          }
        }
      }
    }
  }
}

__device__ __forceinline__ void unit_decode(int u, int nw, int sA, int sB, int sC, bool& g1, int& ti, int& rt) {
  if (u < sA) { g1 = true; ti = u >> 5; rt = u & 31; }
  else if (u < sB) { g1 = false; ti = (u - sA) >> 4; rt = (u - sA) & 15; }
  else if (u < sC) { g1 = true; ti = nw + ((u - sB) >> 5); rt = (u - sB) & 31; }
  else { g1 = false; ti = nw + ((u - sC) >> 4); rt = (u - sC) & 15; }
}

struct MoeArgs {
  const __nv_bfloat16* x;      // gathered expert input, tiled layout (TILE_ELEMS per token tile)
  __nv_bfloat16* inter;        // gate/up output, same tiled layout
  __nv_bfloat16* y;            // [T * 8, 4096] by route
  const uint8_t* w1; const uint8_t* s1; const float* gs1;   // decode-kernel bank
  const uint8_t* w2; const uint8_t* s2; const float* gs2;
  const int* sorted_route; const TileInfo* tiles; const int* num_tiles; int* done1;
};

// One persistent launch for both expert GEMMs: units [0, 32 * tiles) are gate/up (256-row tiles of the
// 8192 rows, SiLU fused), then [.., + 16 * tiles) down; a down unit waits until its token tile's 32 gate/up
// units have stored their rows (done1 counter).
__global__ void __launch_bounds__(NTHREADS, 1) moe_ws_kernel(const MoeArgs args, const __grid_constant__ CUtensorMap tw1,
                                                             const __grid_constant__ CUtensorMap ts1, const __grid_constant__ CUtensorMap tw2,
                                                             const __grid_constant__ CUtensorMap ts2) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = su32(smem);
  const uint32_t bar_full = sbase + NSTAGE * STAGE_BYTES;
  const uint32_t bar_empty = bar_full + NSTAGE * 8;
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < NSTAGE; s++) { mbar_init(bar_full + s * 8, 1); mbar_init(bar_empty + s * 8, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int ntiles = *args.num_tiles;
  // unit order: gate/up then down for the wgmma-width tiles (the first nw tiles), then the same for the
  // narrow (<= SMALL_N) tiles, so every CTA gets about the same mix of long and short units
  const int nw = args.num_tiles[1];
  const int sA = nw * 32, sB = sA + nw * 16, sC = sB + (ntiles - nw) * 32;
  const int total = sC + (ntiles - nw) * 16;
  int stage = 0;
  uint32_t phase = 0;
  if (tid >= 256) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (tid >= 288) return;  // one producer warp (lane 0 issues every copy)
    const int lane = tid & 31;
    for (int u = blockIdx.x; u < total; u += gridDim.x) {
      bool g1; int ti, rt;
      unit_decode(u, nw, sA, sB, sC, g1, ti, rt);
      const int nslab = g1 ? 512 : 256;
      const TileInfo tf = args.tiles[ti];
      if (!g1) {
        // wait for the gate/up units of this token tile; their generic stores -> our async-proxy reads
        if (lane == 0) { while (*(volatile int*)(args.done1 + ti) < 64) __nanosleep(64); }
        __syncwarp();
        __threadfence();
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      const uint8_t* tsrc = (const uint8_t*)((g1 ? args.x : args.inter) + (size_t)ti * TILE_ELEMS);
      const uint32_t tbytes = (uint32_t)((min(tf.n, BMAX) + 7) & ~7) * 128;
      const int ns0 = tf.e * nslab + rt * 16;  // first 16-row slab of this unit (tensor-map dim 2)
      const CUtensorMap* tw = g1 ? &tw1 : &tw2;
      const CUtensorMap* ts = g1 ? &ts1 : &ts2;
      const int c0 = (rt * 2 + ti * 17) & (NCHUNK - 1);
#pragma unroll 1
      for (int cl = 0; cl < NCHUNK; cl++) {
        const int c = (cl + c0) & (NCHUNK - 1);
        mbar_wait(bar_empty + stage * 8, phase ^ 1);
        const uint32_t base = sbase + stage * STAGE_BYTES, fb = bar_full + stage * 8;
        if (lane == 0) {
          expect_tx(fb, tbytes + W_BYTES + S_BYTES);
          bulk_g2s(base, tsrc + (size_t)c * (BMAX * 128), tbytes, fb);
          tmap4_g2s(base + B_BYTES, tw, c & 3, ns0 + (c >> 2), fb);
          tmap_g2s(base + B_BYTES + W_BYTES, ts, 0, ns0 + (c >> 2), fb);
        }
        if (++stage == NSTAGE) { stage = 0; phase ^= 1; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int cw = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int u = blockIdx.x; u < total; u += gridDim.x) {
    bool g1; int ti, rt;
    unit_decode(u, nw, sA, sB, sC, g1, ti, rt);
    const TileInfo tf = args.tiles[ti];
    const int c0 = (rt * 2 + ti * 17) & (NCHUNK - 1);
    float acc[2][64];
    if (tf.n <= SMALL_N) consume_small(acc, sbase, bar_full, bar_empty, stage, phase, cw, warp, lane, tf.n, c0);
    else
    consume_unit(acc, sbase, bar_full, bar_empty, stage, phase, cw, warp, lane, c0);
    const float g = (g1 ? args.gs1 : args.gs2)[tf.e] * 128.0f;  // 2^-7 decode
    const uint32_t wstg = sbase + STG_OFF + cw * 8192;  // this warpgroup's staging
    if (g1) {
      // epilogue pass u: the 4 warps stage their 8 features (slabs 2 * warp + u of the warpgroup's 64-feature
      // chunk) per token in natural order ([128 tokens][4 warps x 16 B], 16-B units XOR-swizzled by (token >> 1) & 3),
      // then every 16-B output unit (u * 4 + g2) of a token = feature pairs (2 g2, 2 g2 + 1) of warps 0..3.
      __nv_bfloat16* ib = args.inter + (size_t)ti * TILE_ELEMS + (size_t)(rt * 2 + cw) * BMAX * 64;
#pragma unroll
      for (int q = 0; q < 2; q++) {
        asm volatile("bar.sync %0, 128;\n" :: "r"(2 + cw) : "memory");  // previous readers of the staging are done
#pragma unroll
        for (int s4 = 0; s4 < 4; s4++) {
          uint32_t r[4];
#pragma unroll
          for (int m = 0; m < 4; m++) {
            const int jj = s4 * 4 + m;
            float a0 = acc[q][jj * 4] * g, a1 = acc[q][jj * 4 + 1] * g, b0 = acc[q][jj * 4 + 2] * g, b1 = acc[q][jj * 4 + 3] * g;
            r[m] = pk2(a0 / (1.f + __expf(-a0)) * b0, a1 / (1.f + __expf(-a1)) * b1);
          }
          const int tok = (s4 * 4 + (lane >> 3)) * 8 + (lane & 7);
          stsm4t(wstg + tok * 64 + ((warp ^ ((tok >> 1) & 3)) << 4), r[0], r[1], r[2], r[3]);
        }
        asm volatile("bar.sync %0, 128;\n" :: "r"(2 + cw) : "memory");
#pragma unroll
        for (int t = 0; t < 4; t++) {
          const int idx = (tid & 127) + 128 * t, col = idx >> 2, g2 = idx & 3;
          if (col < tf.n) {
            const uint32_t row = wstg + col * 64 + g2 * 4, sx = (col >> 1) & 3;
            uint4 v;
            v.x = lds32(row + ((0 ^ sx) << 4)); v.y = lds32(row + ((1 ^ sx) << 4));
            v.z = lds32(row + ((2 ^ sx) << 4)); v.w = lds32(row + ((3 ^ sx) << 4));
            STG_I(ib + col * 64 + (((q * 4 + g2) ^ (col & 7)) << 3), v);
          }
        }
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
      __threadfence();
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + cw) : "memory");
      // one thread publishes the warpgroup's rows: the barrier orders them before its (cumulative) gpu fence
      if ((tid & 127) == 0) { __threadfence(); atomicAdd(args.done1 + ti, 1); }
    } else {
      const uint32_t stg = wstg + warp * 2048;  // per-warp staging
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const int r0 = (rt * 16 + cw * 8 + warp * 2 + q) * 16;  // this warp's 16 output rows
#pragma unroll
        for (int ch = 0; ch < 2; ch++) {
          if (ch * 64 >= tf.n) break;
          __syncwarp();
#pragma unroll
          for (int s4 = 0; s4 < 4; s4++) {
            uint32_t rr[4];
#pragma unroll
            for (int m = 0; m < 4; m++) {
              const int jj = ch * 8 + s4 * 2 + (m >> 1), hi = (m & 1) * 2;
              rr[m] = pk2(acc[q][jj * 4 + hi] * g, acc[q][jj * 4 + hi + 1] * g);
            }
            const int m = lane >> 3;
            stsm4t(stg + ((s4 * 2 + (m >> 1)) * 8 + (lane & 7)) * 32 + (m & 1) * 16, rr[0], rr[1], rr[2], rr[3]);
          }
          __syncwarp();
#pragma unroll
          for (int t = 0; t < 4; t++) {
            const int p = lane + 32 * t, cl = p >> 1, col = ch * 64 + cl;
            if (col < tf.n) {
              const int route = args.sorted_route[tf.start + col];
              stg_ef(args.y + (size_t)route * 4096 + r0 + (p & 1) * 8, lds128(stg + p * 16));
            }
          }
        }
      }
    }
  }
}

// Routing prep, two launches of G blocks (PREP_CHUNK routes each): block histograms, then each block
// takes its offsets, block 0 writes the token-tile list (full 128 tiles first, then the remainders,
// largest first), and every block scatters its route ids to their expert-sorted positions.
#define PREP_CHUNK 4096
__device__ __forceinline__ int warp_slot(int e, int* ctr) {
  // warp-aggregated atomicAdd(&ctr[e], 1) for lanes with a local e (others pass e < 0 / >= 32)
  const unsigned lane = threadIdx.x & 31;
  unsigned m = __match_any_sync(0xffffffffu, e);
  int leader = __ffs(m) - 1;
  int base = 0;
  if ((unsigned)e < 32u && lane == (unsigned)leader) base = atomicAdd(&ctr[e], __popc(m));
  base = __shfl_sync(0xffffffffu, base, leader);
  return base + __popc(m & ((1u << lane) - 1));
}

__global__ void __launch_bounds__(1024) moe_hist_kernel(const int* __restrict__ ids, int nroutes, int* __restrict__ bh) {
  __shared__ int cnt[32];
  if (threadIdx.x < 32) cnt[threadIdx.x] = 0;
  __syncthreads();
  const int lo = blockIdx.x * PREP_CHUNK, hi = min(nroutes, lo + PREP_CHUNK);
  for (int i0 = lo; i0 < hi; i0 += blockDim.x) {
    int i = i0 + threadIdx.x;
    int e = i < hi ? ids[i] : -1;
    if ((unsigned)e >= 32u) e = -1;
    warp_slot(e, cnt);
  }
  __syncthreads();
  if (threadIdx.x < 32) bh[blockIdx.x * 32 + threadIdx.x] = cnt[threadIdx.x];
}

__global__ void __launch_bounds__(1024) moe_scatter_kernel(const int* __restrict__ ids, int nroutes, const int* __restrict__ bh,
                                                           int* __restrict__ sorted_route, TileInfo* __restrict__ tiles,
                                                           int* __restrict__ num_tiles, int* __restrict__ done1, int max_tiles) {
  __shared__ int cnt[32], off[32], cur[32], fullbase[32];
  const int tid = threadIdx.x, G = gridDim.x;
  if (tid < 32) {
    int tot = 0, before = 0;
    for (int b = 0; b < G; b++) { int v = bh[b * 32 + tid]; tot += v; if (b < blockIdx.x) before += v; }
    cnt[tid] = tot;
    // exclusive scan over experts
    int x = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, d); if (tid >= d) x += y; }
    off[tid] = x - tot;
    cur[tid] = x - tot + before;
    int nf = tot / BMAX, fx = nf;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, fx, d); if (tid >= d) fx += y; }
    fullbase[tid] = fx - nf;
  }
  __syncthreads();
  if (blockIdx.x == 0) {
    for (int i = tid; i < max_tiles; i += blockDim.x) done1[i] = 0;
    if (tid < 32) {
      int e = tid, nf = cnt[e] / BMAX;
      for (int k = 0; k < nf; k++) {
        TileInfo t; t.e = e; t.start = off[e] + k * BMAX; t.n = BMAX; t.pad = 0;
        tiles[fullbase[e] + k] = t;
      }
    }
    if (tid < 32) {
      // partial tiles, largest remainder first (ties by expert), ranked in parallel
      const int f = fullbase[31] + cnt[31] / BMAX;
      const int e = tid, r = cnt[e] % BMAX;
      int rank = 0;
#pragma unroll 4
      for (int e2 = 0; e2 < 32; e2++) {
        const int r2 = __shfl_sync(0xffffffffu, r, e2);
        rank += (r2 > r) || (r2 == r && e2 < e);
      }
      const unsigned has = __ballot_sync(0xffffffffu, r != 0), wide = __ballot_sync(0xffffffffu, r > SMALL_N);
      if (r) {
        TileInfo t; t.e = e; t.start = off[e] + (cnt[e] / BMAX) * BMAX; t.n = r; t.pad = 0;
        tiles[f + rank] = t;
      }
      if (tid == 0) { num_tiles[0] = f + __popc(has); num_tiles[1] = f + __popc(wide); }
    }
  }
  const int lo = blockIdx.x * PREP_CHUNK, hi = min(nroutes, lo + PREP_CHUNK);
  for (int i0 = lo; i0 < hi; i0 += blockDim.x) {
    int i = i0 + tid;
    int e = i < hi ? ids[i] : -1;
    if ((unsigned)e >= 32u) e = -1;
    int pos = warp_slot(e, cur);
    if (e >= 0) sorted_route[pos] = i;
  }
}

// x rows -> tiled layout: block = 8 rows (a warp each) of one token tile. Within each 128-B chunk the 32 bf16
// pairs are transposed (unit j = pairs {qq * 8 + j : qq = 0..3}), the k order the decode-layout A fragments use.
__global__ void __launch_bounds__(256) moe_gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ sorted_route,
                                                         const TileInfo* __restrict__ tiles, const int* __restrict__ num_tiles,
                                                         __nv_bfloat16* __restrict__ xs) {
  const int ti = blockIdx.x >> 4;
  if (ti >= *num_tiles) return;
  const TileInfo tf = tiles[ti];
  const int r = (blockIdx.x & 15) * 8 + (threadIdx.x >> 5);
  if (r >= tf.n) return;
  const int lane = threadIdx.x & 31;
  const uint32_t* src = (const uint32_t*)(x + (size_t)(sorted_route[tf.start + r] >> 3) * KDIM);
  uint4* dst = (uint4*)(xs + (size_t)ti * TILE_ELEMS);
#pragma unroll 4
  for (int k = lane; k < KDIM / 8; k += 32) {
    const int c = k >> 3, j = k & 7;
    const uint32_t* s = src + c * 32 + j;
    uint4 v;
    v.x = __ldg(s); v.y = __ldg(s + 8); v.z = __ldg(s + 16); v.w = __ldg(s + 24);
    dst[((size_t)c * BMAX + r) * 8 + (j ^ (r & 7))] = v;
  }
}
void moe_gather(torch::Tensor x, torch::Tensor sorted_route, torch::Tensor tiles, torch::Tensor num_tiles, torch::Tensor xs,
                c10::optional<torch::Tensor> nw, double eps) {
  TORCH_CHECK(!nw.has_value(), "moe_gather (convert-free): the fused pre-expert norm is not implemented");
  auto stream = c10::cuda::getCurrentCUDAStream();
  int max_tiles = (int)tiles.size(0);
  moe_gather_kernel<<<max_tiles * 16, 256, 0, stream>>>((const __nv_bfloat16*)x.data_ptr(), sorted_route.data_ptr<int>(),
                                                        (const TileInfo*)tiles.data_ptr<int>(), num_tiles.data_ptr<int>(),
                                                        (__nv_bfloat16*)xs.data_ptr());
}

void moe_prep(torch::Tensor ids, torch::Tensor sorted_route, torch::Tensor tiles, torch::Tensor num_tiles, torch::Tensor done1,
              torch::Tensor bh) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  int n = (int)ids.numel();
  int G = (n + PREP_CHUNK - 1) / PREP_CHUNK;
  moe_hist_kernel<<<G, 1024, 0, stream>>>(ids.data_ptr<int>(), n, bh.data_ptr<int>());
  moe_scatter_kernel<<<G, 1024, 0, stream>>>(ids.data_ptr<int>(), n, bh.data_ptr<int>(), sorted_route.data_ptr<int>(),
                                             (TileInfo*)tiles.data_ptr<int>(), num_tiles.data_ptr<int>(),
                                             done1.data_ptr<int>(), (int)done1.numel());
}

typedef CUresult (*encode_fn_t)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static encode_fn_t get_encode() {
  static encode_fn_t fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled unavailable");
    fn = (encode_fn_t)p;
  }
  return fn;
}
// 3-D view of a bank: dim0 = one inner block (512 B of codes as int32, or 256 B of scales), dim1 = k group, dim2 = slab
static CUtensorMap make_map_uncached(const void* base, bool scales, int64_t nslabs);
// the maps depend only on the bank's address (fixed per layer): encode once per (pointer, kind) -- the driver call
// costs ~150 us each, which would make eager prefill host-bound
static CUtensorMap make_map(const void* base, bool scales, int64_t nslabs) {
  static std::unordered_map<uint64_t, CUtensorMap> cache;
  static std::mutex mu;
  const uint64_t key = (uint64_t)base ^ ((uint64_t)scales << 62) ^ ((uint64_t)nslabs << 40);
  std::lock_guard<std::mutex> g(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  CUtensorMap m = make_map_uncached(base, scales, nslabs);
  cache.emplace(key, m);
  return m;
}
static CUtensorMap make_map_uncached(const void* base, bool scales, int64_t nslabs) {
  CUtensorMap m;
  // stage-major bank. codes: (128 int32 = 512 B, kg & 3 [4], tile in unit [16], stage row = unit * 16 + stage)
  // scales: (256 B, tile in unit [16], stage row); nslabs = tiles = stage rows
  cuuint64_t gdim[4] = {scales ? 256ull : 128ull, scales ? 16ull : 4ull, scales ? (cuuint64_t)nslabs : 16ull, (cuuint64_t)nslabs};
  cuuint64_t gstr[3] = {scales ? 256ull : 512ull, scales ? 4096ull : 2048ull, 32768ull};
  cuuint32_t box[4] = {scales ? 256u : 128u, scales ? 16u : 1u, scales ? 1u : 16u, 1u};
  cuuint32_t estr[4] = {1u, 1u, 1u, 1u};
  CUresult r = get_encode()(&m, scales ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_INT32, scales ? 3 : 4, const_cast<void*>(base),
                            gdim, gstr, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

// w1/s1: the bank's gate/up rows (int32 [32][512][64][32][4], uint8 [32][512][16][32][8]); w2/s2 the
// down rows ([32][256]...). gs: fp32 [32] per-expert global scales.
void moe_ws(torch::Tensor x, torch::Tensor inter, torch::Tensor y, torch::Tensor w1, torch::Tensor s1, torch::Tensor gs1,
            torch::Tensor w2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor sorted_route, torch::Tensor tiles,
            torch::Tensor num_tiles, torch::Tensor done1, int64_t grid) {
  TORCH_CHECK(w1.numel() * w1.element_size() == (int64_t)32 * 512 * 64 * 512 && s1.numel() * s1.element_size() == (int64_t)32 * 512 * 16 * 256, "moe_ws: w1/s1 bank shape");
  TORCH_CHECK(w2.numel() * w2.element_size() == (int64_t)32 * 256 * 64 * 512 && s2.numel() * s2.element_size() == (int64_t)32 * 256 * 16 * 256, "moe_ws: w2/s2 bank shape");
  int smem = RAW_OFF + 2 * S_BYTES + 1024;
  auto stream = c10::cuda::getCurrentCUDAStream();
  MoeArgs a;
  a.x = (const __nv_bfloat16*)x.data_ptr(); a.inter = (__nv_bfloat16*)inter.data_ptr(); a.y = (__nv_bfloat16*)y.data_ptr();
  a.w1 = (const uint8_t*)w1.data_ptr(); a.s1 = (const uint8_t*)s1.data_ptr(); a.gs1 = gs1.data_ptr<float>();
  a.w2 = (const uint8_t*)w2.data_ptr(); a.s2 = (const uint8_t*)s2.data_ptr(); a.gs2 = gs2.data_ptr<float>();
  a.sorted_route = sorted_route.data_ptr<int>(); a.tiles = (const TileInfo*)tiles.data_ptr<int>();
  a.num_tiles = num_tiles.data_ptr<int>(); a.done1 = done1.data_ptr<int>();
  const CUtensorMap tw1 = make_map(a.w1, false, 32 * 512), ts1 = make_map(a.s1, true, 32 * 512);
  const CUtensorMap tw2 = make_map(a.w2, false, 32 * 256), ts2 = make_map(a.s2, true, 32 * 256);
  cudaFuncSetAttribute(moe_ws_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  moe_ws_kernel<<<grid, NTHREADS, smem, stream>>>(a, tw1, ts1, tw2, ts2);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  PY_DEF(moe_prep);
  PY_DEF(moe_ws);
  PY_DEF(moe_gather);
}
