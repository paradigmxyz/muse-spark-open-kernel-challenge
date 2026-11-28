#pragma once

#include <sgl_kernel/tensor.h>

#include "sm90_common.cuh"

// BF16 routed experts on SM90.
namespace sglang::muse_spark_bf16_moe_sm90 {
// KD is K of both GEMMs. A tile is up to WIDE (or NARROW) routes of one expert; a stage is KT columns.
constexpr int KD = 4096, WIDE = 128, NARROW = 64, KT = 64, STAGES = 4, MB = 2, TOPK = 8;
// One producer warpgroup, NCONS consumer threads; NLOCAL / TOPK cap local experts / top_k; RT plan threads.
constexpr int NCONS = 256, NTHREADS = 128 + NCONS, NLOCAL = 64, RT = 1024;
// A stage holds 2 * MB slabs of 64 weight rows, then the tile's activations; 128-byte rows, 128B swizzle.
constexpr u32 SLAB = 64 * KT * 2, WBYTES = 2 * MB * SLAB, STAGE_BYTES = WBYTES + WIDE * KT * 2;
constexpr size_t SMEM = STAGES * STAGE_BYTES + 16 * STAGES + 1024;
// Spins inside one asm statement, unlike mbar_wait.
SGL_DEVICE void mbar_wait(u32 a, u32 parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}"
      :: "r"(a), "r"(parity) : "memory");
}
SGL_DEVICE void tma_load(u32 dst, const CUtensorMap* map, int k, int row, u32 bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
      :: "r"(dst), "l"(map), "r"(k), "r"(row), "r"(bar) : "memory");
}
// K-major operand of 128-byte rows with the 128B swizzle.
SGL_DEVICE u64 wg_desc(u32 addr) {
  return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)1 << 16) | ((u64)64 << 32) | ((u64)1 << 62);
}
#define BF_R32 R10() R10(1) R10(2) "%30, %31"
#define BF_R64 R10() R10(1) R10(2) R10(3) R10(4) R10(5) "%60, %61, %62, %63"
#define BF_MMA(N, R, AB, ...) \
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" R "}, " AB \
      ", p, 1, 1, 0, 0;\n}\n" : __VA_ARGS__ : "l"(a), "l"(b) : "memory")
// d[4j + v + 2h] accumulates weight row (16 * warp + lane / 4 + 8h) against token (8j + 2 * (lane % 4) + v).
template <int N> SGL_DEVICE void wgmma_ss(float* d, u64 a, u64 b) {
  if constexpr (N == NARROW) {
    BF_MMA(64, BF_R32, "%32, %33", D16(0), D16(16));
  } else {
    BF_MMA(128, BF_R64, "%64, %65", D16(0), D16(16), D16(32), D16(48));
  }
}
#undef BF_MMA
#undef BF_R64
#undef BF_R32
SGL_DEVICE u32 pack_bf16(float lo, float hi) {
  return (u32)__bfloat16_as_ushort(__float2bfloat16(lo)) | ((u32)__bfloat16_as_ushort(__float2bfloat16(hi)) << 16);
}
// Lanes 4 apart hold adjacent weight rows: even row lanes pack rows (r, r + 1), odd ones (r + 7, r + 8).
SGL_DEVICE u32 pair_rows(float c0, float c1, bool odd) {
  float other = __shfl_xor_sync(~0u, odd ? c0 : c1, 4);
  return odd ? pack_bf16(other, c1) : pack_bf16(c0, other);
}
SGL_DEVICE float round_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }
// act_and_mul_kernel's SiLU-and-multiply on the BF16-rounded gate and up.
SGL_DEVICE float swiglu(float gate, float up) {
  float g = round_bf16(gate);
  return g / (1.0f + expf(-g)) * round_bf16(up);
}
struct Params {
  const int* tiles;     // int4 per tile: local expert, first row, routes, tile width; wide tiles first
  const int* hdr;       // wide tiles, narrow tiles
  bf16_t* out;          // [rows, KD]
  int rows_per_expert;
  CUtensorMap wmap;     // weights as [experts * rows_per_expert, KD], box 64 x KT
  CUtensorMap xmap[2];  // activations [rows, KD], boxes WIDE x KT and NARROW x KT
};
// First weight row of slab s = 2 * warpgroup + m in row block rb.
template <bool GATE_UP> SGL_DEVICE int slab_row(int rb, int s) {
  return GATE_UP ? (s & 1) * KD + 128 * rb + 64 * (s >> 1) : 256 * rb + 64 * s;
}

// Consumers, one unit: accumulate MB slabs per warpgroup over K, store BF16 (SwiGLU if GATE_UP).
template <int N, bool GATE_UP>
SGL_DEVICE void unit(const Params& p, int4 t, int rb, u32 base, u32 bars, u32& it) {
  int ctid = (int)threadIdx.x - 128, lane = ctid & 31, c = ctid >> 7, row = 16 * ((ctid >> 5) & 3) + (lane >> 2), q = lane & 3;
  bool odd = (lane >> 2) & 1;
  float acc[MB][N / 2];
  for (int m = 0; m < MB; ++m) {
    for (int i = 0; i < N / 2; ++i) acc[m][i] = 0.f;
    fence_regs(acc[m]);
  }
  _Pragma("unroll 1") for (int ks = 0; ks < KD / KT; ++ks, ++it) {
    u32 st = it % STAGES, a = base + st * STAGE_BYTES + 2 * c * SLAB, b = base + st * STAGE_BYTES + WBYTES;
    mbar_wait(bars + 8 * st, (it / STAGES) & 1);
    wg_fence();
    _Pragma("unroll") for (int kk = 0; kk < KT / 16; ++kk)
      for (int m = 0; m < MB; ++m) wgmma_ss<N>(acc[m], wg_desc(a + m * SLAB + kk * 32), wg_desc(b + kk * 32));
    wg_commit();
    wg_wait<1>();
    // The previous group has retired, so the stage it read is free.
    if (ks > 0 && lane == 0) mbar_arrive(bars + 8 * (STAGES + (it - 1) % STAGES));
  }
  wg_wait<0>();
  if (lane == 0) mbar_arrive(bars + 8 * (STAGES + (it - 1) % STAGES));
  for (int m = 0; m < MB; ++m) fence_regs(acc[m]);
  bf16_t* dst = p.out + (size_t)t.y * KD + (GATE_UP ? 128 * rb + 64 * c : 256 * rb + 128 * c) + row + (odd ? 7 : 0);
  _Pragma("unroll") for (int j = 0; j < N / 8; ++j)
    for (int v = 0; v < 2; ++v) {
      int tok = 8 * j + 2 * q + v, i = 4 * j + v;
      if constexpr (GATE_UP) {
        u32 pr = pair_rows(swiglu(acc[0][i], acc[1][i]), swiglu(acc[0][i + 2], acc[1][i + 2]), odd);
        if (tok < t.z) *(u32*)(dst + (size_t)tok * KD) = pr;
      } else {
        for (int m = 0; m < MB; ++m) {
          u32 pr = pair_rows(acc[m][i], acc[m][i + 2], odd);
          if (tok < t.z) *(u32*)(dst + (size_t)tok * KD + 64 * m) = pr;
        }
      }
    }
}

// Every block walks units blockIdx, blockIdx + grid, ...: unit u is row block u % UPT of tile u / UPT.
template <bool GATE_UP>
__global__ void __launch_bounds__(NTHREADS, 1) gemm_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) unsigned char smem_bf16[];
  constexpr int UPT = GATE_UP ? KD / 128 : KD / 256;
  u32 base = (saddr(smem_bf16) + 1023) & ~1023u, bars = base + STAGES * STAGE_BYTES;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * (STAGES + s), NCONS / 32);
    }
    ASM("fence.mbarrier_init.release.cluster;");
    ASM("fence.proxy.async.shared::cta;");
  }
  __syncthreads();
  int n_units = (__ldg(p.hdr) + __ldg(p.hdr + 1)) * UPT;
  u32 it = 0;
  if (threadIdx.x < 128) {
    // Producer (thread 0): once a stage is free, TMA its weight slabs and tile activations.
    if (threadIdx.x != 0) return;
    for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
      int4 t = __ldg((const int4*)p.tiles + u / UPT);
      int rb = u % UPT, wrow = t.x * p.rows_per_expert;
      const CUtensorMap* xmap = &p.xmap[t.w == WIDE ? 0 : 1];
      for (int ks = 0; ks < KD / KT; ++ks, ++it) {
        u32 st = it % STAGES, full = bars + 8 * st, dst = base + st * STAGE_BYTES;
        mbar_wait(bars + 8 * (STAGES + st), ((it / STAGES) & 1) ^ 1);
        mbar_expect_tx(full, WBYTES + (u32)t.w * KT * 2);
        for (int s = 0; s < 2 * MB; ++s) tma_load(dst + s * SLAB, &p.wmap, ks * KT, wrow + slab_row<GATE_UP>(rb, s), full);
        tma_load(dst + WBYTES, xmap, ks * KT, t.y, full);
      }
    }
    return;
  }
  for (int u = blockIdx.x; u < n_units; u += gridDim.x) {
    int4 t = __ldg((const int4*)p.tiles + u / UPT);
    if (t.w == WIDE)
      unit<WIDE, GATE_UP>(p, t, u % UPT, base, bars, it);
    else
      unit<NARROW, GATE_UP>(p, t, u % UPT, base, bars, it);
  }
}

// c routes of an expert: WIDE tiles, a NARROW one if the remainder fits.
SGL_DEVICE int wide_tiles(int c) { return c / WIDE + (c % WIDE > NARROW ? 1 : 0); }
SGL_DEVICE int narrow_tiles(int c) { return c % WIDE > 0 && c % WIDE <= NARROW ? 1 : 0; }
// pos[i] is route i's row in the expert-sorted buffers (-1 if its expert is not local); routes keep their
// order inside an expert. Writes the tile table and its two counts.
__global__ void __launch_bounds__(RT, 1) plan_kernel(const int* ids, int lstart, int lcount, int n_routes, int* pos, int4* tiles,
    int* hdr) {
  __shared__ int s_wc[RT / 32][NLOCAL], s_cnt[NLOCAL], s_seg[NLOCAL];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int j = lane; j < NLOCAL; j += 32) s_wc[warp][j] = 0;
  __syncthreads();
  // Each warp owns a contiguous run of routes, a multiple of 32.
  int per = (n_routes + RT - 1) / RT * 32, begin = warp * per, end = min(begin + per, n_routes);
  for (int b0 = begin; b0 < end; b0 += 32) {
    int i = b0 + lane, e = i < end ? __ldg(ids + i) - lstart : -1;
    if ((u32)e < (u32)lcount) atomicAdd(&s_wc[warp][e], 1);
  }
  __syncthreads();
  if (tid < NLOCAL) {
    int run = 0;
    for (int w = 0; w < RT / 32; ++w) {
      int v = s_wc[w][tid];
      s_wc[w][tid] = run;
      run += v;
    }
    s_cnt[tid] = run;
  }
  __syncthreads();
  if (tid < NLOCAL) {
    int seg = 0, wide = 0, narrow = 0, all_wide = 0, all_narrow = 0, c = s_cnt[tid];
    for (int j = 0; j < NLOCAL; ++j) {
      int cj = s_cnt[j];
      if (j < tid) {
        seg += cj;
        wide += wide_tiles(cj);
        narrow += narrow_tiles(cj);
      }
      all_wide += wide_tiles(cj);
      all_narrow += narrow_tiles(cj);
    }
    s_seg[tid] = seg;
    for (int i = 0; i < wide_tiles(c); ++i) tiles[wide + i] = make_int4(tid, seg + WIDE * i, min(WIDE, c - WIDE * i), WIDE);
    if (narrow_tiles(c)) tiles[all_wide + narrow] = make_int4(tid, seg + c - c % WIDE, c % WIDE, NARROW);
    if (tid == 0) {
      hdr[0] = all_wide;
      hdr[1] = all_narrow;
    }
  }
  __syncthreads();
  for (int b0 = begin; b0 < end; b0 += 32) {
    int i = b0 + lane, e = i < end ? __ldg(ids + i) - lstart : -1;
    bool loc = (u32)e < (u32)lcount;
    u32 peers = __match_any_sync(~0u, loc ? e : -1);
    int leader = __ffs(peers) - 1;
    int b = loc && lane == leader ? s_wc[warp][e] : 0;
    b = __shfl_sync(~0u, b, leader);
    if (loc && lane == leader) s_wc[warp][e] = b + __popc(peers);
    if (i < end) pos[i] = loc ? s_seg[e] + b + __popc(peers & ((1u << lane) - 1u)) : -1;
  }
}

// One block per token: copy its x row to each local route's sorted row.
__global__ void __launch_bounds__(256) scatter_kernel(const bf16_t* x, const int* __restrict__ pos, int topk, bf16_t* xp) {
  int t = blockIdx.x, tid = threadIdx.x;
  int dst[TOPK];
  for (int k = 0; k < topk; ++k) dst[k] = __ldg(pos + t * topk + k);
  const uint4* src = (const uint4*)(x + (size_t)t * KD);
  for (int h = 0; h < 2; ++h) {
    uint4 v = __ldg(src + tid + 256 * h);
    for (int k = 0; k < topk; ++k)
      if (dst[k] >= 0) ((uint4*)(xp + (size_t)dst[k] * KD))[tid + 256 * h] = v;
  }
}

using TV = tvm::ffi::TensorView;
/**
 * \brief Sort routes by local expert and run gate_up, SwiGLU and down for every local route.
 * \param x [tokens, KD] bf16 expert input.
 * \param ids [tokens, top_k] int32 global expert ids; ids outside [lstart, lstart + experts) are skipped.
 * \param w13 [experts, 2 * KD, KD] bf16, gate rows then up rows.
 * \param w2 [experts, KD, KD] bf16.
 * \param pos [tokens * top_k] int32 out: each route's row in buf[0], or -1.
 * \param work int32 scratch: 4 header ints, then 4 ints per tile.
 * \param buf [2, rows, KD] bf16 scratch with rows >= tokens * top_k + WIDE. buf[0] holds the sorted input, then the
 *            expert outputs; buf[1] the SwiGLU output.
 */
inline void run(TV x, TV ids, TV w13, TV w2, TV pos, TV work, TV buf, int64_t lstart, int64_t sms) {
  int M = x.size(0), topk = ids.size(1), R = M * topk, E = w13.size(0), rows = buf.size(1);
  host::RuntimeCheck(x.size(1) == KD && ids.size(0) == M && topk >= 1 && topk <= TOPK && E >= 1 && E <= NLOCAL, "bf16 moe: bad input");
  host::RuntimeCheck(w13.size(1) == 2 * KD && w13.size(2) == KD && w2.size(0) == E && w2.size(1) == KD && w2.size(2) == KD,
      "bf16 moe: bad weights");
  host::RuntimeCheck(pos.size(0) >= R && buf.size(0) == 2 && buf.size(2) == KD && rows >= R + WIDE
      && work.size(0) >= 4 + 4 * (R / WIDE + 2 * E), "bf16 moe: bad scratch");
  cudaStream_t s = host::LaunchKernel::resolve_device(x.device());
  int* hdr = (int*)work.data_ptr();
  bf16_t* xp = (bf16_t*)buf.data_ptr();
  bf16_t* inter = xp + (size_t)rows * KD;
  plan_kernel<<<1, RT, 0, s>>>((const int*)ids.data_ptr(), (int)lstart, E, R, (int*)pos.data_ptr(), (int4*)(hdr + 4), hdr);
  scatter_kernel<<<M, 256, 0, s>>>((const bf16_t*)x.data_ptr(), (const int*)pos.data_ptr(), topk, xp);
  auto make = [&](CUtensorMap* map, const void* base, int64_t n_rows, int box_rows) {
    const cuuint64_t dims[2] = {KD, (cuuint64_t)n_rows}, strides[1] = {2 * KD};
    const cuuint32_t box[2] = {KT, (cuuint32_t)box_rows};
    tma_encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
  };
  Params p1{hdr + 4, hdr, inter, 2 * KD, {}, {}}, p2{hdr + 4, hdr, xp, KD, {}, {}};
  make(&p1.wmap, w13.data_ptr(), (int64_t)E * 2 * KD, 64);
  make(&p2.wmap, w2.data_ptr(), (int64_t)E * KD, 64);
  for (int i = 0; i < 2; ++i) {
    make(&p1.xmap[i], xp, rows, i ? NARROW : WIDE);
    make(&p2.xmap[i], inter, rows, i ? NARROW : WIDE);
  }
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  gemm_kernel<true><<<(unsigned)sms, NTHREADS, SMEM, s>>>(p1);
  gemm_kernel<false><<<(unsigned)sms, NTHREADS, SMEM, s>>>(p2);
  host::RuntimeDeviceCheck(cudaGetLastError());
}
}
