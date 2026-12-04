// Adapted from AshishKumar4/open-kernel-challenge (commit 103ca7b9a016e2e518b69213a1eee51aa74c9a5a,
// kernels/prefill_layer.py: its persistent fused expert kernel, routing plan, gather and combine), Copyright 2026
// Ashish Kumar Singh, Apache License 2.0, a modified version of team keell0renz's
// https://github.com/keell0renz/muse-open-kernel-challenge, Copyright 2026 team keell0renz (Bohdan Agarkov),
// Apache License 2.0. Their NOTICE credits vjeux/okc-2026 (commit f35a41e), alygg77/okc-muse-spark-kernels
// (commit 6cae49a), chenwainuo/okc, ZhimaoL/sglang, Madhavan113/ParadigmKernelChallenge and Matsvei under the
// Apache License 2.0, and NathenFernandes/muse-bf16-proj under the MIT License (none of its code is used here).
// "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the
// Apache License 2.0." "Submitted by alygg77 under the Apache License 2.0 with this notice retained."
// Modified for SGLang: weights read from the decode kernel's layout (moe_wgs.cuh) in 256-wide K stages of half a
// 256-row unit, with its code and scale decodes; separate weight and activation rings; routes placed in token order;
// SGLang's weight-first post-expert norm in the combine; no programmatic dependent launch or experiment switches.

/**
 * \file
 * \brief Fused NVFP4 W4A16 routed experts for large token counts (prefill) on Hopper (sm_90a).
 *
 * Five launches per call: count each 16-token block's local routes per expert; plan (expert row offsets and a tile
 * list, widest tiles first); gather (every local route's token row into its expert's token tile, columns in the weight
 * layout's K permutation); the persistent expert kernel; the combine. The expert kernel takes items from a global
 * queue: an item is one token tile (32 to 256 routes of one expert) times 128 weight rows (half a unit of
 * layout.py), gate/up items (SwiGLU into the down projection's input tiles) first, then down items, each of which
 * waits for the 64 gate/up items of its tile. Weights are the A operand of warpgroup MMAs, dequantized in registers;
 * token rows are the B operand, in 128-byte swizzled shared-memory tiles. The combine applies the post-expert RMSNorm
 * (weight first) to each local route and sums them with the routing weights, in route order, as the Marlin path's
 * fused_post_expert_norm_weighted_sum does.
 */

#pragma once

#include "moe_wgs.cuh"

namespace sglang {

namespace muse_spark_wgs {

namespace prefill {

// ---------------------------------------------------------------- shapes and shared memory
constexpr int kStages = 16;                 // 256-wide K stages of a matrix (K = 4096) in the weight layout
constexpr int kKBlocks = 64;                // 64-wide K blocks of a matrix: one per activation tile block
static_assert(HD == ID && kStages * 256 == HD && kKBlocks * 64 == HD, "both projections have K = 4096");
constexpr int kTilesA = 2 * ID / 128;       // gate/up items per token tile: 128 weight rows each
constexpr int kTilesB = HD / 128;           // down items per token tile
constexpr int kRowBytes = HD * 2;           // one bf16 token row of 4096 (gate/up input, SwiGLU output, down output)
constexpr int kTokensPerBlock = 16;         // tokens per routing-count and gather block
constexpr int kRoutesPerBlock = kTokensPerBlock * TOPK;
constexpr int kMaxTokens = 16384;           // per call: bounds the workspace (three buffers of 8 rows per token)
constexpr int kThreads = 384;               // a producer warpgroup and two consumer warpgroups
constexpr int kConsumers = 256;
constexpr int kWCodes = 16384;              // one stage of half a unit: two warpgroups' 8 KB code pieces
constexpr int kWSlot = kWCodes + 2048;      // + their scales (two 1 KB pieces at most)
constexpr int kWSlots = 4;
constexpr int kXSlot = 32768;               // up to 256 token rows x 64 K
constexpr int kXSlots = 3;
constexpr int kStageBytes = 34816;          // epilogue staging: 256 rows x 128 B (gate/up) or 128 x 272 B (down)
// Byte offsets from the 1024-aligned dynamic shared-memory base.
constexpr int kOffPub = 240;                // publisher counters: published, enqueued, staging read
constexpr int kOffJobs = 256;               // 8 queued copy-out jobs of 32 B
constexpr int kOffItems = 512;              // the two item slots handed from the weight producer
constexpr int kOffAbort = 520;              // Params::abort, for the bounded waits (moe_wgs.cuh's hang protection)
constexpr int kOffLut = 1024;               // E4M3 table, table scale format only
constexpr int kOffW = 2048;
constexpr int kOffX = kOffW + kWSlots * kWSlot;
constexpr int kOffStage = kOffX + kXSlots * kXSlot;
constexpr size_t kSmemBytes = kOffStage + kStageBytes + 1024;  // + alignment slack
static_assert(kOffX % 1024 == 0 && kOffStage % 1024 == 0, "128-byte swizzled tiles need 1024-byte alignment");
static_assert(kOffItems + 8 <= kOffAbort && kOffAbort % 8 == 0 && kOffAbort + 8 <= kOffLut, "abort pointer slot");
static_assert(kSmemBytes <= 232448, "exceeds the 227 KB of shared memory a Hopper block may use");
// mbarriers (uint64_t) at the base: weights full / empty, activations full / empty, item full / empty
constexpr int kBarWFull = 0;
constexpr int kBarWEmpty = kBarWFull + kWSlots;
constexpr int kBarXFull = kBarWEmpty + kWSlots;
constexpr int kBarXEmpty = kBarXFull + kXSlots;
constexpr int kBarIFull = kBarXEmpty + kXSlots;
constexpr int kBarIEmpty = kBarIFull + 2;
static_assert((kBarIEmpty + 2) * 8 <= kOffPub, "barrier region");

// An expert's last tile: its routes past the full 256-route tiles, rounded up to a width with a wgmma build.
__host__ __device__ constexpr int rem_tile(int r) {
  return r == 0 ? 0 : r <= 32 ? 32 : r <= 64 ? 64 : r <= 128 ? 128 : r <= 160 ? 160 : r <= 192 ? 192 : 256;
}
// 64-wide K blocks of token rows per activation slot.
__host__ __device__ constexpr int x_blocks(int n) { return n >= 160 ? 1 : (n == 128 ? 2 : 4); }
static_assert(x_blocks(256) * 256 * 128 <= kXSlot && x_blocks(128) * 128 * 128 <= kXSlot, "activation slot");
static_assert(x_blocks(64) * 64 * 128 <= kXSlot && x_blocks(32) * 32 * 128 <= kXSlot, "activation slot");

__device__ __forceinline__ int local_expert(int id, int lo, int nloc) {
  const int v = id - lo;
  return (v >= 0 && v < nloc) ? v : -1;
}

struct Params {
  const unsigned char* codes_a;   // gate/up codes, layout.py order (see muse_spark_wgs::Params)
  const unsigned char* scales_a;
  const unsigned char* codes_b;   // down codes
  const unsigned char* scales_b;
  const float* gs_a;              // [local expert] gate global scale, applied to gate and up
  const float* gs_b;              // [local expert] down global scale
  const int4* tiles;              // (local expert, first row, routes rounded up to the tile width, 0)
  const int* num_tiles;
  unsigned char* xt;              // gate/up input tiles; each tile's region then holds its down output rows
  unsigned char* inter;           // SwiGLU tiles, the down projection's input
  int* item_counter;              // the global item queue (zeroed by the plan kernel)
  int* done;                      // [tile] gate/up items finished (zeroed by the plan kernel)
  int* abort;                     // this call's abort word (moe_wgs.cuh's hang protection), zeroed by the plan kernel
  uint32_t zero;                  // always 0, opaque to the compiler
};

// ---------------------------------------------------------------- routing: count, plan, gather
// Each block counts its 128 routes per local expert into blockcnt[expert][block].
__global__ void __launch_bounds__(kRoutesPerBlock)
    count_kernel(const int* __restrict__ topk_ids, int num_routes, int lo, int nloc, int* __restrict__ blockcnt,
                 int num_blocks) {
  __shared__ int cnt[MAX_LOCAL_EXPERTS];
  if (threadIdx.x < MAX_LOCAL_EXPERTS) cnt[threadIdx.x] = 0;
  __syncthreads();
  const int i = blockIdx.x * kRoutesPerBlock + threadIdx.x;
  const int e = i < num_routes ? local_expert(topk_ids[i], lo, nloc) : -1;
  if (e >= 0) atomicAdd(&cnt[e], 1);
  __syncthreads();
  if (threadIdx.x < MAX_LOCAL_EXPERTS) blockcnt[threadIdx.x * num_blocks + blockIdx.x] = cnt[threadIdx.x];
}

// One block, warp e = local expert e: blockoff[e][b] = expert e's routes in blocks before b; expert row offsets and
// counts; the tile list, widest first (the expert kernel takes items in list order); zeroes the expert kernel's
// counters and this call's abort word (item_counter[1]).
__global__ void __launch_bounds__(1024)
    plan_kernel(const int* __restrict__ blockcnt, int* __restrict__ blockoff, int num_blocks, int* __restrict__ exp_off,
                int* __restrict__ exp_cnt, int4* __restrict__ tiles, int* __restrict__ num_tiles,
                int* __restrict__ done, int max_tiles, int* __restrict__ item_counter) {
  __shared__ int s_cnt[MAX_LOCAL_EXPERTS];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int* in = blockcnt + warp * num_blocks;
  int* out = blockoff + warp * num_blocks;
  int carry = 0;
  for (int b0 = 0; b0 < num_blocks; b0 += 256) {
    int v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) v[u] = b0 + 32 * u + lane < num_blocks ? in[b0 + 32 * u + lane] : 0;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      int incl = v[u];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += t;
      }
      if (b0 + 32 * u + lane < num_blocks) out[b0 + 32 * u + lane] = carry + incl - v[u];
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
  }
  if (lane == 0) s_cnt[warp] = carry;
  for (int i = threadIdx.x; i <= max_tiles; i += blockDim.x) {
    if (i < max_tiles) {
      done[i] = 0;
    } else {
      item_counter[0] = 0;
      item_counter[1] = 0;
    }
  }
  __syncthreads();
  if (warp != 0) return;
  const int e = lane;
  const int c = s_cnt[e], full = c >> 8, nr = rem_tile(c & 255);
  const int rows = full * 256 + nr;
  int incl = rows;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, d);
    if (lane >= d) incl += t;
  }
  const int r0 = incl - rows;
  exp_off[e] = r0;
  exp_cnt[e] = c;
  // width classes, widest first; within a class, expert order
  constexpr int kWidths[6] = {256, 192, 160, 128, 64, 32};
  int base = 0;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const int n = (k == 0 ? full : 0) + (nr == kWidths[k] ? 1 : 0);
    int pos = n;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, pos, d);
      if (lane >= d) pos += t;
    }
    const int first = base + pos - n;
    if (k == 0)
      for (int i = 0; i < full; ++i) tiles[first + i] = make_int4(e, r0 + 256 * i, 256, 0);
    if (nr == kWidths[k]) tiles[first + n - 1] = make_int4(e, r0 + 256 * full, nr, 0);
    base += __shfl_sync(0xffffffffu, pos, 31);
  }
  if (lane == 0) *num_tiles = base;
}

// Block b: routes of tokens [16 b, 16 b + 16). Places each local route in token order after the expert's routes of
// earlier blocks (rrow = its row), then copies the token rows into their tiles: tile layout [64 K blocks][tile width]
// [128 B], 16-byte chunks swizzled by row & 7, columns in the weights' K permutation (layout.py's _stage_kperm).
__global__ void __launch_bounds__(256)
    gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ topk_ids, int num_tokens, int lo,
                  int nloc, const int* __restrict__ blockoff, int num_blocks, const int* __restrict__ exp_off,
                  const int* __restrict__ exp_cnt, int* __restrict__ rrow, unsigned char* __restrict__ xt) {
  constexpr int kTokensPerPass = 4;
  __shared__ int s_wc[kRoutesPerBlock / 32][MAX_LOCAL_EXPERTS];
  __shared__ long long s_dst[kRoutesPerBlock];  // byte offset of the route's row in its tile's first K block
  __shared__ int s_stride[kRoutesPerBlock];     // tile width x 128 B (a K block), 0: not a local route
  __shared__ __align__(16) uint32_t s_rows[kTokensPerPass][HD / 2];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t0 = blockIdx.x * kTokensPerBlock;
  const int i = t0 * TOPK + tid;
  if (tid < kRoutesPerBlock) s_wc[warp][lane] = 0;
  __syncthreads();
  int e = -1;
  unsigned peers = 0;
  if (tid < kRoutesPerBlock) {
    e = i < num_tokens * TOPK ? local_expert(topk_ids[i], lo, nloc) : -1;
    peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) s_wc[warp][e] = __popc(peers);
  }
  __syncthreads();
  if (tid < kRoutesPerBlock) {
    long long dst = 0;
    int stride = 0;
    if (e >= 0) {
      int pos = blockoff[e * num_blocks + blockIdx.x] + __popc(peers & ((1u << lane) - 1u));
      for (int w = 0; w < warp; ++w) pos += s_wc[w][e];
      const int c = exp_cnt[e], full = c >> 8;
      const int lr = (pos >> 8) < full ? (pos & 255) : pos - 256 * full;
      const int n = (pos >> 8) < full ? 256 : rem_tile(c & 255);
      dst = (long long)(exp_off[e] + pos - lr) * kRowBytes + lr * 128;
      stride = n * 128;
      rrow[i] = exp_off[e] + pos;
    } else if (i < num_tokens * TOPK) {
      rrow[i] = -1;
    }
    s_dst[tid] = dst;
    s_stride[tid] = stride;
  }
  // thread: k8 group G of stages sg and sg + 8; G holds the bf16 pairs at stage words B(G) + 32 t, t = 0..3, with
  // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1); its chunk is chunk G & 7 of K block 4 stage + (G >> 3)
  const int G = lane, sg = warp;
  const int bg = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
  for (int tk0 = 0; tk0 < kTokensPerBlock; tk0 += kTokensPerPass) {
    uint4 v[kTokensPerPass][2];
#pragma unroll
    for (int u = 0; u < kTokensPerPass; ++u) {
      const int t = min(t0 + tk0 + u, num_tokens - 1);
      const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)t * HD);
      v[u][0] = __ldg(src + tid);
      v[u][1] = __ldg(src + tid + 256);
    }
    __syncthreads();  // routes placed (first pass), the previous pass's rows read
#pragma unroll
    for (int u = 0; u < kTokensPerPass; ++u) {
      uint4* row = reinterpret_cast<uint4*>(s_rows[u]);
      row[tid] = v[u][0];
      row[tid + 256] = v[u][1];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < kTokensPerPass; ++u) {
      if (t0 + tk0 + u >= num_tokens) break;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int st = sg + 8 * hh;
        const uint32_t* r = s_rows[u] + st * 128 + bg;
        const uint4 c = make_uint4(r[0], r[32], r[64], r[96]);
        const int kb = 4 * st + (G >> 3);
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          const int q = (tk0 + u) * TOPK + k;
          const int stride = s_stride[q];
          if (stride) {
            const long long d = s_dst[q];
            *reinterpret_cast<uint4*>(xt + d + (long long)kb * stride + (((G & 7) ^ ((int)(d >> 7) & 7)) << 4)) = c;
          }
        }
      }
    }
  }
}

// out[t] = sum over t's local routes s, in route order, of w[t, s] * rmsnorm(norm_w * y[rrow[t, s]]), fp32, one
// bf16 rounding; tokens without a local route get zeros. One token per block, 16 columns per thread. Also copies a
// set call_abort word into the caller's sticky abort_word, which only the host clears.
__global__ void __launch_bounds__(256)
    combine_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ rrow, const float* __restrict__ topk_w,
                   const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
                   const int* __restrict__ call_abort, int* __restrict__ abort_word) {
  __shared__ float red[8][TOPK];
  __shared__ float tot[TOPK];
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tok == 0 && tid == 0 && *call_abort != 0) *abort_word = 1;
  float g[16];
  {
    const uint4* gp = reinterpret_cast<const uint4*>(norm_w + tid * 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 gv = __ldg(gp + h);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(g2[i]);
        g[8 * h + 2 * i] = f.x;
        g[8 * h + 2 * i + 1] = f.y;
      }
    }
  }
  int rows[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) rows[k] = __ldg(rrow + tok * TOPK + k);
  auto load = [&](int row, float (&f)[16]) {
    const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)row * HD + tid * 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 yv = __ldcg(src + h);
      const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(y2[i]);
        f[8 * h + 2 * i] = a.x * g[8 * h + 2 * i];
        f[8 * h + 2 * i + 1] = a.y * g[8 * h + 2 * i + 1];
      }
    }
  };
  float ss[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    ss[k] = 0.f;
    if (rows[k] >= 0) {  // uniform over the block
      float f[16];
      load(rows[k], f);
#pragma unroll
      for (int i = 0; i < 16; ++i) ss[k] += f[i] * f[i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < TOPK; ++k) red[warp][k] = ss[k];
  }
  __syncthreads();
  if (tid < TOPK) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w][tid];
    tot[tid] = s;
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    if (rows[k] >= 0) {
      const float r = rsqrtf(tot[k] * (1.f / HD) + eps);
      const float s = __ldg(topk_w + tok * TOPK + k);
      float f[16];
      load(rows[k], f);
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += (f[i] * r) * s;
    }
  }
  uint4 o[2];
  uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    ow[i] = *reinterpret_cast<uint32_t*>(&b);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * HD + tid * 16);
  dst[0] = o[0];
  dst[1] = o[1];
}

// ---------------------------------------------------------------- the persistent expert kernel
// wgmma m64nNk16, A (dequantized weights) from registers, B = N token rows of a 128-byte swizzled K-major tile,
// fp32 accumulate (the accumulators start at zero).
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int N>
__device__ __forceinline__ void wgmma_acc(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc);
template <>
__device__ __forceinline__ void wgmma_acc<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_acc<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_acc<128>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63}, "
      "{%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_acc<160>(float (&d)[80], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, "
      "%78, %79}, "
      "{%80, %81, %82, %83}, %84, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
        "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]),
        "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_acc<192>(float (&d)[96], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, "
      "%78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, "
      "{%96, %97, %98, %99}, %100, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
        "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]),
        "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]),
        "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]),
        "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <>
__device__ __forceinline__ void wgmma_acc<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
      "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
      "%40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, "
      "%78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, "
      "%97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, "
      "%113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, "
      "{%128, %129, %130, %131}, %132, 1, 1, 1, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]),
        "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]),
        "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]),
        "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]),
        "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]),
        "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
        "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]),
        "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]),
        "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]),
        "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// The scale decodes of moe_wgs.cuh's wgs_seg, copied verbatim; keep them in step. They stay out of moe_wgs.cuh because
// moving them into shared functions there changed the decode kernel's machine code.
// Shared-memory table entry: E4M3 byte i -> bf16x2 (value * 2^64), computed (no global load).
__device__ __forceinline__ uint32_t e4m3_lut_entry(int i) {
  const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
  uint32_t b;
  if (ex == 15 && mt == 7) {
    b = 0xFFFFu;
  } else {
    float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
    v *= 0x1p64f;
    b = __float_as_uint(sgn ? -v : v) >> 16;
  }
  return b | (b << 16);
}

// The K permutation makes step j of every load group scale block 4 t + j for this lane: the thread's 8 [j][h] scale
// bytes of a stage give the 4 (row g, row g + 8) scale pairs sgs[j] as bf16x2 (value * 2^64). ps: the warpgroup's
// scale piece of the stage, wt: the thread's index in its warpgroup, k16c: an opaque 16 (six-bit: 4).
template <int kScaleFormat>
__device__ __forceinline__ void stage_scales(
    const unsigned char* ps, int wt, uint32_t k16c, const uint32_t* lut, uint32_t (&sgs)[4]) {
  if constexpr (kScaleFormat == kScaleSixBit) {
    // 768 B per warpgroup: plane W (uint32 per thread) | plane H (uint16 per thread); byte n of a plane is
    // (v_n << 2) | two bits of v_6 or v_7, v = scale byte - 0x40 (layout.py's _to_six_bit)
    const uint32_t W = *reinterpret_cast<const uint32_t*>(ps + wt * 4);
    const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(ps + 512 + wt * 2));
    const uint32_t X = W & 0xFCFCFCFCu;
    const uint32_t Hm = H & 0xFCFCu;
    // the multiplies gather the 2-bit pieces of v_6 (W bytes 0..2) and v_7 (W byte 3, H bytes 0..1) as
    // (v << 2) into byte 3 of p6 and p7
    const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
    const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
    // (v << 4) + 192 << 7 is the bf16 of (0x40 + v as E4M3) * 2^64
    sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
    sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
    sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
    sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
  } else {
    const uint2 sc = *reinterpret_cast<const uint2*>(ps + wt * 8);
    if constexpr (kScaleFormat == kScaleTable) {
      sgs[0] = __byte_perm(lut[sc.x & 0xFFu], lut[(sc.x >> 8) & 0xFFu], 0x5410u);
      sgs[1] = __byte_perm(lut[(sc.x >> 16) & 0xFFu], lut[sc.x >> 24], 0x5410u);
      sgs[2] = __byte_perm(lut[sc.y & 0xFFu], lut[(sc.y >> 8) & 0xFFu], 0x5410u);
      sgs[3] = __byte_perm(lut[(sc.y >> 16) & 0xFFu], lut[sc.y >> 24], 0x5410u);
    } else {
      // (byte << 4) puts a positive normal E4M3's exponent and mantissa in the bf16 fields; + 184 << 7 rebiases
      sgs[0] = __byte_perm(sc.x, 0u, 0x4140u) * k16c + 0x5C005C00u;
      sgs[1] = __byte_perm(sc.x, 0u, 0x4342u) * k16c + 0x5C005C00u;
      sgs[2] = __byte_perm(sc.y, 0u, 0x4140u) * k16c + 0x5C005C00u;
      sgs[3] = __byte_perm(sc.y, 0u, 0x4342u) * k16c + 0x5C005C00u;
    }
  }
}

__device__ __forceinline__ void named_bar_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}
// The item hand-off's wait, unbounded as before hang protection (moe_wgs.cuh): a bound in the consumers' item loop
// costs their main loop about 100 bytes of spills. weight_producer bounds it instead: it hands a terminal item also
// after giving up.
__device__ __forceinline__ void wait_item(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
          "r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ int ld_acquire_cta(const volatile int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32((const void*)p)) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta(volatile int* p, int v) {
  asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32((const void*)p)), "r"(v) : "memory");
}

// Epilogue copy-out jobs, handed by consumer thread 0 to the publisher warp so that the next item's main loop does
// not wait for the stores: kind 0 = a gate/up item's SwiGLU block (one bulk copy, then the tile's done count),
// kind 1 = down rows of 256 B from a 272-byte staging pitch.
struct PubQueue {
  volatile int* published;  // jobs published (release); -(count + 1) once the consumers exit
  volatile int* enqueued;   // consumer thread 0's own count
  volatile int* read;       // jobs whose staging the publisher has finished reading
  volatile long long* jobs; // 8 entries of 32 B: dst, done counter, kind, amount
};
__device__ __forceinline__ void enqueue_job(const PubQueue& q, void* dst, int* done, int kind, int amount) {
  const int n = *q.enqueued;
  // the publisher is behind only if wait_staging_free gave up: then a job it may be reading must not be overwritten
  if (ld_acquire_cta(q.read) < n) return;
  volatile long long* e = q.jobs + 4 * (n & 7);
  e[0] = (long long)dst;
  e[1] = (long long)done;
  reinterpret_cast<volatile int*>(e)[4] = kind;
  reinterpret_cast<volatile int*>(e)[5] = amount;
  *q.enqueued = n + 1;
  st_release_cta(q.published, n + 1);
}
// Until the publisher has read the staging of every queued job, or the launch gives up.
__device__ __forceinline__ void wait_staging_free(const PubQueue& q, uint32_t abort_at) {
  const int n = *q.enqueued;
  if (ld_acquire_cta(q.read) < n) wait_slow(abort_at, [&] { return ld_acquire_cta(q.read) >= n; });
}

// Needs no bound of its own (hang protection): the consumers publish the exit marker on taking the terminal item,
// which weight_producer hands also after giving up.
__device__ void publisher(const PubQueue& q, unsigned char* stage) {
  const int lane = threadIdx.x & 31;
  const uint32_t stage_s = smem_u32(stage);
  int seen = 0;
  while (true) {
    int r = 0;
    r = __shfl_sync(0xffffffffu, ld_acquire_cta(q.published), 0);
    const int avail = r < 0 ? -r - 1 : r;
    while (seen < avail) {
      volatile long long* e = q.jobs + 4 * (seen & 7);
      unsigned char* dst = reinterpret_cast<unsigned char*>(e[0]);
      int* done = reinterpret_cast<int*>(e[1]);
      const int kind = reinterpret_cast<volatile int*>(e)[4], amount = reinterpret_cast<volatile int*>(e)[5];
      if (kind == 0) {
        if (lane == 0) {
          asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(dst), "r"(stage_s),
                       "r"(amount)
                       : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        }
      } else {
        for (int i = lane; i < amount * 16; i += 32) {
          const int tl = i >> 4, c = i & 15;
          *reinterpret_cast<uint4*>(dst + (size_t)tl * kRowBytes + c * 16) =
              *reinterpret_cast<const uint4*>(stage + tl * 272 + c * 16);
        }
      }
      __syncwarp();
      st_release_cta(q.read, seen + 1);
      if (lane == 0 && done != nullptr) {
        // the bulk copy's writes, then a GPU-scope release: pairs with the down item's acquire of done
        asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        atomicAdd(done, 1);
      }
      ++seen;
    }
    if (r < 0) break;
    __nanosleep(64);
  }
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}

struct ItemInfo {
  bool down;
  int tile, nt;  // token tile, 128-row weight n-tile
};
__device__ __forceinline__ ItemInfo item_info(int item, int n1) {
  ItemInfo r;
  r.down = item >= n1;
  const int it = r.down ? item - n1 : item;
  r.tile = r.down ? it / kTilesB : it / kTilesA;
  r.nt = r.down ? it % kTilesB : it % kTilesA;
  return r;
}

// Thread 0: takes items from the global queue, hands each to the consumers and the activation producer, and streams
// its 16 weight stages: the two warpgroup code pieces (16 KB) and scale pieces of half a unit, contiguous in layout.py.
template <int kScaleFormat>
__device__ void weight_producer(const Params& p, uint64_t* bars, volatile int* items, unsigned char* wring,
                                int nitems, int n1, uint32_t abort_at) {
  constexpr uint32_t kPiece = stage_scale_bytes(kScaleFormat) / 4;
  int k = 0, ws = 0;
  uint32_t iph = 0, wph = 0;
  auto issue_items = [&] {  // false once the launch gave up: then it issued nothing more
    while (true) {
      if (aborted(abort_at) || !mbar_wait(bars + kBarIEmpty + k, iph ^ 1, abort_at)) return false;
      const int item = atomicAdd(p.item_counter, 1);
      items[k] = item;
      mbar_arrive(bars + kBarIFull + k);
      k ^= 1;
      if (k == 0) iph ^= 1;
      if (item >= nitems) return true;
      const ItemInfo it = item_info(item, n1);
      const int e = p.tiles[it.tile].x;
      const int units = it.down ? HD / 256 : 2 * ID / 256;  // 256-row units per expert
      // warpgroup piece index of (expert, unit, stage 0, warpgroup 2 h): pieces are [expert][unit][stage][4]
      const size_t piece0 = ((size_t)e * units + (it.nt >> 1)) * kStages * 4 + 2 * (it.nt & 1);
      const unsigned char* codes = it.down ? p.codes_b : p.codes_a;
      const unsigned char* scales = it.down ? p.scales_b : p.scales_a;
#pragma unroll 1
      for (int st = 0; st < kStages; ++st) {
        // mbar_wait's steps in C++ (with the asm form, ptxas spilled the publisher's registers in this region)
        if (!mbar_try_wait(bars + kBarWEmpty + ws, wph ^ 1) &&
            !wait_slow(abort_at, [&] { return mbar_try_wait(bars + kBarWEmpty + ws, wph ^ 1); }))
          return false;
        // the consumers read the slot with generic loads: order them before the bulk copy's writes
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        uint64_t* full = bars + kBarWFull + ws;
        unsigned char* slot = wring + ws * kWSlot;
        const size_t piece = piece0 + (size_t)st * 4;
        mbar_expect_tx(full, kWCodes + 2 * kPiece);
        bulk_load(slot, codes + piece * (STAGE_CODES / 4), kWCodes, full);
        bulk_load(slot + kWCodes, scales + piece * kPiece, 2 * kPiece, full);
        if (++ws == kWSlots) {
          ws = 0;
          wph ^= 1;
        }
      }
    }
  };
  // after giving up: the consumers and the activation producer wait for items without a bound (wait_item), so hand
  // them a terminal item in the next slot, which they free promptly as their own waits give up too
  if (!issue_items() && mbar_wait_for(bars + kBarIEmpty + k, iph ^ 1, kWaitBudgetNs)) {
    items[k] = nitems;
    mbar_arrive(bars + kBarIFull + k);
  }
  drain_copies<kWSlots>(bars + kBarWFull, ws, wph);
}

// One thread: each item's token tile, x_blocks(width) K blocks per slot. A down item first waits until the 64
// gate/up items of its tile have published their SwiGLU blocks.
__device__ void x_producer(const Params& p, uint64_t* bars, volatile int* items, unsigned char* xring, int nitems,
                           int n1, uint32_t abort_at) {
  int k = 0, xs = 0;
  uint32_t iph = 0, xph = 0;
  bool issuing = true;  // false once the launch gave up: then it only frees item slots, for the terminal item
  while (true) {
    wait_item(bars + kBarIFull + k, iph);
    const int item = items[k];
    mbar_arrive(bars + kBarIEmpty + k);
    if (item >= nitems) break;
    k ^= 1;
    if (k == 0) iph ^= 1;
    if (!issuing) continue;
    const ItemInfo it = item_info(item, n1);
    const int4 ti = p.tiles[it.tile];
    const unsigned char* src = (it.down ? p.inter : p.xt) + (size_t)ti.y * kRowBytes;
    if (it.down) {
      issuing = wait_at_least<64>(p.done + it.tile, kTilesA, abort_at);
      if (!issuing) continue;
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    const int kpx = x_blocks(ti.z);
    const uint32_t bytes = (uint32_t)(kpx * ti.z * 128);
#pragma unroll 1
    for (int kb = 0; kb < kKBlocks; kb += kpx) {
      issuing = mbar_wait(bars + kBarXEmpty + xs, xph ^ 1, abort_at);
      if (!issuing) break;
      uint64_t* full = bars + kBarXFull + xs;
      mbar_expect_tx(full, bytes);
      bulk_load(xring + xs * kXSlot, src + (size_t)kb * ti.z * 128, bytes, full);
      if (++xs == kXSlots) {
        xs = 0;
        xph ^= 1;
      }
    }
  }
  drain_copies<kXSlots>(bars + kBarXFull, xs, xph);
}

struct Ring {
  int ws, xs;
  uint32_t wph, xph;
};
struct Shared {
  uint64_t* bars;
  const uint32_t* lut;
  unsigned char* wring;
  unsigned char* xring;
  unsigned char* stage;
  PubQueue q;
  uint32_t abort_at;  // shared-memory address of Params::abort (moe_wgs.cuh's hang protection)
};

// Gate/up epilogue: rows g / g + 8 of 16-row block q are the gate / up rows of SwiGLU column 8 q + g of this item's
// 64-column K block of the down input (layout.py's gate_up_row_order); stored transposed into a swizzled tile block.
template <int N>
__device__ __forceinline__ void epilogue_gate_up(const float (&acc)[N / 2], float cs, unsigned char* stage, int q,
                                                 int lane) {
#pragma unroll
  for (int j4 = 0; j4 < N / 32; ++j4) {
    uint32_t r[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int jj = 4 * j4 + u;
      const float h0 = silu_mul(acc[4 * jj] * cs, acc[4 * jj + 2] * cs);
      const float h1 = silu_mul(acc[4 * jj + 1] * cs, acc[4 * jj + 3] * cs);
      __nv_bfloat162 v = __floats2bfloat162_rn(h0, h1);
      r[u] = *reinterpret_cast<uint32_t*>(&v);
    }
    const int rr = lane & 7, tokr = 8 * (4 * j4 + (lane >> 3)) + rr;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(
                     smem_u32(stage + tokr * 128 + ((q ^ rr) << 4))),
                 "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3])
                 : "memory");
  }
}

// Down epilogue for 8 NJ tokens from 8-token group 16 H: output columns 16 q + g and + 8 of this item's 128,
// stored transposed into 272-byte staging rows.
template <int H, int NJ, int N>
__device__ __forceinline__ void stage_down_rows(const float (&acc)[N / 2], float cs, unsigned char* stage, int q,
                                                int lane) {
  static_assert(NJ % 2 == 0, "pairs of 8-token groups");
#pragma unroll
  for (int j2 = 0; j2 < NJ / 2; ++j2) {
    uint32_t r[4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int ai = 4 * (2 * j2 + u + H * 16);
      __nv_bfloat162 lo = __floats2bfloat162_rn(acc[ai] * cs, acc[ai + 1] * cs);
      __nv_bfloat162 hi = __floats2bfloat162_rn(acc[ai + 2] * cs, acc[ai + 3] * cs);
      r[2 * u] = *reinterpret_cast<uint32_t*>(&lo);
      r[2 * u + 1] = *reinterpret_cast<uint32_t*>(&hi);
    }
    const int m = lane >> 3, rr = lane & 7;
    const int tl = 8 * (2 * j2 + (m >> 1)) + rr;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(
                     smem_u32(stage + tl * 272 + (q * 16 + 8 * (m & 1)) * 2)),
                 "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3])
                 : "memory");
  }
}

// One item on the two consumer warpgroups (warpgroup wg: weight rows 64 wg .. + 63 of the item's 128).
template <int N, int kScaleFormat>
__device__ __forceinline__ void consume(const Params& p, const Shared& sh, Ring& ring, int e, int row0, int tile,
                                        int nt, bool down) {
  constexpr int KPX = x_blocks(N);
  constexpr int XB = N * 128;  // one K block of the tile
  // up to 128 tokens: one commit group per K block, and the next block's dequantization overlaps it; consecutive
  // groups (and, at 32 tokens, alternate k16 steps) accumulate into separate register sets, summed at the end
  constexpr bool kGroup4 = N <= 128;
  constexpr int kNacc = !kGroup4 ? 1 : (N <= 32 ? 4 : 2);
  constexpr int kPiece = stage_scale_bytes(kScaleFormat) / 4;
  const int ctid = threadIdx.x - (kThreads - kConsumers);
  const int wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, wt = ctid & 127;
  // opaque 16 (4 for six-bit bytes, already shifted left by 2): the scale decode's multiply stays an IMAD
  const uint32_t k16c = (kScaleFormat == kScaleSixBit ? 4u : 16u) + p.zero;
  float acc[kNacc][N / 2];
#pragma unroll
  for (int a = 0; a < kNacc; ++a)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[a][i] = 0.f;
  uint32_t afrag[kGroup4 ? 8 : 2][4];
  int xprev = -1;  // activation slot the last committed group may still read
  const uint32_t xring_s = smem_u32(sh.xring);
#pragma unroll 1
  for (int st = 0; st < kStages; ++st) {
    // a wait that gave up falls through: garbage values, same addresses and barriers (bounded, deadlock-free); a slot
    // is released only once its copy has landed (the try_waits below), so the producer, finding it busy, gives up
    // too instead of refilling it with a copy maybe still in flight
    mbar_wait(sh.bars + kBarWFull + ring.ws, ring.wph, sh.abort_at);
    const unsigned char* slot = sh.wring + ring.ws * kWSlot;
    uint32_t sgs[4];
    stage_scales<kScaleFormat>(slot + kWCodes + wg * kPiece, wt, k16c, sh.lut, sgs);
    // codes [warpgroup][load group][warp][lane][4 words]: one 4-step load group ahead
    const unsigned char* wc = slot + wg * (kWCodes / 2) + wt * 16;
    uint4 nwq = *reinterpret_cast<const uint4*>(wc);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 wq = nwq;
      if (lg < 3)
        nwq = *reinterpret_cast<const uint4*>(wc + (lg + 1) * 2048);
      else if (mbar_try_wait(sh.bars + kBarWFull + ring.ws, ring.wph))
        mbar_arrive(sh.bars + kBarWEmpty + ring.ws);  // every code and scale of the stage is in registers
      const bool slot_start = lg % KPX == 0;
      if (slot_start) mbar_wait(sh.bars + kBarXFull + ring.xs, ring.xph, sh.abort_at);
      const uint64_t desc = desc_sw128(xring_s + ring.xs * kXSlot + (lg % KPX) * XB);
      if constexpr (kGroup4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          uint32_t(&af)[4] = afrag[(lg & 1) * 4 + j];
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          af[0] = bmul2l(r0, sgs[j]);
          af[1] = bmul2h(r1, sgs[j]);
          af[2] = bmul2l(r2, sgs[j]);
          af[3] = bmul2h(r3, sgs[j]);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int a = kNacc == 4 ? ((lg & 1) | ((j & 1) << 1)) : (kNacc == 2 ? (lg & 1) : 0);
          wgmma_acc<N>(acc[a], afrag[(lg & 1) * 4 + j], desc + 2 * j);
        }
        wg_commit();
        wg_wait<1>();
        // the previous K block's group has retired: its activation slot is free
        if (slot_start && xprev >= 0) {
          mbar_arrive(sh.bars + kBarXEmpty + xprev);
          xprev = -1;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          afrag[j & 1][0] = bmul2l(r0, sgs[j]);
          afrag[j & 1][1] = bmul2h(r1, sgs[j]);
          afrag[j & 1][2] = bmul2l(r2, sgs[j]);
          afrag[j & 1][3] = bmul2h(r3, sgs[j]);
          wg_fence();
          wgmma_acc<N>(acc[0], afrag[j & 1], desc + 2 * j);
          wg_commit();
          wg_wait<1>();
          if (j == 0 && slot_start && xprev >= 0) {
            mbar_arrive(sh.bars + kBarXEmpty + xprev);
            xprev = -1;
          }
        }
      }
      if (lg % KPX == KPX - 1) {
        xprev = mbar_try_wait(sh.bars + kBarXFull + ring.xs, ring.xph) ? ring.xs : -1;
        if (++ring.xs == kXSlots) {
          ring.xs = 0;
          ring.xph ^= 1;
        }
      }
    }
    if (++ring.ws == kWSlots) {
      ring.ws = 0;
      ring.wph ^= 1;
    }
  }
  wg_wait<0>();
  if (xprev >= 0) mbar_arrive(sh.bars + kBarXEmpty + xprev);
  if constexpr (kNacc == 4) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[0][i] = (acc[0][i] + acc[2][i]) + (acc[1][i] + acc[3][i]);
  } else if constexpr (kNacc == 2) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[0][i] += acc[1][i];
  }

  // epilogue through the staging buffer, once the publisher has read the previous item's
  const float cs = (down ? p.gs_b[e] : p.gs_a[e]) * TWO62;
  const int q = wg * 4 + w;
  if (ctid == 0) wait_staging_free(sh.q, sh.abort_at);
  named_bar_sync(1, kConsumers);
  if (!down) {
    epilogue_gate_up<N>(acc[0], cs, sh.stage, q, lane);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // the bulk copy-out reads the staging
    named_bar_sync(1, kConsumers);
    if (ctid == 0) enqueue_job(sh.q, p.inter + (size_t)row0 * kRowBytes + (size_t)nt * XB, p.done + tile, 0, XB);
  } else {
    // rows of 256 B per token; above 128 tokens the consumers copy the first 128 out themselves
    unsigned char* y = p.xt + ((size_t)row0 * HD + nt * 128) * 2;
    if constexpr (N > 128) {
      stage_down_rows<0, 16, N>(acc[0], cs, sh.stage, q, lane);
      named_bar_sync(1, kConsumers);
      for (int i = ctid; i < 128 * 16; i += kConsumers) {
        const int tl = i >> 4, c = i & 15;
        *reinterpret_cast<uint4*>(y + (size_t)tl * kRowBytes + c * 16) =
            *reinterpret_cast<const uint4*>(sh.stage + tl * 272 + c * 16);
      }
      named_bar_sync(1, kConsumers);
      stage_down_rows<1, (N - 128) / 8, N>(acc[0], cs, sh.stage, q, lane);
      named_bar_sync(1, kConsumers);
      if (ctid == 0) enqueue_job(sh.q, y + (size_t)128 * kRowBytes, nullptr, 1, N - 128);
    } else {
      stage_down_rows<0, N / 8, N>(acc[0], cs, sh.stage, q, lane);
      named_bar_sync(1, kConsumers);
      if (ctid == 0) enqueue_job(sh.q, y, nullptr, 1, N);
    }
  }
}

template <int kScaleFormat>
__global__ void __launch_bounds__(kThreads, 1) experts_kernel(const Params p) {
  const uint32_t raw = smem_u32(smem_raw);
  unsigned char* base = smem_raw + (((raw + 1023) & ~1023u) - raw);
  uint64_t* bars = reinterpret_cast<uint64_t*>(base);
  volatile int* items = reinterpret_cast<volatile int*>(base + kOffItems);
  uint32_t* lut = reinterpret_cast<uint32_t*>(base + kOffLut);
  Shared sh;
  sh.bars = bars;
  sh.lut = lut;
  sh.wring = base + kOffW;
  sh.xring = base + kOffX;
  sh.stage = base + kOffStage;
  sh.q.published = reinterpret_cast<volatile int*>(base + kOffPub);
  sh.q.enqueued = reinterpret_cast<volatile int*>(base + kOffPub + 4);
  sh.q.read = reinterpret_cast<volatile int*>(base + kOffPub + 8);
  sh.q.jobs = reinterpret_cast<volatile long long*>(base + kOffJobs);
  sh.abort_at = smem_u32(base + kOffAbort);
  const int tid = threadIdx.x;
  if (tid == 0) {
    *sh.q.published = 0;
    *sh.q.enqueued = 0;
    *sh.q.read = 0;
    *reinterpret_cast<int**>(base + kOffAbort) = p.abort;
    for (int s = 0; s < kWSlots; ++s) {
      mbar_init(bars + kBarWFull + s, 1);
      mbar_init(bars + kBarWEmpty + s, kConsumers);
    }
    for (int s = 0; s < kXSlots; ++s) {
      mbar_init(bars + kBarXFull + s, 1);
      mbar_init(bars + kBarXEmpty + s, kConsumers);
    }
    for (int s = 0; s < 2; ++s) {
      mbar_init(bars + kBarIFull + s, 1);
      mbar_init(bars + kBarIEmpty + s, kConsumers + 1);  // + the activation producer
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (kScaleFormat == kScaleTable) {
    for (int i = tid; i < 256; i += kThreads) lut[i] = e4m3_lut_entry(i);
  }
  __syncthreads();
  const int ntiles = *p.num_tiles;
  const int n1 = ntiles * kTilesA, nitems = n1 + ntiles * kTilesB;
  if (tid < kThreads - kConsumers) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (tid == 0)
      weight_producer<kScaleFormat>(p, bars, items, sh.wring, nitems, n1, sh.abort_at);
    else if (tid >= 32 && tid < 64)
      publisher(sh.q, sh.stage);
    else if (tid == 64)
      x_producer(p, bars, items, sh.xring, nitems, n1, sh.abort_at);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int ctid = tid - (kThreads - kConsumers);
  Ring ring{0, 0, 0, 0};
  int k = 0;
  uint32_t iph = 0;
  while (true) {
    wait_item(bars + kBarIFull + k, iph);
    const int item = items[k];
    named_bar_sync(1, kConsumers);
    mbar_arrive(bars + kBarIEmpty + k);
    if (item >= nitems) {
      if (ctid == 0) st_release_cta(sh.q.published, -(*sh.q.enqueued + 1));  // the publisher drains and exits
      break;
    }
    k ^= 1;
    if (k == 0) iph ^= 1;
    const ItemInfo it = item_info(item, n1);
    const int4 ti = p.tiles[it.tile];
    switch (ti.z) {
      case 32:
        consume<32, kScaleFormat>(p, sh, ring, ti.x, ti.y, it.tile, it.nt, it.down);
        break;
      case 64:
        consume<64, kScaleFormat>(p, sh, ring, ti.x, ti.y, it.tile, it.nt, it.down);
        break;
      case 128:
        consume<128, kScaleFormat>(p, sh, ring, ti.x, ti.y, it.tile, it.nt, it.down);
        break;
      case 160:
        consume<160, kScaleFormat>(p, sh, ring, ti.x, ti.y, it.tile, it.nt, it.down);
        break;
      case 192:
        consume<192, kScaleFormat>(p, sh, ring, ti.x, ti.y, it.tile, it.nt, it.down);
        break;
      default:
        consume<256, kScaleFormat>(p, sh, ring, ti.x, ti.y, it.tile, it.nt, it.down);
        break;
    }
  }
}

// Workspace carve-up for num_tokens tokens (bytes; every part 256-byte aligned).
struct Layout {
  int64_t rows, blocks, max_tiles;
  int64_t xt, inter, rrow, blockcnt, blockoff, exp_off, exp_cnt, tiles, num_tiles, item_counter, done, total;
};
inline Layout layout(int64_t num_tokens) {
  Layout l{};
  l.rows = num_tokens * TOPK + MAX_LOCAL_EXPERTS * 256;  // every route local, plus each expert's tile padding
  l.blocks = (num_tokens + kTokensPerBlock - 1) / kTokensPerBlock;
  l.max_tiles = num_tokens * TOPK / 256 + MAX_LOCAL_EXPERTS + 1;
  int64_t off = 0;
  auto take = [&](int64_t bytes) {
    const int64_t at = off;
    off += (bytes + 255) / 256 * 256;
    return at;
  };
  l.xt = take(l.rows * kRowBytes);
  l.inter = take(l.rows * kRowBytes);
  l.rrow = take(num_tokens * TOPK * 4);
  l.blockcnt = take(MAX_LOCAL_EXPERTS * l.blocks * 4);
  l.blockoff = take(MAX_LOCAL_EXPERTS * l.blocks * 4);
  l.exp_off = take(MAX_LOCAL_EXPERTS * 4);
  l.exp_cnt = take(MAX_LOCAL_EXPERTS * 4);
  l.tiles = take(l.max_tiles * 16);
  l.num_tiles = take(4);
  l.item_counter = take(8);  // the item queue, then this call's abort word
  l.done = take(l.max_tiles * 4);
  l.total = off;
  return l;
}

}  // namespace prefill

}  // namespace muse_spark_wgs

/**
 * \brief Launcher of the prefill expert kernels (see the file comment).
 *
 * \tparam kScaleFormat Block-scale format of `scales_a` and `scales_b` (see MuseSparkWgsMoe).
 */
template <int kScaleFormat>
struct MuseSparkWgsPrefillMoe {
  static_assert(kScaleFormat >= muse_spark_wgs::kScaleSixBit && kScaleFormat <= muse_spark_wgs::kScaleTable);

  /// \brief Bytes of the workspace `run` needs for `num_tokens` tokens; it needs no initialization.
  static int64_t workspace_bytes(int64_t num_tokens) {
    return muse_spark_wgs::prefill::layout(num_tokens).total;
  }

  /**
   * \param codes_a       Gate/up codes in the kernel layout, uint8 [E, 2 * 4096 * 4096 / 2].
   * \param scales_a      Gate/up block scales in the kernel layout (see MuseSparkWgsMoe).
   * \param codes_b       Down codes in the kernel layout, uint8 [E, 4096 * 4096 / 2].
   * \param scales_b      Down block scales in the kernel layout.
   * \param gs_a          Per-expert gate global scale, fp32 [E]; it also scales up.
   * \param gs_b          Per-expert down global scale, fp32 [E].
   * \param norm_w        Post-expert RMSNorm weight as applied (weight first), bf16 [4096].
   * \param x             Normalized expert input, bf16 [M, 4096], 1 <= M <= 16384.
   * \param topk_ids      Global expert ids, int32 [M, 8]; ids outside [expert_offset, expert_offset + E) are skipped.
   * \param topk_weights  Routing weights, fp32 [M, 8].
   * \param out           Weighted sum of this GPU's routes, bf16 [M, 4096]; rows without a local route are zero.
   * \param workspace     uint8 [workspace_bytes(M)], any contents; used by this call only.
   * \param abort_word    int32 [1], zeroed once by the caller: a call that gave up a wait (hang protection, see
   *                      moe_wgs.cuh) sets it and leaves `out` garbage; the kernels never clear it. Each call's waits
   *                      use their own word in the workspace, so a give-up does not make later calls give up.
   * \param expert_offset Global id of local expert 0.
   * \param norm_eps      Post-expert RMSNorm epsilon.
   */
  static void
  run(tvm::ffi::TensorView codes_a,
      tvm::ffi::TensorView scales_a,
      tvm::ffi::TensorView codes_b,
      tvm::ffi::TensorView scales_b,
      tvm::ffi::TensorView gs_a,
      tvm::ffi::TensorView gs_b,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView workspace,
      tvm::ffi::TensorView abort_word,
      int64_t expert_offset,
      double norm_eps) {
    using namespace host;
    using namespace muse_spark_wgs;
    namespace pf = muse_spark_wgs::prefill;
    constexpr int64_t kStageScales = stage_scale_bytes(kScaleFormat);
    constexpr int64_t kCodesA = 2LL * ID * HD / 2, kScalesA = (2LL * ID / 256) * (HD / 256) * kStageScales;
    constexpr int64_t kCodesB = 1LL * HD * ID / 2, kScalesB = (1LL * HD / 256) * (ID / 256) * kStageScales;

    auto M = SymbolicSize{"num_tokens"};
    auto E = SymbolicSize{"num_local_experts"};
    auto W = SymbolicSize{"workspace_bytes"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, HD}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x).verify(out);
    TensorMatcher({M, TOPK}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({M, TOPK}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
    TensorMatcher({E, kCodesA}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(codes_a);
    TensorMatcher({E, kScalesA}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(scales_a);
    TensorMatcher({E, kCodesB}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(codes_b);
    TensorMatcher({E, kScalesB}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(scales_b);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(gs_a).verify(gs_b);
    TensorMatcher({HD}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(norm_w);
    TensorMatcher({W}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(256).verify(workspace);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(abort_word);

    const int64_t num_tokens = M.unwrap();
    const int64_t num_experts = E.unwrap();
    CHECK_HOST(num_tokens >= 1 && num_tokens <= pf::kMaxTokens)
        << "muse_spark_wgs prefill: num_tokens must be in [1, " << pf::kMaxTokens << "], got " << num_tokens;
    CHECK_HOST(num_experts <= MAX_LOCAL_EXPERTS)
        << "muse_spark_wgs prefill: at most " << MAX_LOCAL_EXPERTS << " local experts, got " << num_experts;
    const pf::Layout l = pf::layout(num_tokens);
    CHECK_HOST(W.unwrap() >= l.total) << "muse_spark_wgs prefill: workspace needs " << l.total << " bytes";
    const DLDevice device = device_.unwrap();

    auto* ws = static_cast<unsigned char*>(workspace.data_ptr());
    auto* ids = static_cast<const int*>(topk_ids.data_ptr());
    auto* blockcnt = reinterpret_cast<int*>(ws + l.blockcnt);
    auto* blockoff = reinterpret_cast<int*>(ws + l.blockoff);
    auto* exp_off = reinterpret_cast<int*>(ws + l.exp_off);
    auto* exp_cnt = reinterpret_cast<int*>(ws + l.exp_cnt);
    auto* rrow = reinterpret_cast<int*>(ws + l.rrow);
    const int lo = static_cast<int>(expert_offset), nloc = static_cast<int>(num_experts);
    const int blocks = static_cast<int>(l.blocks), max_tiles = static_cast<int>(l.max_tiles);

    pf::Params p{};
    p.codes_a = static_cast<const unsigned char*>(codes_a.data_ptr());
    p.scales_a = static_cast<const unsigned char*>(scales_a.data_ptr());
    p.codes_b = static_cast<const unsigned char*>(codes_b.data_ptr());
    p.scales_b = static_cast<const unsigned char*>(scales_b.data_ptr());
    p.gs_a = static_cast<const float*>(gs_a.data_ptr());
    p.gs_b = static_cast<const float*>(gs_b.data_ptr());
    p.tiles = reinterpret_cast<const int4*>(ws + l.tiles);
    p.num_tiles = reinterpret_cast<const int*>(ws + l.num_tiles);
    p.xt = ws + l.xt;
    p.inter = ws + l.inter;
    p.item_counter = reinterpret_cast<int*>(ws + l.item_counter);
    p.done = reinterpret_cast<int*>(ws + l.done);
    p.abort = p.item_counter + 1;
    p.zero = 0;

    LaunchKernel(blocks, pf::kRoutesPerBlock, device)(
        pf::count_kernel, ids, static_cast<int>(num_tokens * TOPK), lo, nloc, blockcnt, blocks);
    LaunchKernel(1, 1024, device)(
        pf::plan_kernel,
        blockcnt,
        blockoff,
        blocks,
        exp_off,
        exp_cnt,
        reinterpret_cast<int4*>(ws + l.tiles),
        reinterpret_cast<int*>(ws + l.num_tiles),
        p.done,
        max_tiles,
        p.item_counter);
    LaunchKernel(blocks, 256, device)(
        pf::gather_kernel,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        ids,
        static_cast<int>(num_tokens),
        lo,
        nloc,
        blockoff,
        blocks,
        exp_off,
        exp_cnt,
        rrow,
        p.xt);
    const auto kernel = pf::experts_kernel<kScaleFormat>;
    static bool smem_configured[64] = {};
    const bool cacheable = device.device_id >= 0 && device.device_id < 64;
    if (!cacheable || !smem_configured[device.device_id]) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pf::kSmemBytes));
      if (cacheable) smem_configured[device.device_id] = true;
    }
    // The CTAs only wait on items that running CTAs took earlier from the queue, so they need not be co-resident.
    const auto grid = static_cast<int>(runtime::get_sm_count(device.device_id));
    LaunchKernel(grid, pf::kThreads, device, pf::kSmemBytes)(kernel, p);
    LaunchKernel(static_cast<int>(num_tokens), 256, device)(
        pf::combine_kernel,
        reinterpret_cast<const __nv_bfloat16*>(p.xt),
        rrow,
        static_cast<const float*>(topk_weights.data_ptr()),
        static_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        static_cast<float>(norm_eps),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        p.abort,
        static_cast<int*>(abort_word.data_ptr()));
  }
};

}  // namespace sglang
