// Small-batch MoE over NVFP4 experts packed for Marlin (W4A16: BF16 activations).
//
// Decode and speculative-verify steps route a few tokens to each expert, so the expert GEMMs are
// bound by streaming the 4-bit weights. These kernels read the tensors that
// prepare_moe_nvfp4_layer_for_marlin produces (no extra weight memory; Marlin keeps prefill) and
// decode and round exactly as the Marlin kernel does (gemm/marlin/dequant.h and its epilogue).
//
// Marlin's repack stores each 16 (k) x 64 (n) tile as 32 lanes x 16 bytes; word j of lane
// (g = lane / 4, t = lane % 4) holds rows 16 j + g and 16 j + g + 8 at k = 2t, 2t+1, 2t+8, 2t+9,
// which is an m16n8k16 A fragment. So the weights are the MMA A operand and up to 8 tokens its B.
// A CTA owns one 64-row output tile (gemm2) or one gate/up tile pair (gemm1) of one routed item
// (an expert and up to 8 * NB of its tokens); its 4 warps split K and reduce in shared memory.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <utility>

namespace nvfp4_marlin_moe {

constexpr int kWarps = 4;  // warps per CTA, splitting K
constexpr int kThreads = kWarps * 32;
constexpr int kTileN = 64;  // rows per Marlin tile
constexpr int kTileK = 16;  // k per Marlin tile, also the NVFP4 scale group

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Marlin's FP4 (E2M1) -> BF16 decode (dequant<nv_bfloat162, kFE2M1f, true>): the nibbles at bits
// 8-11 / 24-27 become `lo`, those at 12-15 / 28-31 become `hi`, each scaled by 2^-126; the global
// scale carries the 2^126 (nvfp4_marlin_process_global_scale).
__device__ __forceinline__ void fp4_to_bf16x2(uint32_t q, uint32_t& lo, uint32_t& hi) {
  hi = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
  q <<= 4;
  lo = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
}

// Marlin's scale decode (dequant_fp8_scales<nv_bfloat162, kFE4M3fn>) of 4 processed scale bytes:
// lo = (byte 0, byte 2), hi = (byte 1, byte 3), each the block scale times 2^7.
__device__ __forceinline__ void scales_to_bf16x2(uint32_t q, uint32_t& lo, uint32_t& hi) {
  hi = ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4);
  q <<= 8;
  lo = ((q & 0x80008000u) >> 1) | ((q & 0x7F007F00u) >> 4);
}

__device__ __forceinline__ uint32_t hmul_bf16x2(uint32_t a, __nv_bfloat162 s) {
  __nv_bfloat162 v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), s);
  return *reinterpret_cast<uint32_t*>(&v);
}

// One Marlin word and its (row g, row g + 8) scale pair -> the scaled m16n8k16 A fragment.
// Rows g are Marlin's frag_b0 (word << 8), rows g + 8 its frag_b1 (the word itself).
__device__ __forceinline__ void a_fragment(uint32_t q, uint32_t scale_pair, uint32_t (&a)[4]) {
  uint32_t g_lo, g_hi, h_lo, h_hi;
  fp4_to_bf16x2(q << 8, g_lo, g_hi);
  fp4_to_bf16x2(q, h_lo, h_hi);
  const __nv_bfloat162 s = *reinterpret_cast<__nv_bfloat162*>(&scale_pair);
  const __nv_bfloat162 s_g = __low2bfloat162(s), s_h = __high2bfloat162(s);
  a[0] = hmul_bf16x2(g_lo, s_g);  // row g,     k 2t, 2t+1
  a[1] = hmul_bf16x2(h_lo, s_h);  // row g + 8, k 2t, 2t+1
  a[2] = hmul_bf16x2(g_hi, s_g);  // row g,     k 2t+8, 2t+9
  a[3] = hmul_bf16x2(h_hi, s_h);  // row g + 8, k 2t+8, 2t+9
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t word(const uint4& v, int j) {
  return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

// Activation order: in each group of 32 k, lane t's 16 bytes hold the B fragments of both
// k-tiles: k = 2t, 2t+1, 2t+8, 2t+9, 16+2t, 17+2t, 24+2t, 25+2t.
__device__ __forceinline__ int permuted_k(int k) {
  const int r = k & 15;
  return (k & ~31) + 8 * ((r & 7) >> 1) + 4 * ((k >> 4) & 1) + 2 * (r >> 3) + (r & 1);
}

// Weight words and scale bytes of U pairs of k-tiles, from pair p on (nothing past n_pairs).
template <int NT, int U>
__device__ __forceinline__ void load_pairs(
    const uint8_t* const (&w)[NT],
    size_t w_stride,
    const uint8_t* const (&s)[NT],
    size_t s_stride,
    int p,
    int n_pairs,
    uint4 (&wq)[U][NT][2],
    uint2 (&sq)[U][NT][2]) {
  if (p >= n_pairs) return;
#pragma unroll
  for (int u = 0; u < U; ++u)
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const size_t kt = 2 * (p + u) + h;
        wq[u][i][h] = __ldcs(reinterpret_cast<const uint4*>(w[i] + kt * w_stride));
        sq[u][i][h] = __ldg(reinterpret_cast<const uint2*>(s[i] + kt * s_stride));
      }
}

// MMAs of U pairs of k-tiles, from pair p on, for NT tiles and NB blocks of 8 tokens.
template <int NT, int NB, int U>
__device__ __forceinline__ void mma_pairs(
    const __nv_bfloat16* const (&b)[NB],
    int p,
    int valid,
    const uint4 (&wq)[U][NT][2],
    const uint2 (&sq)[U][NT][2],
    float (&acc)[NT][4][NB][4]) {
#pragma unroll
  for (int u = 0; u < U; ++u) {
    uint4 xv[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
      xv[nb] = *reinterpret_cast<const uint4*>(b[nb] + (p + u) * 32);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        uint32_t sc[4];
        scales_to_bf16x2(sq[u][i][h].x, sc[0], sc[1]);
        scales_to_bf16x2(sq[u][i][h].y, sc[2], sc[3]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t a[4];
          a_fragment(word(wq[u][i][h], j), sc[j], a);
#pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            if (nb * 8 < valid) {  // warp-uniform: skip token blocks past the item's tokens
              mma_bf16(acc[i][j][nb], a, h ? xv[nb].z : xv[nb].x, h ? xv[nb].w : xv[nb].y);
            }
          }
        }
      }
    }
  }
}

// One warp's share of K for NT Marlin tiles and NB blocks of 8 tokens. w[i] / s[i]: this lane's
// weight chunk / scale bytes of tile i at the warp's first k-tile; k-tiles are w_stride / s_stride
// bytes apart. b[nb]: this lane's activation chunk for token block nb at that k. n_pairs (pairs of
// k-tiles) must be a multiple of 2 U. WAIT: wait for the previous kernel after the first weight
// loads are issued (weights are static, only the activations come from it).
template <int NT, int NB, int U, bool WAIT>
__device__ __forceinline__ void warp_mma(
    const uint8_t* const (&w)[NT],
    size_t w_stride,
    const uint8_t* const (&s)[NT],
    size_t s_stride,
    const __nv_bfloat16* const (&b)[NB],
    int n_pairs,
    int valid,
    float (&acc)[NT][4][NB][4]) {
  // Two register sets: one is in flight while the other feeds the MMAs.
  uint4 wq0[U][NT][2], wq1[U][NT][2];
  uint2 sq0[U][NT][2], sq1[U][NT][2];
  load_pairs<NT, U>(w, w_stride, s, s_stride, 0, n_pairs, wq0, sq0);
  if constexpr (WAIT) pdl_wait();
  for (int p = 0; p < n_pairs; p += 2 * U) {
    load_pairs<NT, U>(w, w_stride, s, s_stride, p + U, n_pairs, wq1, sq1);
    mma_pairs<NT, NB, U>(b, p, valid, wq0, sq0, acc);
    load_pairs<NT, U>(w, w_stride, s, s_stride, p + 2 * U, n_pairs, wq0, sq0);
    mma_pairs<NT, NB, U>(b, p + U, valid, wq1, sq1, acc);
  }
}

// Routed item: expert e (bits 0-15) and its token chunk (bits 16-31) of 8 * NB tokens.
struct Item {
  int expert, valid;
  const int* list;
};

__device__ __forceinline__ Item load_item(
    const int* __restrict__ items,
    int item_idx,
    const int* __restrict__ counts,
    const int* __restrict__ lists,
    int cap,
    int tb) {
  const int item = items[item_idx];
  Item it;
  it.expert = item & 0xFFFF;
  const int chunk = item >> 16;
  it.valid = min(tb, counts[it.expert] - chunk * tb);
  it.list = lists + it.expert * cap + chunk * tb;
  return it;
}

// Routes the local slots (block 0) and writes the activations in permuted order (other blocks).
// ids: [n_slots] local expert per (token, k) slot, -1 if the expert is not on this rank.
__global__ void prep_kernel(
    const int* __restrict__ ids,
    int n_slots,
    int num_experts,
    int cap,
    int tb,
    int* __restrict__ counts,
    int* __restrict__ lists,
    int* __restrict__ items,
    int* __restrict__ n_items,
    const uint32_t* __restrict__ x,
    uint4* __restrict__ xp,
    int num_tokens,
    int K) {
  pdl_trigger();  // gemm1 waits for this grid before reading anything it writes
  if (blockIdx.x == 0) {
    __shared__ int cnt[1024];
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x)
      cnt[e] = 0;
    __syncthreads();
    for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
      const int e = ids[s];
      if (e >= 0 && e < num_experts) lists[e * cap + atomicAdd(&cnt[e], 1)] = s;
    }
    __syncthreads();
    if (num_experts <= 32) {
      if (threadIdx.x < 32) {  // lane e places expert e's chunks after those of experts 0..e-1
        const int lane = threadIdx.x;
        const int c = lane < num_experts ? cnt[lane] : 0;
        if (lane < num_experts) counts[lane] = c;
        const int n_chunks = (c + tb - 1) / tb;
        int before = n_chunks;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {  // inclusive prefix sum
          const int v = __shfl_up_sync(0xFFFFFFFFu, before, o);
          if (lane >= o) before += v;
        }
        before -= n_chunks;
        for (int k = 0; k < n_chunks; ++k)
          items[before + k] = lane | (k << 16);
        const int total = __shfl_sync(0xFFFFFFFFu, before + n_chunks, 31);
        if (lane == 0) *n_items = total;
      }
    } else if (threadIdx.x == 0) {
      int n = 0;
      for (int e = 0; e < num_experts; ++e) {
        const int c = cnt[e];
        counts[e] = c;
        for (int k = 0; k * tb < c; ++k)
          items[n++] = e | (k << 16);
      }
      *n_items = n;
    }
    return;
  }
  // xp chunk i (8 values): row i / (K / 8); lane t = i % 4 of k-group (i % (K / 8)) / 4.
  const int chunks = num_tokens * (K / 8);
  for (int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x; i < chunks; i += (gridDim.x - 1) * blockDim.x) {
    const int row = i / (K / 8), c = i % (K / 8);
    const int base = (row * K + (c >> 2) * 32 + 2 * (c & 3)) >> 1;  // in 32-bit pairs
    xp[i] = make_uint4(x[base], x[base + 4], x[base + 8], x[base + 12]);
  }
}

// Marlin's epilogue rounding: the FP32 sum to BF16, then times the BF16 global scale in BF16.
__device__ __forceinline__ __nv_bfloat162 marlin_round(float c0, float c1, __nv_bfloat162 global_scale) {
  return __hmul2(__floats2bfloat162_rn(c0, c1), global_scale);
}

// gemm1 + SwiGLU: unit = (gate/up tile pair p, item). act[slot][permuted_k(c)] = silu(gate) * up
// for intermediate column c, rounded as Marlin's gemm1 and SGLang's silu_and_mul round it.
template <int NB, int U>
__global__ void __launch_bounds__(kThreads) gemm1_kernel(
    const __nv_bfloat16* __restrict__ xp,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sf,
    const __nv_bfloat16* __restrict__ global_scale,
    const int* __restrict__ counts,
    const int* __restrict__ lists,
    const int* __restrict__ items,
    const int* __restrict__ n_items_ptr,
    __nv_bfloat16* __restrict__ act,
    int K,
    int I,
    int cap,
    int top_k) {
  constexpr int TB = NB * 8;
  __shared__ float red[kWarps][2][4][NB][4][32];
  pdl_wait();  // routing and xp come from prep_kernel
  const int n_items = *n_items_ptr;
  const int n_tiles = I / kTileN, N = 2 * I;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int kt_per_warp = K / kTileK / kWarps, kt0 = warp * kt_per_warp;
  for (int unit = blockIdx.x; unit < n_items * n_tiles; unit += gridDim.x) {
    const int tile = unit / n_items;
    const Item it = load_item(items, unit % n_items, counts, lists, cap, TB);
    const uint8_t* we = w + (size_t)it.expert * K * N / 2 + (size_t)kt0 * N * 8 + lane * 16;
    const uint8_t* se = sf + (size_t)it.expert * (K / kTileK) * N + (size_t)kt0 * N + g * 8;
    const uint8_t* wt[2] = {we + tile * 512, we + (tile + n_tiles) * 512};  // gate, up
    const uint8_t* st[2] = {se + tile * kTileN, se + (tile + n_tiles) * kTileN};
    const __nv_bfloat16* bp[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int r = nb * 8 + g;  // rows past the item reuse token 0; their columns are discarded
      bp[nb] = xp + (size_t)(it.list[r < it.valid ? r : 0] / top_k) * K + kt0 * kTileK + 8 * t;
    }
    float acc[2][4][NB][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
          acc[i][j][nb][0] = acc[i][j][nb][1] = acc[i][j][nb][2] = acc[i][j][nb][3] = 0.f;
    warp_mma<2, NB, U, false>(wt, (size_t)N * 8, st, (size_t)N, bp, kt_per_warp / 2, it.valid, acc);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
          for (int c = 0; c < 4; ++c)
            red[warp][i][j][nb][c][lane] = acc[i][j][nb][c];
    __syncthreads();
    // Warp j finishes rows 16 j .. 16 j + 15 of both tiles.
    const int j = warp;
    const __nv_bfloat162 gs = __bfloat162bfloat162(global_scale[it.expert]);
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {  // c0, c1: row g; c2, c3: row g + 8
        float gate[2], up[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          gate[h] = up[h] = 0.f;
#pragma unroll
          for (int ws = 0; ws < kWarps; ++ws) {
            gate[h] += red[ws][0][j][nb][2 * hh + h][lane];
            up[h] += red[ws][1][j][nb][2 * hh + h][lane];
          }
        }
        const float2 gate_r = __bfloat1622float2(marlin_round(gate[0], gate[1], gs));
        const float2 up_r = __bfloat1622float2(marlin_round(up[0], up[1], gs));
        const int col = permuted_k(tile * kTileN + 16 * j + 8 * hh + g);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = nb * 8 + 2 * t + h;
          if (r < it.valid) {
            const float gv = h ? gate_r.y : gate_r.x, uv = h ? up_r.y : up_r.x;
            act[(size_t)it.list[r] * I + col] = __float2bfloat16_rn(gv / (1.f + __expf(-gv)) * uv);
          }
        }
      }
    }
    __syncthreads();  // red is reused by the next unit
  }
  pdl_trigger();
}

// gemm2: unit = (output tile of 64 rows, item). y[slot][n] in BF16, rounded as Marlin's gemm2.
template <int NB, int U>
__global__ void __launch_bounds__(kThreads) gemm2_kernel(
    const __nv_bfloat16* __restrict__ act,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sf,
    const __nv_bfloat16* __restrict__ global_scale,
    const int* __restrict__ counts,
    const int* __restrict__ lists,
    const int* __restrict__ items,
    const int* __restrict__ n_items_ptr,
    __nv_bfloat16* __restrict__ y,
    int K,
    int H,
    int cap) {
  constexpr int TB = NB * 8;
  __shared__ float red[kWarps][4][NB][4][32];
  // Only prep_kernel's outputs are read before pdl_wait: every gemm1 CTA waited for prep_kernel
  // before it triggered or exited, so prep_kernel has finished once this grid can start.
  const int n_items = *n_items_ptr;
  const int n_tiles = H / kTileN;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
  const int kt_per_warp = K / kTileK / kWarps, kt0 = warp * kt_per_warp;
  for (int unit = blockIdx.x; unit < n_items * n_tiles; unit += gridDim.x) {
    const int tile = unit / n_items;
    const Item it = load_item(items, unit % n_items, counts, lists, cap, TB);
    const uint8_t* wt[1] = {w + (size_t)it.expert * K * H / 2 + (size_t)kt0 * H * 8 + tile * 512 + lane * 16};
    const uint8_t* st[1] = {sf + (size_t)it.expert * (K / kTileK) * H + (size_t)kt0 * H + tile * kTileN + g * 8};
    const __nv_bfloat16* bp[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int r = nb * 8 + g;
      bp[nb] = act + (size_t)it.list[r < it.valid ? r : 0] * K + kt0 * kTileK + 8 * t;
    }
    float acc[1][4][NB][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
        acc[0][j][nb][0] = acc[0][j][nb][1] = acc[0][j][nb][2] = acc[0][j][nb][3] = 0.f;
    warp_mma<1, NB, U, true>(wt, (size_t)H * 8, st, (size_t)H, bp, kt_per_warp / 2, it.valid, acc);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int c = 0; c < 4; ++c)
          red[warp][j][nb][c][lane] = acc[0][j][nb][c];
    __syncthreads();
    const int j = warp;
    const __nv_bfloat162 gs = __bfloat162bfloat162(global_scale[it.expert]);
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        float v[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          v[h] = 0.f;
#pragma unroll
          for (int ws = 0; ws < kWarps; ++ws)
            v[h] += red[ws][j][nb][2 * hh + h][lane];
        }
        const __nv_bfloat162 out = marlin_round(v[0], v[1], gs);
        const int n = tile * kTileN + 16 * j + 8 * hh + g;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = nb * 8 + 2 * t + h;
          if (r < it.valid) y[(size_t)it.list[r] * H + n] = h ? __high2bfloat16(out) : __low2bfloat16(out);
        }
      }
    }
    __syncthreads();
  }
  pdl_trigger();
}

template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), int grid, cudaStream_t stream, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
}

template <typename Kernel>
int resident_ctas(Kernel kernel) {
  int device = 0, sms = 0, per_sm = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, 0));
  return sms * (per_sm > 0 ? per_sm : 1);
}

// Resident CTAs per launch, queried once outside CUDA graph capture (see warmup()).
template <int NB, int U1, int U2>
std::pair<int, int> grid_limits() {
  static const std::pair<int, int> limits{resident_ctas(gemm1_kernel<NB, U1>), resident_ctas(gemm2_kernel<NB, U2>)};
  return limits;
}

template <int NB, int U1, int U2>
void run(
    const torch::Tensor& x,
    const torch::Tensor& ids,
    const torch::Tensor& w13,
    const torch::Tensor& s13,
    const torch::Tensor& gs13,
    const torch::Tensor& w2,
    const torch::Tensor& s2,
    const torch::Tensor& gs2,
    torch::Tensor& out,
    int num_experts,
    int I) {
  const int num_tokens = x.size(0), K = x.size(1), top_k = ids.size(1), H = out.size(2);
  const int n_slots = num_tokens * top_k, cap = num_tokens, tb = NB * 8;
  const int max_items = std::min(num_experts, n_slots) + n_slots / tb;
  auto opts = x.options().dtype(torch::kInt32);
  auto counts = torch::empty({num_experts}, opts);
  auto lists = torch::empty({(int64_t)num_experts * cap}, opts);
  auto items = torch::empty({max_items}, opts);
  auto n_items = torch::empty({1}, opts);
  auto xp = torch::empty_like(x);
  auto act = torch::empty({(int64_t)n_slots, I}, x.options());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = at::cuda::getCurrentDeviceProperties()->major >= 9;

  const int prep_blocks = 1 + std::min(64, (num_tokens * (K / 8) + kThreads - 1) / kThreads);
  launch(
      prep_kernel,
      prep_blocks,
      stream,
      false,
      ids.data_ptr<int>(),
      n_slots,
      num_experts,
      cap,
      tb,
      counts.data_ptr<int>(),
      lists.data_ptr<int>(),
      items.data_ptr<int>(),
      n_items.data_ptr<int>(),
      reinterpret_cast<const uint32_t*>(x.data_ptr()),
      reinterpret_cast<uint4*>(xp.data_ptr()),
      num_tokens,
      K);

  const auto [resident1, resident2] = grid_limits<NB, U1, U2>();
  launch(
      gemm1_kernel<NB, U1>,
      std::min(resident1, max_items * (I / kTileN)),
      stream,
      pdl,
      reinterpret_cast<const __nv_bfloat16*>(xp.data_ptr()),
      reinterpret_cast<const uint8_t*>(w13.data_ptr()),
      reinterpret_cast<const uint8_t*>(s13.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(gs13.data_ptr()),
      counts.data_ptr<int>(),
      lists.data_ptr<int>(),
      items.data_ptr<int>(),
      n_items.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(act.data_ptr()),
      K,
      I,
      cap,
      top_k);
  launch(
      gemm2_kernel<NB, U2>,
      std::min(resident2, max_items * (H / kTileN)),
      stream,
      pdl,
      reinterpret_cast<const __nv_bfloat16*>(act.data_ptr()),
      reinterpret_cast<const uint8_t*>(w2.data_ptr()),
      reinterpret_cast<const uint8_t*>(s2.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(gs2.data_ptr()),
      counts.data_ptr<int>(),
      lists.data_ptr<int>(),
      items.data_ptr<int>(),
      n_items.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      I,
      H,
      cap);
}

}  // namespace nvfp4_marlin_moe

// x: [T, K] bf16 (expert input); ids: [T, top_k] int32 local expert ids (-1: not on this rank);
// w13 / s13 / gs13 and w2 / s2 / gs2: the Marlin-prepared NVFP4 expert weights, block scales and
// global scales; out: [T, top_k, H] bf16, written for the local slots only. block_tokens: 8 or 16
// tokens per routed item.
void nvfp4_marlin_moe_small_batch(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor w13,
    torch::Tensor s13,
    torch::Tensor gs13,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor gs2,
    torch::Tensor out,
    int64_t num_experts,
    int64_t intermediate_size,
    int64_t block_tokens) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.dim() == 2 && ids.size(0) == x.size(0) && ids.is_contiguous());
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 3 && out.is_contiguous());
  TORCH_CHECK(out.size(0) == x.size(0) && out.size(1) == ids.size(1));
  TORCH_CHECK(gs13.scalar_type() == at::kBFloat16 && gs2.scalar_type() == at::kBFloat16);
  TORCH_CHECK(num_experts >= 1 && num_experts <= 1024);
  for (const auto* t : {&w13, &s13, &gs13, &w2, &s2, &gs2})
    TORCH_CHECK(t->is_cuda() && t->is_contiguous());
  const int64_t E = num_experts, K = x.size(1), I = intermediate_size, H = out.size(2);
  TORCH_CHECK(K % 1024 == 0 && I % 1024 == 0 && H % 64 == 0, "unsupported expert shape");
  TORCH_CHECK(w13.nbytes() == E * K * I && s13.nbytes() == E * (K / 16) * 2 * I && gs13.numel() == E);
  TORCH_CHECK(w2.nbytes() == E * I * H / 2 && s2.nbytes() == E * (I / 16) * H && gs2.numel() == E);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  if (x.size(0) == 0) return;
  if (block_tokens == 8) {
    nvfp4_marlin_moe::run<1, 2, 4>(x, ids, w13, s13, gs13, w2, s2, gs2, out, E, I);
  } else {
    TORCH_CHECK(block_tokens == 16, "block_tokens must be 8 or 16");
    nvfp4_marlin_moe::run<2, 1, 2>(x, ids, w13, s13, gs13, w2, s2, gs2, out, E, I);
  }
}

namespace nvfp4_marlin_moe {

constexpr int kDequantKTiles = 8;  // k-tiles (128 k) per CTA, one per warp
constexpr int kDequantPad = 8;     // bf16 row padding: rows land 4 banks apart

// Rows [n0, n0 + gridDim.y * 64) of every expert's Marlin-packed weight -> row-major BF16
// out[e][n - n0][k], each value exactly the one Marlin's MMA consumes, times 2^64 (exact: a
// power of two) to keep the products of the following BF16 GEMM clear of FP32 subnormals.
__global__ void __launch_bounds__(kDequantKTiles * 32) dequant_kernel(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, __nv_bfloat16* __restrict__ out, int K, int N, int n0) {
  __shared__ __align__(16) __nv_bfloat16 tile[kTileN][kDequantKTiles * kTileK + kDequantPad];
  const int e = blockIdx.z, nt = n0 / kTileN + blockIdx.y, kt0 = blockIdx.x * kDequantKTiles;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int kt = kt0 + warp;
  const uint8_t* we = w + (size_t)e * K * N / 2;
  const uint8_t* se = s + (size_t)e * (K / kTileK) * N;
  const uint4 q = __ldcs(reinterpret_cast<const uint4*>(we + (size_t)kt * N * 8 + (size_t)nt * 512 + lane * 16));
  const uint2 sq = __ldg(reinterpret_cast<const uint2*>(se + (size_t)kt * N + nt * kTileN + 8 * g));
  uint32_t sc[4];
  scales_to_bf16x2(sq.x, sc[0], sc[1]);
  scales_to_bf16x2(sq.y, sc[2], sc[3]);
  const __nv_bfloat162 two64 = __float2bfloat162_rn(18446744073709551616.0f);
  const int col = warp * kTileK + 2 * t;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t a[4];
    a_fragment(word(q, j), sc[j], a);
    const int r = 16 * j + g;
    *reinterpret_cast<uint32_t*>(&tile[r][col]) = hmul_bf16x2(a[0], two64);
    *reinterpret_cast<uint32_t*>(&tile[r + 8][col]) = hmul_bf16x2(a[1], two64);
    *reinterpret_cast<uint32_t*>(&tile[r][col + 8]) = hmul_bf16x2(a[2], two64);
    *reinterpret_cast<uint32_t*>(&tile[r + 8][col + 8]) = hmul_bf16x2(a[3], two64);
  }
  __syncthreads();
  constexpr int kChunks = kDequantKTiles * kTileK / 8;  // 16-byte chunks per row
  __nv_bfloat16* oe = out + ((size_t)e * gridDim.y * kTileN + (size_t)blockIdx.y * kTileN) * K + kt0 * kTileK;
  for (int i = threadIdx.x; i < kTileN * kChunks; i += blockDim.x) {
    const int r = i / kChunks, c = i % kChunks;
    *reinterpret_cast<uint4*>(oe + (size_t)r * K + c * 8) = *reinterpret_cast<const uint4*>(&tile[r][c * 8]);
  }
}

}  // namespace nvfp4_marlin_moe

// out[e][n - n_start][k] = 2^64 * (Marlin's dequantized weight), for n in [n_start, n_start + out.size(1)).
void nvfp4_marlin_dequant_bf16(torch::Tensor w, torch::Tensor s, torch::Tensor out, int64_t size_k, int64_t size_n, int64_t n_start) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && s.is_cuda() && s.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.dim() == 3);
  const int64_t E = out.size(0), n_count = out.size(1);
  TORCH_CHECK(out.size(2) == size_k && size_k % (nvfp4_marlin_moe::kDequantKTiles * nvfp4_marlin_moe::kTileK) == 0);
  TORCH_CHECK(size_n % nvfp4_marlin_moe::kTileN == 0 && n_start % nvfp4_marlin_moe::kTileN == 0);
  TORCH_CHECK(n_count % nvfp4_marlin_moe::kTileN == 0 && n_start + n_count <= size_n && n_count / 64 <= 65535 && E <= 65535);
  TORCH_CHECK(w.nbytes() == E * size_k * size_n / 2 && s.nbytes() == E * (size_k / 16) * size_n, "not Marlin NVFP4 experts");
  const at::cuda::OptionalCUDAGuard guard(out.device());
  if (E == 0 || n_count == 0) return;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(size_k / (nvfp4_marlin_moe::kDequantKTiles * nvfp4_marlin_moe::kTileK), n_count / nvfp4_marlin_moe::kTileN, E);
  cfg.blockDim = dim3(nvfp4_marlin_moe::kDequantKTiles * 32);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &cfg,
      nvfp4_marlin_moe::dequant_kernel,
      reinterpret_cast<const uint8_t*>(w.data_ptr()),
      reinterpret_cast<const uint8_t*>(s.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      (int)size_k,
      (int)size_n,
      (int)n_start));
}

void nvfp4_marlin_moe_small_batch_warmup() {
  nvfp4_marlin_moe::grid_limits<1, 2, 4>();
  nvfp4_marlin_moe::grid_limits<2, 1, 2>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("warmup", &nvfp4_marlin_moe_small_batch_warmup, "Size the launch grids for the current device");
  m.def(
      "nvfp4_marlin_moe_small_batch",
      &nvfp4_marlin_moe_small_batch,
      "Small-batch NVFP4 MoE (Marlin-packed experts): writes the per-slot expert outputs");
  m.def(
      "dequant_bf16",
      &nvfp4_marlin_dequant_bf16,
      "Marlin-packed NVFP4 expert rows -> row-major BF16 (times 2^64), exactly as Marlin dequantizes");
}
