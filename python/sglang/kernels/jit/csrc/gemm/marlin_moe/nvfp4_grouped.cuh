// Grouped route GEMM over Marlin-packed NVFP4 MoE weights (BF16 activations);
// see kernels/ops/moe/marlin_nvfp4_grouped.py. One CTA owns one expert and a
// strip of 128 output columns (two warpgroups of 64) and streams the strip's
// packed weights through K once, per pass of up to 128 routed rows.
//
// gptq_marlin_repack stores each 16 (k) x 64 (n) tile as 128 words; word
// 4 * lane + j holds columns 16 j + lane / 4 and + 8 at k = 2 (lane % 4) +
// {0, 1} and + 8: the register A fragment of warp j for wgmma m64nNk16 with the
// weight columns as M. Decoding uses Marlin's dequant.h bit operations and
// __hmul2 (bit-equal operands); the routed rows are the B operand (shared
// memory, K-major, 128-byte swizzle); Marlin's epilogue rounding.
// blockIdx.y is a rank: experts with more route blocks are dispatched first.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <climits>
#include <cstdint>

namespace sglang {
namespace nvfp4_grouped {

struct Params {
  const __nv_bfloat16* __restrict__ a;          // [rows of A, K] activations
  const uint32_t* __restrict__ q;               // [E, K / 16, 2 N] Marlin-packed E2M1
  const uint8_t* __restrict__ s;                // [E, K / 16, N] processed E4M3 scales
  const __nv_bfloat16* __restrict__ gscale;     // [E] BF16 global scale
  const int32_t* __restrict__ sorted_ids;       // aligner output
  const int32_t* __restrict__ expert_ids;       // per route block, ascending
  const int32_t* __restrict__ num_post_padded;  // [1]
  __nv_bfloat16* __restrict__ c;                // [num_valid_rows, N]
  int32_t n;
  int32_t k;
  int32_t num_valid_rows;  // size_m * top_k
  int32_t a_row_div;       // top_k for the up GEMM, 1 for the down GEMM
  int32_t block_size;      // aligner block
};

constexpr int kThreads = 256;               // two warpgroups
constexpr int kStripCols = 128;             // output columns per CTA
constexpr int kBk = 64;                     // k per pipeline stage (4 Marlin k tiles)
constexpr int kMaxTok = 128;                // routed rows per pass
constexpr int kMaxExperts = 256;
constexpr int kATileBytes = kMaxTok * 128;  // rows x 64 BF16, 128-byte swizzle
constexpr int kQBytes = 4 * 2 * 512;        // 4 k tiles x 2 Marlin tiles
constexpr int kSBytes = 4 * 2 * 64;
constexpr int kStageBytes = ((kATileBytes + kQBytes + kSBytes + 1023) / 1024) * 1024;
constexpr int kCRow = kStripCols * 2 + 16;  // padded output row (epilogue staging)

template <int kStages>
constexpr int smem_bytes() {
  return kStages * kStageBytes + 1024;  // + slack for 1024-byte alignment
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* gmem, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int kN>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(kN) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int kN>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(kN) : "memory"); }
__device__ __forceinline__ void fence_operand(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void fence_operand(uint32_t& r) { asm volatile("" : "+r"(r)::"memory"); }

// Shared memory descriptor: K-major, 128-byte swizzle, 8-row groups 1024 bytes apart.
__device__ __forceinline__ uint64_t smem_desc(uint32_t addr) {
  uint64_t d = static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>(1) << 16;
  d |= static_cast<uint64_t>(1024 >> 4) << 32;
  d |= static_cast<uint64_t>(1) << 62;
  return d;
}

// Marlin's E2M1 pair decode (dequant<nv_bfloat162, kFE2M1f, true>) of the
// codes in nibbles p and p + 4, times the scale pair (__hmul2).
__device__ __forceinline__ uint32_t decode_pair(uint32_t q, int p, uint32_t scale2) {
  const uint32_t t = q << (4 * (3 - p));
  const uint32_t code2 = (t & 0x80008000u) | ((t & 0x70007000u) >> 6);
  __nv_bfloat162 v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&code2),
                             *reinterpret_cast<const __nv_bfloat162*>(&scale2));
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t select_bits(uint32_t a, uint32_t b, uint32_t mask) {
  // (a & mask) | (b & ~mask) in one LOP3.
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xE4;\n" : "=r"(r) : "r"(a), "r"(b), "r"(mask));
  return r;
}

// The four BF16 pairs of one Marlin word, as decode_pair(q, p) for p = 0..3,
// with the bit operations of the Marlin BF16 E2M1 decode (dequant.h): for
// nibbles 7|3 and 6|2 one select keeps the sign bits of q and takes every
// other bit from q >> 6; the same on q << 8 gives nibbles 5|1 and 4|0.
__device__ __forceinline__ void decode_word(uint32_t q, uint32_t* pair) {
  constexpr uint32_t kSigns = 0x88008800u, kMask = 0x81C081C0u;
  const uint32_t t = select_bits(q, q >> 6, kSigns);
  const uint32_t q8 = q << 8;
  const uint32_t t8 = select_bits(q8, q8 >> 6, kSigns);
  pair[3] = t & kMask;
  pair[2] = (t << 4) & kMask;
  pair[1] = t8 & kMask;
  pair[0] = (t8 << 4) & kMask;
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t x, uint32_t y) {
  __nv_bfloat162 v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&x), *reinterpret_cast<const __nv_bfloat162*>(&y));
  return *reinterpret_cast<uint32_t*>(&v);
}

// Two processed E4M3 scale bytes of a 32-bit word decoded as
// dequant_fp8_scales<nv_bfloat162, kFE4M3fn> does, ((b & 0x80) << 7) |
// ((b & 0x7F) << 4), into the low / high BF16 halves: bytes 1 and 3 when
// kOdd, else bytes 0 and 2 (the select bit operations of dequant.h).
template <bool kOdd>
__device__ __forceinline__ uint32_t decode_scale_pair(uint32_t u) {
  constexpr uint32_t kMask = 0x47F047F0u;
  if constexpr (kOdd) return (select_bits(u, u >> 3, 0x80008000u) >> 1) & kMask;
  else return (select_bits(u << 3, u, 0x04000400u) << 4) & kMask;
}

// dequant_fp8_scales<nv_bfloat162, kFE4M3fn> for one processed scale byte,
// duplicated into both halves.
__device__ __forceinline__ uint32_t decode_scale2(uint32_t b) {
  const uint32_t s = ((b & 0x80u) << 7) | ((b & 0x7Fu) << 4);
  return s | (s << 16);
}

// Position of column n % 64's scale byte inside a 64-byte group, inverting
// marlin_permute_scales (64-wide) and the [0, 2, 1, 3] reorder.
__device__ __forceinline__ int scale_slot(int c) {
  const int d = (c % 8) * 8 + c / 8;
  const int u = d % 4;
  return d - u + (u % 2) * 2 + u / 2;
}

// D[64 x 16] += A[64 x 16] (registers) * B[16 x 16] (shared memory, K-major, 128-byte swizzle)
__device__ __forceinline__ void wgmma_rs_n16(float* d, const uint32_t* a, uint64_t desc_b) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7"
      "}, "
      "{%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}

// D[64 x 32] += A[64 x 16] (registers) * B[16 x 32] (shared memory, K-major, 128-byte swizzle)
__device__ __forceinline__ void wgmma_rs_n32(float* d, const uint32_t* a, uint64_t desc_b) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
      "}, "
      "{%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}

// D[64 x 64] += A[64 x 16] (registers) * B[16 x 64] (shared memory, K-major, 128-byte swizzle)
__device__ __forceinline__ void wgmma_rs_n64(float* d, const uint32_t* a, uint64_t desc_b) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}

// D[64 x 128] += A[64 x 16] (registers) * B[16 x 128] (shared memory, K-major, 128-byte swizzle)
__device__ __forceinline__ void wgmma_rs_n128(float* d, const uint32_t* a, uint64_t desc_b) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15,"
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31,"
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47,"
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, "
      "{%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n"
      "}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
}


template <int kNt>
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc_b) {
  if constexpr (kNt == 16) wgmma_rs_n16(d, a, desc_b);
  else if constexpr (kNt == 32) wgmma_rs_n32(d, a, desc_b);
  else if constexpr (kNt == 64) wgmma_rs_n64(d, a, desc_b);
  else wgmma_rs_n128(d, a, desc_b);
}

// One pass: up to kNt routed rows (s_rows) of this expert against this CTA's strip.
template <int kNt, int kStages>
__device__ __forceinline__ void run_pass(
    const Params& p, uint32_t smem_base, uint8_t* smem_ptr, const int* s_rows, int expert, int strip) {
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int wg = warp / 4;
  const int j = warp % 4;
  const int n_tiles = p.n / 64;
  const int k_tiles = p.k / 16;
  const int num_k = p.k / kBk;

  const uint8_t* q_e = reinterpret_cast<const uint8_t*>(p.q) +
                       static_cast<int64_t>(expert) * k_tiles * (2 * p.n) * 4;
  const uint8_t* s_e = p.s + static_cast<int64_t>(expert) * k_tiles * p.n;

  // Fixed per-thread copy slots; the sources advance by a constant per stage.
  const int q_kk = tid / 64, q_rest = tid % 64;
  const uint8_t* q_src = q_e + (static_cast<int64_t>(q_kk) * n_tiles + strip * 2) * 512 + q_rest * 16;
  const uint32_t q_dst = kATileBytes + q_kk * 1024 + q_rest * 16;
  const int64_t q_step = static_cast<int64_t>(4) * n_tiles * 512;
  const int s_kk = (tid % 32) / 8, s_rest = tid % 8;
  const uint8_t* s_src = s_e + static_cast<int64_t>(s_kk) * p.n + strip * 128 + s_rest * 16;
  const uint32_t s_dst = kATileBytes + kQBytes + s_kk * 128 + s_rest * 16;
  const int64_t s_step = static_cast<int64_t>(4) * p.n;
  constexpr int kAChunks = kNt * 8;
  constexpr int kAPer = (kAChunks + kThreads - 1) / kThreads;
  const uint8_t* a_src[kAPer];
  uint32_t a_dst[kAPer];
  bool a_ok[kAPer];
#pragma unroll
  for (int r = 0; r < kAPer; ++r) {
    const int i = tid + r * kThreads;
    const int row_i = i / 8, ch = i % 8;
    const int row = i < kAChunks ? s_rows[row_i] : p.num_valid_rows;
    a_ok[r] = i < kAChunks && row < p.num_valid_rows;
    a_src[r] = reinterpret_cast<const uint8_t*>(
                   p.a + static_cast<int64_t>(a_ok[r] ? row / p.a_row_div : 0) * p.k) + ch * 16;
    a_dst[r] = row_i * 128 + ((ch ^ (row_i % 8)) << 4);
  }

  auto load_stage = [&](int slot, int ks) {
    const uint32_t base = smem_base + slot * kStageBytes;
    cp_async16(base + q_dst, q_src + ks * q_step, true);
    if (tid < 32) cp_async16(base + s_dst, s_src + ks * s_step, true);
#pragma unroll
    for (int r = 0; r < kAPer; ++r) {
      if (kAChunks % kThreads == 0 || tid + r * kThreads < kAChunks)
        cp_async16(base + a_dst[r], a_src[r] + ks * (kBk * 2), a_ok[r]);
    }
  };


  float acc[kNt / 2];
#pragma unroll
  for (int i = 0; i < kNt / 2; ++i) acc[i] = 0.f;

#pragma unroll
  for (int st = 0; st < kStages - 1; ++st) {
    if (st < num_k) load_stage(st, st);
    cp_async_commit();
  }

  for (int ks = 0; ks < num_k; ++ks) {
    cp_async_wait<kStages - 2>();
    fence_proxy_async();
    __syncthreads();
    const int next = ks + kStages - 1;
    if (next < num_k) load_stage(next % kStages, next);
    cp_async_commit();

    const int slot = ks % kStages;
    const uint8_t* stage = smem_ptr + slot * kStageBytes;
    const uint32_t stage_addr = smem_base + slot * kStageBytes;
    uint32_t frag[2][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t word =
          *reinterpret_cast<const uint32_t*>(stage + kATileBytes + (kk * 2 + wg) * 512 + (4 * lane + j) * 4);
      // A lane's scale bytes for columns 16 j' + g + 8 a of the 64-byte group sit
      // at 8 g + 4 (j' / 2) + (j' % 2) + 2 a: one 32-bit load holds both of warp j's.
      const uint32_t sw = *reinterpret_cast<const uint32_t*>(
          stage + kATileBytes + kQBytes + (kk * 2 + wg) * 64 + 8 * (lane / 4) + 4 * (j / 2));
      const uint32_t sc = (j % 2) ? decode_scale_pair<true>(sw) : decode_scale_pair<false>(sw);
      const uint32_t s2a = __byte_perm(sc, 0, 0x1010);  // column g, both halves
      const uint32_t s2b = __byte_perm(sc, 0, 0x3232);  // column g + 8
      uint32_t* f = frag[kk % 2];
      if (kk >= 2) wgmma_wait<1>();
      uint32_t pair[4];
      decode_word(word, pair);
      f[0] = bf16x2_mul(pair[0], s2a);  // column g,     k 2t, 2t + 1
      f[1] = bf16x2_mul(pair[2], s2b);  // column g + 8, k 2t, 2t + 1
      f[2] = bf16x2_mul(pair[1], s2a);  // column g,     k 2t + 8, 2t + 9
      f[3] = bf16x2_mul(pair[3], s2b);  // column g + 8, k 2t + 8, 2t + 9
#pragma unroll
      for (int i = 0; i < kNt / 2; ++i) fence_operand(acc[i]);
      wgmma_fence();
      wgmma_rs<kNt>(acc, f, smem_desc(stage_addr + kk * 32));
      wgmma_commit();
    }
    wgmma_wait<0>();
#pragma unroll
    for (int i = 0; i < kNt / 2; ++i) fence_operand(acc[i]);
  }
  cp_async_wait<0>();
  __syncthreads();

  // Epilogue: round to BF16, multiply by the BF16 global scale (Marlin's two
  // rounding points), stage [row][column] in shared memory, store whole rows.
  const __nv_bfloat16 gs = p.gscale[expert];
  const int col0 = wg * 64 + 16 * j + lane / 4;
#pragma unroll
  for (int i = 0; i < kNt / 8; ++i) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int tok = i * 8 + 2 * (lane % 4) + (r % 2);
      const int col = col0 + (r / 2) * 8;
      const __nv_bfloat16 v = __hmul(__float2bfloat16_rn(acc[i * 4 + r]), gs);
      *reinterpret_cast<__nv_bfloat16*>(smem_ptr + tok * kCRow + col * 2) = v;
    }
  }
  __syncthreads();
  constexpr int kRowChunks = kStripCols * 2 / 16;
  for (int i = tid; i < kNt * kRowChunks; i += kThreads) {
    const int tok = i / kRowChunks;
    const int ch = i % kRowChunks;
    const int row = s_rows[tok];
    if (row < p.num_valid_rows) {
      *reinterpret_cast<int4*>(reinterpret_cast<uint8_t*>(p.c + static_cast<int64_t>(row) * p.n + strip * kStripCols) +
                               ch * 16) = *reinterpret_cast<const int4*>(smem_ptr + tok * kCRow + ch * 16);
    }
  }
}

template <int kStages>
__global__ void __launch_bounds__(kThreads, 2) grouped_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t smem_raw[];
  __shared__ int s_rows[kMaxTok];
  __shared__ int s_last;

  __shared__ int s_blocks[kMaxExperts];
  __shared__ int s_pick[2];

  const int tid = threadIdx.x;
  const int strip = blockIdx.x;
  const int num_experts = gridDim.y;

  // Route blocks per expert; the aligner's block ids ascend (inactive -1 first).
  for (int e = tid; e < num_experts; e += kThreads) s_blocks[e] = 0;
  if (tid < 2) s_pick[tid] = 0;
  __syncthreads();
  const int num_blocks = *p.num_post_padded / p.block_size;
  int inactive = 0;
  for (int b0 = 0; b0 < num_blocks; b0 += kThreads) {
    const int b = b0 + tid;
    const int e = b < num_blocks ? p.expert_ids[b] : -1;
    if (e >= 0) atomicAdd(&s_blocks[e], 1);
    inactive += __syncthreads_count(b < num_blocks && e < 0);
  }
  __syncthreads();
  // blockIdx.y is a rank: experts with more blocks come first, so the CTAs
  // with the most passes are dispatched first.
  for (int e = tid; e < num_experts; e += kThreads) {
    const int n_e = s_blocks[e];
    int rank = 0;
    for (int f = 0; f < num_experts; ++f) {
      const int n_f = s_blocks[f];
      rank += (n_f > n_e) || (n_f == n_e && f < e);
    }
    if (rank == static_cast<int>(blockIdx.y)) s_pick[0] = e;
  }
  __syncthreads();
  const int expert = s_pick[0];
  const int mine = s_blocks[expert];
  if (mine == 0) return;
  int below = 0;
  for (int e = tid; e < expert; e += kThreads) below += s_blocks[e];
  if (below) atomicAdd(&s_pick[1], below);
  __syncthreads();
  const int before = inactive + s_pick[1];
  const int seg = before * p.block_size;
  const int seg_len = mine * p.block_size;

  // Rows past the last routed one are padding.
  if (tid == 0) s_last = -1;
  __syncthreads();
  int last = -1;
  for (int i = tid; i < seg_len; i += kThreads) {
    if (p.sorted_ids[seg + i] < p.num_valid_rows) last = i;
  }
  if (last >= 0) atomicMax(&s_last, last);
  __syncthreads();
  const int end = s_last + 1;
  if (end == 0) return;

  const uint32_t raw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  const uint32_t smem_base = (raw_addr + 1023) & ~1023u;
  uint8_t* smem_ptr = smem_raw + (smem_base - raw_addr);

  for (int p0 = 0; p0 < end; p0 += kMaxTok) {
    const int ntok = min(kMaxTok, end - p0);
    __syncthreads();
    if (tid < kMaxTok) s_rows[tid] = tid < ntok ? p.sorted_ids[seg + p0 + tid] : p.num_valid_rows;
    __syncthreads();
    if (ntok <= 16)
      run_pass<16, kStages>(p, smem_base, smem_ptr, s_rows, expert, strip);
    else if (ntok <= 32)
      run_pass<32, kStages>(p, smem_base, smem_ptr, s_rows, expert, strip);
    else if (ntok <= 64)
      run_pass<64, kStages>(p, smem_base, smem_ptr, s_rows, expert, strip);
    else
      run_pass<128, kStages>(p, smem_base, smem_ptr, s_rows, expert, strip);
  }
}

template <int kStages>
struct Grouped {
  static void run(
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView gscale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post_padded,
      const tvm::ffi::TensorView c,
      int64_t size_n,
      int64_t size_k,
      int64_t num_valid_rows,
      int64_t a_row_div,
      int64_t block_size) {
    using namespace host;
    RuntimeCheck(size_n % kStripCols == 0, "N must be a multiple of ", kStripCols);
    RuntimeCheck(size_k % kBk == 0, "K must be a multiple of ", kBk);
    const int64_t num_experts = q.size(0);
    RuntimeCheck(num_experts <= kMaxExperts, "at most ", kMaxExperts, " experts");
    Params p{
        static_cast<const __nv_bfloat16*>(a.data_ptr()),
        static_cast<const uint32_t*>(q.data_ptr()),
        static_cast<const uint8_t*>(s.data_ptr()),
        static_cast<const __nv_bfloat16*>(gscale.data_ptr()),
        static_cast<const int32_t*>(sorted_ids.data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_post_padded.data_ptr()),
        static_cast<__nv_bfloat16*>(c.data_ptr()),
        static_cast<int32_t>(size_n),
        static_cast<int32_t>(size_k),
        static_cast<int32_t>(num_valid_rows),
        static_cast<int32_t>(a_row_div),
        static_cast<int32_t>(block_size)};
    auto kernel = grouped_kernel<kStages>;
    constexpr int kSmem = smem_bytes<kStages>();
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    const dim3 grid(static_cast<unsigned>(size_n / kStripCols), static_cast<unsigned>(num_experts));
    LaunchKernel(grid, kThreads, a.device(), kSmem)(kernel, p);
  }
};

}  // namespace nvfp4_grouped
}  // namespace sglang
