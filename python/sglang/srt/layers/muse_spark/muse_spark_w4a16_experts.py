"""W4A16 NVFP4 grouped-GEMM experts for Muse Spark decode-sized batches (CUDA, mma.sync bf16).

Replaces the two Marlin GEMMs and the activation in MuseSpark1xFp4Experts._marlin_expert_outputs;
SGLang's own post-expert norm and weighted sum still run on the result. It is enabled only after a
load-time comparison against the stock Marlin path has passed, and then it takes Marlin's place: the
Marlin copies are dropped, so the experts take no more GPU memory than before.
"""

import functools
import logging
import os
import tempfile

import torch
from torch.utils.cpp_extension import load_inline

logger = logging.getLogger(__name__)


H = 4096              # hidden width == expert width (the GEMMs are 4096-wide in K and N alike)
TOP_K = 8
LOCAL_EXPERTS = 32
POST_NORM_EPS = 1e-8
K_CHUNK = 128         # K extent of one weight chunk: 8 mma steps of 16
N_CHUNKS = H // K_CHUNK


# =============================================================================================
# CUDA: routing and the grouped GEMM
# =============================================================================================
_CUDA_DECLARATIONS = r"""
#include <torch/extension.h>
void route(at::Tensor topk_ids, at::Tensor local_start_t, int64_t local_start, at::Tensor local_ids,
           at::Tensor sorted_ids, at::Tensor block_experts, at::Tensor n_padded,
           int64_t rows_per_tile, int64_t max_tiles);
void gemm1(at::Tensor x, at::Tensor w, at::Tensor s, at::Tensor gs, at::Tensor sorted_ids,
           at::Tensor block_experts, at::Tensor n_padded, at::Tensor out, int64_t num_slots,
           int64_t mt, int64_t warps, int64_t max_tiles);
void gemm2(at::Tensor x, at::Tensor w, at::Tensor s, at::Tensor gs, at::Tensor sorted_ids,
           at::Tensor block_experts, at::Tensor n_padded, at::Tensor out, int64_t num_slots,
           int64_t mt, int64_t warps, int64_t max_tiles);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

constexpr int kH = 4096;           // K of both GEMMs and N of gemm2 / half of N of gemm1
constexpr int kTopK = 8;
constexpr int kLocalExperts = 32;
constexpr int kChunks = kH / 128;  // 128-wide K chunks per row
constexpr int kPrefetch = 4;       // weight chunks held in registers ahead of use
constexpr int kStages = 3;         // cp.async ring depth for the activation tile
constexpr int kRowBytes = 272;     // 128 bf16 = 256 B per K chunk row, padded by 16 B (no ldmatrix conflicts)

// ---------------------------------------------------------------------------------------------
// Routing: one block. topk_ids (global) -> local ids (-1 when not on this GPU), per-expert row
// counts, and the grouped-GEMM schedule:
//   sorted_ids[t * R + i]  slot (= token * 8 + k) handled by row i of tile t, or `slots` for padding
//   block_experts[t]       the (local) expert tile t belongs to
//   n_padded[0]            total rows including padding, a multiple of R = rows per tile
// ---------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ topk_ids, const int* __restrict__ local_start_ptr, int local_start_val,
             int slots, int rows_per_tile, int max_tiles, int* __restrict__ local_ids,
             int* __restrict__ sorted_ids, int* __restrict__ block_experts, int* __restrict__ n_padded) {
  __shared__ int count[kLocalExperts];
  __shared__ int fill[kLocalExperts];
  __shared__ int first_tile[kLocalExperts + 1];
  const int tid = threadIdx.x;
  const int local_start = local_start_ptr ? local_start_ptr[0] : local_start_val;

  if (tid < kLocalExperts) { count[tid] = 0; fill[tid] = 0; }
  for (int j = tid; j < max_tiles * rows_per_tile; j += blockDim.x) sorted_ids[j] = slots;
  __syncthreads();

  for (int i = tid; i < slots; i += blockDim.x) {
    const int e = topk_ids[i] - local_start;
    const int local = (e >= 0 && e < kLocalExperts) ? e : -1;
    local_ids[i] = local;
    if (local >= 0) atomicAdd(&count[local], 1);
  }
  __syncthreads();

  if (tid == 0) {  // 32 experts: a serial prefix sum is cheaper than a scan
    int tiles = 0;
    for (int e = 0; e < kLocalExperts; ++e) {
      first_tile[e] = tiles;
      tiles += (count[e] + rows_per_tile - 1) / rows_per_tile;
    }
    first_tile[kLocalExperts] = tiles;
    n_padded[0] = tiles * rows_per_tile;
  }
  __syncthreads();

  if (tid < kLocalExperts)
    for (int t = first_tile[tid]; t < first_tile[tid + 1]; ++t) block_experts[t] = tid;
  for (int i = tid; i < slots; i += blockDim.x) {
    const int local = local_ids[i];  // written by this same thread above
    if (local >= 0) sorted_ids[first_tile[local] * rows_per_tile + atomicAdd(&fill[local], 1)] = i;
  }
}

// ---------------------------------------------------------------------------------------------
// Small PTX wrappers
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16-byte global->shared copy; src_bytes = 0 zero-fills the destination (used for padding rows).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// a * b on two packed bf16 values (fma with -0 so the product is exact and keeps zero signs)
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}

__device__ __forceinline__ uint32_t byte_permute(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

// ---------------------------------------------------------------------------------------------
// Weight decode.
// A packed word holds 8 E2M1 codes (s e1 e0 m). Register r (0..3) of the word is built from the
// 4 bits stored at the bit positions listed in kPos, once for each 16-bit half:
//     r:      m  e0  e1  s          (bit positions inside a half)
//     0       6   7   8  15
//     1       0   1   2   9
//     2       3   4   5  14
//     3      10  11  12  13
// A bf16 with sign at 15, exponent bits 8..7 and mantissa bit 6 reads as value * 2^-126 for every
// E2M1 code (the exponent-0 codes become subnormals, which is exactly 0 and 0.5 * 2^-126).
// Register 0 needs one AND, register 1 a shift and an AND, registers 2 and 3 two shifts, two
// ANDs and an OR. prepare() produces exactly this placement (see _pack_words in the Python).
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void decode_word(uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t kAll = 0x81C081C0u;  // bits 15, 8, 7, 6 of each half
  r0 = w & kAll;
  r1 = (w << 6) & kAll;
  r2 = ((w << 3) & 0x01C001C0u) | ((w << 1) & 0x80008000u);
  r3 = ((w >> 4) & 0x01C001C0u) | ((w << 2) & 0x80008000u);
}

// Block scale `idx` (0..7) out of 8 packed scale codes -> bf16x2 holding s * 2^118 in both halves.
// A code is ((exponent - 118) << 3 | mantissa3) of the E4M3 scale read as FP32; see _pack_scales.
template <int kIdx>
__device__ __forceinline__ uint32_t scale_pair(uint2 codes) {
  const uint32_t word = (kIdx < 4) ? codes.x : codes.y;
  const uint32_t sel = 0x4040u | ((kIdx & 3) << 8) | (kIdx & 3);  // byte -> bytes 0 and 2, zeros between
  return byte_permute(word, 0u, sel) * 16u + 0x76007600u;
}

template <int kWord>
__device__ __forceinline__ uint32_t pick_word(const uint4& v) {
  return kWord == 0 ? v.x : (kWord == 1 ? v.y : (kWord == 2 ? v.z : v.w));
}

// Two k16 steps (one 32-bit weight word per tile) for the two n8 tiles a warp owns.
template <int MT, int kWord>
__device__ __forceinline__ void mma_two_steps(uint32_t a_base, int lane, const uint4 (&w)[2], const uint2 (&sc)[2],
                                              float (&acc)[MT][2][4]) {
  uint32_t a_lo[MT][4], a_hi[MT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const uint32_t addr = a_base + (mt * 16 + (lane & 15)) * kRowBytes + (kWord * 32 + (lane >> 4) * 8) * 2;
    ldmatrix_x4(a_lo[mt], addr);        // k16 step 2*kWord
    ldmatrix_x4(a_hi[mt], addr + 32);   // k16 step 2*kWord + 1
  }
#pragma unroll
  for (int tw = 0; tw < 2; ++tw) {
    uint32_t r0, r1, r2, r3;
    decode_word(pick_word<kWord>(w[tw]), r0, r1, r2, r3);
    const uint32_t s_lo = scale_pair<2 * kWord>(sc[tw]), s_hi = scale_pair<2 * kWord + 1>(sc[tw]);
    const uint32_t b0 = mul_bf16x2(r0, s_lo), b1 = mul_bf16x2(r1, s_lo);
    const uint32_t b2 = mul_bf16x2(r2, s_hi), b3 = mul_bf16x2(r3, s_hi);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mma_bf16_16816(acc[mt][tw], a_lo[mt], b0, b1);
      mma_bf16_16816(acc[mt][tw], a_hi[mt], b2, b3);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// The grouped GEMM. One block = one tile of 16*MT rows of one expert x (warps * 16) output columns
// of weight rows. Grid: (column groups, tiles); blocks past n_padded exit at once.
//   kGate1 = true : gemm1, N = 8192 weight rows. Warp j owns gate n8 tile `t` and up n8 tile
//                   `t + 512`, so the SwiGLU of 8 columns is computed in the same registers.
//   kGate1 = false: gemm2, N = 4096. Warp j owns two adjacent n8 tiles.
// Weight layout (see prepare): [expert][n8 tile][chunk][lane][4 words] and scales
// [expert][n8 tile][chunk][row in tile][8 codes], both read with plain 16 / 8-byte loads.
// ---------------------------------------------------------------------------------------------
template <int MT, bool kGate1, int kWarps>
__global__ void __launch_bounds__(kWarps * 32, (MT >= 4 ? 1 : (kWarps >= 8 ? 2 : 4)))
moe_gemm(const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ weights, const uint8_t* __restrict__ scales,
         const float* __restrict__ tensor_scale, const int* __restrict__ sorted_ids,
         const int* __restrict__ block_experts, const int* __restrict__ n_padded, __nv_bfloat16* __restrict__ out,
         int num_slots) {
  constexpr int kRows = 16 * MT;
  constexpr int kTiles = kGate1 ? 1024 : 512;  // n8 weight tiles per expert
  const int tile = blockIdx.y;
  if (tile * kRows >= n_padded[0]) return;
  const int expert = block_experts[tile];
  if (expert < 0) return;

  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* a_ring = smem;                                      // kStages x kRows x kRowBytes
  int* row_src = (int*)(smem + kStages * kRows * kRowBytes);   // activation row to read, -1 = padding
  int* row_slot = row_src + kRows;                             // slot to write, -1 = padding
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  for (int i = tid; i < kRows; i += kWarps * 32) {
    const int slot = sorted_ids[tile * kRows + i];
    const bool valid = slot >= 0 && slot < num_slots;
    row_slot[i] = valid ? slot : -1;
    row_src[i] = valid ? (kGate1 ? slot / kTopK : slot) : -1;  // gemm1 reads the token, gemm2 the slot
  }
  __syncthreads();

  const int tile0 = kGate1 ? blockIdx.x * kWarps + warp : (blockIdx.x * kWarps + warp) * 2;
  const int tile1 = kGate1 ? tile0 + 512 : tile0 + 1;
  const int g = lane >> 2, t = lane & 3;  // mma fragment coordinates
  const uint4* w0 = (const uint4*)(weights + (size_t)(expert * kTiles + tile0) * kChunks * 128) + lane;
  const uint4* w1 = (const uint4*)(weights + (size_t)(expert * kTiles + tile1) * kChunks * 128) + lane;
  const uint2* s0 = (const uint2*)(scales + (size_t)(expert * kTiles + tile0) * kChunks * 64) + g;
  const uint2* s1 = (const uint2*)(scales + (size_t)(expert * kTiles + tile1) * kChunks * 64) + g;

  float acc[MT][2][4] = {};

  auto load_activations = [&](int chunk, int stage) {
    uint8_t* dst = a_ring + stage * kRows * kRowBytes;
#pragma unroll
    for (int it = 0; it < (kRows * 16) / (kWarps * 32); ++it) {
      const int p = tid + it * kWarps * 32;
      const int row = p >> 4, col16 = p & 15;
      const int src = row_src[row];
      const __nv_bfloat16* gp = x + (size_t)(src < 0 ? 0 : src) * kH + chunk * 128 + col16 * 8;
      cp_async16(smem_addr(dst + row * kRowBytes + col16 * 16), gp, src < 0 ? 0 : 16);
    }
  };

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) { load_activations(s, s); cp_async_commit(); }

  uint4 wq[kPrefetch][2];
  uint2 sq[kPrefetch][2];
#pragma unroll
  for (int j = 0; j < kPrefetch; ++j) {
    wq[j][0] = __ldg(w0 + j * 32); wq[j][1] = __ldg(w1 + j * 32);
    sq[j][0] = __ldg(s0 + j * 8);  sq[j][1] = __ldg(s1 + j * 8);
  }

  for (int base = 0; base < kChunks; base += kPrefetch) {
#pragma unroll
    for (int j = 0; j < kPrefetch; ++j) {
      const int chunk = base + j;
      cp_async_wait<kStages - 2>();
      __syncthreads();  // this chunk's activations landed; the stage about to be refilled is free
      if (chunk + kStages - 1 < kChunks) load_activations(chunk + kStages - 1, (chunk + kStages - 1) % kStages);
      cp_async_commit();
      const uint32_t a_base = smem_addr(a_ring + (chunk % kStages) * kRows * kRowBytes);
      mma_two_steps<MT, 0>(a_base, lane, wq[j], sq[j], acc);
      mma_two_steps<MT, 1>(a_base, lane, wq[j], sq[j], acc);
      mma_two_steps<MT, 2>(a_base, lane, wq[j], sq[j], acc);
      mma_two_steps<MT, 3>(a_base, lane, wq[j], sq[j], acc);
      if (chunk + kPrefetch < kChunks) {  // refill the register slot we just consumed
        wq[j][0] = __ldg(w0 + (chunk + kPrefetch) * 32); wq[j][1] = __ldg(w1 + (chunk + kPrefetch) * 32);
        sq[j][0] = __ldg(s0 + (chunk + kPrefetch) * 8);  sq[j][1] = __ldg(s1 + (chunk + kPrefetch) * 8);
      }
    }
  }

  // Epilogue. The decode left every weight scaled by 2^-8; the tensor scale restores it.
  const float factor = tensor_scale[expert] * 256.0f;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {  // fragment rows g and g + 8
      const int slot = row_slot[mt * 16 + g + half * 8];
      if (slot < 0) continue;
      __nv_bfloat16* row = out + (size_t)slot * kH;
      if (kGate1) {
        float v[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const float gate = acc[mt][0][half * 2 + q] * factor;
          const float up = acc[mt][1][half * 2 + q] * factor;
          v[q] = gate / (1.f + __expf(-gate)) * up;  // silu(gate) * up
        }
        *(__nv_bfloat162*)(row + tile0 * 8 + 2 * t) = __floats2bfloat162_rn(v[0], v[1]);
      } else {
#pragma unroll
        for (int tw = 0; tw < 2; ++tw)
          *(__nv_bfloat162*)(row + (tile0 + tw) * 8 + 2 * t) =
              __floats2bfloat162_rn(acc[mt][tw][half * 2] * factor, acc[mt][tw][half * 2 + 1] * factor);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------
template <int MT, bool kGate1, int kWarps>
static void launch(const at::Tensor& x, const at::Tensor& w, const at::Tensor& s, const at::Tensor& gs,
                   const at::Tensor& sorted_ids, const at::Tensor& block_experts, const at::Tensor& n_padded,
                   at::Tensor& out, int num_slots, int max_tiles) {
  constexpr int kRows = 16 * MT;
  const int smem = kStages * kRows * kRowBytes + 2 * kRows * 4;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(moe_gemm<MT, kGate1, kWarps>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  dim3 grid((kGate1 ? 512 : 256) / kWarps, max_tiles);
  moe_gemm<MT, kGate1, kWarps><<<grid, kWarps * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)x.data_ptr(), (const uint32_t*)w.data_ptr(), (const uint8_t*)s.data_ptr(),
      gs.data_ptr<float>(), sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(), n_padded.data_ptr<int>(),
      (__nv_bfloat16*)out.data_ptr(), num_slots);
}

template <int MT, bool kGate1>
static void launch_warps(int warps, const at::Tensor& x, const at::Tensor& w, const at::Tensor& s, const at::Tensor& gs,
                         const at::Tensor& sorted_ids, const at::Tensor& block_experts, const at::Tensor& n_padded,
                         at::Tensor& out, int num_slots, int max_tiles) {
  if (warps == 2) launch<MT, kGate1, 2>(x, w, s, gs, sorted_ids, block_experts, n_padded, out, num_slots, max_tiles);
  else if (warps == 4) launch<MT, kGate1, 4>(x, w, s, gs, sorted_ids, block_experts, n_padded, out, num_slots, max_tiles);
  else launch<MT, kGate1, 8>(x, w, s, gs, sorted_ids, block_experts, n_padded, out, num_slots, max_tiles);
}

template <bool kGate1>
static void launch_mt(int mt, int warps, const at::Tensor& x, const at::Tensor& w, const at::Tensor& s,
                      const at::Tensor& gs, const at::Tensor& sorted_ids, const at::Tensor& block_experts,
                      const at::Tensor& n_padded, at::Tensor& out, int num_slots, int max_tiles) {
  if (mt == 1) launch_warps<1, kGate1>(warps, x, w, s, gs, sorted_ids, block_experts, n_padded, out, num_slots, max_tiles);
  else if (mt == 2) launch_warps<2, kGate1>(warps, x, w, s, gs, sorted_ids, block_experts, n_padded, out, num_slots, max_tiles);
  else launch_warps<4, kGate1>(warps, x, w, s, gs, sorted_ids, block_experts, n_padded, out, num_slots, max_tiles);
}

void route(at::Tensor topk_ids, at::Tensor local_start_t, int64_t local_start, at::Tensor local_ids,
           at::Tensor sorted_ids, at::Tensor block_experts, at::Tensor n_padded, int64_t rows_per_tile,
           int64_t max_tiles) {
  route_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
      topk_ids.data_ptr<int>(), local_start_t.numel() ? local_start_t.data_ptr<int>() : nullptr, (int)local_start,
      (int)topk_ids.numel(), (int)rows_per_tile, (int)max_tiles, local_ids.data_ptr<int>(),
      sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(), n_padded.data_ptr<int>());
}
void gemm1(at::Tensor x, at::Tensor w, at::Tensor s, at::Tensor gs, at::Tensor sorted_ids, at::Tensor block_experts,
           at::Tensor n_padded, at::Tensor out, int64_t num_slots, int64_t mt, int64_t warps, int64_t max_tiles) {
  launch_mt<true>((int)mt, (int)warps, x, w, s, gs, sorted_ids, block_experts, n_padded, out, (int)num_slots, (int)max_tiles);
}
void gemm2(at::Tensor x, at::Tensor w, at::Tensor s, at::Tensor gs, at::Tensor sorted_ids, at::Tensor block_experts,
           at::Tensor n_padded, at::Tensor out, int64_t num_slots, int64_t mt, int64_t warps, int64_t max_tiles) {
  launch_mt<false>((int)mt, (int)warps, x, w, s, gs, sorted_ids, block_experts, n_padded, out, (int)num_slots, (int)max_tiles);
}
"""


@functools.lru_cache(maxsize=None)
def _build_extension():
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
    return load_inline(
        name="okc_moe_w4a16", cpp_sources=_CUDA_DECLARATIONS, cuda_sources=_CUDA_SOURCE,
        functions=["route", "gemm1", "gemm2"], extra_cuda_cflags=["-O3"],
        build_directory=tempfile.mkdtemp(prefix="okc_moe_"), with_cuda=True, verbose=False)


# =============================================================================================
# Weight repacking (prepare, untimed)
# =============================================================================================
# Bit positions (m, e0, e1, sign) of decode register r inside each 16-bit half of a packed word.
# Must match decode_word in the CUDA source.
_CODE_BITS = [(6, 7, 8, 15), (0, 1, 2, 9), (3, 4, 5, 14), (10, 11, 12, 13)]


def _pack_words(codes: torch.Tensor) -> torch.Tensor:
    """E2M1 codes int64 [R, K] -> int32 [R/8, K/128, 32, 4], laid out per mma lane.

    Lane (g, t) of n8 tile `tile` feeds mma B-fragment registers for weight row 8*tile+g, and for
    each K chunk and k16 step s needs the elements k = 16s + 8h + 2t + p (h, p in {0, 1}). Word w
    of a lane covers steps 2w and 2w+1; its decode register r = 2*(step in word) + h takes element
    p = 0 in the low half and p = 1 in the high half.
    """
    rows, k = codes.shape
    tiles = rows // 8
    c = codes.reshape(tiles, 8, k // 128, 4, 2, 2, 4, 2)  # tile, g, chunk, word, step-in-word, h, t, p
    word = None
    for r in range(4):
        step_in_word, h = r >> 1, r & 1
        m, e0, e1, sign = _CODE_BITS[r]
        for p in range(2):
            cc = c[:, :, :, :, step_in_word, h, :, p]
            bits = ((cc & 1) << m) | (((cc >> 1) & 1) << e0) | (((cc >> 2) & 1) << e1) | (((cc >> 3) & 1) << sign)
            bits = bits << (16 * p)
            word = bits if word is None else (word | bits)
    word = word.permute(0, 2, 1, 4, 3)  # tile, chunk, g, t, word
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    return word.reshape(tiles, k // 128, 32, 4).contiguous()


def _pack_scales(scale: torch.Tensor, rows: int, k: int):
    """E4M3 block scales float32 [R, K/16] -> uint8 codes [R/8, K/128, 8, 8] and a mask of zero scales.

    The kernel needs s * 2^118 as a bf16. Its exponent is E - 118 + 236 with E the FP32 exponent of
    s, and its 3 mantissa bits are those of s, so (E - 118) << 3 | mantissa3 fits one byte for every
    E4M3 value (E4M3's 18 binades). Decode: byte * 16 + 0x7600 placed in a bf16 (scale_pair).
    """
    bits = scale.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 255
    mantissa = (bits >> 20) & 7
    code = ((exponent - 118) << 3) | mantissa
    zero = scale == 0
    code = torch.where(zero, torch.zeros_like(code), code).clamp(0, 255).to(torch.uint8)
    return code.reshape(rows // 8, 8, k // 128, 8).permute(0, 2, 1, 3).contiguous(), zero


def _repack_expert(packed: torch.Tensor, scale_e4m3: torch.Tensor):
    rows = packed.shape[0]
    k = packed.shape[1] * 2
    p = packed.to(torch.int64)
    codes = torch.stack((p & 15, p >> 4), dim=-1).reshape(rows, k)  # element 2i in the low nibble
    scale_codes, zero = _pack_scales(scale_e4m3.float(), rows, k)
    # A zero block scale cannot be expressed as a code; its weights dequantize to 0 anyway.
    codes = torch.where(zero.repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
    return _pack_words(codes), scale_codes


def prepare_experts(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, norm_weight):
    """Repack this GPU's experts (the first 32 entries of the weights; the problem's local ids are 0..31).

    norm_weight is the post-expert RMSNorm weight as it is applied (already 1 + w), bfloat16 [H].
    """
    device = w13.device
    ext = _build_extension()
    w1 = torch.empty((LOCAL_EXPERTS, 1024, N_CHUNKS, 32, 4), dtype=torch.int32, device=device)
    s1 = torch.empty((LOCAL_EXPERTS, 1024, N_CHUNKS, 8, 8), dtype=torch.uint8, device=device)
    w2_packed = torch.empty((LOCAL_EXPERTS, 512, N_CHUNKS, 32, 4), dtype=torch.int32, device=device)
    s2 = torch.empty((LOCAL_EXPERTS, 512, N_CHUNKS, 8, 8), dtype=torch.uint8, device=device)
    for e in range(LOCAL_EXPERTS):
        w1[e], s1[e] = _repack_expert(w13[e], w13_sf[e])
        w2_packed[e], s2[e] = _repack_expert(w2[e], w2_sf[e])
    torch.cuda.synchronize()
    return {
        "ext": ext, "w1": w1, "s1": s1, "w2": w2_packed, "s2": s2,
        "gs1": w13_gs[:LOCAL_EXPERTS].float().contiguous(),
        "gs2": w2_gs[:LOCAL_EXPERTS].float().contiguous(),
        "norm_w": norm_weight.to(torch.bfloat16).contiguous(),
        "no_tensor": torch.empty(0, dtype=torch.int32, device=device),
    }


# =============================================================================================
# SGLang glue
# =============================================================================================
# Natives are the checkpoint's expert tensors; the Marlin names exist only while the first layer is verified.
_NATIVE_NAMES = (
    "gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2",
)
_MARLIN_NAMES = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale",
                 "w13_weight_scale_2", "w2_weight_scale_2")
_state = {"checked": False, "enabled": True}


def _tile_config(num_tokens: int):
    if num_tokens <= 192:
        return 1, 4
    return 2, 8


def expert_outputs(x, topk_ids, local_start, state):
    """Per-route expert outputs [T, 8, H] and local expert ids [T, 8] (-1 when not on this GPU)."""
    x = x.contiguous()
    num_tokens = x.shape[0]
    slots = num_tokens * TOP_K
    device = x.device
    if num_tokens == 0:
        return (torch.empty((0, TOP_K, H), dtype=torch.bfloat16, device=device),
                torch.empty((0, TOP_K), dtype=torch.int32, device=device))
    mt, warps = _tile_config(num_tokens)
    rows = 16 * mt
    max_tiles = slots // rows + LOCAL_EXPERTS + 1  # every expert wastes at most one partial tile
    ext = state["ext"]
    local_ids = torch.empty(slots, dtype=torch.int32, device=device)
    sorted_ids = torch.empty(max_tiles * rows, dtype=torch.int32, device=device)
    block_experts = torch.empty(max_tiles, dtype=torch.int32, device=device)
    n_padded = torch.empty(1, dtype=torch.int32, device=device)
    ext.route(topk_ids.to(torch.int32).contiguous(), state["no_tensor"], int(local_start), local_ids,
              sorted_ids, block_experts, n_padded, rows, max_tiles)
    swiglu = torch.empty((slots, H), dtype=torch.bfloat16, device=device)
    expert_out = torch.empty((slots, H), dtype=torch.bfloat16, device=device)
    ext.gemm1(x, state["w1"], state["s1"], state["gs1"], sorted_ids, block_experts, n_padded, swiglu,
              slots, mt, warps, max_tiles)
    ext.gemm2(swiglu, state["w2"], state["s2"], state["gs2"], sorted_ids, block_experts, n_padded, expert_out,
              slots, mt, warps, max_tiles)
    return expert_out.view(num_tokens, TOP_K, H), local_ids.view(num_tokens, TOP_K)


def _release(layer, names):
    for name in names:
        if name in layer._parameters:
            del layer._parameters[name]
        elif hasattr(layer, name):
            delattr(layer, name)


def can_skip_marlin(state) -> bool:
    """True once an earlier layer passed verification: this layer then never builds Marlin tensors."""
    return state is not None and _state["checked"] and _state["enabled"]


@torch.no_grad()
def try_build(layer):
    """Repack this layer's raw NVFP4 experts into our layout. Call before Marlin consumes them."""
    if not _state["enabled"] or not torch.cuda.is_available():
        return None
    try:
        w13, w2 = layer.gate_up_proj, layer.down_proj
        ok = (layer.top_k == TOP_K and layer.num_local_experts == LOCAL_EXPERTS and layer.hidden_size == H
              and layer.intermediate_size_per_partition == H and w13.dtype == torch.uint8
              and tuple(w13.shape) == (LOCAL_EXPERTS, 2 * H, H // 2) and tuple(w2.shape) == (LOCAL_EXPERTS, H, H // 2)
              and w13.is_cuda and torch.cuda.get_device_capability(w13.device) == (9, 0))
        if not ok:
            return None
        return prepare_experts(w13, layer.gate_up_proj_weight_scale, layer.gate_up_proj_weight_scale_2[:, 0].float(),
                               w2, layer.down_proj_weight_scale, layer.down_proj_weight_scale_2.float(),
                               torch.ones(H, dtype=torch.bfloat16, device=w13.device))
    except Exception as exc:  # any failure leaves the stock Marlin path in place
        logger.warning("W4A16 experts disabled (build failed), using Marlin: %r", exc)
        if not _state["checked"]:
            _state["enabled"] = False
        return None


@torch.no_grad()
def _selftest(layer, state):
    dev = layer.w13_weight.device
    if layer._expert_map is not None and layer._expert_map.device != dev:
        layer._expert_map = layer._expert_map.to(dev)
    g = torch.Generator(device=dev)
    g.manual_seed(1234)
    for tokens in (1, 5, 33, 160, 600, 2500):
        x = torch.randn((tokens, H), generator=g, device=dev).to(torch.bfloat16)
        ids = torch.randint(0, layer.global_num_experts, (tokens, TOP_K), generator=g, device=dev, dtype=torch.int32)
        ids[:, :4] = layer.local_expert_offset + torch.randint(
            0, LOCAL_EXPERTS, (tokens, 4), generator=g, device=dev, dtype=torch.int32)
        scores = torch.rand((tokens, TOP_K), generator=g, device=dev) + 0.1
        ref, ref_ids = layer._marlin_expert_outputs(x, scores, ids)
        got, got_ids = expert_outputs(x, ids, layer.local_expert_offset, state)
        valid = (ref_ids >= 0)
        if not torch.equal(valid, got_ids >= 0):
            return False
        a, b = got[valid].float(), ref[valid].float()
        rel = ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
        logger.info("W4A16 experts self-test tokens=%d rel_err_vs_marlin=%.4f", tokens, rel)
        if not rel < 0.03:
            return False
    return True


def adopt(layer, state):
    """Use our kernel for this layer and free the tensors Marlin would have needed."""
    layer._w4a16_fast = state
    _release(layer, _NATIVE_NAMES + _MARLIN_NAMES)


def verify_and_adopt(layer, state):
    """First layer only, after the Marlin tensors exist: compare against Marlin, then keep ours or Marlin."""
    layer._w4a16_fast = None
    if state is None:
        return
    try:
        _state["enabled"] = bool(_selftest(layer, state))
    except Exception as exc:
        logger.warning("W4A16 experts self-test error, using Marlin: %r", exc)
        _state["enabled"] = False
    _state["checked"] = True
    logger.warning("W4A16 experts self-test %s", "passed" if _state["enabled"] else "FAILED; using Marlin")
    if _state["enabled"]:
        adopt(layer, state)
