# okc: problem=muse_moe_w4a16
"""Routed NVFP4 experts on H200: one routing kernel, two grouped W4A16 mma.sync GEMMs and a norm/weighted sum.

prepare() repacks each local expert losslessly:
- E2M1 codes are permuted so each lane's 32-bit word holds exactly its m16n8k16 A fragment (8 codes),
  16 rows x 64 K per 512 B, with gate and up rows interleaved 8/8 so SwiGLU fuses in-thread.
- K is permuted inside every 32-wide group (position 2i <- i, 2i+1 <- 16+i) so each bf16x2 pair spans the
  group's two scale blocks; activations are permuted the same way (pure reordering, still BF16).
- E4M3 block scales (non-negative) are re-encoded bit-exactly as unsigned E5M3 so (byte << 4) is a BF16.

- Codes and scales are stored in groups of 8 row tiles ([group][64-wide K chunk][tile]), so one tiled CTA's
  k-step reads 8 KB of codes and 1 KB of scales, each contiguous.

kernel_fn: route (per-expert token lists + items of <= TT tokens, and the K-permuted copy of x),
gemm1 (x @ W13^T, SwiGLU, bf16 inter), gemm2 (inter @ W2^T, y per route: bf16 as in SGLang, or fp32 when K-split
adds partials), then the norm+sum.
The tiled kernels are chained by counters instead of whole-grid waits: each gemm1 CTA bumps its item's ready
counter, and a gemm2 CTA waits only for its own item's, so gemm2 streams w2 through gemm1's tail; each gemm2 CTA
bumps its tokens' route counters, and the norm waits only for its token's routes.

For M <= SK_MAX_M the GEMMs are stream-K warp kernels instead: every warp of a one-wave grid takes an equal
slice of all (item, 64-row unit, 64-wide K chunk) work, loads its mma A fragments straight from global memory
(no shared memory, no block syncs) and adds its partial sums into fp32 buffers with red.add.

For M == 1 it is m1_kernel instead: each CTA runs gemm2 split-K on the inter features its own gemm1 tiles made, in
the same weight stream, and adds its partial y with red.add (no gemm1 -> gemm2 hand-off); the last CTA does the norm.

For 2 <= M <= 16 the whole call is one cooperative persistent kernel instead (mk16_kernel, one CTA per SM): it
routes, streams its slice of the touched items' tiles (a tile-contiguous weight copy) through a cp.async.bulk
ring from t = 0, runs gemm1 + SwiGLU, then gemm2 (each item waits on a counter of its gemm1 tiles, in a two-wave
order that has it complete in time), a grid barrier, and the norm + sum."""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8]
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


TOP_K = 8
LOCAL_START, LOCAL_COUNT = 0, 32
D = 4096
POST_NORM_EPS = 1e-8

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

#define KD 4096
#define YS (KD + 64)  // bf16 y row stride on the sentinel path (KD values, padded)
#define NMMA @@NMMA@@
#define WAIT0 @@WAIT0@@
#define MINB @@MINB@@
#define WIDE @@WIDE@@
#define WIDE_MINB @@WIDE_MINB@@
#define NDEEP 16
#define FINE @@FINE@@
#ifndef WG_S5
#define WG_S5 1
#endif

// Programmatic dependent launch: every kernel after the routing is launched with programmatic stream
// serialization. A kernel calls griddep_wait() before it reads its predecessor's output, and calls
// griddep_launch() only after its own wait, so a kernel's grand-predecessor is always complete when it starts.
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

// Per-item ready counters between gemm1 and gemm2 (release after a CTA's stores, acquire before reading them).
__device__ __forceinline__ void flag_signal(int* f) {
  __syncthreads();
  if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(f) : "memory");
}
__device__ __forceinline__ void flag_wait(const int* f, int need) {
  if (threadIdx.x == 0) {
    int v;
    while (true) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(f) : "memory");
      if (v >= need) break;
      __nanosleep(100);
    }
  }
  __syncthreads();
}

template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
// Shared loads at a uniform stage base plus a loop-invariant per-thread offset and an immediate, so ptxas emits
// LDS [R+UR+imm] with no per-k-step address math.
template <int IMM> __device__ __forceinline__ uint4 lds128(uint32_t base, uint32_t off) {
  uint4 v;
  asm volatile("{\n.reg .u32 a;\nadd.u32 a, %4, %5;\nld.shared.v4.u32 {%0,%1,%2,%3}, [a+%6];\n}\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(base), "r"(off), "n"(IMM));
  return v;
}
// j is a compile-time constant after unrolling, so only one branch survives.
__device__ __forceinline__ uint4 lds128q(uint32_t base, uint32_t off, int j) {
  return j == 0 ? lds128<0>(base, off) : j == 1 ? lds128<512>(base, off) : j == 2 ? lds128<1024>(base, off) : lds128<1536>(base, off);
}
__device__ __forceinline__ uint32_t lds32(uint32_t base, uint32_t off) {
  uint32_t v;
  asm volatile("{\n.reg .u32 a;\nadd.u32 a, %1, %2;\nld.shared.u32 %0, [a];\n}\n" : "=r"(v) : "r"(base), "r"(off));
  return v;
}
__device__ __forceinline__ uint32_t lds8(uint32_t base, uint32_t off) {
  uint32_t v;
  asm volatile("{\n.reg .u32 a;\nadd.u32 a, %1, %2;\nld.shared.u8 %0, [a];\n}\n" : "=r"(v) : "r"(base), "r"(off));
  return v;
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}
// p = [b0, 0, b1, 0]: two E5M3 scale bytes -> bf16x2 of (e4m3 value * 2^17).
// (b << 4) is the bf16 of value * 2^-110, always normal with exponent field <= 31, so adding 127 to the
// exponent field (one IMAD, no carry between halves) multiplies by 2^127 exactly. A zero scale would turn
// into 1.0, so prepare() zeroes the codes of every zero-scale block (their weights are 0 either way).
__device__ __forceinline__ uint32_t scale_pair(uint32_t p) { return p * 16u + 0x3F803F80u; }
// 8 E2M1 codes -> A fragment (bf16 = e2m1 * 2^-126, then * scale), result = e2m1 * scale * 2^-109
// (bf16 normal for every nonzero code and scale; the 2^109 is folded into the global scales).
// Bit layout (prepare's _pack_codes): register i takes the bf16 positions (magnitude 6-8 / 22-24, sign 15 / 31)
// of q rotated left by 0, 10 and 13 for i < 3 (one rotate and one mask each). Register 3 is
// ((q & 0x001B001B) * (4 + 128 + 4096)) & K: the multiply adds three shifted copies of the 8 masked bits (by 2, 7
// and 12) whose bits never overlap, so it carries nothing, and exactly one copy of each bit lands in K.
// 8 integer operations per 8 codes (7 ALU + 1 IMAD).
__device__ __forceinline__ uint32_t rotl(uint32_t q, int n) { return __funnelshift_l(q, q, n); }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sh, uint32_t* a) {
  const uint32_t K = 0x81C081C0u;
  a[0] = bmul(q & K, sg);
  a[1] = bmul(rotl(q, 10) & K, sh);
  a[2] = bmul(rotl(q, 13) & K, sg);
  a[3] = bmul(((q & 0x001B001Bu) * 0x1084u) & K, sh);
}
// Multipliers held in registers whose values ptxas cannot prove (MulK), so scale_pair's multiply-add and register
// 3's multiply stay single IMADs on the FMA pipe instead of SHF/LEA chains. Same bits.
struct MulK {
  uint32_t m16, m3;
  // x is any kernel argument that is non-negative at runtime, so (x >> 31) == 0 but is unknown to the compiler.
  __device__ __forceinline__ explicit MulK(int x) : m16(16u + ((uint32_t)x >> 31)), m3(0x1084u + ((uint32_t)x >> 31)) {}
  __device__ __forceinline__ MulK(int x, int y) : m16(16u + ((uint32_t)x >> 31)), m3(0x1084u + ((uint32_t)y >> 31)) {}
};
__device__ __forceinline__ uint32_t scale_pair(uint32_t p, const MulK& mk) { return p * mk.m16 + 0x3F803F80u; }
// wg 5-bit scale code (_pack_scales_wg5): a k-step's 4 scale pairs per thread are offsets from per-row bases, in a
// word w ((kgl, mt) = (0,0) bits 0-4 / 16-20, (0,1) bits 5-9 / 21-25, (1,0) bits 10-14 / 26-30; (1,1)'s low bits at
// 15 / 31) and a byte h ((1,1)'s high 4 bits, one nibble per row). bc[mt] = (base(row g) << 4 | base(row g + 8) << 20) + 0x3F803F80 folds the bases into the
// addend, so each pair is still two integer ops (LOP3 + IMAD or LOP3 + LEA.HI) and equals scale_pair of the bytes.
__device__ __forceinline__ uint32_t wg_sp5(uint32_t w, uint32_t h, uint2 bc, int kgl, int mt, const MulK& mk) {
  if (kgl == 0 && mt == 0) return (w & 0x001F001Fu) * mk.m16 + bc.x;
  if (kgl == 0) return ((w & 0x03E003E0u) >> 1) + bc.y;
  if (mt == 0) return ((w & 0x7C007C00u) >> 6) + bc.x;
  // (1,1): byte h = (rh0 >> 1) | (rh1 >> 1) << 4 (the a << 17, c << 9 terms are masked off), low bits in w bits 15 / 31.
  return (((h * 0x00020020u) & 0x01E001E0u) | ((w >> 11) & 0x00100010u)) + bc.y;
}
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sh, uint32_t* a, const MulK& mk) {
  const uint32_t K = 0x81C081C0u;
  a[0] = bmul(q & K, sg);
  a[1] = bmul(rotl(q, 10) & K, sh);
  a[2] = bmul(rotl(q, 13) & K, sg);
  a[3] = bmul(((q & 0x001B001Bu) * mk.m3) & K, sh);
}
// sp = [s_g, s_h] (one scale_pair of prmt 0x4140 / 0x4342): mul.rn.bf16x2 by {lo, lo} or {hi, hi}, which ptxas
// folds into HMUL2's .H0_H0 / .H1_H1 operand swizzle, so a row pair's two scales cost one prmt and one IMAD.
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {l, l};\nmul.rn.bf16x2 %0, %1, t;\n}\n" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {h, h};\nmul.rn.bf16x2 %0, %1, t;\n}\n" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ void dequant_gh(uint32_t q, uint32_t sp, uint32_t* a, const MulK& mk) {
  const uint32_t K = 0x81C081C0u;
  a[0] = bmul_lo(q & K, sp);
  a[1] = bmul_hi(rotl(q, 10) & K, sp);
  a[2] = bmul_lo(rotl(q, 13) & K, sp);
  a[3] = bmul_hi(((q & 0x001B001Bu) * mk.m3) & K, sp);
}
__device__ __forceinline__ int kpos(int k) { return (k & ~31) | ((k & 15) << 1) | ((k >> 4) & 1); }
// The wg kernels' K order (prepare's _korig_wg): in each 64-wide chunk, position 16 j + 8 kh + 2 t + kl holds
// feature 16 t + 4 j + 2 kh + kl, so the 16 K positions an A-fragment lane t holds per row are one NVFP4 block (t)
// and each lane applies one scale per row and k-chunk. kpos_wg: feature -> position.
__device__ __forceinline__ int kpos_wg(int k) {
  return (k & ~63) | (((k >> 2) & 3) << 4) | (((k >> 1) & 1) << 3) | (((k >> 4) & 3) << 1) | (k & 1);
}

// Block 0: routing. Blocks 1..M: K-permuted copy of x.
__global__ void route_kernel(const int* __restrict__ ids, int R, int lstart, int tt, int max_items,
                             int4* __restrict__ items, int* __restrict__ perm,
                             const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xp) {
  griddep_launch();  // gemm1 waits for our completion itself
  if (blockIdx.x > 0) {
    const int m = blockIdx.x - 1;
    __shared__ __align__(16) __nv_bfloat16 src[KD];
    for (int i = threadIdx.x; i < KD / 8; i += blockDim.x)
      reinterpret_cast<uint4*>(src)[i] = reinterpret_cast<const uint4*>(x + (size_t)m * KD)[i];
    __syncthreads();
    uint32_t* dst = reinterpret_cast<uint32_t*>(xp + (size_t)m * KD);
    // kpos_wg order: position pair w (8 j + 4 kh + t in its chunk) holds feature pair 8 t + 2 j + kh.
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
    // evict_last: gemm1's CTAs re-read these rows at every k-step while the weight stream passes through L2.
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    // Position pairs 4 q .. 4 q + 3 (r & 3 = 0..3) take source pairs b, b + 8, b + 16, b + 24: one v4 store each.
    for (int q = threadIdx.x; q < KD / 8; q += blockDim.x) {
      const int w = 4 * q, r = w & 31;
      const uint32_t* sb = s32 + ((w & ~31) | ((r >> 3) << 1) | ((r >> 2) & 1));
      asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n"
                   :: "l"(dst + w), "r"(sb[0]), "r"(sb[8]), "r"(sb[16]), "r"(sb[24]), "l"(pol)
                   : "memory");
    }
    return;
  }
  __shared__ int cnt[32], start[32], fill[32];
  const int tid = threadIdx.x;
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  __shared__ int total;
  if (tid < 32) {
    // Lane e = expert e. Tokens stay in expert order; the items go out busiest expert first (largest work
    // first, so the last wave holds the cheap items), each expert's items adjacent so they share its weights in L2.
    const int e = tid, c = cnt[e], ni = (c + tt - 1) / tt;
    int s = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, s, o);
      if (e >= o) s += v;
    }
    s -= c;
    start[e] = s;
    int off = 0, tot = 0;
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, c, j), nj = __shfl_sync(0xffffffffu, ni, j);
      if (cj > c || (cj == c && j < e)) off += nj;
      tot += nj;
    }
    if (tt > 48) {
      // Wide items: the expert's tokens split evenly over its ni items (each <= tt).
      for (int j = 0; j < ni; ++j) {
        const int a0 = j * c / ni, a1 = (j + 1) * c / ni;
        items[off++] = make_int4(e, s + a0, a1 - a0, 0);
      }
    } else {
      for (int p = 0; p < c; p += tt) items[off++] = make_int4(e, s + p, min(tt, c - p), 0);
    }
    if (e == 0) total = tot;
  }
  __syncthreads();
  for (int it = total + tid; it < max_items; it += blockDim.x) items[it] = make_int4(0, 0, 0, 0);
  for (int r = tid; r < R; r += blockDim.x) perm[R + r] = 0;  // route counters (gemm2 -> norm)
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = r;
  }
}

// ---------------- wgmma variant: A = dequantized weights in registers, B = tokens from swizzled smem ----------------
// K-major B, 128-byte swizzle: a slab is [rows][64 K] (128 B per row, 16 B chunk c of row r at c ^ (r & 7)),
// 8-row groups 1024 B apart. The k16 slice i of a slab starts 32 i bytes in.
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
@@WGMMA_DEFS@@
__device__ __forceinline__ void red_add_f32(float* p, float a) {
  asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory");
}

// Sentinel path (gemm2 without a K-split): gemm1 CTA rb fills its 64-column slice of its item's bf16 y rows
// with all-ones (0xFFFF is a NaN no conversion produces). gemm2 plain-stores y, and the norm polls y itself
// instead of route counters. The fill is
// published to gemm2 by the item's ready counter, and to the norm by the PDL chain (it lands before the trigger
// that lets gemm2, and then the norm, launch).
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void st_el_v4(void* p, uint4 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}
__device__ __forceinline__ void wg_sent_fill(float* yz, const int* __restrict__ perm, int p0, int ntok, int rb) {
  __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(yz);
  // evict_last: the lines stay in L2 for gemm2's stores and the norm's polls.
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  for (int i = threadIdx.x; i < ntok * 8; i += blockDim.x) {
    __nv_bfloat16* row = yb + (size_t)perm[p0 + (i >> 3)] * YS;
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%1,%1,%1}, %2;\n"
                 :: "l"(reinterpret_cast<uint4*>(row + rb * 64) + (i & 7)), "r"(~0u), "l"(pol) : "memory");
  }
}

// One CTA: 128 weight rows (2 wgmma M=64 groups: warp w holds tiles 2w + mt) x N tokens of one item.
// KS > 1 (gemm2 only): the CTA takes K-slice ksi of KS and adds its partial sums into y, which gemm1 zeroed.
template <int MODE, int TT, int STAGES, int N, int KS, bool LR = false>
__device__ __forceinline__ void wg_main(const uint8_t* __restrict__ Wb, const uint8_t* __restrict__ Sb,
                                        uint8_t* smem, uint32_t sbase, const __nv_bfloat16* const* xrow,
                                        int ntok, float gs, int p0, int rb, const int* __restrict__ perm,
                                        void* __restrict__ out, const MulK mk, int* flag, int* rc, int ksi,
                                        float* __restrict__ yz, uint32_t fm, int sent) {
  constexpr int BK = 128, NKS = KD / BK / KS;
  Wb += (size_t)ksi * NKS * 16384;  // NUMA copy: 16 KB per k-step (see wg_item)
#if WG_S5
  // 5-bit code: the group's 1 KB base table [thread][mt], then 640 B per k-step.
  const uint2 bcv = *reinterpret_cast<const uint2*>(Sb + threadIdx.x * 8);
  Sb += 1024 + (size_t)ksi * NKS * 640;
  constexpr int S_CP = 40, S_KB = 640;
#else
  Sb += (size_t)ksi * NKS * 1024;
  constexpr int S_CP = 64, S_KB = 1024;
#endif
  constexpr int W_ST = 8192, S_ST = 1024, X_ST = TT * 256, ST = W_ST + S_ST + X_ST;
  constexpr int NXL = (N * 16 + 127) / 128;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // Each thread's copies are fixed for the whole K loop; a k-step only moves the sources (running pointers) and
  // the stage. Global weight order [group of 8 tiles][k-chunk][tile][512 B], so a CTA's k-step is 8 KB contiguous:
  // copy i of thread (warp, lane) is 16 B of tile warp + 4 (i >> 1), k-chunk half kg = i & 1.
  const uint8_t* wsrc = Wb + warp * 512 + lane * 16;
  const uint32_t wdst = warp * 1024 + lane * 16;
  // Scales (_pack_scales_wg) [group][k-step][thread][kgl][mt][row g / g + 8]: a k-step's 1 KB is copied by
  // threads 0..63 as is.
  const uint8_t* ssrc = Sb + tid * 16;
  const uint32_t sdst = W_ST + tid * 16;
  // Wide items (N > 48): no per-thread x pointer arrays (register pressure); each copy reads its token row's base
  // from the shared xrow table instead.
  constexpr bool WD = N > 48;
  constexpr int NXA = WD ? 1 : NXL;
  const uint8_t* xsrc[NXA];
  uint32_t xdst[NXA];
  bool xon[NXA];
  int xks = ksi * NKS * BK;
  // gemm2's wide items: the item's inter rows are contiguous (p0 + row), so copy i of a thread is one running
  // pointer plus i * 8 rows (an immediate) and one fixed smem offset plus i * 1 KB; no row table, and only the last
  // copy has a predicate (rows ntok..N-1 can sit only there and are skipped).
  const uint8_t* xg = nullptr;
  uint32_t xgd = 0;
  // Only the last copy (rows N-8..N-1) can hold padding rows (ntok > N - 8): skip it there.
  const bool xlast = (tid >> 4) + 8 * (NXL - 1) < ntok;
  if constexpr (WD && MODE == 2) {
    xg = reinterpret_cast<const uint8_t*>(xrow[0] + (size_t)(tid >> 4) * KD + ksi * NKS * BK + (tid & 15) * 8);
    const int c = tid & 15, row = tid >> 4;
    xgd = W_ST + S_ST + (c >> 3) * (TT * 128) + row * 128 + (((c & 7) ^ (row & 7)) << 4);
  }
  // gemm1's wide items: a thread's token rows (row + 8 i) are fixed, so keep their token ids in registers, two
  // 16-bit ids per register (M < 65536 tokens): one IMAD.WIDE per copy, no table read. Rows ntok..N-1 (only in the
  // last copy) are skipped.
  uint32_t xtk[WD && MODE == 1 ? (NXL + 1) / 2 : 1];
  if constexpr (WD && MODE == 1) {
    const int c = tid & 15, row = tid >> 4;
    xg = reinterpret_cast<const uint8_t*>(xrow[0]) - (size_t)(perm[p0] >> 3) * KD * 2 + (size_t)(ksi * NKS * BK + c * 8) * 2;
#pragma unroll
    for (int j = 0; j < (NXL + 1) / 2; ++j) {
      const int r0 = row + 16 * j, r1 = r0 + 8;
      const uint32_t t0 = r0 < ntok ? (uint32_t)(perm[p0 + r0] >> 3) : 0u;
      const uint32_t t1 = (2 * j + 1 < NXL && r1 < ntok) ? (uint32_t)(perm[p0 + r1] >> 3) : 0u;
      xtk[j] = t0 | (t1 << 16);
    }
    xgd = W_ST + S_ST + (c >> 3) * (TT * 128) + row * 128 + (((c & 7) ^ (row & 7)) << 4);
  }
#pragma unroll
  for (int i = 0; i < (WD ? 0 : NXL); ++i) {
    const int idx = tid + i * 128, row = idx >> 4, c = idx & 15;
    xon[i] = idx < N * 16 && row < ntok;
    xsrc[i] = reinterpret_cast<const uint8_t*>(xrow[xon[i] ? row : 0] + ksi * NKS * BK + c * 8);
    xdst[i] = W_ST + S_ST + (c >> 3) * (TT * 128) + row * 128 + (((c & 7) ^ (row & 7)) << 4);
  }
  // Running sources: each load call issues step `ks` and advances them by one k-step.
  // NUMA copy: k-step page 0 sits at +0 and +4 KB, page 1 at +12 KB and +8 KB; bit ks of fm picks this SM's
  // partition's copy (see wg_item).
  auto load_ws = [&](uint32_t st) {
    const uint32_t d0 = (fm & 1u) << 12;
    fm >>= 1;
    const uint8_t* p0 = wsrc + d0;
    const uint8_t* p1 = wsrc + (12288 - d0);
    cp_async16(st + wdst, p0);
    cp_async16(st + wdst + 512, p1);
    cp_async16(st + wdst + 4096, p0 + 2048);
    cp_async16(st + wdst + 4608, p1 + 2048);
    if (tid < S_CP) cp_async16(st + sdst, ssrc);
    wsrc += 16384;
    ssrc += S_KB;
  };
  auto load_x = [&](uint32_t st) {
    if constexpr (WD && MODE == 2) {
#pragma unroll
      for (int i = 0; i < NXL; ++i) if (i < NXL - 1 || xlast) cp_async16(st + xgd + i * 1024, xg + (size_t)i * 8 * KD * 2);
      xg += BK * 2;
      return;
    }
    if constexpr (WD && MODE == 1) {
#pragma unroll
      for (int i = 0; i < NXL; ++i) {
        const uint32_t t = (i & 1) ? (xtk[i >> 1] >> 16) : (xtk[i >> 1] & 0xffffu);
        if (i < NXL - 1 || xlast) cp_async16(st + xgd + i * 1024, xg + (size_t)t * (KD * 2));
      }
      xg += BK * 2;
      return;
    }
    if constexpr (WD) {
#pragma unroll
      for (int i = 0; i < NXL; ++i) {
        const int idx = tid + i * 128, row = idx >> 4, c = idx & 15;
        if (idx < N * 16 && row < ntok)
          cp_async16(st + W_ST + S_ST + (c >> 3) * (TT * 128) + row * 128 + (((c & 7) ^ (row & 7)) << 4), xrow[row] + xks + c * 8);
      }
      xks += BK;
      return;
    }
#pragma unroll
    for (int i = 0; i < NXA; ++i) {
      if (xon[i]) cp_async16(st + xdst[i], xsrc[i]);
      xsrc[i] += BK * 2;
    }
  };
  // wgmma B descriptor, low word: start address >> 4 plus the leading byte offset field (1); high word constant.
  const uint32_t dhi = (uint32_t)(1024 >> 4) | (1u << 30);

  float acc[2][N / 2];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < N / 2; ++b) acc[a][b] = 0.f;

  // Prefetch distance STAGES - 2: the slot refilled at step ks was read by step ks - 2, whose wgmmas are done
  // (at most one wgmma group, the latest, is in flight after each commit).
  constexpr int DIST = (N <= NMMA || WAIT0) ? STAGES - 1 : STAGES - 2;
  // Weights do not depend on the previous kernel: issue the prologue's weight loads before waiting on it (PDL).
  // They all land in cp.async group 0, which every later wait covers.
#pragma unroll
  for (int s = 0; s < DIST; ++s) load_ws(sbase + s * ST);
  if (MODE == 1 && yz != nullptr) {
    if (sent) {
      wg_sent_fill(yz, perm, p0, ntok, rb);
    } else {
      // gemm2 adds K-split partials into y: zero this CTA's 64-column slice of its tokens' y rows (published to
      // gemm2 by this item's ready counter, like inter).
      const uint64_t pol = pol_evict_last();
      for (int i = tid; i < ntok * 16; i += 128)
        st_el_v4(reinterpret_cast<uint4*>(yz + (size_t)perm[p0 + (i >> 4)] * KD + rb * 64) + (i & 15), make_uint4(0u, 0u, 0u, 0u), pol);
    }
  }
  if (MODE == 2) {
    // gemm1 waited for the routing and launched us only after all its CTAs started, so they can all finish
    // while we spin: wait only for this item's rows of inter.
    flag_wait(flag, 2 * KD / 128);
    griddep_launch();
  }
#pragma unroll
  for (int s = 0; s < DIST; ++s) { load_x(sbase + s * ST); cp_async_commit(); }

  const uint32_t qoff = warp * 2048 + lane * 16, swoff = W_ST + tid * 4, shoff = W_ST + 512 + tid;
  const uint32_t send = sbase + STAGES * ST;
  uint32_t sld = sbase + DIST * ST, scp = sbase;  // stage being loaded, stage being computed
  for (int ks = 0; ks < NKS; ++ks) {
    cp_async_wait<DIST - 1>();
    __syncthreads();
    {
      const int nk = ks + DIST;
      if (nk < NKS) { load_ws(sld); load_x(sld); }
      cp_async_commit();
      sld += ST;
      if (sld == send) sld = sbase;
    }
    const uint32_t cur = scp;
    const uint32_t xs = scp + W_ST + S_ST;
    const uint64_t dbase = ((uint64_t)dhi << 32) | (uint64_t)((1u << 16) + (xs >> 4));
    scp += ST;
    if (scp == send) scp = sbase;
#if WG_S5
    const uint32_t s5w = lds32(cur, swoff);
    const uint32_t s5h = lds8(cur, shoff);
#define WG_SP(kgl, mt) wg_sp5(s5w, s5h, bcv, kgl, mt, mk)
#else
    const uint2 sc = *reinterpret_cast<const uint2*>(smem + (cur - sbase) + W_ST + tid * 8);
#define WG_SP(kgl, mt) scale_pair(prmt((kgl) ? sc.y : sc.x, 0x4140 + (mt) * 0x0202), mk)
#endif
    if constexpr (N >= FINE || LR) {
      // Wide N: one wgmma group per (kgl, mt) with one group in flight, so only 2 x 16 A registers are live
      // next to the N accumulators; the dequant of the next group overlaps the previous group's wgmmas.
#pragma unroll
      for (int kgl = 0; kgl < 2; ++kgl)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          uint32_t a[4][4];
          const uint4 q = lds128q(cur, qoff, mt * 2 + kgl);
          const uint32_t sp = WG_SP(kgl, mt);
          dequant_gh(q.x, sp, a[0], mk);
          dequant_gh(q.y, sp, a[1], mk);
          dequant_gh(q.z, sp, a[2], mk);
          dequant_gh(q.w, sp, a[3], mk);
          wg_fence();
#pragma unroll
          for (int i = 0; i < 4; ++i) wgmma_rs<N>(acc[mt], a[i], dbase + (uint64_t)(kgl * (TT * 8) + i * 2));
          wg_commit();
          if (kgl == 1 && mt == 1) wg_wait<0>(); else wg_wait<1>();
        }
      continue;
    }
    uint32_t a[2][2][4][4];
#pragma unroll
    for (int kgl = 0; kgl < 2; ++kgl) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const uint4 q = lds128q(cur, qoff, mt * 2 + kgl);
        // One block per row: both halves of every A register take the same scale (rows g and g + 8).
        const uint32_t sp = WG_SP(kgl, mt);
        dequant_gh(q.x, sp, a[kgl][mt][0], mk);
        dequant_gh(q.y, sp, a[kgl][mt][1], mk);
        dequant_gh(q.z, sp, a[kgl][mt][2], mk);
        dequant_gh(q.w, sp, a[kgl][mt][3], mk);
      }
      if constexpr (N <= NMMA) {
        // Small N: mma.sync overlaps with the dequant ALU work, RS wgmma does not.
#pragma unroll
        for (int nt = 0; nt < N / 8; ++nt)
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int row = nt * 8 + (lane & 7);
            uint32_t b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, xs + kgl * (TT * 128) + row * 128 + (((jj * 4 + (lane >> 3)) ^ (row & 7)) << 4));
            mma16816(&acc[0][nt * 4], a[kgl][0][2 * jj], b0, b1);
            mma16816(&acc[1][nt * 4], a[kgl][1][2 * jj], b0, b1);
            mma16816(&acc[0][nt * 4], a[kgl][0][2 * jj + 1], b2, b3);
            mma16816(&acc[1][nt * 4], a[kgl][1][2 * jj + 1], b2, b3);
          }
      } else {
        wg_fence();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint64_t desc = dbase + (uint64_t)(kgl * (TT * 8) + i * 2);
          wgmma_rs<N>(acc[0], a[kgl][0][i], desc);
          wgmma_rs<N>(acc[1], a[kgl][1][i], desc);
        }
        wg_commit();
        if (MINB >= 4) wg_wait<0>();
        else if (WAIT0) { if (kgl == 1) wg_wait<0>(); } else wg_wait<1>();
      }
    }
  }
#undef WG_SP
  wg_wait<0>();
  cp_async_wait<0>();
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int b = 0; b < N / 2; ++b) asm volatile("" : "+f"(acc[mt][b]) :: "memory");

  const int g = lane >> 2, t = lane & 3;
  if (MODE == 1 || KS == 1) {
    // Coalesced epilogue: the CTA's output tile is staged in the (now idle) ring smem and written as 16 B pieces
    // of whole token rows. gemm1: 64 inter features (one 128 B K-chunk in kpos_wg order) per token row, padded
    // to 144 B. gemm2 without a K-split: 128 bf16 y rows per token. With a K-split it adds fp32 partials below.
    __syncthreads();
    if (MODE == 1) {
      constexpr int RS = 72;
      __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int f = kpos_wg((warp * 2 + mt) * 8 + g);
#pragma unroll
        for (int nt = 0; nt < N / 8; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int n = nt * 8 + 2 * t + h;
            const float gt = acc[mt][nt * 4 + h] * gs, up = acc[mt][nt * 4 + 2 + h] * gs;
            tile[n * RS + f] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
          }
      }
      __syncthreads();
      __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out) + (size_t)p0 * KD + rb * 64;
      const uint64_t pol = pol_evict_last();
      for (int i = tid; i < ntok * 8; i += 128) {
        const int row = i >> 3, c = i & 7;
        st_el_v4(o + (size_t)row * KD + c * 8, *reinterpret_cast<const uint4*>(tile + row * RS + c * 8), pol);
      }
      flag_signal(flag);
    } else {
      // y in bf16 (as SGLang's gemm2 output): 128 rows per token, padded to 272 B (conflict-free scatter).
      constexpr int RS = 136;
      __nv_bfloat16* tile = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r = (warp * 2 + mt) * 16 + g;
#pragma unroll
        for (int nt = 0; nt < N / 8; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int n = nt * 8 + 2 * t + h;
            tile[n * RS + r] = __float2bfloat16(acc[mt][nt * 4 + h] * gs);
            tile[n * RS + r + 8] = __float2bfloat16(acc[mt][nt * 4 + 2 + h] * gs);
          }
      }
      __syncthreads();
      // Sentinel publish (see wg_sent_fill): the 16 threads of a token row each store 8 values of y. The norm
      // polls y itself and sums its squares.
      __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(out);
      const int c = tid & 15;
      for (int i = tid; i < ntok * 16; i += 128) {
        const int row = i >> 4;
        *reinterpret_cast<uint4*>(yb + (size_t)perm[p0 + row] * YS + rb * 128 + c * 8) =
            *reinterpret_cast<const uint4*>(tile + row * RS + c * 8);
      }
    }
    return;
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int T = rb * 8 + warp * 2 + mt;
#pragma unroll
    for (int nt = 0; nt < N / 8; ++nt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = nt * 8 + 2 * t + h;
        if (n < ntok) {
          if (MODE == 1) {
            const float gt = acc[mt][nt * 4 + h] * gs, up = acc[mt][nt * 4 + 2 + h] * gs;
            const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(out)[(size_t)(p0 + n) * KD + kpos_wg(8 * T + g)] = __float2bfloat16(v);
          } else {
            float* y = reinterpret_cast<float*>(out) + (size_t)perm[p0 + n] * KD + 16 * T + g;
            if (KS > 1) {
              red_add_f32(y, acc[mt][nt * 4 + h] * gs);
              red_add_f32(y + 8, acc[mt][nt * 4 + 2 + h] * gs);
            } else {
              y[0] = acc[mt][nt * 4 + h] * gs;
              y[8] = acc[mt][nt * 4 + 2 + h] * gs;
            }
          }
        }
      }
    }
  }
  if (MODE == 1) {
    flag_signal(flag);
  } else {
    // Route counters for the norm: each of the RB2 CTAs of an item adds 1 to each of its tokens' routes.
    __syncthreads();
    if (tid < ntok) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(rc + perm[p0 + tid]) : "memory");
  }
}

// SM partitions (bit smid), region homes c(R) of the wg NUMA copy (_wg_numa) and whether the probe succeeded.
struct WgPL { uint32_t sm[8]; uint32_t c[16]; int ok; };
template <int MODE, int TT, int STAGES, int KS>
__device__ __forceinline__ void wg_item(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ perm, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int tiles_per_expert, int* __restrict__ rc, float* __restrict__ yz, const int y,
    const WgPL& plt, int sent) {
  constexpr int KG = KD / 64;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  constexpr int XR = TT == 16 ? 32 : TT;  // the TT16 kernel takes items of up to 32 tokens
  __shared__ const __nv_bfloat16* xrow[XR];
  const int4 it = items[y];
  const int ntok = it.z;
  if (ntok == 0) return;
  const int nrb = tiles_per_expert >> 3;  // blockIdx.x = ksi * nrb + rb
  const int e = it.x, p0 = it.y, rb = blockIdx.x % nrb, ksi = blockIdx.x / nrb;
  const int tid = threadIdx.x;
  if (tid < XR) {
    int row = 0;
    if (tid < ntok) row = (MODE == 1) ? (perm[p0 + tid] >> 3) : (p0 + tid);
    xrow[tid] = X + (size_t)row * KD;
  }
  __syncthreads();
  // NUMA-local copy (see _wg_numa): logical 8 KB k-step m (pages 2m, 2m + 1) is stored twice in physical pages
  // 4m..4m+3 as (2m, 2m, 2m+1, 2m+1) at slots (0, 1, 3, 2): slots 0 and 3 are homed in L2 partition
  // pi(m) = parity(m & 0x2A) ^ c(R), slots 1 and 2 in the other. A CTA's k-steps lie in one 2 MB region R; bit ks of
  // fm is pi(m0 + ks) ^ q for this SM's partition q (m0 is a multiple of 16, so bits 1 and 3 of ks and bit 5 of m0).
  const size_t m0 = (((size_t)e * tiles_per_expert + rb * 8) * KG * 512 + (size_t)ksi * (KD / 128 / (MODE == 2 ? KS : 1)) * 8192) >> 13;
  const uint8_t* Wb = W + (m0 - (size_t)ksi * (KD / 128 / (MODE == 2 ? KS : 1))) * 16384;
  uint32_t fm = 0x55555555u;
  if (plt.ok) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const int R = (int)(m0 >> 7);
    const uint32_t q = (plt.sm[(smid >> 5) & 7] >> (smid & 31)) & 1u;
    const uint32_t c = (plt.c[(R >> 5) & 15] >> (R & 31)) & 1u;
    fm = 0x33cc33ccu ^ (0u - ((((uint32_t)(m0 >> 5)) & 1u) ^ c ^ q));
  }
  const uint8_t* Sb = S + ((size_t)e * (tiles_per_expert >> 3) + rb) * (WG_S5 ? 1024 + KD / 128 * 640 : KD / 128 * 1024);
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  uint8_t* smem = smem_raw + (sbase - sraw);
  const float gs = gsc[e];
  const int nt = (ntok + 7) >> 3;
  // The item's ready counter (its unused .w, zeroed by the routing): gemm1 CTAs add 1 when their rows of inter
  // are written, gemm2 CTAs wait for all RB1 of them instead of for the whole gemm1 grid.
  int* flag = const_cast<int*>(reinterpret_cast<const int*>(items + y)) + 3;
  // TT = WIDE: items of up to 48 tokens run the TT48 ring (3 stages), wider ones a 2-stage ring of WIDE-row x slots
  // in the same shared memory.
  // Items of up to NDEEP tokens run N-row x slots with as many stages as the same shared memory holds (8: 6, 16: 5,
  // 24: 4): they are latency-bound on the weight prefetch.
#define WG_CASE(K) \
  if (nt == K) { if constexpr (TT == 16 && 8 * K > 16 && 8 * K <= 32) { \
    wg_main<MODE, 32, STAGES * (9216 + 16 * 256) / (9216 + 32 * 256), 8 * K, KS, true>(Wb, Sb, smem, sbase, xrow, ntok, gs, p0, rb, perm, out, MulK(tiles_per_expert), flag, rc, ksi, yz, fm, sent); \
  } else if constexpr (8 * K <= TT) { \
    constexpr bool wide = TT == WIDE && 8 * K > 48, deep = TT == WIDE && 8 * K <= NDEEP; \
    constexpr int DSTG = std::max(STAGES * (9216 + 48 * 256), 2 * (9216 + TT * 256)) / (9216 + 8 * K * 256); \
    wg_main<MODE, deep ? 8 * K : (TT == WIDE && !wide) ? 48 : TT, wide ? 2 : deep ? DSTG : STAGES, 8 * K, KS>(Wb, Sb, smem, sbase, xrow, ntok, gs, p0, rb, perm, out, MulK(tiles_per_expert), flag, rc, ksi, yz, fm, sent); } return; }
  WG_CASE(1) WG_CASE(2) WG_CASE(3) WG_CASE(4) WG_CASE(5) WG_CASE(6) WG_CASE(7) WG_CASE(8)
  WG_CASE(9) WG_CASE(10) WG_CASE(11) WG_CASE(12) WG_CASE(13) WG_CASE(14) WG_CASE(15) WG_CASE(16)
#undef WG_CASE
}

// The main launch has one grid row per item row up to a likely-sufficient count (rows, see _wg_rows), so few empty
// CTAs delay gemm2's launch. SPILL launches (2 rows, after the main gemm2) loop over the item rows from y0 on, which
// are empty on almost every routing.
template <int MODE, int TT, int STAGES, int KS, int SPILL>
__global__ void __launch_bounds__(128, TT == WIDE ? WIDE_MINB : MINB) wg_gemm_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ perm, const __nv_bfloat16* __restrict__ X,
    void* __restrict__ out, int tiles_per_expert, int* __restrict__ rc, float* __restrict__ yz, int y0, int ny,
    const __grid_constant__ WgPL plt, int sent) {
  // PDL: gemm1 needs the routing before anything else, and lets gemm2 launch only once the routing is complete,
  // so gemm2 may read items/perm (and stream its weights) before it waits for gemm1's inter.
  // A SPILL gemm1 needs no wait: it launches only after every main gemm2 CTA passed its item's flag wait, so the
  // routing (which every main gemm1 CTA waited for) is complete.
  if (MODE == 1) {
    if (!SPILL) griddep_wait();
    // A SPILL gemm1 on the sentinel path fills all its items' y slices before it lets gemm2 (and so the norm,
    // which polls y without waiting on the grid) launch.
    if (SPILL && sent && yz != nullptr) {
      for (int y = y0 + blockIdx.y; y < ny; y += gridDim.y) {
        const int4 it = items[y];
        if (it.z == 0) break;
        wg_sent_fill(yz, perm, it.y, it.z, blockIdx.x % (tiles_per_expert >> 3));
      }
    }
    griddep_launch();
  }
  if constexpr (!SPILL) {
    wg_item<MODE, TT, STAGES, KS>(W, S, gsc, items, perm, X, out, tiles_per_expert, rc, yz, blockIdx.y, plt, sent);
  } else {
    for (int y = y0 + blockIdx.y; y < ny; y += gridDim.y) {
      if (items[y].z == 0) return;
      __syncthreads();
      wg_item<MODE, TT, STAGES, KS>(W, S, gsc, items, perm, X, out, tiles_per_expert, rc, yz, y, plt, sent);
    }
  }
}

template <int MODE, int TT, int STAGES, int KS, int SPILL>
static void launch_wg2(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor perm,
                       torch::Tensor X, torch::Tensor out, int tiles, float* yz, int y0, int rows, const WgPL& plt, int sent) {
  constexpr int SMEM = (TT == WIDE ? std::max(STAGES * (9216 + 48 * 256), 2 * (9216 + TT * 256))
                                    : STAGES * (8192 + 1024 + TT * 256)) + 1024;
  auto kern = wg_gemm_kernel<MODE, TT, STAGES, KS, SPILL>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); init = true; }
  launch_pdl(kern, dim3(tiles / 8 * KS, rows), dim3(128), SMEM, W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(),
             gs.data_ptr<float>(), reinterpret_cast<const int4*>(items.data_ptr<int>()), perm.data_ptr<int>(),
             reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), out.data_ptr(), tiles,
             perm.data_ptr<int>() + perm.size(0) / 2, yz, y0, (int)items.size(0), plt, sent);  // perm's second half: the route counters
}
template <int MODE, int TT, int STAGES, int KS>
static void launch_wg(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor perm,
                      torch::Tensor X, torch::Tensor out, int tiles, float* yz, int y0, int rows, const WgPL& plt, int sent) {
  if (y0 == 0) launch_wg2<MODE, TT, STAGES, KS, 0>(W, S, gs, items, perm, X, out, tiles, yz, 0, rows, plt, sent);
  else launch_wg2<MODE, TT, STAGES, KS, 1>(W, S, gs, items, perm, X, out, tiles, yz, y0, rows, plt, sent);
}

// ks: gemm2's K-split (gemm2 then adds its partial sums into y). gemm1 with ks > 1 zeroes y (passed as yz) for it.
// ks == 1 is the sentinel path: gemm1 fills the bf16 y (passed as yz) with all-ones, and gemm2 takes nw as yz.
void gemm_wg(int64_t mode, int64_t tt, int64_t stages, int64_t ks, torch::Tensor W, torch::Tensor S,
             torch::Tensor gs, torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out,
             int64_t tiles, torch::Tensor yz, int64_t y0, int64_t rows, torch::Tensor plh) {
  const int sent = ks == 1;
  TORCH_CHECK(!sent || (mode == 1 ? yz.scalar_type() == at::kBFloat16 && yz.size(1) == YS
                                  : yz.scalar_type() == at::kFloat && yz.numel() == KD), "gemm_wg: bad sentinel y / nw");
  float* yzp = (mode == 1 || sent) ? reinterpret_cast<float*>(yz.data_ptr()) : nullptr;
  WgPL plt;
  static_assert(sizeof(WgPL) == 25 * 4, "WgPL");
  TORCH_CHECK(plh.numel() == 25 && !plh.is_cuda() && plh.dtype() == torch::kInt32, "gemm_wg: bad layout table");
  memcpy(&plt, plh.data_ptr<int>(), sizeof(WgPL));
#define WGL(MD, T, SG, K) \
  if (mode == MD && tt == T && stages == SG && (MD == 1 || ks == K)) return launch_wg<MD, T, SG, K>(W, S, gs, items, perm, X, out, (int)tiles, yzp, (int)y0, (int)rows, plt, sent);
  WGL(1, 8, 5, 1) WGL(1, 16, 4, 1) WGL(1, 48, 3, 1)
  WGL(2, 48, 3, 1) WGL(2, 8, 5, 2) WGL(2, 16, 4, 2)
  WGL(1, WIDE, 3, 1) WGL(2, WIDE, 3, 1)
#undef WGL
  TORCH_CHECK(false, "bad wg config");
}

// ---------------- stream-K warp GEMM for small M (one n-tile of <= 8 tokens per item) ----------------
__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldg_stream2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void red_add(float* p, float a) {
  asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(a) : "memory");
}
__device__ __forceinline__ void red_add2(float* p, float a, float b) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
}
// Feature f (natural order) -> offset in the B-fragment layout: per 64-wide chunk, lane t's 16 values
// (k16 steps j = 0..3, each {2t, 2t+1, 2t+8, 2t+9} of the K-permuted positions) are contiguous.
__device__ __forceinline__ int opos(int f) {
  const int pos = kpos(f), q = pos & 15;
  return (pos & ~63) | (((q & 7) >> 1) << 4) | (((pos >> 4) & 3) << 2) | (q & 1) | ((q >> 3) << 1);
}
__device__ __forceinline__ int osrc(int o) {  // inverse of opos: layout offset -> natural feature
  const int t = (o >> 4) & 3, j = (o >> 2) & 3, e = o & 3;
  const int pos = (o & ~63) | (j << 4) | (2 * t + (e & 1) + 8 * (e >> 1));
  const int w = pos & 31;
  return pos - w + (w >> 1) + 16 * (w & 1);
}

// Block 0: routing. Blocks 1..M: token m's B-layout copy of x, zeroing of its local h / y rows and a slice of cnt.
__global__ void route_sk_kernel(const int* __restrict__ ids, int M, int lstart, int tt, int4* __restrict__ items,
                                int* __restrict__ nitems, int* __restrict__ perm,
                                const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xf,
                                float* __restrict__ h, float* __restrict__ y, int* __restrict__ cnt, int ncnt) {
  griddep_launch();  // gemm1 waits for our completion itself
  const int tid = threadIdx.x;
  const int R = M * 8;
  if (blockIdx.x > 0) {  // one block per route: zero its h / y rows (if local) and a slice of cnt
    const int r = blockIdx.x - 1, m = r >> 3;
    if ((r & 7) == 0) {  // and token m's B-layout copy of x
      __shared__ __align__(16) __nv_bfloat16 xsm[KD];
      const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)m * KD);
      __nv_bfloat16* dst = xf + (size_t)m * KD;
      for (int i = tid; i < KD / 8; i += blockDim.x) reinterpret_cast<uint4*>(xsm)[i] = src[i];
      __syncthreads();
      for (int o = tid; o < KD; o += blockDim.x) dst[o] = xsm[osrc(o)];
    }
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((unsigned)(ids[r] - lstart) < 32u) {
      float4* hr = reinterpret_cast<float4*>(h + (size_t)r * 2 * KD);
      float4* yr = reinterpret_cast<float4*>(y + (size_t)r * KD);
      for (int i = tid; i < 2 * KD / 4; i += blockDim.x) hr[i] = z;
      for (int i = tid; i < KD / 4; i += blockDim.x) yr[i] = z;
    }
    const int per = (ncnt + R - 1) / R;
    const int hi = min(ncnt, (r + 1) * per);
    for (int i = r * per + tid; i < hi; i += blockDim.x) cnt[i] = 0;
    return;
  }
  __shared__ int scnt[32], start[32], fill[32];
  if (tid < 32) { scnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) atomicAdd(&scnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0, it = 0;
    for (int e = 0; e < 32; ++e) {
      start[e] = s;
      const int c = scnt[e];
      for (int p = 0; p < c; p += tt) items[it++] = make_int4(e, s + p, min(tt, c - p), 0);
      s += c;
    }
    *nitems = it;
  }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    const unsigned e = (unsigned)(ids[r] - lstart);
    if (e < 32u) perm[start[e] + atomicAdd(&fill[e], 1)] = r;
  }
}

// Work = nitems x (tiles / RT) units x 64 K-chunks of 64, split evenly over all warps (stream-K).
// Each chunk: RT x (16 rows x 64 K) of weights, loaded straight into mma A fragments, DEPTH chunks in flight.
// MODE 1: partial sums go to h[route][2f + {gate, up}] (fp32, red.add) and the warp that completes a unit
// applies SwiGLU into bf16 inter (B layout). MODE 2: partial sums * gs go to y[route][f] with red.add.
// Launched as exactly one wave (SMs x co-resident CTAs), since the work per warp is equal.
template <int MODE, int RT, int DEPTH, int NT>
__global__ void __launch_bounds__(128) sk_gemm_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const float* __restrict__ gsc,
    const int4* __restrict__ items, const int* __restrict__ nitems_p, const int* __restrict__ perm,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ accb, __nv_bfloat16* __restrict__ inter,
    int* __restrict__ cnt, int tiles, int log2u) {
  if (MODE == 1) {  // everything gemm1 reads first comes from the routing kernel
    griddep_wait();
    griddep_launch();
  }
  const int lane = threadIdx.x & 31;
  const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nw = (gridDim.x * blockDim.x) >> 5;
  const int g = lane >> 2, t = lane & 3;
  const long long T = (long long)(*nitems_p) << (log2u + 6);
  const int c0 = (int)(T * gw / nw), c1 = (int)(T * (gw + 1) / nw);
  if (c0 >= c1) return;
  const int umask = (1 << log2u) - 1;
  const MulK mk(tiles);

  const uint8_t* wp = nullptr;
  const uint8_t* sp = nullptr;
  const __nv_bfloat16* bp[NT];
  uint4 qa[DEPTH][RT];
  uint2 qs[DEPTH][RT];
  uint4 qb[DEPTH][NT][2];

  auto set_load = [&](int u) {
    const int4 it = items[u >> log2u];
    // Weights are in groups of 8 tiles ([group][k-chunk][8 tiles][512 B]); this unit is half h of its group.
    const size_t tb = (size_t)it.x * tiles + (size_t)(u & umask) * RT;
    const size_t h = (tb >> 2) & 1;
    wp = W + (tb & ~(size_t)7) * 64 * 512 + h * (4 * 512) + lane * 16;
    sp = S + (tb & ~(size_t)7) * 64 * 64 + h * (4 * 64) + g * 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = nt * 8 + g;
      bp[nt] = nullptr;
      if (n < it.z) {
        const int row = (MODE == 1) ? (perm[it.y + n] >> 3) : (it.y + n);
        bp[nt] = X + (size_t)row * KD + t * 16;
      }
    }
  };
// Weights (and the routing) first, then the activations: MODE 2 issues its first weight loads before it waits
// for gemm1 (PDL). Its activations are gemm1's output, so they are read through L2 (ld.cg), never the nc path.
#define SK_LOADW(C, D)                                                                 \
  {                                                                                    \
    const int c_ = (C);                                                                \
    const int kc = c_ & 63;                                                            \
    if (kc == 0 || c_ == c0) set_load(c_ >> 6);                                        \
    _Pragma("unroll") for (int r = 0; r < RT; ++r) {                                   \
      qa[D][r] = ldg_stream(wp + (size_t)(kc * 8 + r) * 512);                          \
      qs[D][r] = ldg_stream2(sp + (size_t)(kc * 8 + r) * 64);                          \
    }                                                                                  \
  }
#define SK_LOADB(C, D)                                                                 \
  {                                                                                    \
    const int kc = (C) & 63;                                                           \
    _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) {                                \
      if (bp[nt] != nullptr) {                                                         \
        const uint4* b_ = reinterpret_cast<const uint4*>(bp[nt] + kc * 64);            \
        qb[D][nt][0] = (MODE == 1) ? __ldg(b_) : __ldcg(b_);                           \
        qb[D][nt][1] = (MODE == 1) ? __ldg(b_ + 1) : __ldcg(b_ + 1);                   \
      } else {                                                                         \
        qb[D][nt][0] = make_uint4(0, 0, 0, 0);                                         \
        qb[D][nt][1] = make_uint4(0, 0, 0, 0);                                         \
      }                                                                                \
    }                                                                                  \
  }
#define SK_LOAD(C, D) { SK_LOADW(C, D) SK_LOADB(C, D) }

  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[r][nt][i] = 0.f;

#pragma unroll
  for (int d = 0; d < DEPTH; ++d)
    if (c0 + d < c1) SK_LOADW(c0 + d, d)
  if (MODE == 2) {
    griddep_wait();
    griddep_launch();
  }
#pragma unroll
  for (int d = 0; d < DEPTH; ++d)
    if (c0 + d < c1) SK_LOADB(c0 + d, d)

  int ustart = c0;
  for (int base = c0; base < c1; base += DEPTH) {
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) {
      const int c = base + d;
      if (c < c1) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const uint4 q = qa[d][r];
          const uint2 sc = qs[d][r];
          const uint32_t g01 = scale_pair(prmt(sc.x, 0x4140), mk), g23 = scale_pair(prmt(sc.x, 0x4342), mk);
          const uint32_t h01 = scale_pair(prmt(sc.y, 0x4140), mk), h23 = scale_pair(prmt(sc.y, 0x4342), mk);
          uint32_t a[4];
          dequant(q.x, g01, h01, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][0].x, qb[d][nt][0].y);
          dequant(q.y, g01, h01, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][0].z, qb[d][nt][0].w);
          dequant(q.z, g23, h23, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][1].x, qb[d][nt][1].y);
          dequant(q.w, g23, h23, a, mk);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma16816(acc[r][nt], a, qb[d][nt][1].z, qb[d][nt][1].w);
        }
        if ((c & 63) == 63 || c == c1 - 1) {
          const int u = c >> 6, nch = c - ustart + 1;
          const int4 it = items[u >> log2u];
          const int tile0 = (u & umask) * RT;
          const float gs = gsc[it.x];
          // Token n = nt * 8 + 2t + hh of the item; its route is perm[it.y + n].
          int rr[NT][2];
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int n = nt * 8 + 2 * t + hh;
              rr[nt][hh] = (n < it.z) ? perm[it.y + n] : -1;
            }
          if (MODE == 2) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int r = 0; r < RT; ++r) {
                const int f = 16 * (tile0 + r) + g;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  if (rr[nt][hh] >= 0) {
                    red_add(accb + (size_t)rr[nt][hh] * KD + f, acc[r][nt][hh] * gs);
                    red_add(accb + (size_t)rr[nt][hh] * KD + f + 8, acc[r][nt][2 + hh] * gs);
                  }
                }
              }
          } else if (nch == 64) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int r = 0; r < RT; ++r) {
                const int o = opos(8 * (tile0 + r) + g);
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                  if (rr[nt][hh] >= 0) {
                    const float gt = acc[r][nt][hh] * gs, up = acc[r][nt][2 + hh] * gs;
                    inter[(size_t)(it.y + nt * 8 + 2 * t + hh) * KD + o] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
                  }
                }
              }
          } else {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int r = 0; r < RT; ++r) {
                const int f = 8 * (tile0 + r) + g;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
                  if (rr[nt][hh] >= 0)
                    red_add2(accb + (size_t)rr[nt][hh] * 2 * KD + 2 * f, acc[r][nt][hh], acc[r][nt][2 + hh]);
              }
            __threadfence();
            __syncwarp();
            int last = 0;
            if (lane == 0) last = (atomicAdd(cnt + u, nch) + nch == 64);
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
              __threadfence();
#pragma unroll
              for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                  const int f = 8 * (tile0 + r) + g;
                  const int o = opos(f);
#pragma unroll
                  for (int hh = 0; hh < 2; ++hh) {
                    if (rr[nt][hh] >= 0) {
                      const float2 v = __ldcg(reinterpret_cast<const float2*>(accb + (size_t)rr[nt][hh] * 2 * KD + 2 * f));
                      const float gt = v.x * gs, up = v.y * gs;
                      inter[(size_t)(it.y + nt * 8 + 2 * t + hh) * KD + o] =
                          __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
                    }
                  }
                }
            }
          }
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
              for (int i = 0; i < 4; ++i) acc[r][nt][i] = 0.f;
          ustart = c + 1;
        }
        if (c + DEPTH < c1) SK_LOAD(c + DEPTH, d)
      }
    }
  }
#undef SK_LOAD
#undef SK_LOADW
#undef SK_LOADB
}

template <int MODE, int RT, int DEPTH, int NT>
static void launch_sk(torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items, torch::Tensor nitems,
                      torch::Tensor perm, torch::Tensor X, torch::Tensor accb, torch::Tensor inter, torch::Tensor cnt,
                      int tiles, int sms) {
  int log2u = 0;
  while ((RT << log2u) < tiles) ++log2u;
  // One wave: stream-K splits the work evenly, so a partial second wave would double the time.
  static int occ = 0;
  if (occ == 0) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, sk_gemm_kernel<MODE, RT, DEPTH, NT>, 128, 0);
  const int blocks = sms * occ;
  launch_pdl(sk_gemm_kernel<MODE, RT, DEPTH, NT>, dim3(blocks), dim3(128), 0,
             W.data_ptr<uint8_t>(), S.data_ptr<uint8_t>(), gs.data_ptr<float>(),
             reinterpret_cast<const int4*>(items.data_ptr<int>()), nitems.data_ptr<int>(), perm.data_ptr<int>(),
             reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), accb.data_ptr<float>(),
             reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), cnt.data_ptr<int>(), tiles, log2u);
}

void route_sk(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor nitems, torch::Tensor perm,
              torch::Tensor xf, torch::Tensor h, torch::Tensor y, torch::Tensor cnt, int64_t tt, int64_t lstart) {
  const int M = x.size(0);
  route_sk_kernel<<<1 + 8 * M, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), M, (int)lstart, (int)tt, reinterpret_cast<int4*>(items.data_ptr<int>()),
      nitems.data_ptr<int>(), perm.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(xf.data_ptr()), h.data_ptr<float>(), y.data_ptr<float>(),
      cnt.data_ptr<int>(), (int)cnt.numel());
}

// RT = 4 row tiles (64 rows) per warp and DEPTH = 1 measured best: more warps beat deeper per-warp queues.
// NT n-tiles of 8 tokens per item share each dequantized A fragment.
void gemm_sk(int64_t mode, int64_t nt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
             torch::Tensor nitems, torch::Tensor perm, torch::Tensor X, torch::Tensor accb, torch::Tensor inter,
             torch::Tensor cnt, int64_t tiles, int64_t sms) {
#define SK_CASE(MD, N) \
  if (mode == MD && nt == N) return launch_sk<MD, 4, 1, N>(W, S, gs, items, nitems, perm, X, accb, inter, cnt, (int)tiles, (int)sms);
  SK_CASE(1, 1) SK_CASE(2, 1) SK_CASE(1, 2) SK_CASE(2, 2) SK_CASE(1, 4) SK_CASE(2, 4)
#undef SK_CASE
  TORCH_CHECK(false, "bad sk config");
}

// out[tok] = sum over local routes k of tw[k] * rmsnorm(y[k] * nw). One CTA per token, 8 features per thread.
// The routing fields and nw are read before waiting for the GEMM (PDL); y is read through L2.
template <typename YT>
__global__ void __launch_bounds__(512) norm_sum_kernel(const YT* __restrict__ y, const float* __restrict__ nw,
                                                       const float* __restrict__ tw, const int* __restrict__ ids,
                                                       __nv_bfloat16* __restrict__ out, float eps, int lo,
                                                       const int* __restrict__ rc, int need) {
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float red[8][16];
  const float4 w0 = reinterpret_cast<const float4*>(nw)[tid * 2];
  const float4 w1 = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
  bool loc[8];
  float sc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    loc[k] = (unsigned)(ids[tok * 8 + k] - lo) < 32u;
    sc[k] = tw[tok * 8 + k];
  }
  float v[8][8], ss[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ss[k] = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[k][i] = 0.f;
  }
  // Route k's y row: its 8 values for this thread times nw, and their sum of squares.
  auto load_route = [&](int k) {
    float4 a, b;
    if constexpr (sizeof(YT) == 4) {
      const float4* yr = reinterpret_cast<const float4*>(y + (size_t)(tok * 8 + k) * KD) + tid * 2;
      a = __ldcg(yr);
      b = __ldcg(yr + 1);
    } else {
      const uint4 q = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(tok * 8 + k) * KD) + tid);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
      a = make_float4(f0.x, f0.y, f1.x, f1.y);
      b = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    v[k][0] = a.x * w0.x; v[k][1] = a.y * w0.y; v[k][2] = a.z * w0.z; v[k][3] = a.w * w0.w;
    v[k][4] = b.x * w1.x; v[k][5] = b.y * w1.y; v[k][6] = b.z * w1.z; v[k][7] = b.w * w1.w;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss[k] += v[k][i] * v[k][i];
  };
  if (rc == nullptr) {
    griddep_wait();
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (loc[k]) load_route(k);
  } else {
    // Each warp reads this token's local routes as they complete (each is complete when all `need` gemm2 CTAs
    // of its item are done): lanes 0..7 poll the route counters, and the warp loads the routes that are ready,
    // so only the last route's row is read after the last gemm2 CTA. bar.warp.sync orders the lanes' acquire
    // before the warp's loads.
    unsigned pend = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) pend |= (unsigned)loc[k] << k;
    while (pend) {
      bool ready = false;
      if (lane < 8 && ((pend >> lane) & 1u)) {
        int c;
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(c) : "l"(rc + tok * 8 + lane) : "memory");
        ready = c >= need;
      }
      const unsigned rm = __ballot_sync(0xffffffffu, ready);
      __syncwarp();
      if (rm == 0u) {
        __nanosleep(100);
        continue;
      }
      pend &= ~rm;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if ((rm >> k) & 1u) load_route(k);
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
    if (lane == 0) red[k][warp] = ss[k];
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (loc[k]) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += red[k][w];
      const float r = rsqrtf(tot / KD + eps) * sc[k];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] += v[k][i] * r;
    }
  }
  uint4 o;
  __nv_bfloat162 p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  o.x = *reinterpret_cast<uint32_t*>(&p[0]);
  o.y = *reinterpret_cast<uint32_t*>(&p[1]);
  o.z = *reinterpret_cast<uint32_t*>(&p[2]);
  o.w = *reinterpret_cast<uint32_t*>(&p[3]);
  reinterpret_cast<uint4*>(out + (size_t)tok * KD)[tid] = o;
}

void norm_sum(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor out,
              double eps, int64_t lo, torch::Tensor perm, int64_t need) {
  // need > 0: perm's second half holds route counters that gemm2 completes to `need` (else wait for the grid).
  const int* rc = need > 0 ? perm.data_ptr<int>() + perm.size(0) / 2 : nullptr;
  if (y.scalar_type() == at::kBFloat16)
    launch_pdl(norm_sum_kernel<__nv_bfloat16>, dim3(out.size(0)), dim3(512), 0,
               reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), nw.data_ptr<float>(),
               tw.data_ptr<float>(), ids.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               (float)eps, (int)lo, rc, (int)need);
  else
    launch_pdl(norm_sum_kernel<float>, dim3(out.size(0)), dim3(512), 0, y.data_ptr<float>(), nw.data_ptr<float>(),
               tw.data_ptr<float>(), ids.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               (float)eps, (int)lo, rc, (int)need);
}

// Sentinel path (see wg_sent_fill): y is bf16 [R][YS]. Every thread polls its 8 values of each route of y until
// none is all-ones, then the CTA sums (y * nw)^2 per route in fp32.
__device__ __forceinline__ uint4 ld_relaxed_v4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ bool has_sent16(uint4 q) {
  return (__vcmpeq2(q.x, ~0u) | __vcmpeq2(q.y, ~0u) | __vcmpeq2(q.z, ~0u) | __vcmpeq2(q.w, ~0u)) != 0u;
}
__global__ void __launch_bounds__(512) norm_sent_kernel(const __nv_bfloat16* __restrict__ y, const float* __restrict__ nw,
                                                        const float* __restrict__ tw, const int* __restrict__ ids,
                                                        __nv_bfloat16* __restrict__ out, float eps, int lo) {
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float tot[8];
  const float4 w0 = reinterpret_cast<const float4*>(nw)[tid * 2];
  const float4 w1 = reinterpret_cast<const float4*>(nw)[tid * 2 + 1];
  bool loc[8];
  float sc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    loc[k] = (unsigned)(ids[tok * 8 + k] - lo) < 32u;
    sc[k] = tw[tok * 8 + k];
  }
  __shared__ float red[16][8];
  uint4 q[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (loc[k]) q[k] = ld_relaxed_v4(reinterpret_cast<const uint4*>(y + (size_t)(tok * 8 + k) * YS) + tid);
  // Each thread polls its own values of y until no all-ones sentinel is left, reloading every pending route at once.
  unsigned pend = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (loc[k] && has_sent16(q[k])) pend |= 1u << k;
  while (pend) {
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (pend & (1u << k)) q[k] = ld_relaxed_v4(reinterpret_cast<const uint4*>(y + (size_t)(tok * 8 + k) * YS) + tid);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if ((pend & (1u << k)) && !has_sent16(q[k])) pend &= ~(1u << k);
  }
  // fp32 sums of (y * nw)^2: per thread, then a transposing butterfly (9 shuffles for 8 routes) leaves route
  // (lane >> 2) & 7's warp sum in lanes with lane & 3 == 0, then 16 warps through shared memory.
  float ss[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ss[k] = 0.f;
    if (loc[k]) {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[k].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[k].y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[k].z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[k].w));
      const float v0 = f0.x * w0.x, v1 = f0.y * w0.y, v2 = f1.x * w0.z, v3 = f1.y * w0.w;
      const float v4 = f2.x * w1.x, v5 = f2.y * w1.y, v6 = f3.x * w1.z, v7 = f3.y * w1.w;
      ss[k] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5 + v6 * v6 + v7 * v7;
    }
  }
  float a4[4], a2[2];
  const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    a4[j] = (b4 ? ss[j + 4] : ss[j]) + __shfl_xor_sync(0xffffffffu, b4 ? ss[j] : ss[j + 4], 16);
#pragma unroll
  for (int j = 0; j < 2; ++j)
    a2[j] = (b3 ? a4[j + 2] : a4[j]) + __shfl_xor_sync(0xffffffffu, b3 ? a4[j] : a4[j + 2], 8);
  float s1 = (b2 ? a2[1] : a2[0]) + __shfl_xor_sync(0xffffffffu, b2 ? a2[0] : a2[1], 4);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
  if ((lane & 3) == 0) red[warp][lane >> 2] = s1;
  __syncthreads();
  if (tid < 128) {
    float s = red[tid & 15][tid >> 4];
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 15) == 0) tot[tid >> 4] = s;
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (loc[k]) {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[k].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[k].y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[k].z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q[k].w));
      const float r = rsqrtf(tot[k] / KD + eps) * sc[k];
      acc[0] += f0.x * w0.x * r; acc[1] += f0.y * w0.y * r; acc[2] += f1.x * w0.z * r; acc[3] += f1.y * w0.w * r;
      acc[4] += f2.x * w1.x * r; acc[5] += f2.y * w1.y * r; acc[6] += f3.x * w1.z * r; acc[7] += f3.y * w1.w * r;
    }
  }
  uint4 o;
  __nv_bfloat162 p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  o.x = *reinterpret_cast<uint32_t*>(&p[0]);
  o.y = *reinterpret_cast<uint32_t*>(&p[1]);
  o.z = *reinterpret_cast<uint32_t*>(&p[2]);
  o.w = *reinterpret_cast<uint32_t*>(&p[3]);
  reinterpret_cast<uint4*>(out + (size_t)tok * KD)[tid] = o;
}

void norm_sent(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor out,
               double eps, int64_t lo) {
  TORCH_CHECK(y.scalar_type() == at::kBFloat16 && y.size(1) == YS, "norm_sent: bad y");
  launch_pdl(norm_sent_kernel, dim3(out.size(0)), dim3(512), 0, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
             nw.data_ptr<float>(), tw.data_ptr<float>(), ids.data_ptr<int>(),
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps, (int)lo);
}

void route(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor perm, torch::Tensor xp,
           int64_t tt, int64_t lstart) {
  const int M = x.size(0);
  route_kernel<<<1 + M, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), (int)ids.numel(), (int)lstart, (int)tt, (int)items.size(0),
      reinterpret_cast<int4*>(items.data_ptr<int>()), perm.data_ptr<int>(),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(xp.data_ptr()));
}
// ---------------- persistent kernels for M <= 16: routing, gemm1 + SwiGLU, gemm2, norm + sum in one launch ----------------
// Weights in a second, tile-contiguous copy: one 16-row tile (all 4096 K) is 32 KB of codes ([kc][512 B], the same
// A-fragment words as above) then 4 KB of scales ([kc][64 B]), so one cp.async.bulk moves one tile.
// One CTA per SM (cooperative launch), three roles:
// - the producer warp routes (every CTA redundantly, deterministically), then its lane 0 streams the CTA's gemm1
//   tiles and then its gemm2 tiles through a ring of whole-tile stages from t = 0, never waiting on activations;
// - MK_NCW compute warps: warp w takes k-chunks [MK_KCW w, MK_KCW (w + 1)) of every tile, keeps the item's B
//   fragments in registers and leaves its partial sums in a shared slot;
// - the reducer warp adds a tile's partials and writes its outputs (SwiGLU into inter, or y and the norm's sums
//   of squares), so the compute warps never wait for an epilogue.
// - the stager warp releases the CTA's gemm1 tiles on per-item counters and bulk-copies each item's B rows into
//   shared memory.
// A grid barrier separates gemm2 (y) from the norm.
#define MK_TILE 36864
// Scale bytes per mk16 tile: the dense 5-bit code (_pack_scales_mk5: 80 bits per thread + 8 row-pair bases), per
// m1 gemm1 tile: the 3-plane code (_pack_scales_mk5p: 3 u32 planes x 256 threads + 8 row-pair bases), or
// the 8-bit bytes. The ring keeps MK_TILE slots either way.
#if WG_S5
#define MK_SB 2592
#define M1_SB 3104
#else
#define MK_SB 4096
#define M1_SB 4096
#endif
// Dense mk16 5-bit scale code (_pack_scales_mk5): thread tid's 80-bit stream S = A | B << 32 | H << 64 (A, B: u32
// planes 0 and 1, H: u16 plane at byte 2048) holds kc 3 i + r's offsets of rows g / g + 8 at bits 30 i + 5 r /
// 30 i + 15 + 5 r (i < 2), kc 6 + r's at 60 + 5 r / 70 + 5 r. Rebuilt into the word form wg_sp5 reads (bits 5 r /
// 16 + 5 r; bits 15 and 31 are never read). bc as before, 8 u32 at byte 2560.
__device__ __forceinline__ void mk5_words(const uint8_t* sb, int tid, int g, uint32_t* sw, uint32_t& bc) {
  const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sb);
  const uint32_t A = s32[tid], B = s32[256 + tid];
  const uint32_t H = reinterpret_cast<const uint16_t*>(sb + 2048)[tid];
  bc = s32[640 + g];
  sw[0] = (A & 0x7FFFu) | ((A << 1) & 0x7FFF0000u);
  const uint32_t x1 = __funnelshift_r(A, B, 30);
  sw[1] = (x1 & 0x7FFFu) | ((x1 << 1) & 0x7FFF0000u);
  const uint32_t x2 = __funnelshift_r(B, H, 28);
  sw[2] = (x2 & 0x3FFu) | ((x2 << 6) & 0x03FF0000u);
}
#define MK_NCW 8
#define MK_KCW (64 / MK_NCW)
#define MK1_NACC 4  // mk16_kernel's accumulator chains per tile
#define MK_RS 1       // partial-sum slots
#define MK_SLEEP 0  // grid barrier poll backoff, ns
#define MK_EVF 1    // weights stream with L2 evict_first
#define MK_XROW 8208  // shared bytes per x row: 8 KB + 16 B, so the 8 token rows of a B gather hit distinct banks
#define MK_THREADS (32 * MK_NCW + 64)
#define MK_POOL 128  // mk16 tail pool: the last MK_POOL v-tiles of segment 3 (item NI - 1), claimed one at a time
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t par) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(a), "r"(par) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ unsigned long long ld_acquire64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acquire32(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// Grid barrier on a 64-bit counter that only grows (never reset): every barrier adds exactly n, so the value an
// arrival gets back lies in [k n, (k + 1) n) for the k-th barrier ever, and the barrier is done at (k + 1) n.
// One thread per CTA, all CTAs co-resident (cooperative launch).
// The arrival is a release (cumulative over the CTA's writes, which cons_sync ordered before it) and the polls are
// acquires, so no separate fences.
__device__ __forceinline__ void grid_sync(unsigned long long* bar, unsigned n) {
  unsigned long long v;
  // acq_rel: the last arrival (v + 1 == target) has synchronized with every earlier release through the add chain
  // and needs no poll round trip.
  asm volatile("atom.add.acq_rel.gpu.global.u64 %0, [%1], 1;\n" : "=l"(v) : "l"(bar) : "memory");
  const unsigned long long target = (v / n + 1) * n;
  if (v + 1 == target) return;
  while (ld_acquire64(bar) < target) {
    if (MK_SLEEP) __nanosleep(MK_SLEEP);
  }
}
#ifdef MK_DBG
__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define STAMP(k) if (dbg != nullptr && tid == 0) dbg[blockIdx.x * 8 + (k)] = gtime();
#else
#define STAMP(k)
#define PSTAMP(k)
#endif
// Compute and reducer warps.
__device__ __forceinline__ void cons_sync() { asm volatile("bar.sync 1, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory"); }
__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) { return (uint32_t)lo | ((uint32_t)hi << 16); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  return pack2(__bfloat16_as_ushort(__float2bfloat16(lo)), __bfloat16_as_ushort(__float2bfloat16(hi)));
}

#define MK_POLL_NS 64
#define MK_SENT 0xffffffffu  // a NaN no arithmetic produces: "not written yet" in mk16's y and gss
__device__ __forceinline__ void st_relaxed(float* p, float v) {
  asm volatile("st.relaxed.gpu.global.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ float4 ld_relaxed4(const float* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ bool is_sent4(float4 v) {
  return (__float_as_uint(v.x) == MK_SENT) | (__float_as_uint(v.y) == MK_SENT) | (__float_as_uint(v.z) == MK_SENT) |
         (__float_as_uint(v.w) == MK_SENT);
}
// ---------------- persistent kernel for 9 <= M <= 16 (mk16_kernel) ----------------
// Items of <= 8 tokens: an expert with more than 8 routed tokens is cut into items of 8
// (one n8 B tile each), so its weights stream once per item. All of x does not fit beside the ring, so B comes
// from an 8-row staging buffer: at each item switch the compute warps load the item's B fragments from it, and a
// stager warp then bulk-copies the next item's rows into it (x for gemm1; inter for gemm2, once the item's gemm1
// counter is full). The two-wave split (set A = the first NI / 2 items) makes those counters full before they are
// needed. The norm runs on 8 CTAs per token.
#define MK16_MAXI 48  // most items: min(128 routes, 32 experts + 128 / 8)
#define MK16_NWT 98   // most gemm2 tiles a CTA can get (ceil(256 * 48 / 132) + the complement's rounding)
// NUMA-local weight layout (see _pl_layout): tile t lives in 9 4 KB pages homed in L2 partition t & 1. Page p of a
// 2 MB region R is homed in partition parity(p & 0xAB) ^ c(R), so the 8 pages base + {0,4} + {0,16} + {0,64} (base
// with bits 2, 4, 6 clear) share a home and one 5-d TMA box fetches them. Tile t = 2 k + q: region R = k / 28, slot
// j = k % 28, 8-set bs[l][j] and 9th page from 8-set bs[l][28 + j / 8], l = q ^ c(R).
struct MkPL { uint32_t c13[32]; uint32_t c2[16]; uint8_t qr[256]; uint16_t bs[64]; int ok; };
__device__ __forceinline__ int pl_off8(int j) { return 4 * (j & 1) + 16 * ((j >> 1) & 1) + 64 * (j >> 2); }
// Global page of tile t's 8-set base; xp: its 9th page.
__device__ __forceinline__ int pl_tile(const MkPL& pl, const uint32_t* cb, int t, int& xp) {
  const int k = t >> 1, R = k / 28, j = k - 28 * R;
  const int l = ((t & 1) ^ (cb[R >> 5] >> (R & 31)) & 1) * 32;
  xp = R * 512 + pl.bs[l + 28 + (j >> 3)] + pl_off8(j & 7);
  return R * 512 + pl.bs[l + j];
}
__device__ __forceinline__ void tma5_g2s(uint32_t dst, const CUtensorMap* tm, int c1, int c2, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;\n"
               :: "r"(dst), "l"(tm), "r"(0), "r"(c1), "r"(c2), "r"(0), "r"(0), "r"(mbar), "l"(pol) : "memory");
}
// [pages / 4 x 16 KB] view of a 2 MB-aligned buffer: dims (8 B x 256, half page x 8, 16 KB, 64 KB, 256 KB); box
// (256, 2, 2, 2, 2) at (0, 2 (G & 3), G >> 2, 0, 0) is the 8-set based at page G.
torch::Tensor pl_tmap(torch::Tensor buf) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) ==
                cudaSuccess && q == cudaDriverEntryPointSuccess, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap m;
  cuuint64_t dims[5] = {256, 8, (cuuint64_t)(buf.numel() / 16384), 2, 2};
  cuuint64_t strides[4] = {2048, 16384, 65536, 262144};
  cuuint32_t box[5] = {256, 2, 2, 2, 2}, es[5] = {1, 1, 1, 1, 1};
  CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_INT64, 5, buf.data_ptr(), dims, strides, box, es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  auto out = torch::empty({32}, torch::kInt32);
  memcpy(out.data_ptr<int>(), &m, 128);
  return out;
}
__global__ void pl_chain_kernel(const uint8_t* buf, const int64_t* offs, int nchains, int n, int64_t* cyc, int* sm, int zero) {
  extern __shared__ uint8_t pl_dummy[];
  const int c = blockIdx.x;
  if (threadIdx.x != 0) return;
  unsigned s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  sm[c] = s;
  unsigned v = 0;
  for (int q = 0; q < nchains; ++q) {
    const int64_t* o = offs + ((long long)c * nchains + q) * n;
    const long long t0 = clock64();
    for (int i = 0; i < n; ++i) {
      const unsigned* p = (const unsigned*)(buf + o[i] + (long long)(v * zero));
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    }
    const long long t1 = clock64();
    cyc[c * nchains + q] = t1 - t0;
  }
  if (v == 0x12345678u) pl_dummy[0] = 1;
}
void pl_chain(torch::Tensor buf, torch::Tensor offs, int64_t nblocks, int64_t nchains, int64_t n, torch::Tensor cyc,
              torch::Tensor sm) {
  cudaFuncSetAttribute(pl_chain_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 150000);
  pl_chain_kernel<<<nblocks, 32, 150000, at::cuda::getCurrentCUDAStream()>>>(buf.data_ptr<uint8_t>(),
      offs.data_ptr<int64_t>(), (int)nchains, (int)n, cyc.data_ptr<int64_t>(), sm.data_ptr<int>(), 0);
}

template <int STAGES>
__global__ void __launch_bounds__(MK_THREADS + 32, 1) mk16_kernel(
    const uint8_t* __restrict__ W13, const uint8_t* __restrict__ W2, const float* __restrict__ gs13,
    const float* __restrict__ gs2, const int* __restrict__ ids, const float* __restrict__ tw,
    const float* __restrict__ nw, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ inter,
    float* __restrict__ y, float* __restrict__ gss, __nv_bfloat16* __restrict__ out,
    unsigned* __restrict__ epoch, int* __restrict__ icnt, int M, int lstart, float eps,
    const __grid_constant__ MkPL pl, const __grid_constant__ CUtensorMap tm13, const __grid_constant__ CUtensorMap tm2) {
  extern __shared__ __align__(128) uint8_t smem[];  // [STAGES][MK_TILE] weight ring, [8][MK_XROW] staged B rows
  __shared__ __align__(8) uint64_t full[STAGES], empty[STAGES], rfull[MK_RS], rfree[MK_RS], bfull, bfree, relbar;
  __shared__ int s_cnt[32], s_start[32], s_perm[128], s_ids[128], s_iexp[MK16_MAXI], s_ist[MK16_MAXI],
      s_icn[MK16_MAXI], s_NI;
  __shared__ unsigned s_ep;
  __shared__ __align__(16) float4 red[MK_RS][MK_NCW][32];
  __shared__ float s_nw[MK16_NWT][16];
  __shared__ __align__(16) float s_pnw[MK_POOL > 0 ? MK_POOL : 1][16];
  __shared__ __align__(8) uint64_t pnwbar;
  __shared__ int s_tile[STAGES], s_rt;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int R = M * 8, G = gridDim.x, b = blockIdx.x;
  const uint32_t sbase = smem_u32(smem);
  constexpr int PRODUCER = MK_NCW + 1, REDUCER = MK_NCW, STAGER = MK_NCW + 2;

  if (warp == PRODUCER) {
    // Routing, 4 routes per lane (route r = lane + 32 j): expert e, position start[e] + rank among e's routes.
    int ej[4], rk[4];
    // This CTA's call count, loaded first so its miss overlaps the ids loads'.
    unsigned ep0 = 0;
    if (lane == 0) asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(ep0) : "l"(epoch + b) : "memory");
    const unsigned lt = (1u << lane) - 1u;
    s_cnt[lane] = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = lane + 32 * j;
      ej[j] = 32;
      if (r < R) { s_ids[r] = ids[r]; const unsigned e = (unsigned)(s_ids[r] - lstart); if (e < 32u) ej[j] = e; }
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned mj = __match_any_sync(0xffffffffu, ej[j]);
      rk[j] = (ej[j] < 32) ? s_cnt[ej[j]] + __popc(mj & lt) : 0;
      __syncwarp();
      if (ej[j] < 32 && (mj & lt) == 0) s_cnt[ej[j]] += __popc(mj);
      __syncwarp();
    }
    const int c = s_cnt[lane];
    int sc = c;
    const int ni = (c + 7) >> 3;  // items of this expert
    int si = ni;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, sc, o), w = __shfl_up_sync(0xffffffffu, si, o);
      if (lane >= o) { sc += v; si += w; }
    }
    sc -= c;
    si -= ni;
    s_start[lane] = sc;
    for (int k = 0; k < ni; ++k) {
      s_iexp[si + k] = lane;
      s_ist[si + k] = sc + 8 * k;
      s_icn[si + k] = min(8, c - 8 * k);
    }
    if (lane == 31) s_NI = si + ni;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (ej[j] < 32) s_perm[s_start[ej[j]] + rk[j]] = lane + 32 * j;
    if (lane == 0) {
      // This CTA's call count: every CTA runs every call, so all agree on it.
      s_ep = ep0;
      epoch[b] = ep0 + 1;
      for (int s = 0; s < STAGES; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), MK_NCW); }
      for (int s = 0; s < MK_RS; ++s) { mbar_init(smem_u32(&rfull[s]), MK_NCW); mbar_init(smem_u32(&rfree[s]), 1); }
      mbar_init(smem_u32(&bfull), 1);
      mbar_init(smem_u32(&bfree), MK_NCW);
      mbar_init(smem_u32(&relbar), 1);
      mbar_init(smem_u32(&pnwbar), 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncthreads();
  // Two-wave schedule: items split into set A = [0, NA) and set B = [NA, NI); each CTA takes flat
  // slices of A's gemm1 tiles, B's, A's gemm2 tiles, B's (segments 0..3), so every gemm2 item's inter rows are
  // complete (or nearly) before any CTA needs them.
  const int NI = s_NI, NA = NI / 2, NB = NI - NA;
  const unsigned ep = s_ep;
  // Token m's y and gss are complete when its counter (this call's parity) reaches 256 per local route.
  float* const yb = y;
  float* const gb = gss;
  int* const tcnt = reinterpret_cast<int*>(epoch) + 256;
  int* const tc = tcnt + (ep & 1) * 16;
  float* const gsum = reinterpret_cast<float*>(epoch) + 288;  // [2][128] per-route sums of squares
  float* const gq = gsum + (ep & 1) * 128;
  // NUMA-local split (pl.ok): the CTA on an SM of L2 partition qq, rank rr among the partition's G / 2 SMs, takes
  // the tiles u = 2 v + qq (homed in its partition) for v in its flat slice of the half (v-space, L = 1).
  int L = 0, qq = 0, rr = b, Gp = G;
  if (pl.ok) {
    unsigned smid_;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
    const int v = pl.qr[smid_ & 255];
    L = 1; qq = v >> 7; rr = v & 127; Gp = G >> 1;
  }
  // Tail pool: when segment 3 is long enough, its last P v-tiles (all in item NI - 1, so the B staging stays static)
  // leave the flat split, and each CTA claims them one at a time on its partition's counter after its own tiles.
  const int P = (MK_POOL > 0 && ((256 * NB) >> L) - MK_POOL >= 4 * Gp) ? MK_POOL : 0;
  const int pv0 = ((256 * NA) >> L) + ((256 * NB) >> L) - P, pitem = NI - 1;
  int* const pctr = reinterpret_cast<int*>(epoch) + 544;  // [2][2] pool counters (parity, partition)
  int sa[5], sz[5];
  sa[4] = 0; sz[4] = 0x7fffffff;
  {
    const int n[4] = {(512 * NA) >> L, (512 * NB) >> L, (256 * NA) >> L, ((256 * NB) >> L) - P},
              o[4] = {0, (512 * NA) >> L, 0, (256 * NA) >> L};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      sa[s] = o[s] + (int)((unsigned)(n[s] * rr) / (unsigned)Gp);
      sz[s] = o[s] + (int)((unsigned)(n[s] * (rr + 1)) / (unsigned)Gp);
    }
    if (n[3] >= 4 * Gp) {
      // Segment 3 takes the complement of the others, so every CTA's total is the flat split of all 768 NI tiles.
      const int W = ((768 * NI) >> L) - P;
      sa[3] = o[3] + (int)((unsigned)(W * rr) / (unsigned)Gp) - (sa[0] - o[0]) - (sa[1] - o[1]) - (sa[2] - o[2]);
      sz[3] = o[3] + (int)((unsigned)(W * (rr + 1)) / (unsigned)Gp) - (sz[0] - o[0]) - (sz[1] - o[1]) - (sz[2] - o[2]);
    }
  }
  const uint32_t xbase = sbase + STAGES * MK_TILE;
  const int lastst = sz[3] > sa[3] ? (((sz[3] - 1) << L) + qq) >> 8 : -1;

  if (warp == PRODUCER) {
    uint64_t pol_w, pol_x;
    if (MK_EVF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_w));
    else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_x));
    if (lane == 0) {
      // The first item's x rows first (staging step 0): the B fragments are on the critical path, and a copy queued
      // behind the weight burst waits for it. Every CTA has gemm1 tiles, so its first item is a gemm1 item.
      {
        const int it = sz[0] > sa[0] ? sa[0] >> (9 - L) : sa[1] >> (9 - L);
        const int p0 = s_ist[it], ntok = s_icn[it];
        mbar_expect_tx(smem_u32(&bfull), ntok * KD * 2);
        for (int n = 0; n < ntok; ++n)
          bulk_g2s(xbase + n * MK_XROW, x + (size_t)(s_perm[p0 + n] >> 3) * KD, KD * 2, smem_u32(&bfull), pol_x);
      }
    }
    if (lane == 0) {
      int i = 0;
#pragma unroll 1
      for (int s = 0; s < 4; ++s)
#pragma unroll 1
        for (int v = sa[s]; v < sz[s]; ++v, ++i) {
          const int u = (v << L) + qq;
          const int slot = i % STAGES, k = i / STAGES;
          if (k > 0) mbar_wait(smem_u32(&empty[slot]), (k - 1) & 1);
          if (i == 2) mbar_wait(smem_u32(&full[0]), 0);
          mbar_expect_tx(smem_u32(&full[slot]), 32768 + MK_SB);
          int xp;
          const int G = s < 2 ? pl_tile(pl, pl.c13, s_iexp[u >> 9] * 512 + (u & 511), xp)
                              : pl_tile(pl, pl.c2, s_iexp[u >> 8] * 256 + (u & 255), xp);
          tma5_g2s(sbase + slot * MK_TILE, s < 2 ? &tm13 : &tm2, 2 * (G & 3), G >> 2, smem_u32(&full[slot]), pol_w);
          bulk_g2s(sbase + slot * MK_TILE + 32768, (s < 2 ? W13 : W2) + (size_t)xp * 4096, MK_SB, smem_u32(&full[slot]),
                   pol_w);
        }
      if (P > 0) {
        // The pool: claim a tile (the claim's latency overlaps the slot wait), stream it, claim the next. The first
        // failed claim ends the CTA's stream with a sentinel slot (no bytes) that the compute warps read as the end.
        int* const pc = pctr + (ep & 1) * 2 + qq;
        int c;
        asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(c) : "l"(pc) : "memory");
#pragma unroll 1
        for (;; ++i) {
          const int slot = i % STAGES, k = i / STAGES;
          if (k > 0) mbar_wait(smem_u32(&empty[slot]), (k - 1) & 1);
          if (c >= P) {
            s_tile[slot] = -1;
            mbar_arrive(smem_u32(&full[slot]));
            break;
          }
          const int u = ((pv0 + c) << L) + qq;
          s_tile[slot] = pv0 + c;
          mbar_expect_tx(smem_u32(&full[slot]), 32768 + MK_SB);
          int xp;
          const int G = pl_tile(pl, pl.c2, s_iexp[u >> 8] * 256 + (u & 255), xp);
          tma5_g2s(sbase + slot * MK_TILE, &tm2, 2 * (G & 3), G >> 2, smem_u32(&full[slot]), pol_w);
          bulk_g2s(sbase + slot * MK_TILE + 32768, W2 + (size_t)xp * 4096, MK_SB, smem_u32(&full[slot]), pol_w);
          asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(c) : "l"(pc) : "memory");
        }
      }
    } else if (b == 0 && lane <= 16) {
      // The next call's token counters (the other parity: the last call to read them has ended) start at 0.
      tcnt[(~ep & 1) * 16 + lane - 1] = 0;
    } else if (b == 0 && lane <= 18) {
      // And the next call's pool counters.
      pctr[(~ep & 1) * 2 + lane - 17] = 0;
    } else if (b == 1) {
      // So do the next call's per-route sums of squares.
      for (int j = lane - 1; j < 128; j += 31) gsum[(~ep & 1) * 128 + j] = 0.f;
    }
    return;
  }
  if (warp == STAGER) {
    if (lane == 0) {
      // Staging steps 1, 2, ...: each item switch after the first. Waits for the staging rows to be free (the
      // compute warps have the previous item's B in registers), for a gemm2 item's 512 gemm1 tiles (icnt), then
      // bulk-copies the item's token rows (x for gemm1, inter for gemm2).
      uint64_t pol_x;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_x));
      int j = 0;
#pragma unroll 1
      for (int s = 0; s < 4; ++s)
        if (sz[s] > sa[s]) {
          const int sh = (s < 2 ? 9 : 8) - L;
#pragma unroll 1
          for (int it = sa[s] >> sh; it <= (sz[s] - 1) >> sh; ++it, ++j) {
            if (j == 0) continue;  // the producer's
            mbar_wait(smem_u32(&bfree), (j - 1) & 1);
            const int p0 = s_ist[it], ntok = s_icn[it];
            if (s >= 2) {
              const int tgt = (int)(512u * (ep + 1));
              while (ld_acquire32(icnt + it) - tgt < 0) {
              }
              asm volatile("fence.proxy.async.global;\n" ::: "memory");
            }
            mbar_expect_tx(smem_u32(&bfull), ntok * KD * 2);
            for (int n = 0; n < ntok; ++n) {
              const __nv_bfloat16* src = s < 2 ? x + (size_t)(s_perm[p0 + n] >> 3) * KD : inter + (size_t)(p0 + n) * KD;
              bulk_g2s(xbase + n * MK_XROW, src, KD * 2, smem_u32(&bfull), pol_x);
            }
          }
        }
      if (P > 0 && lastst != pitem) {
        // The pool item's inter rows, staged whether or not this CTA claims a pool tile.
        mbar_wait(smem_u32(&bfree), (j - 1) & 1);
        const int p0 = s_ist[pitem], ntok = s_icn[pitem];
        const int tgt = (int)(512u * (ep + 1));
        while (ld_acquire32(icnt + pitem) - tgt < 0) {
        }
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        mbar_expect_tx(smem_u32(&bfull), ntok * KD * 2);
        for (int n = 0; n < ntok; ++n)
          bulk_g2s(xbase + n * MK_XROW, inter + (size_t)(p0 + n) * KD, KD * 2, smem_u32(&bfull), pol_x);
      }
    } else if (lane >= 2) {
      if (P > 0) {
        for (int k = lane - 2; k < P * 4; k += 30) {
          const int q = k >> 2, u = ((pv0 + q) << L) + qq;
          reinterpret_cast<float4*>(s_pnw[q])[k & 3] = __ldg(reinterpret_cast<const float4*>(nw + 16 * (u & 255)) + (k & 3));
        }
        __syncwarp(0xfffffffcu);
        if (lane == 2) mbar_arrive(smem_u32(&pnwbar));
      }
    } else if (lane == 1) {
      // The reducer signals relbar once a gemm1 segment's last inter tile is stored: release the CTA's tiles of
      // each of the segment's items on their counters (one fence, then plain adds), off the reducer's path.
      // Counters only grow, by 512 per item per call: the items this call does not have get theirs here.
      if (b == 0)
        for (int xi = NI; xi < MK16_MAXI; ++xi)
          asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(icnt + xi), "r"(512) : "memory");
      int k = 0;
#pragma unroll 1
      for (int s = 0; s < 2; ++s)
        if (sz[s] > sa[s]) {
          mbar_wait(smem_u32(&relbar), (k++) & 1);
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
          for (int xi = sa[s] >> (9 - L); xi <= (sz[s] - 1) >> (9 - L); ++xi) {
            const int n = min(sz[s], (xi + 1) * (512 >> L)) - max(sa[s], xi * (512 >> L));
            asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(icnt + xi), "r"(n) : "memory");
          }
        }
    }
    return;
  }

  const int g = lane >> 2, t = lane & 3;
  // Norm operands, loaded by the norm threads before the final grid barrier (off the post-barrier chain).
  const int m = b >> 3, f4 = (b & 7) * 128 + tid;
  const bool nthr = m < M && tid < 128;
  float4 w = make_float4(0.f, 0.f, 0.f, 0.f);
  float sc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) sc[k] = 0.f;
  if (m < M && tid == 0) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(tw + m * 8));

  if (warp == REDUCER) {
    // The 1 + w of this CTA's gemm2 tiles (segments 2 then 3), read at the start so the cold misses overlap gemm1.
    {
      const int l2 = sz[2] - sa[2], l3 = sz[3] - sa[3];
      for (int j = lane; j < (l2 + l3) * 16; j += 32) {
        const int q = j >> 4, u = ((q < l2 ? sa[2] + q : sa[3] + q - l2) << L) + qq;
        s_nw[q][j & 15] = nw[16 * (u & 255) + (j & 15)];
      }
    }
    __syncwarp();
    const int ntot = (sz[0] - sa[0]) + (sz[1] - sa[1]) + (sz[2] - sa[2]) + (sz[3] - sa[3]);
    int i = 0, q2 = 0, nt = 0;
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      const int phase = s >> 1, sh = phase ? 8 : 9;
#pragma unroll 1
      for (int vv = sa[s]; vv < sz[s]; ++vv, ++i) {
        const int u = (vv << L) + qq;
        const int it = u >> sh, T = u & ((1 << sh) - 1);
        const int e = s_iexp[it], p0 = s_ist[it], ntok = s_icn[it];
        const float gs = phase ? gs2[e] : gs13[e];
        const int rs = i % MK_RS;
        // Named barriers for the partial handoff (MK_RS == 1): bar.sync parks the warp without issuing.
        asm volatile("bar.sync 6, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
        float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < MK_NCW; ++w) {
          const float4 r = red[rs][w][lane];
          v[0] += r.x; v[1] += r.y; v[2] += r.z; v[3] += r.w;
        }
        if (P > 0 || i + 1 < ntot) asm volatile("bar.arrive 5, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
        if (phase == 0) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int n = 2 * t + hh;
            if (n < ntok) {
              const float gt = v[hh] * gs, up = v[2 + hh] * gs;
              inter[(size_t)(p0 + n) * KD + 8 * T + g] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
            }
          }
          if (vv == sz[s] - 1) {
            // The segment's last inter tile is stored: the stager's lane 1 releases the segment's items.
            __syncwarp();
            if (lane == 0) mbar_arrive(smem_u32(&relbar));
          }
        } else {
          const float w0 = s_nw[q2][g], w1 = s_nw[q2][g + 8];
          ++q2;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int n = 2 * t + hh;
            const float y0 = v[hh] * gs, y1 = v[2 + hh] * gs;
            float z = (y0 * w0) * (y0 * w0) + (y1 * w1) * (y1 * w1);
            z += __shfl_xor_sync(0xffffffffu, z, 4);
            z += __shfl_xor_sync(0xffffffffu, z, 8);
            z += __shfl_xor_sync(0xffffffffu, z, 16);
            if (n < ntok) {
              const int r = s_perm[p0 + n];
              float* yr = yb + (size_t)r * KD + 16 * T + g;
              __stcg(yr, y0);
              __stcg(yr + 8, y1);
              if (g == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(gq + r), "f"(z) : "memory");
            }
          }
          ++nt;
          if (vv == sz[s] - 1 || ((((vv + 1) << L) + qq) >> 8) != it) {
            // The item's run of tiles here is stored: count them on its tokens' counters.
            __syncwarp();
            if (g == 0) {
              asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const int n = 2 * t + hh;
                if (n < ntok)
                  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(tc + (s_perm[p0 + n] >> 3)), "r"(nt)
                               : "memory");
              }
            }
            nt = 0;
          }
        }
      }
    }
    if (P > 0) {
      // The pool tiles this CTA claimed, one per handoff, until the compute warps post s_rt = -1. All are gemm2
      // tiles of item pitem.
      const int p0 = s_ist[pitem], ntok = s_icn[pitem];
      const float gs = gs2[s_iexp[pitem]];
      mbar_wait(smem_u32(&pnwbar), 0);
#pragma unroll 1
      for (;;) {
        asm volatile("bar.sync 6, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
        const int vv = *reinterpret_cast<volatile int*>(&s_rt);
        if (vv < 0) break;
        const int T = ((vv << L) + qq) & 255;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < MK_NCW; ++w) {
          const float4 r = red[0][w][lane];
          v[0] += r.x; v[1] += r.y; v[2] += r.z; v[3] += r.w;
        }
        asm volatile("bar.arrive 5, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
        const float w0 = s_pnw[vv - pv0][g], w1 = s_pnw[vv - pv0][g + 8];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int n = 2 * t + hh;
          const float y0 = v[hh] * gs, y1 = v[2 + hh] * gs;
          float z = (y0 * w0) * (y0 * w0) + (y1 * w1) * (y1 * w1);
          z += __shfl_xor_sync(0xffffffffu, z, 4);
          z += __shfl_xor_sync(0xffffffffu, z, 8);
          z += __shfl_xor_sync(0xffffffffu, z, 16);
          if (n < ntok) {
            const int r = s_perm[p0 + n];
            float* yr = yb + (size_t)r * KD + 16 * T + g;
            __stcg(yr, y0);
            __stcg(yr + 8, y1);
            if (g == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(gq + r), "f"(z) : "memory");
          }
        }
        ++nt;
      }
      if (nt > 0) {
        // Count the pool tiles on the item's tokens' counters.
        __syncwarp();
        if (g == 0) {
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int n = 2 * t + hh;
            if (n < ntok)
              asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(tc + (s_perm[p0 + n] >> 3)), "r"(nt)
                           : "memory");
          }
        }
      }
    }
  } else {
    // Compute warps.
    const MulK mk(M, lstart);
    int i = 0, j = 0;
    uint4 bq[MK_KCW][2];
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      const int phase = s >> 1, sh = phase ? 8 : 9;
      int cur = -1;
#pragma unroll 1
      for (int v = sa[s]; v < sz[s]; ++v, ++i) {
        const int it = ((v << L) + qq) >> sh;
        if (it != cur) {
          cur = it;
          const int ntok = s_icn[it];
          mbar_wait(smem_u32(&bfull), j & 1);
          if (g < ntok) {
            // B fragments from the staged row g: in the kpos_wg K order lane t's 16 values of a 64-chunk are
            // features 16 t .. 16 t + 15.
            const uint16_t* xr = reinterpret_cast<const uint16_t*>(smem + STAGES * MK_TILE + g * MK_XROW);
#pragma unroll
            for (int kc = 0; kc < MK_KCW; ++kc) {
              const uint4* xs = reinterpret_cast<const uint4*>(xr + (warp * MK_KCW + kc) * 64 + 16 * t);
              bq[kc][0] = xs[0];
              bq[kc][1] = xs[1];
            }
          } else {
#pragma unroll
            for (int kc = 0; kc < MK_KCW; ++kc) bq[kc][0] = bq[kc][1] = make_uint4(0, 0, 0, 0);
          }
          // The staging rows are free for the next item's copy.
          __syncwarp();
          if (lane == 0) mbar_arrive(smem_u32(&bfree));
          ++j;
        }
        const int slot = i % STAGES;
        mbar_wait(smem_u32(&full[slot]), (i / STAGES) & 1);
        float acc[MK1_NACC][4];
#pragma unroll
        for (int jj = 0; jj < MK1_NACC; ++jj) acc[jj][0] = acc[jj][1] = acc[jj][2] = acc[jj][3] = 0.f;
        {
          const uint8_t* st = smem + slot * MK_TILE;
#if WG_S5
          // 5-bit code: kc 3 i + r is the pair at bits 5 r / 16 + 5 r of word i, plus the row pair's base bc.
          uint32_t sw[3], bc;
          mk5_words(st + 32768, tid, g, sw, bc);
#else
          const uint4 s4 = *reinterpret_cast<const uint4*>(st + 32768 + tid * 16);
          const uint32_t sw[4] = {s4.x, s4.y, s4.z, s4.w};
#endif
#pragma unroll
          for (int kc = 0; kc < MK_KCW; ++kc) {
            const int kk = warp * MK_KCW + kc;
            const uint4 q = *reinterpret_cast<const uint4*>(st + kk * 512 + lane * 16);
            if (kc == MK_KCW - 1) {
              __syncwarp();
              if (lane == 0) mbar_arrive(smem_u32(&empty[slot]));
            }
#if WG_S5
            const uint32_t w5 = sw[kc / 3];
            const uint32_t sp = kc % 3 == 0 ? (w5 & 0x001F001Fu) * mk.m16 + bc
                              : kc % 3 == 1 ? ((w5 & 0x03E003E0u) >> 1) + bc : ((w5 & 0x7C007C00u) >> 6) + bc;
#else
            const uint32_t sp = scale_pair(prmt(sw[kc >> 1], 0x4140 + (kc & 1) * 0x0202), mk);
#endif
            uint32_t a[4];
            dequant_gh(q.x, sp, a, mk);
            mma16816(acc[0], a, bq[kc][0].x, bq[kc][0].y);
            dequant_gh(q.y, sp, a, mk);
            mma16816(acc[1 % MK1_NACC], a, bq[kc][0].z, bq[kc][0].w);
            dequant_gh(q.z, sp, a, mk);
            mma16816(acc[2 % MK1_NACC], a, bq[kc][1].x, bq[kc][1].y);
            dequant_gh(q.w, sp, a, mk);
            mma16816(acc[3 % MK1_NACC], a, bq[kc][1].z, bq[kc][1].w);
          }
        }
#pragma unroll
        for (int jj = 1; jj < MK1_NACC; ++jj)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[0][c] += acc[jj][c];
        {
          const int rs = i % MK_RS;
          if (i > 0) asm volatile("bar.sync 5, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
          red[rs][warp][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
          asm volatile("bar.arrive 6, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
        }
      }
    }
    if (P > 0) {
      // The pool: the producer fills slots with claimed tiles (s_tile) and ends with a sentinel slot (-1).
      bool fresh = lastst != pitem;  // pitem's B rows are not in registers yet
#pragma unroll 1
      for (;; ++i) {
        const int slot = i % STAGES;
        mbar_wait(smem_u32(&full[slot]), (i / STAGES) & 1);
        const int v = *reinterpret_cast<volatile int*>(&s_tile[slot]);
        if (v < 0) break;
        if (fresh) {
          fresh = false;
          const int ntok = s_icn[pitem];
          mbar_wait(smem_u32(&bfull), j & 1);
          if (g < ntok) {
            const uint16_t* xr = reinterpret_cast<const uint16_t*>(smem + STAGES * MK_TILE + g * MK_XROW);
#pragma unroll
            for (int kc = 0; kc < MK_KCW; ++kc) {
              const uint4* xs = reinterpret_cast<const uint4*>(xr + (warp * MK_KCW + kc) * 64 + 16 * t);
              bq[kc][0] = xs[0];
              bq[kc][1] = xs[1];
            }
          } else {
#pragma unroll
            for (int kc = 0; kc < MK_KCW; ++kc) bq[kc][0] = bq[kc][1] = make_uint4(0, 0, 0, 0);
          }
          ++j;
        }
        float acc[MK1_NACC][4];
#pragma unroll
        for (int jj = 0; jj < MK1_NACC; ++jj) acc[jj][0] = acc[jj][1] = acc[jj][2] = acc[jj][3] = 0.f;
        {
          const uint8_t* st = smem + slot * MK_TILE;
#if WG_S5
          uint32_t sw[3], bc;
          mk5_words(st + 32768, tid, g, sw, bc);
#else
          const uint4 s4 = *reinterpret_cast<const uint4*>(st + 32768 + tid * 16);
          const uint32_t sw[4] = {s4.x, s4.y, s4.z, s4.w};
#endif
#pragma unroll
          for (int kc = 0; kc < MK_KCW; ++kc) {
            const int kk = warp * MK_KCW + kc;
            const uint4 q = *reinterpret_cast<const uint4*>(st + kk * 512 + lane * 16);
            if (kc == MK_KCW - 1) {
              __syncwarp();
              if (lane == 0) mbar_arrive(smem_u32(&empty[slot]));
            }
#if WG_S5
            const uint32_t w5 = sw[kc / 3];
            const uint32_t sp = kc % 3 == 0 ? (w5 & 0x001F001Fu) * mk.m16 + bc
                              : kc % 3 == 1 ? ((w5 & 0x03E003E0u) >> 1) + bc : ((w5 & 0x7C007C00u) >> 6) + bc;
#else
            const uint32_t sp = scale_pair(prmt(sw[kc >> 1], 0x4140 + (kc & 1) * 0x0202), mk);
#endif
            uint32_t a[4];
            dequant_gh(q.x, sp, a, mk);
            mma16816(acc[0], a, bq[kc][0].x, bq[kc][0].y);
            dequant_gh(q.y, sp, a, mk);
            mma16816(acc[1 % MK1_NACC], a, bq[kc][0].z, bq[kc][0].w);
            dequant_gh(q.z, sp, a, mk);
            mma16816(acc[2 % MK1_NACC], a, bq[kc][1].x, bq[kc][1].y);
            dequant_gh(q.w, sp, a, mk);
            mma16816(acc[3 % MK1_NACC], a, bq[kc][1].z, bq[kc][1].w);
          }
        }
#pragma unroll
        for (int jj = 1; jj < MK1_NACC; ++jj)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[0][c] += acc[jj][c];
        if (i > 0) asm volatile("bar.sync 5, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
        red[0][warp][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
        if (tid == 0) s_rt = v;
        asm volatile("bar.arrive 6, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
      }
      // End of the pool: the reducer reads s_rt = -1 as its end.
      if (i > 0) asm volatile("bar.sync 5, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
      if (tid == 0) s_rt = -1;
      asm volatile("bar.arrive 6, %0;\n" :: "n"(32 * MK_NCW + 32) : "memory");
      // The stager's copy of pitem's rows, when no pool tile consumed it: let it land before the CTA exits.
      if (fresh) mbar_wait(smem_u32(&bfull), j & 1);
    }
    if (nthr) {
      w = reinterpret_cast<const float4*>(nw)[f4];
#pragma unroll
      for (int k = 0; k < 8; ++k)
        if ((unsigned)(s_ids[m * 8 + k] - lstart) < 32u) sc[k] = tw[m * 8 + k];
    }
  }

  // Norm + weighted sum: CTA 8 m + p does features [512 p, 512 p + 512) of token m, 4 per thread (128 threads).
  if (!nthr) return;
  float4 a[8], ps[8];
  float ss[8];
  // No grid barrier: wait for this token's counter, then read its local routes' y slices and gss.
  unsigned need = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    a[k] = ps[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((unsigned)(s_ids[m * 8 + k] - lstart) < 32u) need |= 1u << k;
  }
  if (tid == 0) {
    const int tgt = 256 * __popc(need);
    while (ld_acquire32(tc + m) < tgt) {
    }
  }
  asm volatile("bar.sync 3, 128;\n" ::: "memory");
  {
    const float4 s0 = __ldcg(reinterpret_cast<const float4*>(gq + m * 8)),
                 s1 = __ldcg(reinterpret_cast<const float4*>(gq + m * 8) + 1);
    ss[0] = s0.x; ss[1] = s0.y; ss[2] = s0.z; ss[3] = s0.w; ss[4] = s1.x; ss[5] = s1.y; ss[6] = s1.z; ss[7] = s1.w;
  }
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (need >> k & 1) a[k] = __ldcg(reinterpret_cast<const float4*>(yb + (size_t)(m * 8 + k) * KD) + f4);
#pragma unroll
  for (int k = 0; k < 8; ++k) sc[k] *= rsqrtf(ss[k] / KD + eps);
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    acc.x += a[k].x * sc[k]; acc.y += a[k].y * sc[k]; acc.z += a[k].z * sc[k]; acc.w += a[k].w * sc[k];
  }
  reinterpret_cast<uint2*>(out + (size_t)m * KD)[f4] =
      make_uint2(pack_bf16(acc.x * w.x, acc.y * w.y), pack_bf16(acc.z * w.z, acc.w * w.w));
}

template <int STAGES>
static void launch_mk16(torch::Tensor W13, torch::Tensor W2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor ids,
                        torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor inter, torch::Tensor y,
                        torch::Tensor gss, torch::Tensor out, torch::Tensor gbar, torch::Tensor icnt, int lstart, float eps,
                        int sms, torch::Tensor plh) {
  const int M = x.size(0);
  TORCH_CHECK(M <= 16 && sms >= 8 * M && (256 * MK16_MAXI + sms - 1) / sms <= MK16_NWT && icnt.numel() >= MK16_MAXI,
              "mk16 kernel: unsupported shape");
  TORCH_CHECK(gbar.dtype() == torch::kInt32 && gbar.numel() >= sms && y.numel() == 128 * KD &&
              gss.numel() == 2 * 128 * 256 && gbar.numel() >= 256 + 32 + 256 + 8 && sms <= 256, "mk16 kernel: bad epoch / y / gss buffers");
  const int smem = STAGES * MK_TILE + 8 * MK_XROW;
  MkPL pl;
  CUtensorMap tm13, tm2;
  static_assert(sizeof(MkPL) == 145 * 4, "MkPL");
  TORCH_CHECK(plh.numel() == 145 + 64 && !plh.is_cuda() && plh.dtype() == torch::kInt32, "mk16 kernel: bad layout table");
  memcpy(&pl, plh.data_ptr<int>(), sizeof(MkPL));
  memcpy(&tm13, plh.data_ptr<int>() + 145, 128);
  memcpy(&tm2, plh.data_ptr<int>() + 145 + 32, 128);
  if (sms % 2) pl.ok = 0;
  auto kern = mk16_kernel<STAGES>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(sms);
  cfg.blockDim = dim3(MK_THREADS + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;
  attr[0].val.cooperative = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W13.data_ptr<uint8_t>(), (const uint8_t*)W2.data_ptr<uint8_t>(),
                     (const float*)gs13.data_ptr<float>(), (const float*)gs2.data_ptr<float>(),
                     (const int*)ids.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
                     (const float*)nw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), y.data_ptr<float>(), gss.data_ptr<float>(),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     reinterpret_cast<unsigned*>(gbar.data_ptr<int>()), icnt.data_ptr<int>(), M, lstart, eps, pl, tm13, tm2);
}

void mk16_run(int64_t stages, torch::Tensor W13, torch::Tensor W2, torch::Tensor gs13, torch::Tensor gs2,
              torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor inter,
              torch::Tensor y, torch::Tensor gss, torch::Tensor out, torch::Tensor gbar, torch::Tensor icnt,
              int64_t lstart, double eps, int64_t sms, torch::Tensor plh) {
  if (stages == 3) return launch_mk16<3>(W13, W2, gs13, gs2, ids, tw, nw, x, inter, y, gss, out, gbar, icnt, (int)lstart, (float)eps, (int)sms, plh);
  TORCH_CHECK(false, "bad mk16 config");
}

// ---------------- M == 1: gemm2 split-K fused into gemm1 (m1_kernel) ----------------
// The work is units of 32 inter features of one expert: its four gemm1 tiles (gate/up rows 32 j .. 32 j + 31)
// and the two halves (2048 output rows each) of the gemm2 slice of W2 that consumes those 32 features (2048 rows
// x 32 K per 36 KB item, w2s[e][j][half]; in each 32-chunk lane t's 8 K positions per row are NVFP4 block t / 2).
// Every CTA takes an even, contiguous range of all units and streams, through one ring, the gemm1 tiles of all of
// them, then gemm2 half 0 of each, then half 1 of each. The reducer keeps each unit's SwiGLU in shared memory, and
// a compute warp keeps its partial y of the current half in registers (16 row tiles; lane g, t == 0 holds features
// 2048 half + 256 w + 32 g + [0, 32), w2s's row order) and adds it into y with red.add.v4 when the half or the
// expert changes (odd CTAs take half 1 first, so the final adds of all CTAs split over both halves). The last CTA
// to finish does the norm. y alternates between two buffers by call parity (m1's own arrival counter); each call
// zeroes the other one.
#define M1_HSWAP 1
#define M1_NR 4  // norm: routes per load round
#define M1_YLOAD(p, i) __ldcg((p) + (i))
#define M1_NI 8  // most units a CTA can get (ceil(128 * 8 / 132))
// Two compute groups of MK_NCW warps (each with its own reducer warp) take alternate ring items (group i & 1).
// Item i lands on full[i % (2 STAGES)]: with an odd STAGES a slot alternates between the groups, and a group that
// ran two phases ahead of a slot's late copy would pass a parity wait of a STAGES-sized barrier array.
#define M1_NG 2
// Plus one idle warp, so the producer/reducer warps fill a whole warpgroup for setmaxnreg: they drop to M1_RLO
// registers and the compute warpgroups rise to M1_RHI (4 * 128 * M1_RHI + 128 * M1_RLO <= 640 * 96).
#define M1_THREADS (32 * (M1_NG * MK_NCW + 4))
#define M1_RHI 112
#define M1_RLO 32
// Item i of a CTA with n units: gemm1 tile h of unit k (type 0), or gemm2 half h of unit k (type 1).
__device__ __forceinline__ void m1_item(int i, int n, int& type, int& k, int& h) {
  if (i < 4 * n) { type = 0; k = i >> 2; h = i & 3; return; }
  const int m = i - 4 * n;  // gemm2 halves interleaved, so group q takes half q (4 n is even) and flushes once per expert
  type = 1; h = m & 1; k = m >> 1;
  h ^= M1_HSWAP & blockIdx.x;  // odd CTAs take half 1 first, so the final flushes split over both halves
}
__device__ __forceinline__ void mma16816_z(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float x1, x3;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d0), "=f"(x1), "=f"(d2), "=f"(x3)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(d0), "f"(0.f), "f"(d2), "f"(0.f));
}
__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

template <int STAGES>
__global__ void __launch_bounds__(M1_THREADS, 1) m1_kernel(
    const uint8_t* __restrict__ W13, const uint8_t* __restrict__ W2S, const float* __restrict__ gs13,
    const float* __restrict__ gs2, const int* __restrict__ ids, const float* __restrict__ tw,
    const float* __restrict__ nw, const __nv_bfloat16* __restrict__ x, float* __restrict__ ybuf,
    __nv_bfloat16* __restrict__ out, unsigned long long* __restrict__ gbar, int lstart, float eps,
    long long* __restrict__ dbg) {
  extern __shared__ __align__(128) uint8_t smem[];  // [STAGES][MK_TILE] weight ring, then x (8 KB)
  __shared__ __align__(8) uint64_t full[2 * STAGES], empty[STAGES], rfull[M1_NG], rfree[M1_NG], xbar, ifull[M1_NI];
  __shared__ int s_texp[8], s_rt[8], s_E, s_par;
  __shared__ unsigned long long s_tgt;
  __shared__ __align__(16) float4 s_fl[M1_NG * MK_NCW][64];
  __shared__ float s_gs13[8], s_gs2[8], s_tw[8];
  __shared__ __align__(16) float4 red[M1_NG][MK_NCW][32];
  __shared__ __align__(16) uint32_t s_inter[M1_NI][16];
  __shared__ float s_ss[MK_NCW][8 + M1_NR];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;
  const uint32_t sbase = smem_u32(smem);
  constexpr int PRODUCER = M1_NG * MK_NCW + M1_NG, REDUCER = M1_NG * MK_NCW;
  const int gq = warp >= REDUCER ? warp - REDUCER : warp / MK_NCW, wl = warp % MK_NCW, ltid = tid & (32 * MK_NCW - 1);
  STAMP(0)

  if (warp == PRODUCER) {
    // Routing of the token's 8 routes: local ones in route order.
    unsigned e = 32;
    if (lane < 8) e = (unsigned)(ids[lane] - lstart);
    const bool loc = lane < 8 && e < 32u;
    const unsigned msk = __ballot_sync(0xffffffffu, loc);
    if (loc) {
      const int rk = __popc(msk & ((1u << lane) - 1u));
      s_texp[rk] = e;
      s_rt[rk] = lane;
    }
    if (lane == 0) {
      s_E = __popc(msk);
      for (int s = 0; s < STAGES; ++s) mbar_init(smem_u32(&empty[s]), MK_NCW);
      for (int s = 0; s < 2 * STAGES; ++s) mbar_init(smem_u32(&full[s]), 1);
      for (int q = 0; q < M1_NG; ++q) { mbar_init(smem_u32(&rfull[q]), MK_NCW); mbar_init(smem_u32(&rfree[q]), 1); }
      for (int s = 0; s < M1_NI; ++s) mbar_init(smem_u32(&ifull[s]), M1_NG);
      mbar_init(smem_u32(&xbar), 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncwarp();
    // Issue x and the first two weight items now, before the block sync, so the stream starts sooner.
    if (lane == 0) {
      const int E0 = __popc(msk), U0 = 128 * E0;
      const int ua0 = (int)((long long)U0 * b / G), n0 = (int)((long long)U0 * (b + 1) / G) - ua0;
      if (n0 > 0) {
        uint64_t pol_w, pol_x;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_w));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_x));
        mbar_expect_tx(smem_u32(&xbar), KD * 2);
        bulk_g2s(sbase + STAGES * MK_TILE, x, KD * 2, smem_u32(&xbar), pol_x);
        const int i0 = 6 * n0 < 2 ? 6 * n0 : 2;
        for (int i = 0; i < i0; ++i) {
          int type, k, h;
          m1_item(i, n0, type, k, h);
          const int u = ua0 + k, e = s_texp[u >> 7], j = u & 127;
          const uint8_t* src = type == 0 ? W13 + ((size_t)e * 512 + 4 * j + h) * MK_TILE : W2S + ((size_t)e * 256 + 2 * j + h) * MK_TILE;
          const int nby = type == 0 ? 32768 + M1_SB : MK_TILE;
          mbar_expect_tx(smem_u32(&full[i % (2 * STAGES)]), nby);
          bulk_g2s(sbase + (i % STAGES) * MK_TILE, src, nby, smem_u32(&full[i % (2 * STAGES)]), pol_w);
        }
      }
    }
  }
  __syncthreads();
  const int E = s_E;
  const int U = 128 * E;
  const int ua = (int)((long long)U * b / G), uz = (int)((long long)U * (b + 1) / G);
  const int n = uz - ua, tot = 6 * n;
  STAMP(1)

  const int g = lane >> 2, t = lane & 3;
  if (warp >= REDUCER) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(M1_RLO));
    if (warp == PRODUCER) {
      if (lane == 0 && n > 0) {
        uint64_t pol_w, pol_x;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_w));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_x));
        for (int i = tot < 2 ? tot : 2; i < tot; ++i) {
          const int slot = i % STAGES, kk = i / STAGES;
          if (kk > 0) mbar_wait(smem_u32(&empty[slot]), (kk - 1) & 1);
          if (i == 2) mbar_wait(smem_u32(&full[0]), 0);
          int type, k, h;
          m1_item(i, n, type, k, h);
          const int u = ua + k, e = s_texp[u >> 7], j = u & 127;
          const uint8_t* src = type == 0 ? W13 + ((size_t)e * 512 + 4 * j + h) * MK_TILE : W2S + ((size_t)e * 256 + 2 * j + h) * MK_TILE;
          const int nby = type == 0 ? 32768 + M1_SB : MK_TILE;  // gemm1 tiles carry the 3-plane scale code
          mbar_expect_tx(smem_u32(&full[i % (2 * STAGES)]), nby);
          bulk_g2s(sbase + slot * MK_TILE, src, nby, smem_u32(&full[i % (2 * STAGES)]), pol_w);
          if (i == tot - 1) { PSTAMP(8) }
        }
      }
      return;
    }
    if (warp > PRODUCER) return;
    if (lane < E) {
      const int e = s_texp[lane];
      s_gs13[lane] = gs13[e];
      s_gs2[lane] = gs2[e];
      s_tw[lane] = tw[s_rt[lane]];
    }
    if (lane == 0 && gq == 0) {
      const unsigned long long k = ld_acquire64(gbar) / (unsigned long long)G;  // calls so far
      s_par = (int)(k & 1ull);
      s_tgt = (k + 1) * (unsigned long long)G;
    }
    // The norm CTAs' 1 + w, into L2 now so the norm after the barrier does not miss to DRAM.
    if (b < 16 && gq == 0)
      for (int c = lane; c < KD / 32; c += 32) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(nw + 32 * c));
    __syncwarp();
    // Zero this CTA's share of the other parity's y (read by nobody this call, needed zero by the next one).
    if (gq == 0) {
      float4* yz = reinterpret_cast<float4*>(ybuf + (size_t)(s_par ^ 1) * 8 * KD);
      const int za = 8 * KD / 4 * b / G, zz = 8 * KD / 4 * (b + 1) / G;
      for (int q = za + lane; q < zz; q += 32) yz[q] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    int gi = 0;
#pragma unroll 1
    for (int i = 0; i < tot; ++i) {
      int type, k, h;
      if ((i & (M1_NG - 1)) != gq) continue;
      m1_item(i, n, type, k, h);
      if (type) continue;
      const int ei = (ua + k) >> 7;
      mbar_wait(smem_u32(&rfull[gq]), gi & 1);
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < MK_NCW; ++w) {
        const float4 r = red[gq][w][lane];
        v[0] += r.x; v[1] += r.y; v[2] += r.z; v[3] += r.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&rfree[gq]));
      ++gi;
      const int is = k;
      if (t == 0) {
        const float gs = s_gs13[ei];
        const float gt = v[0] * gs, up = v[2] * gs;
        reinterpret_cast<__nv_bfloat16*>(s_inter[is])[8 * h + g] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
      }
      if (h >= 4 - M1_NG) {  // this group's last tile of the unit
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&ifull[is]));
      }
    }
    asm volatile("bar.sync 1, %0;\n" :: "n"(32 * (M1_NG * MK_NCW + M1_NG)) : "memory");
    return;
  }
  {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(M1_RHI));
    const MulK mk((int)gridDim.x, lstart);
    // acc[q] is one mma C/D quad shared by row tiles 2 q (B column 0) and 2 q + 1 (B column 1): lanes g == 0 feed
    // the token's B to column 0 for the even tile and lanes g == 1 to column 1 for the odd one, every other column
    // is fed 0, so each mma accumulates in place into its own tile's half of the quad (lane t == 0: c0 / c2 row g / g + 8
    // of tile 2 q, c1 / c3 of tile 2 q + 1) and no accumulator register is ever zeroed or copied around an mma.
    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
    int acc_key = -1, gi = 0;  // acc_key = 2 * expert index + half of the partials in acc
    // B fragments come from shared memory every item (x for gemm1, the unit's SwiGLU for gemm2). Only column 0
    // (lanes g == 0) is the token; the other lanes load the same values, which only reach output columns that are
    // never read.
    const uint8_t* xr = smem + STAGES * MK_TILE + 32 * t;
    if (n > 0) mbar_wait(smem_u32(&xbar), 0);
// The flush goes through a per-warp shared transpose so that each red.add.v4 instruction covers 512 contiguous bytes
// of y (4 full lines) instead of 8 lanes' 16 B at a 128 B stride: float4 f = 8 g + q of the warp's 256 rows sits in
// slot 8 g + (q ^ g) (conflict-free both ways), and lane l adds float4s l and l + 32.
#define M1_FLUSH                                                                                                   \
  {                                                                                                                \
    const int fe = acc_key >> 1;                                                                                   \
    float4* fl = s_fl[warp];                                                                                       \
    if (t == 0) {                                                                                                  \
      const float gs = s_gs2[fe];                                                                                  \
      _Pragma("unroll") for (int q = 0; q < 8; ++q)                                                                \
        fl[8 * g + (q ^ g)] = make_float4(acc[q][0] * gs, acc[q][2] * gs, acc[q][1] * gs, acc[q][3] * gs);         \
    }                                                                                                              \
    __syncwarp();                                                                                                  \
    float* yr = ybuf + ((size_t)s_par * 8 + s_rt[fe]) * KD + 2048 * (acc_key & 1) + 256 * wl;                    \
    _Pragma("unroll") for (int h2 = 0; h2 < 2; ++h2) {                                                             \
      const int f = lane + 32 * h2, fg = f >> 3;                                                                   \
      const float4 v = fl[8 * fg + ((f & 7) ^ fg)];                                                                \
      red_v4(yr + 4 * f, v.x, v.y, v.z, v.w);                                                                      \
    }                                                                                                              \
    __syncwarp();                                                                                                  \
    _Pragma("unroll") for (int r = 0; r < 8; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;             \
  }
#pragma unroll 1
    for (int i = gq; i < tot; i += M1_NG) {
      int type, k, h;
      m1_item(i, n, type, k, h);
      const int ei = (ua + k) >> 7;
      const int slot = i % STAGES;
      if (type == 0) {
        mbar_wait(smem_u32(&full[i % (2 * STAGES)]), (i / (2 * STAGES)) & 1);
        if (i == 0) { STAMP(2) }
        float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
        const uint8_t* st = smem + slot * MK_TILE;
#if WG_S5
        // The 3-plane 5-bit scale code (_pack_scales_mk5p): kc 3 i + r at bits 5 r / 16 + 5 r of plane i, plus bc.
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(st + 32768);
        const uint32_t sw[3] = {s32[ltid], s32[256 + ltid], s32[512 + ltid]};
        const uint32_t bc = s32[768 + g];
#else
        const uint4 s4 = *reinterpret_cast<const uint4*>(st + 32768 + ltid * 16);
        const uint32_t sw[4] = {s4.x, s4.y, s4.z, s4.w};
#endif
#pragma unroll
        for (int kc = 0; kc < MK_KCW; ++kc) {
          const int kk = wl * MK_KCW + kc;
          const uint4 q = *reinterpret_cast<const uint4*>(st + kk * 512 + lane * 16);
          const uint4 x0 = *reinterpret_cast<const uint4*>(xr + kk * 128), x1 = *reinterpret_cast<const uint4*>(xr + kk * 128 + 16);
          if (kc == MK_KCW - 1) {
            __syncwarp();
            if (lane == 0) mbar_arrive(smem_u32(&empty[slot]));
          }
#if WG_S5
          const uint32_t w5 = sw[kc / 3];
          const uint32_t sp = kc % 3 == 0 ? (w5 & 0x001F001Fu) * mk.m16 + bc
                            : kc % 3 == 1 ? ((w5 & 0x03E003E0u) >> 1) + bc : ((w5 & 0x7C007C00u) >> 6) + bc;
#else
          const uint32_t sp = scale_pair(prmt(sw[kc >> 1], 0x4140 + (kc & 1) * 0x0202), mk);
#endif
          uint32_t a[4];
          dequant_gh(q.x, sp, a, mk);
          mma16816(c0, a, x0.x, x0.y);
          dequant_gh(q.y, sp, a, mk);
          mma16816(c1, a, x0.z, x0.w);
          dequant_gh(q.z, sp, a, mk);
          mma16816(c0, a, x1.x, x1.y);
          dequant_gh(q.w, sp, a, mk);
          mma16816(c1, a, x1.z, x1.w);
        }
        if (gi > 0) mbar_wait(smem_u32(&rfree[gq]), (gi - 1) & 1);
        red[gq][wl][lane] = make_float4(c0[0] + c1[0], c0[1] + c1[1], c0[2] + c1[2], c0[3] + c1[3]);
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&rfull[gq]));
        ++gi;
        if (i >= 4 * n - M1_NG) { STAMP(3) }
      } else {
        const int key = 2 * ei + h;
        if (key != acc_key) {
          if (acc_key >= 0) M1_FLUSH
          acc_key = key;
        }
        mbar_wait(smem_u32(&ifull[k]), 0);
        // In each 32-chunk, A position 16 s + 8 kh + 2 t + kl holds feature 16 (t >> 1) + 8 s + 4 kh + 2 (t & 1) + kl.
        const uint32_t* iw = s_inter[k] + 8 * (t >> 1) + (t & 1);
        uint32_t be[4] = {iw[0], iw[2], iw[4], iw[6]}, bo[4];
#pragma unroll
        for (int z = 0; z < 4; ++z) { bo[z] = g == 1 ? be[z] : 0u; be[z] = g == 0 ? be[z] : 0u; }
        mbar_wait(smem_u32(&full[i % (2 * STAGES)]), (i / (2 * STAGES)) & 1);
        if (i == 4 * n + gq) { STAMP(4) }
        const uint8_t* st = smem + slot * MK_TILE;
        // Scales [warp][g][block t / 2][row tile][rh]; codes [warp][c][lane][row tile 2 c + rr, step s].
        const uint4* sp = reinterpret_cast<const uint4*>(st + 32768 + wl * 512 + g * 64 + (t >> 1) * 32);
        const uint4 sa = sp[0], sb = sp[1];
        const uint32_t sw[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
        const uint4* cp = reinterpret_cast<const uint4*>(st + wl * 4096) + lane;
        // Per row-tile half rr, the 8 code-word pairs into registers, then the mmas with the quad index innermost,
        // so consecutive mmas never chain on one accumulator; the slot is released after the math.
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          uint2 qw[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) qw[c] = reinterpret_cast<const uint2*>(cp + 32 * c)[rr];
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              const uint32_t sp = scale_pair(prmt(sw[c], 0x4140 + 2 * rr * 0x0101), mk);
              uint32_t a[4];
              dequant_gh(ks ? qw[c].y : qw[c].x, sp, a, mk);
              mma16816(acc[c], a, rr ? bo[2 * ks] : be[2 * ks], rr ? bo[2 * ks + 1] : be[2 * ks + 1]);
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&empty[slot]));
      }
    }
    if (acc_key >= 0) M1_FLUSH
#undef M1_FLUSH
    STAMP(5)
  }
  // Every CTA adds 1 to the call's arrival counter with a release (cumulative over its y adds, which cons_sync
  // ordered before it) and is done; CTA 0 (the fewest units, so the first to finish) then polls the counter with
  // acquires until all G arrivals of this call are in and does the whole norm. Nobody waits for an atomic's return.
  asm volatile("bar.sync 1, %0;\n" :: "n"(32 * (M1_NG * MK_NCW + M1_NG)) : "memory");
  if (tid == 0) asm volatile("red.release.gpu.global.add.u64 [%0], %1;\n" :: "l"(gbar), "l"(1ull) : "memory");
  if (b != 0 || warp >= MK_NCW) return;
  const float* y = ybuf + (size_t)s_par * 8 * KD;
  const float4* nw4 = reinterpret_cast<const float4*>(nw);
  float4 wv[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) wv[c] = nw4[tid + 256 * c];
  if (tid == 0) {
    const unsigned long long tgt = s_tgt;
    while (ld_acquire64(gbar) < tgt) {}
  }
  asm volatile("bar.sync 3, %0;\n" :: "n"(32 * MK_NCW) : "memory");
  STAMP(6)
  float4 o[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) o[c] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
  for (int e0 = 0; e0 < E; e0 += M1_NR) {  // M1_NR routes per round, so their loads are in flight together
    float4 a[M1_NR][4];
    float ss[M1_NR];
#pragma unroll
    for (int j = 0; j < M1_NR; ++j) {
      ss[j] = 0.f;
      const bool live = e0 + j < E;
      const float4* yr = reinterpret_cast<const float4*>(y + (size_t)s_rt[live ? e0 + j : e0] * KD);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (live) v = M1_YLOAD(yr, tid + 256 * c);
        a[j][c] = make_float4(v.x * wv[c].x, v.y * wv[c].y, v.z * wv[c].z, v.w * wv[c].w);
        ss[j] += (a[j][c].x * a[j][c].x + a[j][c].y * a[j][c].y) + (a[j][c].z * a[j][c].z + a[j][c].w * a[j][c].w);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
      for (int j = 0; j < M1_NR; ++j) ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], off);
    }
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < M1_NR; ++j) s_ss[warp][e0 + j] = ss[j];
    }
    asm volatile("bar.sync 3, %0;\n" :: "n"(32 * MK_NCW) : "memory");
#pragma unroll
    for (int j = 0; j < M1_NR; ++j) {
      if (e0 + j < E) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < MK_NCW; ++w) tot += s_ss[w][e0 + j];
        const float sc = s_tw[e0 + j] * rsqrtf(tot / KD + eps);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          o[c].x += a[j][c].x * sc; o[c].y += a[j][c].y * sc; o[c].z += a[j][c].z * sc; o[c].w += a[j][c].w * sc;
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c)
    reinterpret_cast<uint2*>(out)[tid + 256 * c] = make_uint2(pack_bf16(o[c].x, o[c].y), pack_bf16(o[c].z, o[c].w));
#ifdef MK_DBG
  if (dbg != nullptr && tid == 0) dbg[blockIdx.x * 16 + 7] = gtime();
#endif
}

template <int STAGES>
static void launch_m1(torch::Tensor W13, torch::Tensor W2S, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor ids,
                      torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor ybuf, torch::Tensor out,
                      torch::Tensor gbar, int lstart, float eps, int sms) {
  TORCH_CHECK(x.size(0) == 1 && sms >= 16, "m1 kernel: unsupported shape");
  const int smem = STAGES * MK_TILE + KD * 2;
  auto kern = m1_kernel<STAGES>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(sms);
  cfg.blockDim = dim3(M1_THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;
  attr[0].val.cooperative = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W13.data_ptr<uint8_t>(), (const uint8_t*)W2S.data_ptr<uint8_t>(),
                     (const float*)gs13.data_ptr<float>(), (const float*)gs2.data_ptr<float>(),
                     (const int*)ids.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
                     (const float*)nw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     ybuf.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                     reinterpret_cast<unsigned long long*>(gbar.data_ptr<int64_t>()), lstart, eps,
                     gbar.numel() > 8 ? reinterpret_cast<long long*>(gbar.data_ptr<int64_t>()) + 8 : nullptr);
}

void m1_run(int64_t stages, torch::Tensor W13, torch::Tensor W2S, torch::Tensor gs13, torch::Tensor gs2,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor ybuf,
            torch::Tensor out, torch::Tensor gbar, int64_t lstart, double eps, int64_t sms) {
  if (stages == 3) return launch_m1<3>(W13, W2S, gs13, gs2, ids, tw, nw, x, ybuf, out, gbar, (int)lstart, (float)eps, (int)sms);
  if (stages == 4) return launch_m1<4>(W13, W2S, gs13, gs2, ids, tw, nw, x, ybuf, out, gbar, (int)lstart, (float)eps, (int)sms);
  if (stages == 5) return launch_m1<5>(W13, W2S, gs13, gs2, ids, tw, nw, x, ybuf, out, gbar, (int)lstart, (float)eps, (int)sms);
  TORCH_CHECK(false, "bad m1 config");
}

"""

CPP_SRC = r"""
void m1_run(int64_t stages, torch::Tensor W13, torch::Tensor W2S, torch::Tensor gs13, torch::Tensor gs2,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor ybuf,
            torch::Tensor out, torch::Tensor gbar, int64_t lstart, double eps, int64_t sms);
void mk16_run(int64_t stages, torch::Tensor W13, torch::Tensor W2, torch::Tensor gs13, torch::Tensor gs2,
              torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor x, torch::Tensor inter,
              torch::Tensor y, torch::Tensor gss, torch::Tensor out, torch::Tensor gbar, torch::Tensor icnt,
              int64_t lstart, double eps, int64_t sms, torch::Tensor plh);
void pl_chain(torch::Tensor buf, torch::Tensor offs, int64_t nblocks, int64_t nchains, int64_t n, torch::Tensor cyc,
              torch::Tensor sm);
torch::Tensor pl_tmap(torch::Tensor buf);
void route(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor perm, torch::Tensor xp,
           int64_t tt, int64_t lstart);
void route_sk(torch::Tensor ids, torch::Tensor x, torch::Tensor items, torch::Tensor nitems, torch::Tensor perm,
              torch::Tensor xf, torch::Tensor h, torch::Tensor y, torch::Tensor cnt, int64_t tt, int64_t lstart);
void gemm_sk(int64_t mode, int64_t nt, torch::Tensor W, torch::Tensor S, torch::Tensor gs, torch::Tensor items,
             torch::Tensor nitems, torch::Tensor perm, torch::Tensor X, torch::Tensor accb, torch::Tensor inter,
             torch::Tensor cnt, int64_t tiles, int64_t sms);
void gemm_wg(int64_t mode, int64_t tt, int64_t stages, int64_t ks, torch::Tensor W, torch::Tensor S,
             torch::Tensor gs, torch::Tensor items, torch::Tensor perm, torch::Tensor X, torch::Tensor out,
             int64_t tiles, torch::Tensor yz, int64_t y0, int64_t rows, torch::Tensor plh);
void norm_sum(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor out,
              double eps, int64_t lo, torch::Tensor perm, int64_t need);
void norm_sent(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor out,
               double eps, int64_t lo);
"""


def _wgmma_defs():
    out = []
    for n in range(8, max(72, WIDE + 8), 8):
        nd = n // 2
        d = ",".join(f"%{i}" for i in range(nd))
        a = ",".join(f"%{nd + i}" for i in range(4))
        dcon = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
        out.append(
            f"template <> __device__ __forceinline__ void wgmma_rs<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, %{nd + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f'    : {dcon}\n'
            f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}')
    return "\n".join(out)


# NMMA: items of up to NMMA tokens use mma.sync instead of RS wgmma (it overlaps with the dequant ALU work;
# 8 beat 16 and 32). WAIT0: retire each k-step's wgmmas before the next, so the prefetch distance is STAGES - 1
# (measured equal to wait 1, and it gives the PDL prologue one more weight stage). MINB: launch-bounds min blocks.
NMMA, WAIT0, MINB = 8, 1, 1
# WIDE: above 64 tokens, an expert's tokens split evenly into items of up to WIDE tokens (one weight pass per
# expert up to WIDE tokens); items over 48 tokens run a 2-stage ring in the TT48 shared memory. WIDE_MINB: its
# launch-bounds min blocks (3 keeps the TT48 residency).
WIDE, WIDE_MINB = 96, 3
# FINE: wgmma items of at least FINE tokens issue one wgmma group per (k-group, M tile) with one group in flight.
FINE = 56
CUDA_SRC = CUDA_SRC.replace("@@FINE@@", str(FINE)).replace("@@WIDE@@", str(WIDE)).replace("@@WIDE_MINB@@", str(WIDE_MINB)).replace("@@WGMMA_DEFS@@", _wgmma_defs()).replace("@@NMMA@@", str(NMMA)).replace(
    "@@WAIT0@@", str(WAIT0)).replace("@@MINB@@", str(MINB))

_EXT = {}
# The wg scale layout of the last prepare(): 5-bit code (_pack_scales_wg5) or, when a row's scales do not fit it,
# the 8-bit bytes (_pack_scales_wg) with an extension built for them.
_S5 = True


def _ext():
    if _S5 not in _EXT:
        _EXT[_S5] = load_inline(name="moe_w4a16_mk16all_cnt9_pool3_128_lr32" + ("" if _S5 else "_s8"), cpp_sources=CPP_SRC,
                                cuda_sources=CUDA_SRC,
                                functions=["route", "route_sk", "gemm_sk", "gemm_wg", "norm_sum", "norm_sent", "mk16_run", "m1_run",
                                           "pl_chain", "pl_tmap"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo",
                                                   "-DWG_S5=%d" % int(_S5)], verbose=False)
    return _EXT[_S5]


def _korig(k, device):
    kk = torch.arange(k, device=device)
    w = kk % 32
    return (kk - w) + w // 2 + 16 * (w % 2)


# Where target bit tgt of A register i is stored in the packed word (see dequant): registers 0-2 rotate the word
# left by 0, 10 and 13; register 3 is ((q & 0x001B001B) * (4 + 128 + 4096)) & K, a carry-free sum of the masked
# bits shifted by 2, 7 and 12, of which exactly one copy of each bit lands in K.
_SRC3 = {6: 4, 7: 0, 8: 1, 15: 3, 22: 20, 23: 16, 24: 17, 31: 19}


def _code_src(i, tgt):
    return _SRC3[tgt] if i == 3 else (tgt - (0, 10, 13)[i]) % 32


def _pack_codes(w, korig):
    """uint8 [R, K/2] packed E2M1 (rows already in tile order) -> uint8 [R/16, K/64, 32 lanes, 16 bytes]."""
    rows, k = w.shape[0], w.shape[1] * 2
    codes = torch.stack((w & 15, w >> 4), dim=-1).view(rows, k)[:, korig]
    a = codes.view(rows // 16, 2, 8, k // 64, 4, 2, 4, 2)  # tile, rh, g, kg, j, kh, t, kl
    p = a.permute(0, 3, 2, 6, 4, 7, 5, 1).reshape(rows // 16, k // 64, 32, 4, 8)  # n = kl*4 + kh*2 + rh
    # Code n goes to A register i = n % 4, half h = n // 4 (see dequant): its bits (m0, m1, m2, sign) belong at
    # bf16 positions (6, 7, 8, 15) + 16h of that register after the decode, so they are stored at _code_src(i, tgt).
    # A lossless bit permutation.
    p = p.to(torch.int64)
    w = torch.zeros(p.shape[:-1], dtype=torch.int64, device=p.device)
    for n in range(8):
        i, h = n % 4, n // 4
        for b in range(4):
            tgt = (6, 7, 8, 15)[b] + 16 * h
            w |= ((p[..., n] >> b) & 1) << _code_src(i, tgt)
    by = torch.stack([(w >> (8 * j)) & 255 for j in range(4)], dim=-1).to(torch.uint8)  # little endian
    # [group of 8 tiles][k-chunk][tile][512 B]: a tiled CTA's k-step (8 tiles x 128 K) is 8 KB contiguous and one
    # stream-K chunk (4 tiles x 64 K) is 2 KB contiguous.
    by = by.reshape(rows // 128, 8, k // 64, 512).permute(0, 2, 1, 3)
    return by.reshape(rows // 16, k // 64, 32, 16).contiguous()


def _pack_scales(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> E5M3 uint8 [R/16, K/64, 64]: [g][row g / g+8][4 blocks]."""
    rows, nb = sf.shape
    e5 = _e5_rows(sf)
    a = e5.view(rows // 16, 2, 8, nb // 4, 4)  # tile, rh, g, kg, blk
    a = a.permute(0, 3, 2, 1, 4).reshape(rows // 128, 8, nb // 4, 64).permute(0, 2, 1, 3)  # same order as codes
    return a.reshape(rows // 16, nb // 4, 64).contiguous()


def _e5_rows(sf):
    """float8_e4m3fn [R, K/16] -> E5M3 uint8 [R, K/16] (the bf16 bits of value * 2^-110, >> 4; exact)."""
    b = sf.view(torch.uint8)
    b = torch.where(b == 0x80, torch.zeros_like(b), b)  # -0 -> +0
    if bool(((b & 0x80) != 0).any()) or bool(((b & 0x7F) == 0x7F).any()):
        raise ValueError("negative or NaN NVFP4 block scales are not supported")
    v = b.view(torch.float8_e4m3fn).float() * (2.0 ** -110)
    s16 = v.to(torch.bfloat16).view(torch.int16).int()
    assert bool(((s16 & 15) == 0).all()) and bool((s16 < 4096).all())
    return (s16 >> 4).to(torch.uint8)


def _korig_wg(k, device):
    """The wg kernels' K order (kpos_wg): position 16 j + 8 kh + 2 t + kl of each 64-chunk holds feature
    16 t + 4 j + 2 kh + kl."""
    p = torch.arange(k, device=device)
    c, r = p // 64, p % 64
    j, kh, t, kl = r // 16, (r // 8) % 2, (r // 2) % 4, r % 2
    return c * 64 + 16 * t + 4 * j + 2 * kh + kl


def _pack_scales_wg(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> E5M3 uint8 [R/128 * K/128 * 1024] for the wg kernels:
    [group of 8 tiles][k-step][warp][lane g * 4 + t][kgl][mt][rh], the byte of row 16 (2 warp + mt) + 8 rh + g,
    block 8 k-step + 4 kgl + t."""
    rows, nb = sf.shape
    e5 = _pack_scales(sf).view(rows // 128, nb // 4, 8, 8, 2, 4)  # group, kc, tile, g, rh, blk (see _pack_scales)
    a = e5.view(rows // 128, nb // 8, 2, 4, 2, 8, 2, 4)  # group, ks, kgl, warp, mt, g, rh, t
    return a.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(-1).contiguous()


def _pack_scales_wg5(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> the wg 5-bit scale code (see wg_sp5), or None when some row's
    nonzero E5M3 bytes span more than 32 values. Per group of 128 rows: [thread][mt] uint32 bc (1 KB), then per
    k-step 128 uint32 words w and 128 bytes h. Offsets are from the row's smallest nonzero byte; zero bytes (blocks
    whose codes prepare() zeroed) get offset 0. Lossless: wg_sp5 rebuilds scale_pair of every nonzero byte."""
    e5 = _e5_rows(sf).to(torch.int64)
    rows, nb = e5.shape
    nz = e5 != 0
    base = torch.where(nz, e5, torch.full_like(e5, 255)).amin(dim=1)
    base = torch.where(nz.any(dim=1), base, torch.zeros_like(base))
    off = torch.where(nz, e5 - base[:, None], torch.zeros_like(e5))
    if int(off.max()) > 31:
        return None
    g_, nks = rows // 128, nb // 8
    o = off.view(g_, 4, 2, 2, 8, nks, 2, 4).permute(0, 5, 1, 4, 7, 6, 2, 3).reshape(g_, nks, 128, 2, 2, 2)
    w = (o[..., 0, 0, 0] | o[..., 0, 0, 1] << 16 | o[..., 0, 1, 0] << 5 | o[..., 0, 1, 1] << 21
         | o[..., 1, 0, 0] << 10 | o[..., 1, 0, 1] << 26)
    h0, h1 = o[..., 1, 1, 0], o[..., 1, 1, 1]
    w = w | (h0 & 1) << 15 | (h1 & 1) << 31
    wb = torch.stack([(w >> (8 * j)) & 255 for j in range(4)], dim=-1).reshape(g_, nks, 512)
    hb = ((h0 >> 1) | (h1 >> 1) << 4).reshape(g_, nks, 128)
    steps = torch.cat((wb, hb), dim=-1).reshape(g_, nks * 640)
    b = base.view(g_, 4, 2, 2, 8)  # group, warp, mt, rh, g
    bc = ((b[:, :, :, 0] << 4) | (b[:, :, :, 1] << 20)) + 0x3F803F80  # group, warp, mt, g
    bc = bc.permute(0, 1, 3, 2)[:, :, :, None, :].expand(g_, 4, 8, 4, 2).reshape(g_, 256)  # [warp][g][t][mt]
    bcb = torch.stack([(bc >> (8 * j)) & 255 for j in range(4)], dim=-1).reshape(g_, 1024)
    return torch.cat((bcb, steps), dim=1).to(torch.uint8).reshape(-1).contiguous()


def _pack_scales_mk(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> E5M3 uint8 [R/16, K] for the persistent kernel's tiles:
    per tile [compute warp][lane g * 4 + t][kc][rh], the byte of row 8 rh + g, block 4 (8 warp + kc) + t."""
    rows, nb = sf.shape
    b = _pack_scales(sf).view(rows // 128, nb // 4, 8, 8, 2, 4)  # group, kk, tile, g, rh, blk
    b = b.permute(0, 2, 4, 3, 1, 5).reshape(rows // 16, 2, 8, nb // 32, 8, 4)  # tile, rh, g, warp, kc, t
    return b.permute(0, 3, 2, 5, 4, 1).reshape(rows // 16, 16 * nb).contiguous()


def _pack_scales_mk5(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> the dense mk16 5-bit scale code [R/16, 4096] (2592 bytes
    used), or None when some row's nonzero E5M3 bytes span more than 32 values. Per tile: thread tid's 80-bit stream
    (kc 3 i + r, rows g / g + 8 at bits 30 i + 5 r / 30 i + 15 + 5 r for i < 2; kc 6 + r at 60 + 5 r / 70 + 5 r) as
    u32 plane 0 (bits 0-31), u32 plane 1 (32-63) and u16 plane (64-79), then per g the uint32
    bc = (base(row g) << 4 | base(row g + 8) << 20) + 0x3F803F80. Offsets and bases as in _pack_scales_wg5."""
    e5 = _e5_rows(sf).to(torch.int64)
    rows, nb = e5.shape
    nz = e5 != 0
    base = torch.where(nz, e5, torch.full_like(e5, 255)).amin(dim=1)
    base = torch.where(nz.any(dim=1), base, torch.zeros_like(base))
    off = torch.where(nz, e5 - base[:, None], torch.zeros_like(e5))
    if int(off.max()) > 31:
        return None
    T = rows // 16
    o = off.view(T, 2, 8, nb // 32, 8, 4).permute(0, 3, 2, 5, 4, 1).reshape(T, 256, 8, 2)  # tile, tid, kc, rh
    pos = []
    for kc in range(8):
        i, r = divmod(kc, 3)
        pos.append((30 * i + 5 * r, 30 * i + 15 + 5 * r) if i < 2 else (60 + 5 * r, 70 + 5 * r))
    lo = torch.zeros((T, 256), dtype=torch.int64, device=sf.device)  # bits 0-63
    hi = torch.zeros((T, 256), dtype=torch.int64, device=sf.device)  # bits 64-79
    for kc in range(8):
        for rh in range(2):
            v, b = o[:, :, kc, rh], pos[kc][rh]
            if b < 64:
                lo |= v << b  # wraps into bit 63 as two's complement; the planes are masked out below
            if b + 5 > 64:
                hi |= v << (b - 64) if b >= 64 else v >> (64 - b)
    lo_w = lo & 0xFFFFFFFF
    hi_w = (lo >> 32) & 0xFFFFFFFF
    b_ = base.view(T, 2, 8)
    bc = ((b_[:, 0] << 4) | (b_[:, 1] << 20)) + 0x3F803F80  # tile, g
    h2 = hi.view(T, 128, 2)
    hw = h2[:, :, 0] | (h2[:, :, 1] << 16)
    words = torch.cat((lo_w, hi_w, hw, bc, torch.zeros((T, 1024 - 648), dtype=torch.int64, device=sf.device)), dim=1)
    words = torch.where(words >= 1 << 31, words - (1 << 32), words)
    return words.to(torch.int32).view(torch.uint8).reshape(T, 4096).contiguous()


def _pack_scales_mk5p(sf):
    """float8_e4m3fn [R, K/16] (rows in tile order) -> m1's 3-plane 5-bit scale code [R/16, 4096] (3104 bytes used), or
    None when some row's nonzero E5M3 bytes span more than 32 values. Per tile: 3 planes of 256 uint32 (thread tid's
    word i holds the offsets of kc 3 i + r, rows g / g + 8, at bits 5 r / 16 + 5 r), then per g the uint32
    bc = (base(row g) << 4 | base(row g + 8) << 20) + 0x3F803F80. Offsets and bases as in _pack_scales_wg5."""
    e5 = _e5_rows(sf).to(torch.int64)
    rows, nb = e5.shape
    nz = e5 != 0
    base = torch.where(nz, e5, torch.full_like(e5, 255)).amin(dim=1)
    base = torch.where(nz.any(dim=1), base, torch.zeros_like(base))
    off = torch.where(nz, e5 - base[:, None], torch.zeros_like(e5))
    if int(off.max()) > 31:
        return None
    T = rows // 16
    o = off.view(T, 2, 8, nb // 32, 8, 4).permute(0, 3, 2, 5, 4, 1).reshape(T, 256, 8, 2)  # tile, tid, kc, rh
    o = torch.cat((o, torch.zeros_like(o[:, :, :1])), dim=2).view(T, 256, 3, 3, 2)  # tile, tid, word, r, rh
    w = torch.zeros((T, 256, 3), dtype=torch.int64, device=sf.device)
    for r in range(3):
        w |= (o[..., r, 0] << (5 * r)) | (o[..., r, 1] << (16 + 5 * r))
    b = base.view(T, 2, 8)
    bc = ((b[:, 0] << 4) | (b[:, 1] << 20)) + 0x3F803F80  # tile, g
    words = torch.cat((w.permute(0, 2, 1).reshape(T, 768), bc, torch.zeros((T, 1024 - 776), dtype=torch.int64,
                                                                             device=sf.device)), dim=1)
    return words.to(torch.int32).view(torch.uint8).reshape(T, 4096).contiguous()


def _tile_major_mk(w, s):
    """wg-layout codes [E, R/16, K/64, 32, 16] ([group of 8 tiles][kc][tile]) and _pack_scales_mk scales
    [E, R/16, K] -> uint8 [E, R/16, 36864]: per tile, its 64 k-chunks of codes then its scales."""
    e, tiles, kcs = w.shape[0], w.shape[1], w.shape[2]
    wc = w.view(e, tiles // 8, kcs, 8, 512).permute(0, 1, 3, 2, 4).reshape(e, tiles, kcs * 512)
    return torch.cat((wc, s), dim=2).contiguous()


# NUMA-local weight copies for mk16_kernel. An H200's L2 is two partitions, each homing half of the memory in 4 KB
# pages: within a 2 MB region page p's home is parity(p & 0xAB) ^ c(region). A CTA reading a page homed in the
# other partition also allocates a replica in its own L2, and under a dirty L2 those extra allocations cost
# write-backs. prepare() reads c for every region and the partition of every SM from dependent-load latencies, then
# lays tile t of the [tiles, 36 KB] stream out in 9 pages homed in partition t & 1, and the kernel's CTAs take the
# tiles of their own partition. The layout is lossless and correct for any probe outcome (a failed probe only
# turns the partition split off).
def _pl_parity(x):
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    x = x ^ (x >> 1)
    return x & 1


def _pl_alloc(n, device):
    raw = torch.empty(n + (2 << 20), dtype=torch.uint8, device=device)
    off = (-raw.data_ptr()) % (2 << 20)
    return raw[off:off + n]


def _pl_words(bits, n):
    w = [0] * n
    for k, v in enumerate(bits):
        w[k >> 5] |= int(v) << (k & 31)
    return [x - (1 << 32) if x >= 1 << 31 else x for x in w]


def _pl_layout(w13t, w2t, sms):
    ext = _ext()
    dev = w13t.device
    srcs = [w13t.view(-1, 4096), w2t.view(-1, 4096)]
    # Per region and partition: 28 tiles in 28 8-sets plus 28 ninth pages from 4 more 8-sets (4 pages spare).
    bufs = [_pl_alloc(-(-(s.shape[0] // 9) // 56) * (2 << 20), dev) for s in srcs]
    junk = torch.empty((256 << 20) // 8 * 2, dtype=torch.int64, device=dev)
    sink = torch.empty((), dtype=torch.int64, device=dev)

    def rflush():
        torch.sum(junk, dim=0, out=sink)
        torch.cuda.synchronize()

    par = lambda p: bin(p & 0xAB).count("1") & 1
    p0 = [p for p in range(512) if par(p) == 0][:16]
    p1 = [p for p in range(512) if par(p) == 1][:16]
    base = min(bufs, key=lambda b: b.data_ptr())
    nregs = [b.numel() >> 21 for b in bufs]
    offs = []
    for b, nr in zip(bufs, nregs):
        d = b.data_ptr() - base.data_ptr()
        for r in range(nr):
            for pl in (p0, p1):
                offs += [d + (r * 512 + p) * 4096 + 128 * (i % 32) for i, p in enumerate(pl)]
    nch = sum(nregs) * 2
    offs_r = torch.tensor(offs, dtype=torch.int64, device=dev)
    lab = lambda r, p: par(p) ^ c13[r]
    for _ in range(4):
        # Region homes: per region, the median over 7 trials of (near - far) chain cycles; one noisy trial (a chain
        # stalled by something else on the GPU) then cannot flip a region.
        d = []
        for _ in range(7):
            cyc = torch.zeros(nch, dtype=torch.int64, device=dev)
            smt = torch.zeros(sms, dtype=torch.int32, device=dev)
            rflush()
            ext.pl_chain(base, offs_r, 1, nch, 16, cyc, smt)
            torch.cuda.synchronize()
            dt = [a - b for a, b in cyc.view(-1, 2).cpu().tolist()]
            # The probe block may land in either partition: orient each trial like the first.
            if d and sum((x < 0) != (y < 0) for x, y in zip(dt, d[0])) * 2 > len(dt):
                dt = [-x for x in dt]
            d.append(dt)
        med = [sorted(col)[3] for col in zip(*d)]
        cls = [0 if m < 0 else 1 for m in med]
        gap = min(abs(m) for m in med) / 16
        c13, c2 = cls[:nregs[0]], cls[nregs[0]:]
        ok = gap > 20 and nregs[0] <= 1024 and nregs[1] <= 512 and sms % 2 == 0
        # SM partitions: each CTA chains 16 lines of label-0 pages vs 16 of label-1 pages (label 0: near the probe SM).
        offs = []
        for k in range(sms):
            r = k % nregs[0]
            for want in (0, 1):
                pg = [p for p in range(512) if lab(r, p) == want][:16]
                offs += [(r * 512 + p) * 4096 + 128 * ((k * 7 + i) % 32) for i, p in enumerate(pg)]
        offs_t = torch.tensor(offs, dtype=torch.int64, device=dev)
        votes = {}
        for _ in range(7):
            cyc = torch.zeros(sms * 2, dtype=torch.int64, device=dev)
            rflush()
            ext.pl_chain(bufs[0], offs_t, sms, 2, 16, cyc, smt)
            torch.cuda.synchronize()
            cy = cyc.view(-1, 2).cpu().tolist()
            for s, (a, b) in zip(smt.cpu().tolist(), cy):
                votes[s] = votes.get(s, 0) + (1 if a < b else -1)
        part = {s: 0 if v > 0 else 1 for s, v in votes.items()}
        ok = ok and len(votes) == sms and all(0 <= s < 256 for s in votes) and all(abs(v) >= 5 for v in votes.values())
        ok = ok and sum(1 for v in part.values() if v == 0) == sms // 2
        if ok:
            break
    qr = [0] * 256
    rank = [0, 0]
    for s in sorted(part):
        if 0 <= s < 256:
            qr[s] = (part[s] << 7) | rank[part[s]]
            rank[part[s]] += 1
    del junk
    # Tile t = 2 k + q -> region R = k // 28, slot j = k % 28, list l = q ^ c(R) (see pl_tile).
    bs = [[p for p in range(512) if (p & 0x54) == 0 and par(p) == v] for v in (0, 1)]
    off8 = [4 * (j & 1) + 16 * ((j >> 1) & 1) + 64 * (j >> 2) for j in range(8)]
    bst = torch.tensor(bs, dtype=torch.int64, device=dev)
    o8 = torch.tensor(off8, dtype=torch.int64, device=dev)
    for src, buf, c in zip(srcs, bufs, (c13, c2)):
        n = src.shape[0] // 9
        t = torch.arange(n, device=dev)
        k = t >> 1
        R, j = k // 28, k % 28
        l = (t & 1) ^ torch.tensor(c, dtype=torch.int64, device=dev)[R]
        pg = torch.empty(n, 9, dtype=torch.int64, device=dev)
        pg[:, :8] = (R * 512 + bst[l, j])[:, None] + o8[None, :]
        pg[:, 8] = R * 512 + bst[l, 28 + (j >> 3)] + o8[j & 7]
        buf.view(-1, 4096)[pg.view(-1)] = src
    qw = [sum(qr[4 * k + j] << (8 * j) for j in range(4)) for k in range(64)]
    qw = [x - (1 << 32) if x >= 1 << 31 else x for x in qw]
    bw = [bs[v][2 * k] | (bs[v][2 * k + 1] << 16) for v in (0, 1) for k in range(16)]
    plh = torch.cat([torch.tensor(_pl_words(c13, 32) + _pl_words(c2, 16) + qw + bw + [1 if ok else 0], dtype=torch.int32),
                     ext.pl_tmap(bufs[0]), ext.pl_tmap(bufs[1])])
    return bufs[0], bufs[1], plh


def _zero_dead_blocks(w, sf):
    """Codes of a block whose scale is +-0 dequantize to 0 whatever they are: make them +0 (see scale_pair)."""
    dead = (sf.view(torch.uint8) & 0x7F) == 0  # [R, K/16]
    return torch.where(dead.repeat_interleave(8, dim=1), torch.zeros_like(w), w)


def _tile_major(w, s):
    """[E, R/16, K/64, 32, 16] codes and [E, R/16, K/64, 64] scales, each stored [group of 8 tiles][kc][tile]
    -> uint8 [E, R/16, 36864]: per tile, its 64 k-chunks of codes then their scales."""
    e, tiles, kcs = w.shape[0], w.shape[1], w.shape[2]
    wc = w.view(e, tiles // 8, kcs, 8, 512).permute(0, 1, 3, 2, 4).reshape(e, tiles, kcs * 512)
    sc = s.view(e, tiles // 8, kcs, 8, 64).permute(0, 1, 3, 2, 4).reshape(e, tiles, kcs * 64)
    return torch.cat((wc, sc), dim=2).contiguous()


def _e5m3(sf):
    """float8_e4m3fn block scales -> the E5M3 bytes of _pack_scales, elementwise."""
    b = sf.view(torch.uint8)
    b = torch.where(b == 0x80, torch.zeros_like(b), b)
    v = b.view(torch.float8_e4m3fn).float() * (2.0 ** -110)
    return (v.to(torch.bfloat16).view(torch.int16).int() >> 4).to(torch.uint8)


def _pack_words(w, korig):
    """_pack_codes' A-fragment words before its tile grouping: int64 [R/16, K/64, 32 lanes, 4 k16 steps]."""
    rows, k = w.shape[0], w.shape[1] * 2
    codes = torch.stack((w & 15, w >> 4), dim=-1).view(rows, k)[:, korig]
    a = codes.view(rows // 16, 2, 8, k // 64, 4, 2, 4, 2)  # tile, rh, g, kg, j, kh, t, kl
    p = a.permute(0, 3, 2, 6, 4, 7, 5, 1).reshape(rows // 16, k // 64, 32, 4, 8).to(torch.int64)
    out = torch.zeros(p.shape[:-1], dtype=torch.int64, device=p.device)
    for n in range(8):
        i, h = n % 4, n // 4
        for b in range(4):
            tgt = (6, 7, 8, 15)[b] + 16 * h
            out |= ((p[..., n] >> b) & 1) << _code_src(i, tgt)
    return out


def _m1_slices(w2, sf2):
    """One expert's W2 [H, I/2] codes and [H, I/16] scales -> uint8 [I/32, 2, 36864] for m1_kernel: per 32-wide
    inter chunk and half of the H rows, the A words ([warp][c][lane][row tile 2 c + rr][k16 step]) then the E5M3
    scales ([warp][g][block][row tile][rh]). In each 32-chunk, position 16 s + 8 kh + 2 t + kl holds feature
    16 (t / 2) + 8 s + 4 kh + 2 (t % 2) + kl, so lane t's positions of a row are one NVFP4 block. Row tile
    128 half + 16 w + r, mma row 8 rh + g holds output feature 2048 half + 256 w + 32 g + 2 r + rh."""
    dev = w2.device
    h, k = w2.shape[0], 2 * w2.shape[1]
    rho = torch.arange(h, device=dev)
    tile, rh, g = rho // 16, (rho // 8) % 2, rho % 8
    f = 2048 * (tile // 128) + 256 * ((tile // 16) % 8) + 32 * g + 2 * (tile % 16) + rh
    p = torch.arange(k, device=dev)
    q, s, kh, t, kl = p // 32, (p // 16) % 2, (p // 8) % 2, (p // 2) % 4, p % 2
    korig = 32 * q + 16 * (t // 2) + 8 * s + 4 * kh + 2 * (t % 2) + kl
    words = _pack_words(_zero_dead_blocks(w2, sf2)[f], korig)  # [256 tiles, K/64, 32 lanes, 4 j = 2 qlo + s]
    nq = k // 32
    words = words.view(2, 8, 8, 2, nq // 2, 32, 2, 2).permute(4, 6, 0, 1, 2, 5, 3, 7).reshape(nq, 2, 8192)
    by = torch.stack([(words >> (8 * j)) & 255 for j in range(4)], dim=-1).to(torch.uint8).reshape(nq, 2, 32768)
    e5 = _e5m3(sf2[f]).view(2, 8, 16, 2, 8, nq, 2).permute(5, 0, 1, 4, 6, 2, 3).reshape(nq, 2, 4096)
    return torch.cat((by, e5), dim=2).contiguous()


# NUMA-local copy for the wg kernels: every 8 KB k-step (pages a, b) is stored twice in a 16 KB block as
# (a, a, b, b) in page slots (0, 1, 3, 2). Slots 0 and 3 share an L2-partition home and slots 1 and 2 have the
# other, so each CTA reads the copy homed in its own SM's partition (see wg_item). Lossless: two identical copies.
def _wg_dup(src):
    src = src.reshape(-1)
    buf = _pl_alloc(2 * src.numel(), src.device)
    s2, b4 = src.view(-1, 2, 4096), buf.view(-1, 4, 4096)
    b4[:, 0] = s2[:, 0]
    b4[:, 1] = s2[:, 0]
    b4[:, 3] = s2[:, 1]
    b4[:, 2] = s2[:, 1]
    return buf


def _wg_probe(bufs, sms):
    """Region homes c(R) of each 2 MB-aligned buffer and every SM's partition (as in _pl_layout), and whether the
    probe is clean."""
    ext = _ext()
    dev = bufs[0].device
    junk = torch.empty((256 << 20) // 8 * 2, dtype=torch.int64, device=dev)
    sink = torch.empty((), dtype=torch.int64, device=dev)

    def rflush():
        torch.sum(junk, dim=0, out=sink)
        torch.cuda.synchronize()

    par = lambda p: bin(p & 0xAB).count("1") & 1
    p0 = [p for p in range(512) if par(p) == 0][:16]
    p1 = [p for p in range(512) if par(p) == 1][:16]
    base = min(bufs, key=lambda b: b.data_ptr())
    nregs = [-(-b.numel() // (2 << 20)) for b in bufs]
    offs = []
    for b, nr in zip(bufs, nregs):
        d = b.data_ptr() - base.data_ptr()
        for r in range(nr):
            for pl in (p0, p1):
                offs += [d + (r * 512 + p) * 4096 + 128 * (i % 32) for i, p in enumerate(pl)]
    nch = sum(nregs) * 2
    offs_r = torch.tensor(offs, dtype=torch.int64, device=dev)
    ok, cs, part = False, [[0] * n for n in nregs], {}
    for _ in range(4):
        d = []
        for _ in range(7):
            cyc = torch.zeros(nch, dtype=torch.int64, device=dev)
            smt = torch.zeros(sms, dtype=torch.int32, device=dev)
            rflush()
            ext.pl_chain(base, offs_r, 1, nch, 16, cyc, smt)
            torch.cuda.synchronize()
            dt = [a - b for a, b in cyc.view(-1, 2).cpu().tolist()]
            if d and sum((x < 0) != (y < 0) for x, y in zip(dt, d[0])) * 2 > len(dt):
                dt = [-x for x in dt]
            d.append(dt)
        med = [sorted(col)[3] for col in zip(*d)]
        cls = [0 if m < 0 else 1 for m in med]
        gap = min(abs(m) for m in med) / 16
        cs, k0 = [], 0
        for n in nregs:
            cs.append(cls[k0:k0 + n])
            k0 += n
        ok = gap > 8 and all(n <= 512 for n in nregs) and sms % 2 == 0 and sms <= 256
        offs = []
        for k in range(sms):
            r = k % nregs[0]
            for want in (0, 1):
                pg = [p for p in range(512) if par(p) ^ cs[0][r] == want][:16]
                offs += [(r * 512 + p) * 4096 + 128 * ((k * 7 + i) % 32) for i, p in enumerate(pg)]
        offs_t = torch.tensor(offs, dtype=torch.int64, device=dev)
        votes = {}
        for _ in range(7):
            cyc = torch.zeros(sms * 2, dtype=torch.int64, device=dev)
            rflush()
            ext.pl_chain(bufs[0], offs_t, sms, 2, 16, cyc, smt)
            torch.cuda.synchronize()
            for sm_, (a, b) in zip(smt.cpu().tolist(), cyc.view(-1, 2).cpu().tolist()):
                votes[sm_] = votes.get(sm_, 0) + (1 if a < b else -1)
        part = {sm_: 0 if v > 0 else 1 for sm_, v in votes.items()}
        ok = ok and len(votes) == sms and all(0 <= sm_ < 256 for sm_ in votes) and all(abs(v) >= 5 for v in votes.values())
        ok = ok and sum(1 for v in part.values() if v == 0) == sms // 2
        if ok:
            break
    del junk
    smw = _pl_words([part.get(sm_, 0) for sm_ in range(256)], 8)
    return [torch.tensor(smw + _pl_words(c, 16) + [1 if ok else 0], dtype=torch.int32) for c in cs]


def prepare(weights):
    global _S5
    device = weights["w13"].device
    i_dim = weights["w13"].shape[1] // 2
    korig = _korig(D, device)
    a = torch.arange(i_dim, device=device).view(i_dim // 8, 8)
    rows13 = torch.cat((a, a + i_dim), dim=1).flatten()
    w13p, s13p, w2p, s2p = [], [], [], []
    for e in range(LOCAL_START, LOCAL_START + LOCAL_COUNT):
        w13p.append(_pack_codes(_zero_dead_blocks(weights["w13"][e], weights["w13_sf"][e])[rows13], korig))
        s13p.append(_pack_scales(weights["w13_sf"][e][rows13]))
        w2p.append(_pack_codes(_zero_dead_blocks(weights["w2"][e], weights["w2_sf"][e]), korig))
        s2p.append(_pack_scales(weights["w2_sf"][e]))
    sl = slice(LOCAL_START, LOCAL_START + LOCAL_COUNT)
    state = {
        "w13": torch.stack(w13p).contiguous(), "s13": torch.stack(s13p).contiguous(),
        "w2": torch.stack(w2p).contiguous(), "s2": torch.stack(s2p).contiguous(),
        "gs13": (weights["w13_gs"][sl].float() * 2.0 ** 109).contiguous(),
        "gs2": (weights["w2_gs"][sl].float() * 2.0 ** 109).contiguous(),
        "norm_w": (weights["post_norm_w"].float() + 1.0).contiguous(),
        "tiles13": 2 * i_dim // 16, "tiles2": D // 16,
        "sms": torch.cuda.get_device_properties(device).multi_processor_count,
    }
    del w13p, s13p, w2p, s2p
    # The wg kernels' copy (one NVFP4 block per A-fragment lane and row, see kpos_wg).
    kwg = _korig_wg(D, device)
    w13g, s13g, w2g, s2g = [], [], [], []
    for e in range(LOCAL_START, LOCAL_START + LOCAL_COUNT):
        w13g.append(_pack_codes(_zero_dead_blocks(weights["w13"][e], weights["w13_sf"][e])[rows13], kwg))
        s13g.append(_pack_scales_wg5(weights["w13_sf"][e][rows13]))
        w2g.append(_pack_codes(_zero_dead_blocks(weights["w2"][e], weights["w2_sf"][e]), kwg))
        s2g.append(_pack_scales_wg5(weights["w2_sf"][e]))
    _S5 = all(s is not None for s in s13g + s2g)
    state["s5"] = _S5
    if not _S5:
        s13g = [_pack_scales_wg(weights["w13_sf"][e][rows13]) for e in range(LOCAL_START, LOCAL_START + LOCAL_COUNT)]
        s2g = [_pack_scales_wg(weights["w2_sf"][e]) for e in range(LOCAL_START, LOCAL_START + LOCAL_COUNT)]
    state["w13g"], state["s13g"] = torch.stack(w13g).contiguous(), torch.stack(s13g).contiguous()
    state["w2g"], state["s2g"] = torch.stack(w2g).contiguous(), torch.stack(s2g).contiguous()
    del w13g, s13g, w2g, s2g
    # Tile-contiguous copy for the persistent (M <= 16) kernels: [expert][tile][32 KB codes | 4 KB scales], in the wg order.
    sl_ = range(LOCAL_START, LOCAL_START + LOCAL_COUNT)
    state["w13t"] = _tile_major_mk(state["w13g"], torch.stack([_pack_scales_mk(weights["w13_sf"][e][rows13]) for e in sl_]))
    state["w2t"] = _tile_major_mk(state["w2g"], torch.stack([_pack_scales_mk(weights["w2_sf"][e]) for e in sl_]))
    if _S5:
        # The tiles carry the 5-bit scale code (mk16 and m1's gemm1); it fits whenever wg's code does.
        # m1 reads w13t's gemm1 tiles with the 3-plane code; mk16's NUMA copies (w13l, w2l) get the dense code.
        s13m = [_pack_scales_mk5p(weights["w13_sf"][e][rows13]) for e in sl_]
        assert all(s is not None for s in s13m)
        state["w13t"][:, :, 32768:] = torch.stack(s13m)
        s13m = [_pack_scales_mk5(weights["w13_sf"][e][rows13]) for e in sl_]
        s2m = [_pack_scales_mk5(weights["w2_sf"][e]) for e in sl_]
        assert all(s is not None for s in s13m + s2m)
        w13d = state["w13t"].clone()
        w13d[:, :, 32768:] = torch.stack(s13m)
        state["w2t"][:, :, 32768:] = torch.stack(s2m)
        del s13m, s2m
    else:
        w13d = state["w13t"]
    state["w13l"], state["w2l"], state["plh"] = _pl_layout(w13d, state["w2t"], state["sms"])
    del w13d
    state["w13g"], state["w2g"] = _wg_dup(state["w13g"]), _wg_dup(state["w2g"])
    state["plw13"], state["plw2"] = _wg_probe([state["w13g"], state["w2g"]], state["sms"])
    state["gbar"] = torch.zeros((GBAR_N,), dtype=torch.int64, device=device)  # grid barrier counter
    state["icnt"] = torch.zeros((64,), dtype=torch.int32, device=device)  # mk16 kernel's per-item gemm1 counters
    # mk16: per-CTA call counts (item counters only grow), and y / gss all MK_SENT (0xffffffff) until written.
    state["mkep"] = torch.zeros((256 + 32 + 256 + 8,), dtype=torch.int32, device=device)
    state["mky"] = torch.full((128 * D,), -1, dtype=torch.int32, device=device).view(torch.float32)
    state["mkgss"] = torch.full((2 * 128 * 256,), -1, dtype=torch.int32, device=device).view(torch.float32)
    # M == 1 (m1_kernel): W2 as 32-feature column slices, its own barrier counter and two y buffers.
    state["w2s"] = torch.stack([_m1_slices(weights["w2"][e], weights["w2_sf"][e]) for e in sl_]).contiguous()
    state["m1bar"] = torch.zeros((M1_BAR_N,), dtype=torch.int64, device=device)
    state["m1y"] = torch.zeros((2 * 8 * D,), dtype=torch.float32, device=device)
    _ext()
    torch.cuda.synchronize()
    return state


# Items of up to TT tokens and wgmma pipeline stages per M. Above 64 tokens, 48-token items with 3 stages (still 3
# CTAs per SM) beat 32-token items with 4 stages by 1-6% (bs 128-256): fewer items re-dequantize a busy expert's
# weights. 40 and 56 were slower. Up to 64 tokens, 16-token items with 4 stages (4 CTAs per SM). Under a read-only
# L2 flush they also win at bs 11-16 over 8-token items with 5 stages (3 CTAs per SM): bs 16 93.1 vs 96.0 us over
# seeds 1000-1005, bs 12 92.7 vs 93.4. 8 tokens / 4 stages tied them, and 5 or 6 stages or 5 CTAs per SM lost.
# Up to 10 tokens the gemm1 grid (~9 experts x 64 CTAs) barely overflows 4 CTAs per SM (a short second wave),
# so 8-token items with 5 stages stay (bs 9: 79.0 vs 82.9 us, bs 10: 83.4 vs 84.8).
WG_TINY_M = 10


# Route split of the TT16 kernel: an expert of 17-32 tokens is one N=24/32 item (one weight pass) instead of two.
WG_TT16_CAP = 32


def _wg_split(tt):
    return WG_TT16_CAP if tt == 16 else tt


def _wg_cfg(m):
    if m <= WG_TINY_M:
        return 8, 5
    if m <= 64:
        return 16, 4
    return WIDE, 3


# gemm2's K-split: up to 64 tokens, gemm2 CTAs take half of K each and add into y (zeroed by gemm1), which halves
# the latency-bound gemm2 work left after the last items' gemm1 (bs 16: 98.6 -> 96.4 us, bs 32: 123.3 -> 120.2).
# Above 64 tokens it loses (bs 128 / 256: +1.4% / +2.4%: more x traffic and y atomics); 4 lost everywhere.
# Grid rows of the main wg launches: items are compact, and 30 + R / (8 TT) covers ~99% of routings (bs 256: 36 rows
# for 27 items on average, p99 32, max seen 37), so few of max_items' empty rows reach the grid (#3288's c3 sizing).
def _wg_rows(m, tt, max_items):
    return min(max_items, 30 + (m * TOP_K + 8 * tt - 1) // (8 * tt))


def _wg_ks(m):
    return 2 if m <= 64 else 1


# Up to SK_MAX_M tokens the stream-K warp GEMMs are used instead of the tiled ones (the tiled kernels chained by
# ready counters win at bs 16; up to MK16_MAX_M the persistent kernel runs instead). SK_LARGE_M is off (at bs 256:
# tiled TT=32 363 us, stream-K 16-token items 412 us).
SK_MAX_M = 8
GBAR_N = 1
SK_LARGE_M = 1 << 30
SK_RT = 4  # row tiles per stream-K unit, must match gemm_sk
SK_NT = 0  # n-tiles per item (0: by M)


def _sk_nt(m):
    if SK_NT:
        return SK_NT
    return 1 if m <= 16 else 2


def _kernel_sk(x, ids, tw, state):
    """Small M: route, gemm1 (split-K partials in fp32 h, SwiGLU by the last warp per unit), gemm2
    (split-K partials in fp32 y), then the norm + weighted sum."""
    ext = _ext()
    m = x.shape[0]
    r = m * TOP_K
    dev = x.device
    nt = _sk_nt(m)
    tt = 8 * nt
    max_items = min(r, min(r, LOCAL_COUNT) + (r + tt - 1) // tt)
    items = torch.empty((max_items, 4), dtype=torch.int32, device=dev)
    nitems = torch.empty((1,), dtype=torch.int32, device=dev)
    perm = torch.empty((r,), dtype=torch.int32, device=dev)
    xf = torch.empty_like(x)
    h = torch.empty((r, 2 * D), dtype=torch.float32, device=dev)
    y = torch.empty((r, D), dtype=torch.float32, device=dev)
    cnt = torch.empty((max_items * (state["tiles13"] // SK_RT),), dtype=torch.int32, device=dev)
    ext.route_sk(ids, x, items, nitems, perm, xf, h, y, cnt, tt, LOCAL_START)
    inter = torch.empty((r, D), dtype=torch.bfloat16, device=dev)
    ext.gemm_sk(1, nt, state["w13"], state["s13"], state["gs13"], items, nitems, perm, xf, h, inter, cnt,
                state["tiles13"], state["sms"])
    ext.gemm_sk(2, nt, state["w2"], state["s2"], state["gs2"], items, nitems, perm, inter, y, inter, cnt,
                state["tiles2"], state["sms"])
    out = torch.empty((m, D), dtype=torch.bfloat16, device=dev)
    ext.norm_sum(y, state["norm_w"], tw, ids, out, POST_NORM_EPS, LOCAL_START, perm, 0)
    return out


# One token: m1_kernel (gemm2 split-K fused after gemm1 in one stream) with this many ring stages; 0 runs mk16.
M1_STAGES = 3
M1_BAR_N = 1  # 8 + 132 * 16 for MK_DBG timelines


# M <= MK16_MAX_M: mk16_kernel (items of <= 8 tokens, B rows staged in shared memory) with this many ring stages.
MK16_MAX_M, MK16_STAGES = 16, 3


def _kernel_mk16(x, ids, tw, state):
    m = x.shape[0]
    r = m * TOP_K
    dev = x.device
    inter = torch.empty((r, D), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, D), dtype=torch.bfloat16, device=dev)
    _ext().mk16_run(MK16_STAGES, state["w13l"], state["w2l"], state["gs13"], state["gs2"], ids, tw, state["norm_w"], x,
                    inter, state["mky"], state["mkgss"], out, state["mkep"], state["icnt"], LOCAL_START, POST_NORM_EPS, state["sms"],
                    state["plh"])
    return out


def kernel_fn(data, state):
    global _S5
    _S5 = state["s5"]
    cfg = data["config"]
    assert cfg["local_start"] == LOCAL_START and cfg["local_count"] == LOCAL_COUNT
    ext = _ext()
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    m = x.shape[0]
    if m == 1 and M1_STAGES:
        out = torch.empty((1, D), dtype=torch.bfloat16, device=x.device)
        ext.m1_run(M1_STAGES, state["w13t"], state["w2s"], state["gs13"], state["gs2"], ids, tw, state["norm_w"], x,
                   state["m1y"], out, state["m1bar"], LOCAL_START, POST_NORM_EPS, state["sms"])
        return out
    if m <= MK16_MAX_M and state["sms"] >= 8 * m:
        return _kernel_mk16(x, ids, tw, state)
    if m <= SK_MAX_M or m > SK_LARGE_M:
        return _kernel_sk(x, ids, tw, state)
    r = m * TOP_K
    tt, stages = _wg_cfg(m)
    rt = _wg_split(tt)
    max_items = min(r, min(r, LOCAL_COUNT) + (r + rt - 1) // rt)
    dev = x.device
    items = torch.empty((max_items, 4), dtype=torch.int32, device=dev)
    perm = torch.empty((2 * r,), dtype=torch.int32, device=dev)  # [perm | route counters]
    xp = torch.empty_like(x)
    ext.route(ids, x, items, perm, xp, rt, LOCAL_START)
    out = torch.empty((m, D), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((r, D), dtype=torch.bfloat16, device=dev)
    ks = _wg_ks(m)
    # gemm2 without a K-split writes y in bf16, as SGLang's gemm2 does, which the norm polls (sentinel path, see
    # wg_sent_fill); the K-split adds fp32 partials.
    y = torch.empty((r, D) if ks > 1 else (r, D + 64), dtype=torch.float32 if ks > 1 else torch.bfloat16, device=dev)
    y2 = y if ks > 1 else state["norm_w"]  # gemm2's yz: nw on the sentinel path
    rows = _wg_rows(m, rt, max_items)
    ext.gemm_wg(1, tt, stages, ks, state["w13g"], state["s13g"], state["gs13"], items, perm, xp, inter,
                state["tiles13"], y, 0, rows, state["plw13"])
    ext.gemm_wg(2, tt, stages, ks, state["w2g"], state["s2g"], state["gs2"], items, perm, inter, y, state["tiles2"], y2,
                0, rows, state["plw2"])
    if rows < max_items:
        # Item rows past `rows` (rare: more items than 30 + R / (8 TT)) run in two looping rows after the main gemm2.
        ext.gemm_wg(1, tt, stages, ks, state["w13g"], state["s13g"], state["gs13"], items, perm, xp, inter,
                    state["tiles13"], y, rows, 2, state["plw13"])
        ext.gemm_wg(2, tt, stages, ks, state["w2g"], state["s2g"], state["gs2"], items, perm, inter, y,
                    state["tiles2"], y2, rows, 2, state["plw2"])
    if ks == 1:
        ext.norm_sent(y, state["norm_w"], tw, ids, out, POST_NORM_EPS, LOCAL_START)
    else:
        # Each of an item's tiles2 / 8 * ks gemm2 CTAs adds 1 to its tokens' route counters.
        ext.norm_sum(y, state["norm_w"], tw, ids, out, POST_NORM_EPS, LOCAL_START, perm, state["tiles2"] // 8 * ks)
    return out
