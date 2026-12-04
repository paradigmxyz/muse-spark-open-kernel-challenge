"""Muse Spark NVFP4 routed experts for Hopper (W4A16): one EP rank's 32 local experts, any token count.

Replaces the Marlin W4A16 path of MuseSpark1xFp4Experts (both GEMMs, SwiGLU, the post-expert RMSNorm and the
top-k weighted sum) with two kernel families that read ONE resident weight layout (the same 864 MiB per layer-rank
as Marlin's repack; built in place of it at load):

- T <= 32 tokens: one cooperative weight-streaming launch (GEMM1 + GEMM2; one CTA per SM, jobs of <= 8 tokens of
  one expert, 16-row tiles over the full K, weights fetched by TMA into a 5-slot shared-memory ring, the GEMM2 half
  of a job starts when its GEMM1 units are counted done), then a split finalize.
- T > 32: route, gather the activations into wgmma B images, two RS-wgmma GEMMs over 256-row x 512-k weight stages
  (stream-K, fixed-order last-arriver sums), then the split finalize. Larger T runs in 4,096-token slices.

Precision, rounded where stock's Marlin path rounds: E2M1 x E4M3 is dequantized to BF16 exactly in registers (6
significant bits), BF16 x BF16 MMA with FP32 accumulation, the per-expert global scale (BF16, as Marlin stores it) on
the FP32 accumulator; GEMM1's gate and up outputs rounded to BF16, SwiGLU in FP32 rounded to BF16; GEMM2's output
rounded to BF16; the post-expert norm ((1 + w) in BF16, eps from the module), the top-k weights and the weighted sum in
FP32, BF16 out. Our outputs then differ from stock's by FP32 summation order only, the size of stock's own
batch-to-batch differences. Every reduction is in a fixed order: outputs are bit-reproducible across replays. The
weights are the checkpoint's 4-bit codes and E4M3 scale bytes, only permuted. The gate global scale serves the up
rows too, as in Marlin: the per-expert gain this leaves on the up half is cancelled by the post-expert norm.

Apache License 2.0, like SGLang.
"""

from __future__ import annotations

import logging
import time

import torch

logger = logging.getLogger(__name__)

D_HIDDEN = 4096
D_EXPERT = 4096
TOP_K = 8
N_LOCAL = 32            # local experts per rank (256 experts under EP8)

# Layout constants shared by the repack and the CUDA source (must agree)
K_DIM = 4096            # reduction length of both GEMMs
UNIT_K = 64             # one unit: 16 weight rows x 64 k = 4 mma k16 steps; 16 B of codes per lane
SU_K = 512              # one super-unit: 8 units; 16 B of scales per lane
NSU = K_DIM // SU_K     # 8
UNITS_PER_SU = SU_K // UNIT_K  # 8
W_SK = 512              # k per stage of the RS-wgmma kernels (must match the CUDA W_SK)
W_IMG_BYTES = 256 * W_SK // 2 + 256 * W_SK // 16   # one (256-row block, stage) image: codes + scales
P_MAX_T = 32            # T above runs the RS-wgmma kernels (the weight-streaming kernel's counters hold 32 x 8 routes)
P_NS = 5                # weight ring slots of the T <= 32 kernel
T_CHUNK = 4096          # larger T runs in slices of this many tokens (bounds the FP32 y scratch, T x 8 x 4096, and the counters)
G_CTR_UNITS = (32 + (T_CHUNK * 8 + 31) // 32) * 32   # stream-K units per GEMM at T_CHUNK
_NUM_SMS = None

# Dequant bit placement: A register i of the m16n8k16 fragment holds two BF16 codes (low half = first): E2M1
# magnitude bits at BF16 bits 6..8 and the sign at bit 15 (+16 for the high half), i.e. BF16 bits = E2M1 value *
# 2^-126 (0.5 is a BF16 subnormal, kept by the HMUL2). Register 0 reads them in place, 1 after << 4, 2 after
# rotl 10, 3 after << 6 (rotl 14 for the two e1 bits); _dest_bit gives the stored position of every code bit.

def _dest_bit(i: int, ab: int, b: int) -> int:
    """Placement: output bit o = (6, 7, 8, 15)[b] + 16 * ab of A register i comes from word bit o (i = 0),
    o - 4 (i = 1, word << 4), o - 10 mod 32 (i = 2, rotl 10), o - 14 mod 32 for the e1 bit and o - 6 otherwise
    (i = 3). The 32 source bits tile the word (asserted in _bitmodel_check)."""
    o = (6, 7, 8, 15)[b] + 16 * ab
    if i == 0:
        return o
    if i == 1:
        return o - 4
    if i == 2:
        return (o - 10) % 32
    return (o - 14) % 32 if b == 2 else o - 6


_CUDA_SRC = r"""
// Raw-pointer launchers only (no torch headers, no STL containers in the .cu: some nvcc builds have
// ICE'd on those).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <cuda.h>
#include <stdint.h>

namespace muse_moe {

// round to BF16 and back
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// Marlin's epilogue value: BF16(BF16(acc) * global scale); acc * pow2 is the accumulator in true units
__device__ __forceinline__ float marlin_out(float acc, float pow2, float gs) { return bf16r(bf16r(acc * pow2) * gs); }

constexpr int K_DIM = 4096;
constexpr int UNIT_K = 64;
constexpr int SU_K = 512;
constexpr int NSU = K_DIM / SU_K;           // 8
constexpr int UNITS_PER_SU = SU_K / UNIT_K; // 8
constexpr int NTILES = 4096 / 16;           // 256
constexpr int NTHREADS = 128;
constexpr int B_ROW_STRIDE = SU_K * 2 + 16; // 1040 bytes
constexpr int SMEM_BYTES = 64 * B_ROW_STRIDE;
constexpr int MAX_LOCAL = 32;

// meta buffer layout (int32): [0,32) cnt  [32,64) off  [64,96) order  [96,129) item_cum  [132,136) counters
constexpr int META_CNT = 0, META_OFF = 32, META_ORDER = 64, META_CUM = 96, META_CTR = 132;
constexpr int EXPERT_BASE_DEV = 0;   // the bank prepare() repacks (EXPERT_BASE in the Python part)

__device__ __forceinline__ uint4 ldg16(const uint8_t* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
// Weights are read exactly once per call: streaming hint keeps them from evicting x/inter from L2.
__device__ __forceinline__ uint4 ldg16_stream(const uint8_t* p) { return __ldcs(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ uint32_t rotr(uint32_t w, int r) { return __funnelshift_r(w, w, r); }
// Named barrier over N threads (a K group's warps); id 0 stays the CTA-wide __syncthreads.
template <int N>
__device__ __forceinline__ void group_sync(int id) {
    if constexpr (N == 128) { __syncthreads(); }
    else { asm volatile("bar.sync %0, %1;" :: "r"(id), "n"(N) : "memory"); }
}

__device__ __forceinline__ uint32_t bf162_mul(uint32_t a, uint32_t b) {
    __nv_bfloat162 x = *reinterpret_cast<__nv_bfloat162*>(&a);
    __nv_bfloat162 y = *reinterpret_cast<__nv_bfloat162*>(&b);
    __nv_bfloat162 z = __hmul2(x, y);
    return *reinterpret_cast<uint32_t*>(&z);
}

// E4M3 pair (low byte = row g, high byte = row g+8) -> one register holding BF16 (s_g * 2^P) in its low
// half and (s_g8 * 2^P) in its high half; the HMUL2 broadcasts either half.
//   SCALE_INT (the normal, non-negative scales this bank has; prepare() inspects every byte): the E4M3
//   bits s=0 eeee mmm become BF16 0 (eeee + 224) mmm0000 = 1.mmm * 2^(eeee - 7) * 2^104, i.e. s * 2^104,
//   with integer ops only: the two bytes are spread to the two halves (byte permute), masked to 7 bits,
//   and (x * 16) + 0x70007000 places eeee at bits 10..7 and mmm at 6..4 of each half under the fixed
//   exponent offset (0x7F0 + 0x7000 < 0x10000: no carry crosses a half). Exact (E4M3 has 4 significant
//   bits), P = 104. Three instructions per unit instead of seven.
//   Otherwise the FP8 -> FP16 -> FP32 -> BF16 path, exact for zero, subnormal and negative scales, P = 119.
// The matching epilogue factor is gs * 2^(126 - P) (see dequant8).
// `word` holds units 2j (bytes 0, 1) and 2j+1 (bytes 2, 3); `odd` selects the unit.
template <bool SCALE_INT>
__device__ __forceinline__ uint32_t scale_pair(uint32_t word, int odd) {
    if constexpr (SCALE_INT) {
        const uint32_t spread = __byte_perm(word, 0u, odd ? 0x4342u : 0x4140u);   // [0, b_g8, 0, b_g], bit 7 clear
        return spread * 16u + 0x70007000u;
    } else {
        const uint32_t pair16 = (word >> (odd * 16)) & 0xFFFFu;
        __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair16, __NV_E4M3);
        __half2 h = *reinterpret_cast<__half2*>(&hr);
        float lo = __low2float(h) * 0x1p119f;
        float hi = __high2float(h) * 0x1p119f;
        __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
        return *reinterpret_cast<uint32_t*>(&v);
    }
}
__device__ __forceinline__ uint32_t bcast_lo(uint32_t s) {
    __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&s);
    __nv_bfloat162 r = __low2bfloat162(v);
    return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bcast_hi(uint32_t s) {
    __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&s);
    __nv_bfloat162 r = __high2bfloat162(v);
    return *reinterpret_cast<uint32_t*>(&r);
}

// 8 E2M1 codes (one 32-bit word, permuted by prepare()) -> 4 BF16x2 A-fragment registers.
// Register i: 0 = (row g, k+0,k+1)  1 = (row g+8, k+0,k+1)  2 = (row g, k+2,k+3)  3 = (row g+8, k+2,k+3).
// Each register needs bits 6..8 (magnitude) and 15 (sign) of each half. Register 0 reads them in place,
// register 1 after a left shift by 6, register 2's magnitudes after a right shift by 4 and its signs
// after a left shift by 2, register 3's magnitudes after a left shift by 3 and its signs after a left
// shift by 1 (the 32 source bits tile the word exactly; the shifts never wrap a needed bit). The left
// shifts are integer multiplies by runtime constants (m64, m8, m4, m2 = 64, 8, 4, 2 from the launcher)
// so they run on the FMA pipe; the ALU pipe, the kernel's limiter, keeps 6 LOP3 + 1 SHF per word.
// Output BF16 = E2M1 * 2^-126; times the scale register (s * 2^P) gives E2M1 * s * 2^(P-126), paid
// back by the epilogue's gs * 2^(126-P) (do not change one half alone).
__device__ __forceinline__ void dequant8(uint32_t w, uint32_t sg, uint32_t sg8, uint32_t a[4],
                                         uint32_t m64, uint32_t m8, uint32_t m4, uint32_t m2) {
    // Placement (_dest_bit): register 0 = the word, 1 = word << 4, 2 = rotl 10, 3 = word << 6 except the two
    // e1 bits (rotl 14); the left shifts as multiplies by runtime 16 (m8 * m2) and 64 (FMA pipe): 7 ALU + 2 IMAD
    const uint32_t M = 0x81C081C0u;
    const uint32_t v0 = w & M;
    const uint32_t v1 = (w * (m8 * m2)) & M;
    const uint32_t v2 = __funnelshift_l(w, w, 10) & M;
    const uint32_t v3 = ((w * m64) & 0x80C080C0u) | (__funnelshift_l(w, w, 14) & 0x01000100u);
    (void)m4;
    a[0] = bf162_mul(v0, sg);
    a[1] = bf162_mul(v1, sg8);
    a[2] = bf162_mul(v2, sg);
    a[3] = bf162_mul(v3, sg8);
}

// The only inline asm in this file. mma.sync has no C++ intrinsic (wmma's fragments are opaque and
// would force an smem round trip for the dequantized weights); Marlin, the baseline, uses this same
// instruction. Fragment map (PTX ISA, m16n8k16 .bf16; g = lane>>2, t = lane&3):
//   a0 = A[g][2t..2t+1]  a1 = A[g+8][2t..2t+1]  a2 = A[g][2t+8..2t+9]  a3 = A[g+8][2t+8..2t+9]
//   b0 = B[2t..2t+1][g]  b1 = B[2t+8..2t+9][g]
//   c0,c1 = C[g][2t,2t+1]  c2,c3 = C[g+8][2t,2t+1]
__device__ __forceinline__ void mma16816(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ------------------------------------------------------------------------------------------------
// route_kernel: one CTA of 1024 threads.
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ topk_ids, int T, int local_start, int local_count, int TC, int ngroups,
             int* __restrict__ meta, int* __restrict__ sorted_pair, int* __restrict__ pair_pos)
{
    // Positions inside an expert follow the pair index (a stable counting sort), so a token's job and the
    // stream-K split points of its units are the same on every call: the outputs are bit-reproducible.
    // Warp w owns the contiguous pair chunk [w*CH, (w+1)*CH); per-warp expert counts via warp-match ranking.
    __shared__ int s_cnt[MAX_LOCAL], s_off[MAX_LOCAL], s_order[MAX_LOCAL], s_cum[MAX_LOCAL + 1];
    __shared__ int s_wc[32][MAX_LOCAL];   // [warp][expert]: count, then the warp's base position
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 4) meta[META_CTR + tid] = 0;
    const int P = T * 8;
    const int CH = ((P + 31) / 32 + 31) & ~31;   // pairs per warp, whole 32-pair steps
    const int p0 = warp * CH, p1 = min(P, p0 + CH);
    s_wc[warp][lane] = 0;
    __syncwarp();
    for (int base = p0; base < p1; base += 32) {
        const int p = base + lane;
        int e = -1;
        if (p < p1) { e = topk_ids[p] - local_start; if (e < 0 || e >= local_count) e = -1; }
        const unsigned mask = __match_any_sync(0xffffffffu, e);
        if (e >= 0 && __popc(mask & ((1u << lane) - 1u)) == 0) s_wc[warp][e] += __popc(mask);
        __syncwarp();
    }
    __syncthreads();
    if (tid < 32) {   // expert totals, then each warp's base inside its expert (warp order)
        int c = 0;
        for (int w = 0; w < 32; ++w) { const int v = s_wc[w][tid]; s_wc[w][tid] = c; c += v; }
        s_cnt[tid] = c;
    }
    __syncthreads();
    if (tid < 32) {
        const int c = s_cnt[tid];
        int x = c;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int y = __shfl_up_sync(0xffffffffu, x, d); if (tid >= d) x += y; }
        s_off[tid] = x - c;                            // exclusive scan: positions of expert tid's pairs
        int rank = 0;                                  // heaviest first, ties by id
        for (int j = 0; j < 32; ++j) { const int cj = s_cnt[j]; rank += (cj > c) || (cj == c && j < tid); }
        s_order[rank] = tid;
        __syncwarp();
        const int e = s_order[tid];
        const int ce = s_cnt[e];
        int it = ((ce + TC - 1) / TC) * ngroups;       // work items of the expert at this rank (0 if empty)
        int y = it;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { int z = __shfl_up_sync(0xffffffffu, y, d); if (tid >= d) y += z; }
        s_cum[tid + 1] = y;
        if (tid == 0) s_cum[0] = 0;
        __syncwarp();
        meta[META_CNT + tid] = c;
        meta[META_OFF + tid] = s_off[tid];
        meta[META_ORDER + tid] = e;
        meta[META_CUM + tid] = s_cum[tid];
        if (tid == 0) meta[META_CUM + 32] = s_cum[32];
    }
    __syncthreads();
    for (int base = p0; base < p1; base += 32) {   // second walk: stable positions in pair order
        const int p = base + lane;
        int e = -1;
        if (p < p1) { e = topk_ids[p] - local_start; if (e < 0 || e >= local_count) e = -1; }
        const unsigned mask = __match_any_sync(0xffffffffu, e);
        const int before = __popc(mask & ((1u << lane) - 1u));
        int pos = -1;
        if (e >= 0) pos = s_off[e] + s_wc[warp][e] + before;
        __syncwarp();
        if (e >= 0 && before == 0) s_wc[warp][e] += __popc(mask);
        __syncwarp();
        if (p < p1) { pair_pos[p] = pos; if (pos >= 0) sorted_pair[pos] = p; }
    }
}

// ------------------------------------------------------------------------------------------------
// finalize_split_kernel (T <= 8): grid (T, 8), 128 threads; CTA (t, part) writes columns
// [part*512, part*512 + 512) of out[t]. The sum of squares of each slot's v = y * (1 + w) is the
// fixed-order sum of the 256 per-tile partials GEMM2 wrote (each lane 8 in order, then a butterfly),
// so no CTA needs the whole row. out[t] = sum_s topk_w[t,s] * v_s * rsqrt(ss_s / 4096 + eps) (FP32).
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
finalize_split_kernel(const float* __restrict__ y, const int* __restrict__ pair_pos, const float* __restrict__ topk_w,
                      const float* __restrict__ w1, const float* __restrict__ ss_part,
                      __nv_bfloat16* __restrict__ out, float eps)
{
    __shared__ float s_ss[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int col0 = blockIdx.y * 512 + tid * 4;
    int pos[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) pos[s] = __ldg(pair_pos + t * 8 + s);   // uniform across the CTA
    const float4 wq = *reinterpret_cast<const float4*>(w1 + col0);
    float4 q[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        q[s] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (pos[s] >= 0) q[s] = __ldcg(reinterpret_cast<const float4*>(y + (size_t)pos[s] * K_DIM + col0));
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int s = warp + 4 * h;
        if (pos[s] >= 0) {
            const float4* src = reinterpret_cast<const float4*>(ss_part + (size_t)pos[s] * 256 + lane * 8);
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            float ss = ((((((a.x + a.y) + a.z) + a.w) + b.x) + b.y) + b.z) + b.w;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
            if (lane == 0) s_ss[s] = ss;
        }
    }
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (pos[s] < 0) continue;   // slots without a local route contribute exact zeros
        const float gsc = __ldg(topk_w + t * 8 + s) * rsqrtf(s_ss[s] * (1.0f / K_DIM) + eps);
        acc[0] += gsc * (q[s].x * wq.x); acc[1] += gsc * (q[s].y * wq.y);
        acc[2] += gsc * (q[s].z * wq.z); acc[3] += gsc * (q[s].w * wq.w);
    }
    __nv_bfloat16* o = out + (size_t)t * K_DIM + col0;
    *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(acc[0], acc[1]);
    *reinterpret_cast<__nv_bfloat162*>(o + 2) = __floats2bfloat162_rn(acc[2], acc[3]);
}

// ------------------------------------------------------------------------------------------------
// probe_dequant_kernel: one warp dequantizes one repacked tile through the real dequant8/scale_pair
// path and writes BF16 [nsub][16][4096] holding E2M1 * s * 2^(P-126) (times gs * 2^(126-P) = the true weight).
// For the selftest only (first thing to run on the H200).
// ------------------------------------------------------------------------------------------------
template <bool SCALE_INT>
__global__ void probe_dequant_kernel(const uint8_t* __restrict__ ctile, const uint8_t* __restrict__ stile,
                                     int nsub, __nv_bfloat16* __restrict__ out, uint32_t m64, uint32_t m8,
                                     uint32_t m4, uint32_t m2)
{
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int su = 0; su < NSU; ++su)
        for (int sub = 0; sub < nsub; ++sub) {
            const int sb = su * nsub + sub;
            const uint4 sc = ldg16(stile + (size_t)sb * 512 + lane * 16);
            const uint32_t scw[4] = {sc.x, sc.y, sc.z, sc.w};
            for (int u = 0; u < UNITS_PER_SU; ++u) {
                const uint4 wq = ldg16(ctile + ((size_t)sb * UNITS_PER_SU + u) * 512 + lane * 16);
                const uint32_t spair = scale_pair<SCALE_INT>(scw[u >> 1], u & 1);
                const uint32_t sg = bcast_lo(spair), sg8 = bcast_hi(spair);
                const uint32_t ww[4] = {wq.x, wq.y, wq.z, wq.w};
                for (int s = 0; s < 4; ++s) {
                    uint32_t a[4];
                    dequant8(ww[s], sg, sg8, a, m64, m8, m4, m2);
                    const int kb = su * SU_K + u * UNIT_K + 16 * t + 4 * s;
                    __nv_bfloat16* o = out + (size_t)sub * 16 * K_DIM;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int row = g + 8 * (i & 1);
                        const int k = kb + 2 * (i >> 1);
                        __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&a[i]);
                        o[(size_t)row * K_DIM + k] = __low2bfloat16(v);
                        o[(size_t)row * K_DIM + k + 1] = __high2bfloat16(v);
                    }
                }
            }
        }
}

// ------------------------------------------------------------------------------------------------
// Weight-streaming kernels for T <= 32: one CTA per SM, 16 warps.
//
// Work unit = (job, tile): a job is <= JT = 8 * NT tokens of one expert (an expert with more pairs is split
// into several jobs); a tile is the 16-row block of the repacked matrix (GEMM1: 16 gate rows + their 16 up rows,
// 72 KB = two 36 KB chunks; GEMM2: 16 rows, one 36 KB chunk) over the FULL K = 4096. Each CTA takes the static
// contiguous range [c*N/G, (c+1)*N/G) of the N = jobs*256 units of a GEMM (every unit costs the same: the same
// weight bytes and NT n-blocks), so the split is balanced to one unit with no queue.
//   * weights: thread 0 streams the CTA's chunks into an NS-slot shared-memory ring with one bulk async copy per
//     chunk part (codes 32 KB + scales 4 KB, both completing on the slot's mbarrier); a slot is refilled right
//     after the CTA barrier that ends its unit, behind a proxy fence.
//   * activations: warp w owns K slice [256w, 256w + 256); lane (g, t) holds token g's (of each n-block) 16 values
//     at k = 256w + 64c + 16t + 0..15, c = 0..3, in registers: the mma B fragments of all 16 k16 steps. Loaded
//     once per job, reused for every tile of that job. No activation staging.
//   * math: the register dequant (NVFP4 -> BF16 exact) and mma.sync m16n8k16 BF16 -> FP32; the 16 warps'
//     K-partials go through shared memory and are summed in a fixed order (warps 0..7, warps 8..15, then the two
//     halves): deterministic.
//   * epilogue (warp k handles token k of the job): GEMM1 writes inter = silu(gate) * up (BF16); GEMM2 writes y
//     (FP32) and the per-token FP32 sum of squares of y * (1 + w) over the tile's 16 rows to ss_part[pos][tile]
//     (fixed butterfly order); finalize_split sums the 256 partials in a fixed order.
// Routing is recomputed by every CTA from the ids (deterministic warp-match ranking).
// moe_p_kernel<PH>: one GEMM per launch, nothing crosses CTAs. moe_pf_kernel: both GEMMs in one
// cooperative launch (all CTAs co-resident by construction of the launch); the weight stream runs on from the
// GEMM1 units into the GEMM2 units, and a GEMM2 unit waits until all 256 GEMM1 units of its job are counted in
// done[job] (count of finished units, release/acquire; the finalize kernel puts the counters back to 0).
// ------------------------------------------------------------------------------------------------
constexpr int P_WARPS = 16, P_THREADS = 512;
constexpr int P_CODES = 32768, P_SC = 4096, P_CHUNK = P_CODES + P_SC;
constexpr int P_MAXP = 256;   // pairs at T <= 32
constexpr int P_MAXJ = 64;    // jobs: <= 32 experts + 256 / 8
constexpr int P_ISSUE_LANES = 32;   // lanes of warp 0 issuing a chunk's copies
constexpr int P_DSTRIDE = 32; // one 128-B line per job counter (polls of different jobs hit different lines)

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void p_mbar_init(uint64_t* bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_addr(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void p_mbar_wait(uint64_t* bar, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n PW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra PW_%=;\n}\n"
                 :: "r"(smem_addr(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void p_bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(bytes), "r"(smem_addr(bar)) : "memory");
}
// The weight stream's L2 policy (evict_first: every weight byte is read once per call).
__device__ __forceinline__ uint64_t p_policy_evict_first() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ void p_bulk_load_hint(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(bytes), "r"(smem_addr(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ void p_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_addr(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ int p_ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

struct PRouteSmem {
    int cnt[MAX_LOCAL], off[MAX_LOCAL], fill[MAX_LOCAL];
    int jcum[MAX_LOCAL + 1];
    int pexp[P_MAXP];
    int sorted[P_MAXP];      // pair index (t * 8 + s) at each expert-sorted position
    int pairpos[P_MAXP];     // position of each pair, -1 if not local
    int jexp[P_MAXJ];        // expert of each job
};

// Every CTA computes the same routing from the ids (pair order inside an expert = pair index order).
template <int JT>
__device__ __forceinline__ void p_route(PRouteSmem& R, const int* __restrict__ ids, int T, int tid) {
    const int P = T * 8;
    const int lane = tid & 31, warp = tid >> 5;
    if (tid < MAX_LOCAL) { R.cnt[tid] = 0; R.fill[tid] = 0; }
    for (int p = tid; p < P_MAXP; p += P_THREADS) {
        int e = -1;
        if (p < P) { e = __ldg(ids + p) - EXPERT_BASE_DEV; if (e < 0 || e >= MAX_LOCAL) e = -1; }
        R.pexp[p] = e;
    }
    __syncthreads();
    if (warp == 0) {
        for (int base = 0; base < P; base += 32) {   // counts (one lane per expert group adds the group size)
            const int p = base + lane;
            const int e = (p < P) ? R.pexp[p] : -1;
            const unsigned mask = __match_any_sync(0xffffffffu, e);
            if (e >= 0 && __popc(mask & ((1u << lane) - 1u)) == 0) R.cnt[e] += __popc(mask);
            __syncwarp();
        }
        const int c = R.cnt[lane];
        int x = c;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += y; }
        R.off[lane] = x - c;
        const int nj = (c + JT - 1) / JT;
        int jx = nj;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int y = __shfl_up_sync(0xffffffffu, jx, d); if (lane >= d) jx += y; }
        R.jcum[lane + 1] = jx;
        if (lane == 0) R.jcum[0] = 0;
        for (int q = 0; q < nj; ++q) R.jexp[jx - nj + q] = lane;
        __syncwarp();
        for (int base = 0; base < P; base += 32) {   // positions: rank among the expert's pairs in pair order
            const int p = base + lane;
            const int e = (p < P) ? R.pexp[p] : -1;
            const unsigned mask = __match_any_sync(0xffffffffu, e);
            const int before = __popc(mask & ((1u << lane) - 1u));
            int pos = -1;
            if (e >= 0) pos = R.off[e] + R.fill[e] + before;
            __syncwarp();
            if (e >= 0 && before == 0) R.fill[e] += __popc(mask);
            __syncwarp();
            if (p < P) R.pairpos[p] = pos;
            if (pos >= 0) R.sorted[pos] = p;
        }
    }
    __syncthreads();
}

// One resident layout (the RS-wgmma images W, byte for byte): the T <= 32 kernel fetches a chunk with TWO
// 5-D TMA tensor copies (codes, scales) over W instead of 16 bulk copies (+25% with those: the cost is per request). Maps
// (int64 elements; built on the host from the image pointers of this call): codes dims {256 (2 KB), 32 (2-KB pieces of
// the 64 KB code part), 8 stages, NRB, 32 experts}, scales (base + 64 KB) dims {64 (512 B), 16 warps, 8, NRB, 32}.
// GEMM2 box {256, 2, 8} / {64, 1, 8} = W block `tile` over the full K; GEMM1 box {256, 4, 4} / {64, 2, 4} = blocks
// 2 tile, 2 tile + 1 over stages 4h..4h+3. A box lands innermost-first, i.e. [stage][sub][4 KB] and [stage][sub][512],
// exactly the slot layout p_compute reads. Lane 0 issues the codes copy, lane 1 the scales copy.
constexpr int P_WIMG = 73728, P_WCODES = 65536;
struct PTmaps { CUtensorMap c1, s1, c2, s2; };
__device__ __forceinline__ uint8_t* p_align128(uint8_t* p) { return p + ((128u - (smem_addr(p) & 127u)) & 127u); }
__device__ __forceinline__ void p_tma5(void* dst, const CUtensorMap* m, int c0, int c1, int c2, int c3, int c4,
                                       uint64_t* bar, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;\n"
                 :: "r"(smem_addr(dst)), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4),
                    "r"(smem_addr(bar)), "l"(pol) : "memory");
}
template <int LANES>
__device__ __forceinline__ void p_issue_chunk(uint8_t* slot, const CUtensorMap* cm, const CUtensorMap* sm, bool p1, int e,
                                              int tile, int h, int lane, uint64_t* bar, uint64_t pol) {
    const int rb = p1 ? (tile >> 3) : (tile >> 4);
    const int wb = p1 ? (tile & 7) * 2 : (tile & 15);   // first W warp block of the unit
    const int st = p1 ? 4 * h : 0;
    if (lane == 0) p_tma5(slot, cm, 0, 2 * wb, st, rb, e, bar, pol);
    if (lane == (LANES == 1 ? 0 : 1)) p_tma5(slot + P_CODES, sm, 0, wb, st, rb, e, bar, pol);
}

constexpr int p_rwp(int ph, int nt) { return 4 * (ph == 1 ? 2 : 1) * nt + 1; }   // red floats per lane (+1 pad)
constexpr int p_red_bytes(int rwp) { return ((2 * P_WARPS * 32 * rwp * 4 + 127) / 128) * 128; }

// Job decode + activation registers for job j (warp's K slice; rows past ntok are zeros).
template <int PH, int NT>
__device__ __forceinline__ void p_job(const PRouteSmem& R, int j, const __nv_bfloat16* __restrict__ X,
                                      const float* __restrict__ gscale, float gs_pow2, int warp, int g, int t,
                                      int& e, int& pos0, int& ntok, float& gsx, uint4 (&xr)[NT][4][2]) {
    constexpr int JT = 8 * NT;
    e = R.jexp[j];
    const int jj = j - R.jcum[e];
    pos0 = R.off[e] + jj * JT;
    ntok = min(JT, R.cnt[e] - jj * JT);
    gsx = gscale[e] * gs_pow2;   // generic load: the fused kernel passes its shared-memory copy
    #pragma unroll
    for (int nb = 0; nb < NT; ++nb) {
        const int r = nb * 8 + g;
        if (r < ntok) {
            const __nv_bfloat16* row = (PH == 1) ? X + (size_t)(R.sorted[pos0 + r] >> 3) * K_DIM
                                                 : X + (size_t)(pos0 + r) * K_DIM;
            const uint4* src = reinterpret_cast<const uint4*>(row + warp * 256 + 16 * t);
            #pragma unroll
            for (int c = 0; c < 4; ++c) { xr[nb][c][0] = __ldcg(src + c * 8); xr[nb][c][1] = __ldcg(src + c * 8 + 1); }
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) { xr[nb][c][0] = make_uint4(0u, 0u, 0u, 0u); xr[nb][c][1] = xr[nb][c][0]; }
        }
    }
}

// One unit's K-partials of this warp (slot S = the chunk holding the warp's K slice) -> red row of this warp.
template <int PH, int NT, bool SCALE_INT>
__device__ __forceinline__ void p_compute(const uint8_t* S, const uint4 (&xr)[NT][4][2], float* rw, int warp, int lane,
                                          uint32_t m64, uint32_t m8, uint32_t m4, uint32_t m2) {
    constexpr int NSUB = (PH == 1) ? 2 : 1;
    constexpr int NCHN = (NT == 1) ? 2 : 1;   // accumulator chains per (sub, n-block)
    const int lsu = (warp >> 1) & 3, uh = warp & 1;
    float acc[NSUB][NT][NCHN][4];
    #pragma unroll
    for (int sub = 0; sub < NSUB; ++sub)
        #pragma unroll
        for (int nb = 0; nb < NT; ++nb)
            #pragma unroll
            for (int ch = 0; ch < NCHN; ++ch)
                #pragma unroll
                for (int k = 0; k < 4; ++k) acc[sub][nb][ch][k] = 0.f;
    #pragma unroll
    for (int sub = 0; sub < NSUB; ++sub) {
        // GEMM1 chunk: [su 4][sub 2][unit 8][lane][16 B]; GEMM2 chunk: [su 8][unit 8][lane][16 B]
        const int sb = (PH == 1) ? (lsu * 2 + sub) : (warp >> 1);
        const uint8_t* cb = S + (size_t)sb * 4096 + uh * 2048 + lane * 16;
        const uint2 sc = *reinterpret_cast<const uint2*>(S + P_CODES + sb * 512 + lane * 16 + uh * 8);
        uint4 wq[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) wq[c] = *reinterpret_cast<const uint4*>(cb + c * 512);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t spair = scale_pair<SCALE_INT>((c < 2) ? sc.x : sc.y, c & 1);
            const uint32_t sg = bcast_lo(spair), sg8 = bcast_hi(spair);
            const uint32_t ww[4] = {wq[c].x, wq[c].y, wq[c].z, wq[c].w};
            uint32_t a[4][4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) dequant8(ww[s], sg, sg8, a[s], m64, m8, m4, m2);
            #pragma unroll
            for (int nb = 0; nb < NT; ++nb) {
                mma16816(acc[sub][nb][0], a[0], xr[nb][c][0].x, xr[nb][c][0].y);
                mma16816(acc[sub][nb][NCHN - 1], a[1], xr[nb][c][0].z, xr[nb][c][0].w);
                mma16816(acc[sub][nb][0], a[2], xr[nb][c][1].x, xr[nb][c][1].y);
                mma16816(acc[sub][nb][NCHN - 1], a[3], xr[nb][c][1].z, xr[nb][c][1].w);
            }
        }
    }
    #pragma unroll
    for (int sub = 0; sub < NSUB; ++sub)
        #pragma unroll
        for (int nb = 0; nb < NT; ++nb)
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                rw[(sub * NT + nb) * 4 + k] = (NCHN == 2) ? acc[sub][nb][0][k] + acc[sub][nb][NCHN - 1][k] : acc[sub][nb][0][k];
}

// Epilogue of one unit: warp tk handles token tk; lane (r16 = lane >> 1, half = lane & 1) sums 8 warps' partials.
template <int PH, int NT>
__device__ __forceinline__ void p_epilogue(const float* red_buf, int warp, int lane, int ntok, int pos0, int tile,
                                           float gsx, float gpow, void* __restrict__ out, const float* __restrict__ w1,
                                           float* __restrict__ ss_part) {
    constexpr int NSUB = (PH == 1) ? 2 : 1;
    constexpr int RWP = p_rwp(PH, NT);
    if (warp >= ntok) return;
    const int tk = warp;
    const int r16 = lane >> 1, half = lane & 1;
    // GEMM1 sub = W block 2 tile + (r16 >> 3), whose fragment rows g / g + 8 are gate / up of column r16
    const int ii = (PH == 1) ? (tk >> 3) * 4 + (tk & 1) + (r16 >> 3) * 4 * NT
                             : (tk >> 3) * 4 + (((r16 >> 3) << 1) | (tk & 1));   // [n-block][i] inside the sub
    const int ln = (r16 & 7) * 4 + ((tk & 7) >> 1);
    const float* rb = red_buf + ((size_t)(half * 8) * 32 + ln) * RWP + ii;
    float s0 = 0.f, s1 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        s0 += rb[k * 32 * RWP];
        if (NSUB == 2) s1 += rb[k * 32 * RWP + 2];   // the up row (fragment row + 8) of the same sub
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    if (NSUB == 2) s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    const size_t pos = (size_t)(pos0 + tk);
    const int col = tile * 16 + r16;
    if constexpr (PH == 1) {
        if (half == 0) {
            const float gs = gsx / gpow, hg = marlin_out(s0, gpow, gs), hu = marlin_out(s1, gpow, gs);
            const float vv = hg / (1.0f + expf(-hg)) * hu;   // silu(gate) * up
            reinterpret_cast<__nv_bfloat16*>(out)[pos * K_DIM + col] = __float2bfloat16_rn(vv);
        }
    } else {
        const float yv = marlin_out(s0, gpow, gsx / gpow);
        if (half == 0) reinterpret_cast<float*>(out)[pos * K_DIM + col] = yv;
        const float vn = yv * __ldg(w1 + col);
        float sq = vn * vn;
        #pragma unroll
        for (int d = 2; d < 32; d <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
        if (lane == 0) ss_part[pos * NTILES + tile] = sq;
    }
}

// PH 1: GEMM1 (w13 tile pair, SwiGLU, inter BF16), CPU = 2 chunks per unit. PH 2: GEMM2 (w2, y FP32 + ss_part).
template <int PH, int NS, int NT, bool SCALE_INT>
__global__ void __launch_bounds__(P_THREADS, 1)
moe_p_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, const float* __restrict__ gscale,
             const __nv_bfloat16* __restrict__ X, void* __restrict__ out, const int* __restrict__ ids, int T,
             int* __restrict__ pair_pos_w, const float* __restrict__ w1, float* __restrict__ ss_part,
             uint32_t m64, uint32_t m8, uint32_t m4, uint32_t m2, const __grid_constant__ PTmaps tm)
{
    constexpr float GS_POW2 = SCALE_INT ? 0x1p22f : 128.0f;   // 2^(126 - P), see scale_pair
    constexpr int CPU = (PH == 1) ? 2 : 1;                   // chunks per unit
    constexpr int RWP = p_rwp(PH, NT);
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem);                  // NS mbarriers (128 B reserved)
    float* red = reinterpret_cast<float*>(smem + 128);                    // [2][16 warps][32 lanes][RWP]
    uint8_t* ring = p_align128(smem + 128 + p_red_bytes(RWP));   // NS x 36 KB; TMA tensor destinations, 128-B aligned
    __shared__ PRouteSmem R;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    p_route<8 * NT>(R, ids, T, tid);
    if (PH == 1 && blockIdx.x == 0) {
        for (int p = tid; p < T * 8; p += P_THREADS) pair_pos_w[p] = R.pairpos[p];
    }
    const int N = R.jcum[MAX_LOCAL] * NTILES;
    const int G = gridDim.x, cta = blockIdx.x;
    const int v0 = (int)(((long long)N * cta) / G), v1 = (int)(((long long)N * (cta + 1)) / G);
    const int nU = v1 - v0, nq = nU * CPU;

    auto issue = [&](int q) {   // warp 0 (all lanes): chunk q of this CTA's stream into slot q % NS (from W)
        const int i = q / CPU, h = q - i * CPU;
        const int v = v0 + i, j = v >> 8, tile = v & (NTILES - 1);
        uint8_t* slot = ring + (q % NS) * P_CHUNK;
        uint64_t* bar = bars + (q % NS);
        if (lane == 0) p_expect_tx(bar, P_CHUNK);
        __syncwarp();
        p_issue_chunk<P_ISSUE_LANES>(slot, PH == 1 ? &tm.c1 : &tm.c2, PH == 1 ? &tm.s1 : &tm.s2, PH == 1, R.jexp[j], tile, h, lane, bar, p_policy_evict_first());
    };
    if (warp == 0) {   // warp 0 issues the stream
        if (lane == 0) {
            for (int k = 0; k < NS; ++k) p_mbar_init(bars + k, 1);
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        __syncwarp();
        for (int q = 0; q < NS && q < nq; ++q) issue(q);
    }
    __syncthreads();

    uint4 xr[NT][4][2];
    int curj = -1, ntok = 0, pos0 = 0, e = 0;
    float gsx = 0.f;
    for (int i = 0; i < nU; ++i) {
        const int v = v0 + i, j = v >> 8, tile = v & (NTILES - 1);
        if (j != curj) { curj = j; p_job<PH, NT>(R, j, X, gscale, GS_POW2, warp, g, t, e, pos0, ntok, gsx, xr); }
        const int q = i * CPU + ((PH == 1) ? (warp >> 3) : 0);
        p_mbar_wait(bars + (q % NS), (uint32_t)((q / NS) & 1));
        float* rb = red + (size_t)(i & 1) * P_WARPS * 32 * RWP;
        p_compute<PH, NT, SCALE_INT>(ring + (q % NS) * P_CHUNK, xr, rb + ((size_t)warp * 32 + lane) * RWP, warp, lane, m64, m8, m4, m2);
        __syncthreads();   // the unit's slots are consumed and every partial is visible
        if (warp == 0) {   // every issuing lane fences its own async-proxy writes after the barrier
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            #pragma unroll
            for (int hh = 0; hh < CPU; ++hh) { const int qn = i * CPU + hh + NS; if (qn < nq) issue(qn); }
        }
        p_epilogue<PH, NT>(rb, warp, lane, ntok, pos0, tile, gsx, GS_POW2, out, w1, ss_part);
    }
}

// GEMM1 and GEMM2 in one cooperative launch (grid <= co-resident CTAs, one per SM).
template <int NS, int NT, bool SCALE_INT>
__global__ void __launch_bounds__(P_THREADS, 1)
moe_pf_kernel(const uint8_t* __restrict__ codes1, const uint8_t* __restrict__ scales1, const float* __restrict__ gs1,
              const uint8_t* __restrict__ codes2, const uint8_t* __restrict__ scales2, const float* __restrict__ gs2,
              const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ inter, float* __restrict__ y,
              const int* __restrict__ ids, int T, int* __restrict__ pair_pos_w, const float* __restrict__ w1,
              float* __restrict__ ss_part, int* __restrict__ done, uint32_t m64, uint32_t m8, uint32_t m4, uint32_t m2, const __grid_constant__ PTmaps tm)
{
    constexpr float GS_POW2 = SCALE_INT ? 0x1p22f : 128.0f;
    constexpr int RWP1 = p_rwp(1, NT), RWP2 = p_rwp(2, NT);
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
    float* red = reinterpret_cast<float*>(smem + 128);                    // sized for GEMM1 (the larger)
    uint8_t* ring = p_align128(smem + 128 + p_red_bytes(RWP1));   // TMA tensor destinations, 128-B aligned
    __shared__ PRouteSmem R;
    __shared__ float s_gs[2][MAX_LOCAL];   // per-expert global scales of both GEMMs

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    if (tid < MAX_LOCAL) { s_gs[0][tid] = __ldg(gs1 + tid); s_gs[1][tid] = __ldg(gs2 + tid); }
    p_route<8 * NT>(R, ids, T, tid);
    if (blockIdx.x == 0) {
        for (int p = tid; p < T * 8; p += P_THREADS) pair_pos_w[p] = R.pairpos[p];
    }
    const int N = R.jcum[MAX_LOCAL] * NTILES;     // units per GEMM
    const int G = gridDim.x, cta = blockIdx.x;
    const int a0 = (int)(((long long)N * cta) / G), a1 = (int)(((long long)N * (cta + 1)) / G);
    const int nA = a1 - a0, nB = nA;              // same split for both GEMMs (same N)
    const int b0 = a0;
    const int nqA = 2 * nA, nq = nqA + nB;

    auto issue = [&](int q) {   // thread 0 only: chunk q of this CTA's stream (GEMM1 chunks, then GEMM2's)
        const bool p1 = q < nqA;
        const int i = p1 ? (q >> 1) : (q - nqA), h = p1 ? (q & 1) : 0;
        const int v = (p1 ? a0 : b0) + i, j = v >> 8, tile = v & (NTILES - 1);
        const size_t tb = (size_t)R.jexp[j] * NTILES + tile;
        uint8_t* slot = ring + (q % NS) * P_CHUNK;
        uint64_t* bar = bars + (q % NS);
        if (lane == 0) p_expect_tx(bar, P_CHUNK);
        __syncwarp();
        const uint64_t pol = p_policy_evict_first();
        (void)tb; (void)scales1; (void)scales2;
        p_issue_chunk<P_ISSUE_LANES>(slot, p1 ? &tm.c1 : &tm.c2, p1 ? &tm.s1 : &tm.s2, p1, R.jexp[j], tile, h, lane, bar, pol);   // from W
    };
    // The first job's activation loads go out BEFORE the weight burst, so they are not queued behind it
    uint4 xr[NT][4][2];
    int curj = -1, ntok = 0, pos0 = 0, e = 0;
    float gsx = 0.f;
    if (nA > 0) { curj = a0 >> 8; p_job<1, NT>(R, curj, X, s_gs[0], GS_POW2, warp, g, t, e, pos0, ntok, gsx, xr); }
    if (warp == 0) {   // warp 0 issues the stream
        if (lane == 0) {
            for (int k = 0; k < NS; ++k) p_mbar_init(bars + k, 1);
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        __syncwarp();
        for (int q = 0; q < NS && q < nq; ++q) issue(q);
    }
    __syncthreads();
    // ---- GEMM1 ----
    for (int i = 0; i < nA; ++i) {
        const int v = a0 + i, j = v >> 8, tile = v & (NTILES - 1);
        if (j != curj) { curj = j; p_job<1, NT>(R, j, X, s_gs[0], GS_POW2, warp, g, t, e, pos0, ntok, gsx, xr); }
        const int q = 2 * i + (warp >> 3);
        p_mbar_wait(bars + (q % NS), (uint32_t)((q / NS) & 1));
        float* rb = red + (size_t)(i & 1) * P_WARPS * 32 * RWP1;
        p_compute<1, NT, SCALE_INT>(ring + (q % NS) * P_CHUNK, xr, rb + ((size_t)warp * 32 + lane) * RWP1, warp, lane, m64, m8, m4, m2);
        __syncthreads();
        if (warp == 0) {   // every issuing lane fences its own async-proxy writes after the barrier
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) { const int qn = 2 * i + hh + NS; if (qn < nq) issue(qn); }
        }
        p_epilogue<1, NT>(rb, warp, lane, ntok, pos0, tile, gsx, GS_POW2, inter, w1, ss_part);
    }
    // publish: this CTA's GEMM1 units, counted per job (release: fence after the CTA barrier, then the adds)
    __syncthreads();
    if (tid == 0 && nA > 0) {
        __threadfence();
        const int jf = a0 >> 8, jl = (a1 - 1) >> 8;
        for (int jj = jf; jj <= jl; ++jj) {
            const int lo = max(a0, jj * NTILES), hi = min(a1, (jj + 1) * NTILES);
            atomicAdd(done + jj * P_DSTRIDE, hi - lo);
        }
    }
    // ---- GEMM2 ----
    curj = -1;
    for (int i = 0; i < nB; ++i) {
        const int v = b0 + i, j = v >> 8, tile = v & (NTILES - 1);
        if (j != curj) {
            curj = j;
            // One poller per CTA (acquire), then the CTA barrier; all GEMM1 units of the job are written
            if (tid == 0) { while (p_ld_acquire(done + j * P_DSTRIDE) < NTILES) __nanosleep(200); }
            __syncthreads();
            p_job<2, NT>(R, j, inter, s_gs[1], GS_POW2, warp, g, t, e, pos0, ntok, gsx, xr);
        }
        const int q = nqA + i;
        p_mbar_wait(bars + (q % NS), (uint32_t)((q / NS) & 1));
        float* rb = red + (size_t)(i & 1) * P_WARPS * 32 * RWP2;
        p_compute<2, NT, SCALE_INT>(ring + (q % NS) * P_CHUNK, xr, rb + ((size_t)warp * 32 + lane) * RWP2, warp, lane, m64, m8, m4, m2);
        __syncthreads();
        if (warp == 0) {   // every issuing lane fences its own async-proxy writes after the barrier
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            const int qn = q + NS;
            if (qn < nq) issue(qn);
        }
        p_epilogue<2, NT>(rb, warp, lane, ntok, pos0, tile, gsx, GS_POW2, y, w1, ss_part);
    }
}

// finalize for the fused path: finalize_split + the job counters put back to 0 (the fused kernel is complete).
__global__ void __launch_bounds__(128)
finalize_split_reset_kernel(const float* __restrict__ y, const int* __restrict__ pair_pos, const float* __restrict__ topk_w,
                            const float* __restrict__ w1, const float* __restrict__ ss_part,
                            __nv_bfloat16* __restrict__ out, float eps, int* __restrict__ done)
{
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < P_MAXJ) done[threadIdx.x * P_DSTRIDE] = 0;
    __shared__ float s_ss[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int col0 = blockIdx.y * 512 + tid * 4;
    int pos[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) pos[s] = __ldg(pair_pos + t * 8 + s);
    const float4 wq = *reinterpret_cast<const float4*>(w1 + col0);
    float4 q[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        q[s] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (pos[s] >= 0) q[s] = __ldcg(reinterpret_cast<const float4*>(y + (size_t)pos[s] * K_DIM + col0));
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int s = warp + 4 * h;
        if (pos[s] >= 0) {
            const float4* src = reinterpret_cast<const float4*>(ss_part + (size_t)pos[s] * 256 + lane * 8);
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            float ss = ((((((a.x + a.y) + a.z) + a.w) + b.x) + b.y) + b.z) + b.w;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
            if (lane == 0) s_ss[s] = ss;
        }
    }
    __syncthreads();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (pos[s] < 0) continue;
        const float gsc = __ldg(topk_w + t * 8 + s) * rsqrtf(s_ss[s] * (1.0f / K_DIM) + eps);
        acc[0] += gsc * (q[s].x * wq.x); acc[1] += gsc * (q[s].y * wq.y);
        acc[2] += gsc * (q[s].z * wq.z); acc[3] += gsc * (q[s].w * wq.w);
    }
    __nv_bfloat16* o = out + (size_t)t * K_DIM + col0;
    *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(acc[0], acc[1]);
    *reinterpret_cast<__nv_bfloat162*>(o + 2) = __floats2bfloat162_rn(acc[2], acc[3]);
}

// ------------------------------------------------------------------------------------------------
// RS-wgmma kernels for T > 32 (moe_w_kernel). Routing from route_kernel (TC = 32, ngroups = 1): jobs of
// <= 32 tokens per expert, heaviest expert first.
// Weights: a second, stage-contiguous copy in the K-PERMUTED order of the header (prepare(): same 4-bit
// codes and E4M3 bytes, permuted): per (expert, 256-row block, 512-k stage) one 72 KB image = codes
// [warp 16][64-k block 8][lane 32][4 words] + scales [warp 16][lane 32][16 B: block b -> bytes 2b, 2b+1]. GEMM1 rows are
// interleaved per 16-row block (8 gate rows, then the same 8 up rows), so SwiGLU pairs sit in one thread.
// Activations: gathered once per call into the wgmma B image per (job, stage): [64-k block 8][32 rows][128 B,
// 16-B chunks XOR-swizzled by row & 7, k in the logical (permuted) order] (rows past the job's tokens are zero); GEMM1's epilogue writes inter in
// the same image for GEMM2.
// One CTA per SM: 4 consumer warpgroups (warpgroup q owns rows 64q..64q+63 of the unit, warp w = 16 rows, the
// m16n8k16 A-fragment layout = wgmma's register A layout) + 1 producer warp issuing ONE bulk copy of weights
// and ONE of activations per stage into 4-slot rings. Per stage a warp dequantizes its 16 k16 steps (bit
// trick, exact) and its warpgroup issues 16 wgmma.m64n32k16 (A registers, B descriptor), one commit, wait 0.
// Stream-K: CTA c takes the stage range [c*S/G, (c+1)*S/G) of S = units*16; a unit cut by a range boundary is
// summed by its last arriver in contributor order from per-CTA part slots (fixed order, bit-reproducible).
// ------------------------------------------------------------------------------------------------
constexpr int W_JT = 32;
constexpr int W_WB = 8;   // k16 steps per wgmma batch
constexpr int W_SK = 512;                       // k per stage
constexpr int W_NST = 4096 / W_SK;              // stages per unit (8)
constexpr int W_NSTEP = W_SK / 16;              // k16 steps per stage (32)
constexpr int W_WSLOT = 256 * W_SK / 2 + 256 * W_SK / 16;   // weight stage image: codes + scale bytes (72 KB)
static_assert(W_WSLOT == P_WIMG && 256 * W_SK / 2 == P_WCODES, "v97: one image layout");
constexpr int W_XSLOT = 32 * W_SK * 2;          // activation stage image (8 blocks x 32 rows x 128 B)
constexpr int W_NSW = 2, W_NSX = 2;
constexpr int W_SMEM = 2048 + W_NSW * W_WSLOT + W_NSX * W_XSLOT;   // barriers + up to 1 KB of alignment slack
constexpr int W_PART = 16 * 32 * 16;            // floats of one CTA's partial of a unit: [warp][lane][16]

// Dequant for the fat image (the _dest_bit placement, as dequant8): register 0 = the word as stored, 1 = word << 4,
// 2 = rotl 10, 3 = word << 6 except the two e1 bits (from rotl 14). The 32 source bits tile the word; 7 ALU + 2 IMAD
// (the left shifts as multiplies by runtime 16 / 64: FMA pipe) + 4 HMUL2 per 8 weights. Output BF16 = E2M1 * 2^-126.
__device__ __forceinline__ void dequant8f(uint32_t w, uint32_t spair, uint32_t a[4], uint32_t m16, uint32_t m64) {
    const uint32_t M = 0x81C081C0u;
    const uint32_t v[4] = {w & M, (w * m16) & M, __funnelshift_l(w, w, 10) & M,
                           ((w * m64) & 0x80C080C0u) | (__funnelshift_l(w, w, 14) & 0x01000100u)};
    const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&spair);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(&v[i]);
        const __nv_bfloat162 r = __hmul2(x, (i & 1) ? __high2bfloat162(s2) : __low2bfloat162(s2));
        a[i] = *reinterpret_cast<const uint32_t*>(&r);
    }
}
template <bool SCALE_INT>
__device__ __forceinline__ uint32_t w_scale_pair(uint32_t word, int odd) {
    if constexpr (SCALE_INT) {   // bytes 0x08..0x7E only (checked in prepare): no sign bit to mask
        return __byte_perm(word, 0u, odd ? 0x4342u : 0x4140u) * 16u + 0x70007000u;
    } else {
        return scale_pair<false>(word, odd);
    }
}
__device__ __forceinline__ uint64_t w_desc(const void* p) {   // K-major, 128B swizzle, LBO 16, SBO 1024
    const uint32_t a = smem_addr(p);
    return (uint64_t)((a >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_mma32(float (&d)[16], const uint32_t (&a)[4], uint64_t b, int sd) {
    asm volatile("{\n.reg .pred p;\n setp.ne.b32 p, %21, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(sd));
}

// Activation gather for GEMM1: grid (job, stage), 128 threads; xg1 image of job j / stage st from hidden rows.
__global__ void __launch_bounds__(128)
w_gather_kernel(const __nv_bfloat16* __restrict__ X, const int* __restrict__ meta, const int* __restrict__ sorted_pair,
                uint8_t* __restrict__ xg, uint8_t* __restrict__ xg2)
{
    __shared__ int s_tok[W_JT];
    const int j = blockIdx.x, st = blockIdx.y, tid = threadIdx.x;
    const int njobs = meta[META_CUM + MAX_LOCAL];
    if (j >= njobs) return;
    if (tid < 32) {   // job -> (expert rank r, pos0, ntok): r = number of cum[1..31] <= j
        const unsigned le = __ballot_sync(0xffffffffu, tid < MAX_LOCAL - 1 && meta[META_CUM + tid + 1] <= j);
        const int r = __popc(le);
        const int e = meta[META_ORDER + r];
        const int jj = j - meta[META_CUM + r];
        const int pos0 = meta[META_OFF + e] + jj * W_JT;
        const int ntok = min(W_JT, meta[META_CNT + e] - jj * W_JT);
        s_tok[tid] = (tid < ntok) ? (__ldg(sorted_pair + pos0 + tid) >> 3) : -1;
    }
    __syncthreads();
    uint8_t* dst = xg + ((size_t)j * W_NST + st) * W_XSLOT;
    constexpr int CPR = W_SK / 8;                 // 16-B chunks per row of the stage
    for (int i = tid; i < 32 * CPR; i += 128) {   // (row r, 16-B chunk cg of the stage's k)
        const int r = i / CPR, cg = i % CPR, blk = cg >> 3, c = cg & 7;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (s_tok[r] >= 0) v = __ldg(reinterpret_cast<const uint4*>(X + (size_t)s_tok[r] * K_DIM + st * W_SK + cg * 8));
        // True pair p = 4c + w = 8t + 2s + h (t = c >> 1, s = 2 (c & 1) + (w >> 1), h = w & 1) goes to logical
        // pair 8s + 4h + t, i.e. logical 16-B chunk 4 (c & 1) + w, word c >> 1
        uint8_t* drow = dst + blk * 4096 + r * 128;
        const uint32_t vw[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w)
            *reinterpret_cast<uint32_t*>(drow + 16 * ((4 * (c & 1) + w) ^ (r & 7)) + 4 * (c >> 1)) = vw[w];
        if (s_tok[r] < 0)   // GEMM2's image: GEMM1 writes the job's rows, the pad rows are zero
            *reinterpret_cast<uint4*>(xg2 + ((size_t)j * W_NST + st) * W_XSLOT + blk * 4096 + r * 128 + 16 * c) = v;
    }
}

template <int PH, int WB, bool SCALE_INT>
__global__ void __launch_bounds__(P_THREADS + 32, 1)
moe_w_kernel(const uint8_t* __restrict__ wimg, const float* __restrict__ gscale, const uint8_t* __restrict__ xg,
             void* __restrict__ out, const int* __restrict__ meta, const float* __restrict__ w1,
             float* __restrict__ ss_part, float* __restrict__ ws, int* __restrict__ ctr,
             uint32_t m64, uint32_t m8, uint32_t m4, uint32_t m2)
{
    constexpr float GS_POW2 = SCALE_INT ? 0x1p22f : 128.0f;
    constexpr int NRB = (PH == 1) ? 32 : 16;    // 256-row blocks (units) per job
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* wfull = reinterpret_cast<uint64_t*>(smem);
    uint64_t* xfull = wfull + W_NSW;
    uint64_t* wemp = wfull + 2 * W_NSW;
    uint64_t* xemp = wfull + 2 * W_NSW + W_NSX;
    // the 128B-swizzle pattern is a function of the absolute shared address: B images must start 1 KB aligned
    // (static shared variables precede the dynamic region, so align at run time)
    uint8_t* xring = smem + ((1024u - (smem_addr(smem) & 1023u)) & 1023u) + 1024;
    uint8_t* wring = xring + W_NSX * W_XSLOT;
    __shared__ int s_cnt[MAX_LOCAL], s_off[MAX_LOCAL], s_order[MAX_LOCAL], s_cum[MAX_LOCAL + 1];
    __shared__ int s_last;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    if (tid < MAX_LOCAL) { s_cnt[tid] = meta[META_CNT + tid]; s_off[tid] = meta[META_OFF + tid]; s_order[tid] = meta[META_ORDER + tid]; }
    if (tid < MAX_LOCAL + 1) s_cum[tid] = meta[META_CUM + tid];
    if (tid == 0) {
        for (int k = 0; k < W_NSW; ++k) { p_mbar_init(wfull + k, 1); p_mbar_init(wemp + k, P_WARPS); }
        for (int k = 0; k < W_NSX; ++k) { p_mbar_init(xfull + k, 1); p_mbar_init(xemp + k, P_WARPS); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int NU = s_cum[MAX_LOCAL] * NRB;
    const long long S = (long long)NU * W_NST;
    const int G = gridDim.x, cta = blockIdx.x;
    const int s0 = (int)((S * cta) / G), s1 = (int)((S * (cta + 1)) / G);
    auto start_of = [&](int c) { return (int)((S * c) / G); };
    auto job_of = [&](int j, int& e, int& pos0, int& ntok) {   // warp-uniform
        const unsigned le = __ballot_sync(0xffffffffu, lane < MAX_LOCAL - 1 && s_cum[lane + 1] <= j);
        const int r = __popc(le);
        e = s_order[r];
        const int jj = j - s_cum[r];
        pos0 = s_off[e] + jj * W_JT;
        ntok = min(W_JT, s_cnt[e] - jj * W_JT);
    };

    if (warp == P_WARPS) {
        // ---- producer: one weight image and one activation image per stage ----
        for (int s = s0; s < s1; ++s) {
            const int q = s - s0, u = s / W_NST, st = s % W_NST;
            const int j = u / NRB, rb = u - j * NRB;
            int e, pos0, ntok;
            job_of(j, e, pos0, ntok);
            if (q >= W_NSW) p_mbar_wait(wemp + (q % W_NSW), (uint32_t)(((q / W_NSW) - 1) & 1));
            if (lane == 0) {
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                uint64_t* wb = wfull + (q % W_NSW);
                p_expect_tx(wb, W_WSLOT);
                p_bulk_load_hint(wring + (q % W_NSW) * W_WSLOT, wimg + (((size_t)e * NRB + rb) * W_NST + st) * W_WSLOT, W_WSLOT, wb,
                                 p_policy_evict_first());   // weights read once per call
            }
            __syncwarp();
            if (q >= W_NSX) p_mbar_wait(xemp + (q % W_NSX), (uint32_t)(((q / W_NSX) - 1) & 1));
            if (lane == 0) {
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                uint64_t* xb = xfull + (q % W_NSX);
                p_expect_tx(xb, W_XSLOT);
                p_bulk_load(xring + (q % W_NSX) * W_XSLOT, xg + ((size_t)j * W_NST + st) * W_XSLOT, W_XSLOT, xb);
            }
            __syncwarp();
        }
        return;
    }

    // ---- consumers: warpgroup q = warp >> 2 owns rows 64q.., warp w = rows 16w.. of the 256-row unit ----
    float d[16];
    int e = 0, pos0 = 0, ntok = 0, curu = -1;
    for (int s = s0; s < s1; ++s) {
        const int q = s - s0, u = s / W_NST, st = s % W_NST;
        if (u != curu) {
            curu = u;
            job_of(u / NRB, e, pos0, ntok);
            #pragma unroll
            for (int k = 0; k < 16; ++k) d[k] = 0.f;
        }
        p_mbar_wait(wfull + (q % W_NSW), (uint32_t)((q / W_NSW) & 1));
        p_mbar_wait(xfull + (q % W_NSX), (uint32_t)((q / W_NSX) & 1));
        const uint8_t* W = wring + (q % W_NSW) * W_WSLOT;
        const uint8_t* XS = xring + (q % W_NSX) * W_XSLOT;
        const uint64_t xdesc = w_desc(XS);
        constexpr int SQN = W_NSTEP / 4;          // step quads per stage
        const uint8_t* cbase = W + (warp * SQN * 32 + lane) * 16;
        // Lane (g, t)'s scale bytes of the stage, one uint4: 64-k block b -> bytes 2b (row g), 2b + 1 (row g + 8)
        // of E4M3 block 4b + t, i.e. word b >> 1, half b & 1 (the T <= 32 scale_pair convention)
        const uint4 sv = *reinterpret_cast<const uint4*>(W + 256 * W_SK / 2 + (warp * 32 + lane) * 16);
        #pragma unroll
        for (int b0 = 0; b0 < W_NSTEP; b0 += WB) {   // WB k16 steps per batch: dequant, then WB async wgmmas, wait 0
            uint4 wq[WB / 4];
            #pragma unroll
            for (int k = 0; k < WB / 4; ++k) wq[k] = *reinterpret_cast<const uint4*>(cbase + ((b0 / 4 + k) * 32) * 16);
            uint32_t spq[WB / 4];                    // one scale pair per 64-k block (4 k16 steps), computed once
            #pragma unroll
            for (int k = 0; k < WB / 4; ++k) {
                const int b = b0 / 4 + k;
                const uint32_t sw = (b >> 1) == 0 ? sv.x : (b >> 1) == 1 ? sv.y : (b >> 1) == 2 ? sv.z : sv.w;
                spq[k] = w_scale_pair<SCALE_INT>(sw, b & 1);
            }
            uint32_t a[WB][4];
            #pragma unroll
            for (int k = 0; k < WB; ++k) {
                const uint32_t wv = (k & 3) == 0 ? wq[k >> 2].x : (k & 3) == 1 ? wq[k >> 2].y : (k & 3) == 2 ? wq[k >> 2].z : wq[k >> 2].w;
                dequant8f(wv, spq[k >> 2], a[k], m4 * m4, m64);   // runtime 16 and 64 (opaque: IMAD, not SHF)
            }
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            #pragma unroll
            for (int k = 0; k < WB; ++k) {
                const int sp = b0 + k;
                wg_mma32(d, a[k], xdesc + (uint64_t)(((sp >> 2) * 4096 + (sp & 3) * 32) >> 4), 1);
            }
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        }
        __syncwarp();
        if (lane == 0) {
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_addr(wemp + (q % W_NSW))) : "memory");
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_addr(xemp + (q % W_NSX))) : "memory");
        }
        const bool unit_end = (st == W_NST - 1) || (s + 1 == s1);
        if (!unit_end) continue;

        // ---- unit end: whole unit here, or a part combined in contributor (CTA) order ----
        float r[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) r[k] = d[k];
        const int ufirst = u * W_NST, ulast = u * W_NST + W_NST - 1;
        const bool whole = (ufirst >= s0) && (ulast < s1);
        bool do_epi = whole;
        if (!whole) {
            int c_lo = (int)(((long long)ufirst * G) / S);
            while (c_lo > 0 && start_of(c_lo) > ufirst) --c_lo;
            while (c_lo + 1 < G && start_of(c_lo + 1) <= ufirst) ++c_lo;
            int c_hi = (int)(((long long)ulast * G) / S);
            while (c_hi > 0 && start_of(c_hi) > ulast) --c_hi;
            while (c_hi + 1 < G && start_of(c_hi + 1) <= ulast) ++c_hi;
            const int slot = (u == s0 / W_NST) ? 0 : 1;
            float* mine = ws + ((size_t)cta * 2 + slot) * W_PART + ((size_t)warp * 32 + lane) * 16;
            #pragma unroll
            for (int k = 0; k < 16; k += 4) *reinterpret_cast<float4*>(mine + k) = make_float4(r[k], r[k + 1], r[k + 2], r[k + 3]);
            __threadfence();
            asm volatile("bar.sync 1, %0;\n" :: "n"(P_THREADS) : "memory");
            if (tid == 0) {
                const int old = atomicAdd(ctr + u, 1);
                const int last = (old == c_hi - c_lo);
                if (last) ctr[u] = 0;
                s_last = last;
            }
            asm volatile("bar.sync 1, %0;\n" :: "n"(P_THREADS) : "memory");
            do_epi = s_last != 0;
            if (do_epi) {
                __threadfence();
                #pragma unroll
                for (int k = 0; k < 16; ++k) r[k] = 0.f;
                for (int c = c_lo; c <= c_hi; ++c) {
                    const int cs = (u == start_of(c) / W_NST) ? 0 : 1;
                    const float* part = ws + ((size_t)c * 2 + cs) * W_PART + ((size_t)warp * 32 + lane) * 16;
                    #pragma unroll
                    for (int k = 0; k < 16; k += 4) {
                        const float4 v = __ldcg(reinterpret_cast<const float4*>(part + k));
                        r[k] += v.x; r[k + 1] += v.y; r[k + 2] += v.z; r[k + 3] += v.w;
                    }
                }
            }
        }
        if (!do_epi) continue;
        const float gsx = __ldg(gscale + e) * GS_POW2;
        const int j = u / NRB, rb = u - j * NRB;
        // accumulator d[4jn + h] = (row g, token 8jn + 2t + h), d[4jn + 2 + h] = (row g + 8, same token)
        if constexpr (PH == 1) {
            // rows g = gate, g + 8 = up of inter column c = rb*128 + warp*8 + g; write inter into GEMM2's B image
            const int c = rb * 128 + warp * 8 + g;
            // True k kc of the 64-k block -> logical k 16 ((kc >> 2) & 3) + 8 ((kc >> 1) & 1) + 2 (kc >> 4) + (kc & 1)
            const int st2 = c / W_SK, blk = (c % W_SK) >> 6, kc = c & 63, ch = (kc >> 1) & 7, el = ((kc >> 4) << 1) | (kc & 1);
            uint8_t* img = reinterpret_cast<uint8_t*>(out) + ((size_t)j * W_NST + st2) * W_XSLOT + blk * 4096;
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn)
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int tok = jn * 8 + 2 * t + h;
                    if (tok < ntok) {
                        const float gs = gsx / GS_POW2, hg = marlin_out(r[4 * jn + h], GS_POW2, gs), hu = marlin_out(r[4 * jn + 2 + h], GS_POW2, gs);
                        const float vv = hg / (1.0f + expf(-hg)) * hu;
                        *reinterpret_cast<__nv_bfloat16*>(img + tok * 128 + 16 * (ch ^ (tok & 7)) + el * 2) = __float2bfloat16_rn(vv);
                    }
                }
        } else {
            const int tile = rb * 16 + warp;
            const float wa = __ldg(w1 + tile * 16 + g), wb8 = __ldg(w1 + tile * 16 + g + 8);
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                float sq[2];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int tok = jn * 8 + 2 * t + h;
                    const float gs = gsx / GS_POW2, y0 = marlin_out(r[4 * jn + h], GS_POW2, gs), y8 = marlin_out(r[4 * jn + 2 + h], GS_POW2, gs);
                    if (tok < ntok) {
                        float* yr = reinterpret_cast<float*>(out) + (size_t)(pos0 + tok) * K_DIM + tile * 16;
                        yr[g] = y0;
                        yr[g + 8] = y8;
                    }
                    const float v0 = y0 * wa, v8 = y8 * wb8;
                    sq[h] = v0 * v0 + v8 * v8;
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (int dd = 4; dd < 32; dd <<= 1) sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], dd);
                    const int tok = jn * 8 + 2 * t + h;
                    if (g == 0 && tok < ntok) ss_part[(size_t)(pos0 + tok) * NTILES + tile] = sq[h];
                }
            }
        }
    }
}

} // namespace muse_moe

// ------------------------------------------------------------------------------------------------
// Raw-pointer launchers (called from the cpp wrappers)
// ------------------------------------------------------------------------------------------------
using namespace muse_moe;

// The four tensor maps of the T <= 32 kernel over the W images (see p_issue_chunk); 0 on success.
typedef CUresult (*muse_moe_encode_t)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                      const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                      CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static muse_moe_encode_t muse_moe_encode_fn() {
    static muse_moe_encode_t fn = nullptr;
    if (!fn) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) == cudaSuccess &&
            q == cudaDriverEntryPointSuccess)
            fn = reinterpret_cast<muse_moe_encode_t>(p);
    }
    return fn;
}
static int muse_moe_tmap(const uint8_t* img, int ph, CUtensorMap* cm, CUtensorMap* sm) {
    muse_moe_encode_t enc = muse_moe_encode_fn();
    if (!enc) return -18;
    const cuuint64_t nrb = ph == 1 ? 32 : 16, IMG = 73728;
    const cuuint64_t cd[5] = {256, 32, 8, nrb, MAX_LOCAL}, sd[5] = {64, 16, 8, nrb, MAX_LOCAL};
    const cuuint64_t cs[4] = {2048, IMG, 8 * IMG, nrb * 8 * IMG}, ss[4] = {512, IMG, 8 * IMG, nrb * 8 * IMG};
    const cuuint32_t cb[5] = {256, ph == 1 ? 4u : 2u, ph == 1 ? 4u : 8u, 1, 1}, sb[5] = {64, ph == 1 ? 2u : 1u, ph == 1 ? 4u : 8u, 1, 1};
    const cuuint32_t es[5] = {1, 1, 1, 1, 1};
    if (enc(cm, CU_TENSOR_MAP_DATA_TYPE_INT64, 5, const_cast<uint8_t*>(img), cd, cs, cb, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return -19;
    if (enc(sm, CU_TENSOR_MAP_DATA_TYPE_INT64, 5, const_cast<uint8_t*>(img + 65536), sd, ss, sb, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return -20;
    return 0;
}
int muse_moe_tmap_ok(const uint8_t* img, int ph) { CUtensorMap c, s; return muse_moe_tmap(img, ph, &c, &s); }

constexpr int p_smem_bytes(int ph, int ns, int nt) { return 256 + p_red_bytes(p_rwp(ph, nt)) + ns * P_CHUNK; }   // +128 alignment slack
template <int PH, int NS, int NT, bool SI>
static void p_attr_one() {
    cudaFuncSetAttribute(moe_p_kernel<PH, NS, NT, SI>, cudaFuncAttributeMaxDynamicSharedMemorySize, p_smem_bytes(PH, NS, NT));
}
template <int NS, int NT, bool SI>
static void pf_attr_one() {
    cudaFuncSetAttribute(moe_pf_kernel<NS, NT, SI>, cudaFuncAttributeMaxDynamicSharedMemorySize, p_smem_bytes(1, NS, NT));
}
template <int PH, int NS, int NT, bool SI>
static void p_launch_one(const uint8_t* codes, const uint8_t* scales, const float* gs, const void* X, void* out,
                         const int* ids, int T, int* pair_pos_w, const float* w1, float* ss_part, int grid,
                         cudaStream_t stream) {
    PTmaps tm = {};   // pgemm checks muse_moe_tmap_ok first
    muse_moe_tmap(codes, PH, PH == 1 ? &tm.c1 : &tm.c2, PH == 1 ? &tm.s1 : &tm.s2);
    moe_p_kernel<PH, NS, NT, SI><<<grid, P_THREADS, p_smem_bytes(PH, NS, NT), stream>>>(
        codes, scales, gs, reinterpret_cast<const __nv_bfloat16*>(X), out, ids, T, pair_pos_w, w1, ss_part,
        64u, 8u, 4u, 2u, tm);
}
void muse_pgemm_launch(int ph, int ns, int nt, int scale_int, const uint8_t* codes, const uint8_t* scales, const float* gs,
                      const void* X, void* out, const int* ids, int T, int* pair_pos_w, const float* w1,
                      float* ss_part, int grid, cudaStream_t stream) {
#define P_CASE(PH_, NS_, NT_) if (ph == PH_ && ns == NS_ && nt == NT_) { \
        if (scale_int) p_launch_one<PH_, NS_, NT_, true>(codes, scales, gs, X, out, ids, T, pair_pos_w, w1, ss_part, grid, stream); \
        else           p_launch_one<PH_, NS_, NT_, false>(codes, scales, gs, X, out, ids, T, pair_pos_w, w1, ss_part, grid, stream); \
        return; }
    P_CASE(1, 5, 1) P_CASE(2, 5, 1)
#undef P_CASE
}
template <int NS, int NT, bool SI>
static int pf_launch_one(const uint8_t* c1, const uint8_t* s1, const float* g1, const uint8_t* c2, const uint8_t* s2,
                         const float* g2, const void* X, void* inter, void* y, const int* ids, int T, int* pair_pos_w,
                         const float* w1, float* ss_part, int* done, int grid, cudaStream_t stream) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(P_THREADS); cfg.dynamicSmemBytes = p_smem_bytes(1, NS, NT);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeCooperative; attr[0].val.cooperative = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    const __nv_bfloat16* Xb = reinterpret_cast<const __nv_bfloat16*>(X);
    __nv_bfloat16* ib = reinterpret_cast<__nv_bfloat16*>(inter);
    float* yf = reinterpret_cast<float*>(y);
    uint32_t a = 64u, b = 8u, c = 4u, d = 2u;
    PTmaps tm;
    { const int rc = muse_moe_tmap(c1, 1, &tm.c1, &tm.s1); if (rc) return rc; }
    { const int rc = muse_moe_tmap(c2, 2, &tm.c2, &tm.s2); if (rc) return rc; }
    return (int)cudaLaunchKernelEx(&cfg, moe_pf_kernel<NS, NT, SI>, c1, s1, g1, c2, s2, g2, Xb, ib, yf, ids, T,
                                   pair_pos_w, w1, ss_part, done, a, b, c, d, tm);
}
int muse_pfused_launch(int ns, int nt, int scale_int, const uint8_t* c1, const uint8_t* s1, const float* g1,
                      const uint8_t* c2, const uint8_t* s2, const float* g2, const void* X, void* inter, void* y,
                      const int* ids, int T, int* pair_pos_w, const float* w1, float* ss_part, int* done, int grid,
                      cudaStream_t stream) {
#define PF_CASE(NS_, NT_) if (ns == NS_ && nt == NT_) { \
        return scale_int ? pf_launch_one<NS_, NT_, true>(c1, s1, g1, c2, s2, g2, X, inter, y, ids, T, pair_pos_w, w1, ss_part, done, grid, stream) \
                         : pf_launch_one<NS_, NT_, false>(c1, s1, g1, c2, s2, g2, X, inter, y, ids, T, pair_pos_w, w1, ss_part, done, grid, stream); }
    PF_CASE(5, 1)
#undef PF_CASE
    return -1;
}
void muse_finalize_reset_launch(const float* y, const int* pair_pos, const float* topk_w, const float* w1,
                               const float* ss_part, void* out, float eps, int* done, int T, cudaStream_t stream) {
    finalize_split_reset_kernel<<<dim3(T, 8), 128, 0, stream>>>(y, pair_pos, topk_w, w1, ss_part,
                                                               reinterpret_cast<__nv_bfloat16*>(out), eps, done);
}
int muse_pf_max_ctas(int ns, int nt) {   // co-resident CTAs per SM of the fused kernel (prepare-time check)
    int n = 0;
    if (ns == 5 && nt == 1) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, moe_pf_kernel<5, 1, true>, P_THREADS, p_smem_bytes(1, 5, 1));
    return n;
}

template <int PH, int WB, bool SI>
static void w_attr_one() { cudaFuncSetAttribute(moe_w_kernel<PH, WB, SI>, cudaFuncAttributeMaxDynamicSharedMemorySize, W_SMEM); }
template <int PH, int WB, bool SI>
static void w_launch_one(const uint8_t* wimg, const float* gs, const uint8_t* xg, void* out, const int* meta,
                         const float* w1, float* ss_part, float* ws, int* ctr, int grid, cudaStream_t stream) {
    moe_w_kernel<PH, WB, SI><<<grid, P_THREADS + 32, W_SMEM, stream>>>(wimg, gs, xg, out, meta, w1, ss_part, ws, ctr, 64u, 8u, 4u, 2u);
}
void muse_wgemm_launch(int ph, int scale_int, const uint8_t* wimg, const float* gs, const uint8_t* xg, void* out,
                      const int* meta, const float* w1, float* ss_part, float* ws, int* ctr, int grid, cudaStream_t stream) {
    if (ph == 1) { if (scale_int) w_launch_one<1, W_WB, true>(wimg, gs, xg, out, meta, w1, ss_part, ws, ctr, grid, stream);
                   else           w_launch_one<1, W_WB, false>(wimg, gs, xg, out, meta, w1, ss_part, ws, ctr, grid, stream); }
    else         { if (scale_int) w_launch_one<2, W_WB, true>(wimg, gs, xg, out, meta, w1, ss_part, ws, ctr, grid, stream);
                   else           w_launch_one<2, W_WB, false>(wimg, gs, xg, out, meta, w1, ss_part, ws, ctr, grid, stream); }
}
void muse_wgather_launch(const void* X, const int* meta, const int* sorted_pair, uint8_t* xg, uint8_t* xg2, int njmax,
                        cudaStream_t stream) {
    w_gather_kernel<<<dim3(njmax, W_NST), 128, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(X), meta, sorted_pair, xg, xg2);
}
void muse_p_attrs() {
    w_attr_one<1, W_WB, true>(); w_attr_one<2, W_WB, true>(); w_attr_one<1, W_WB, false>(); w_attr_one<2, W_WB, false>();
    p_attr_one<1, 5, 1, true>(); p_attr_one<2, 5, 1, true>(); p_attr_one<1, 5, 1, false>(); p_attr_one<2, 5, 1, false>();
    pf_attr_one<5, 1, true>(); pf_attr_one<5, 1, false>();
}

void muse_init_attrs() {
    muse_p_attrs();
}

void muse_route_launch(const int* ids, int T, int local_start, int local_count, int TC, int ngroups,
                      int* meta, int* sorted_pair, int* pair_pos, cudaStream_t stream) {
    route_kernel<<<1, 1024, 0, stream>>>(ids, T, local_start, local_count, TC, ngroups, meta, sorted_pair, pair_pos);
}

void muse_finalize_split_launch(const float* y, const int* pair_pos, const float* topk_w, const float* w1,
                               const float* ss_part, void* out, float eps, int T, cudaStream_t stream) {
    finalize_split_kernel<<<dim3(T, 8), 128, 0, stream>>>(y, pair_pos, topk_w, w1, ss_part,
                                                         reinterpret_cast<__nv_bfloat16*>(out), eps);
}

void muse_probe_launch(const uint8_t* ctile, const uint8_t* stile, int nsub, int scale_int, void* out, cudaStream_t stream) {
    if (scale_int) probe_dequant_kernel<true><<<1, 32, 0, stream>>>(ctile, stile, nsub, reinterpret_cast<__nv_bfloat16*>(out), 64u, 8u, 4u, 2u);
    else           probe_dequant_kernel<false><<<1, 32, 0, stream>>>(ctile, stile, nsub, reinterpret_cast<__nv_bfloat16*>(out), 64u, 8u, 4u, 2u);
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

void muse_init_attrs();
void muse_route_launch(const int* ids, int T, int local_start, int local_count, int TC, int ngroups,
                      int* meta, int* sorted_pair, int* pair_pos, cudaStream_t stream);
void muse_probe_launch(const uint8_t* ctile, const uint8_t* stile, int nsub, int scale_int, void* out, cudaStream_t stream);
void muse_finalize_split_launch(const float* y, const int* pair_pos, const float* topk_w, const float* w1,
                               const float* ss_part, void* out, float eps, int T, cudaStream_t stream);

void init_attrs() { muse_init_attrs(); }
void muse_pgemm_launch(int ph, int ns, int nt, int scale_int, const uint8_t* codes, const uint8_t* scales, const float* gs,
                      const void* X, void* out, const int* ids, int T, int* pair_pos_w, const float* w1,
                      float* ss_part, int grid, cudaStream_t stream);
int muse_pfused_launch(int ns, int nt, int scale_int, const uint8_t* c1, const uint8_t* s1, const float* g1,
                      const uint8_t* c2, const uint8_t* s2, const float* g2, const void* X, void* inter, void* y,
                      const int* ids, int T, int* pair_pos_w, const float* w1, float* ss_part, int* done, int grid,
                      cudaStream_t stream);
void muse_finalize_reset_launch(const float* y, const int* pair_pos, const float* topk_w, const float* w1,
                               const float* ss_part, void* out, float eps, int* done, int T, cudaStream_t stream);
int muse_pf_max_ctas(int ns, int nt);
int muse_moe_tmap_ok(const uint8_t* img, int ph);
void pgemm(int64_t ph, int64_t ns, int64_t nt, int64_t scale_int, torch::Tensor codes, torch::Tensor scales, torch::Tensor gs,
           torch::Tensor X, torch::Tensor out, torch::Tensor ids, torch::Tensor pair_pos, torch::Tensor w1,
           torch::Tensor ss_part, int64_t grid) {
    TORCH_CHECK(X.is_contiguous() && out.is_contiguous() && codes.is_contiguous() && scales.is_contiguous(), "contig");
    TORCH_CHECK(ids.dtype() == torch::kInt32 && ids.is_contiguous() && ids.size(0) <= 32, "ids (T <= 32 path)");
    TORCH_CHECK(ss_part.dtype() == torch::kFloat32 && ss_part.numel() >= ids.size(0) * 8 * 256, "ss_part");
    TORCH_CHECK(muse_moe_tmap_ok(codes.data_ptr<uint8_t>(), (int)ph) == 0, "tensor map encode failed");
    muse_pgemm_launch((int)ph, (int)ns, (int)nt, (int)scale_int, codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(),
                     gs.data_ptr<float>(), X.data_ptr(), out.data_ptr(), ids.data_ptr<int>(), (int)ids.size(0),
                     pair_pos.data_ptr<int>(), w1.data_ptr<float>(), ss_part.data_ptr<float>(), (int)grid,
                     at::cuda::getCurrentCUDAStream().stream());
}
void pfused(int64_t ns, int64_t nt, int64_t scale_int, torch::Tensor c1, torch::Tensor s1, torch::Tensor g1,
            torch::Tensor c2, torch::Tensor s2, torch::Tensor g2, torch::Tensor X, torch::Tensor inter, torch::Tensor y,
            torch::Tensor ids, torch::Tensor pair_pos, torch::Tensor w1, torch::Tensor ss_part, torch::Tensor done,
            int64_t grid) {
    TORCH_CHECK(X.is_contiguous() && inter.is_contiguous() && y.is_contiguous(), "contig");
    TORCH_CHECK(ids.dtype() == torch::kInt32 && ids.is_contiguous() && ids.size(0) <= 32, "ids (T <= 32 path)");
    TORCH_CHECK(done.dtype() == torch::kInt32 && done.numel() >= 64 * 32, "done");
    const int rc = muse_pfused_launch((int)ns, (int)nt, (int)scale_int, c1.data_ptr<uint8_t>(), s1.data_ptr<uint8_t>(),
                      g1.data_ptr<float>(), c2.data_ptr<uint8_t>(), s2.data_ptr<uint8_t>(), g2.data_ptr<float>(),
                      X.data_ptr(), inter.data_ptr(), y.data_ptr(), ids.data_ptr<int>(), (int)ids.size(0),
                      pair_pos.data_ptr<int>(), w1.data_ptr<float>(), ss_part.data_ptr<float>(), done.data_ptr<int>(),
                      (int)grid, at::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(rc == 0, "fused MoE launch failed: ", rc);
}
void finalize_reset(torch::Tensor y, torch::Tensor pair_pos, torch::Tensor topk_w, torch::Tensor w1,
                    torch::Tensor ss_part, torch::Tensor out, double eps, torch::Tensor done) {
    muse_finalize_reset_launch(y.data_ptr<float>(), pair_pos.data_ptr<int>(), topk_w.data_ptr<float>(),
                              w1.data_ptr<float>(), ss_part.data_ptr<float>(), out.data_ptr(), (float)eps,
                              done.data_ptr<int>(), (int)out.size(0), at::cuda::getCurrentCUDAStream().stream());
}
int64_t pf_max_ctas(int64_t ns, int64_t nt) { return muse_pf_max_ctas((int)ns, (int)nt); }
void muse_wgemm_launch(int ph, int scale_int, const uint8_t* wimg, const float* gs, const uint8_t* xg, void* out,
                      const int* meta, const float* w1, float* ss_part, float* ws, int* ctr, int grid, cudaStream_t stream);
void muse_wgather_launch(const void* X, const int* meta, const int* sorted_pair, uint8_t* xg, uint8_t* xg2, int njmax,
                        cudaStream_t stream);
void wgemm(int64_t ph, int64_t scale_int, torch::Tensor wimg, torch::Tensor gs, torch::Tensor xg, torch::Tensor out,
           torch::Tensor meta, torch::Tensor w1, torch::Tensor ss_part, torch::Tensor ws, torch::Tensor ctr, int64_t grid) {
    TORCH_CHECK(wimg.is_contiguous() && xg.is_contiguous() && out.is_contiguous(), "contig");
    TORCH_CHECK(ws.dtype() == torch::kFloat32 && ws.numel() >= grid * 2 * 8192, "ws");
    TORCH_CHECK(ctr.dtype() == torch::kInt32 && ctr.numel() >= (xg.numel() / (16 * 16384)) * 32, "ctr");   // one counter per GEMM1 unit
    muse_wgemm_launch((int)ph, (int)scale_int, wimg.data_ptr<uint8_t>(), gs.data_ptr<float>(), xg.data_ptr<uint8_t>(),
                     out.data_ptr(), meta.data_ptr<int>(), w1.data_ptr<float>(), ss_part.data_ptr<float>(),
                     ws.data_ptr<float>(), ctr.data_ptr<int>(), (int)grid, at::cuda::getCurrentCUDAStream().stream());
}
void wgather(torch::Tensor X, torch::Tensor meta, torch::Tensor sorted_pair, torch::Tensor xg, torch::Tensor xg2,
             int64_t njmax) {
    TORCH_CHECK(X.is_contiguous() && xg.numel() >= njmax * 16 * 16384 && xg2.numel() >= njmax * 16 * 16384, "xg");
    muse_wgather_launch(X.data_ptr(), meta.data_ptr<int>(), sorted_pair.data_ptr<int>(), xg.data_ptr<uint8_t>(),
                       xg2.data_ptr<uint8_t>(), (int)njmax, at::cuda::getCurrentCUDAStream().stream());
}

void route(torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t TC, int64_t ngroups,
           torch::Tensor meta, torch::Tensor sorted_pair, torch::Tensor pair_pos) {
    TORCH_CHECK(ids.is_cuda() && ids.dtype() == torch::kInt32 && ids.is_contiguous(), "ids");
    muse_route_launch(ids.data_ptr<int>(), (int)ids.size(0), (int)local_start, (int)local_count, (int)TC, (int)ngroups,
                     meta.data_ptr<int>(), sorted_pair.data_ptr<int>(), pair_pos.data_ptr<int>(),
                     at::cuda::getCurrentCUDAStream().stream());
}

void finalize_split(torch::Tensor y, torch::Tensor pair_pos, torch::Tensor topk_w, torch::Tensor w1,
                    torch::Tensor ss_part, torch::Tensor out, double eps) {
    muse_finalize_split_launch(y.data_ptr<float>(), pair_pos.data_ptr<int>(), topk_w.data_ptr<float>(),
                              w1.data_ptr<float>(), ss_part.data_ptr<float>(), out.data_ptr(), (float)eps,
                              (int)out.size(0), at::cuda::getCurrentCUDAStream().stream());
}

void probe_dequant(torch::Tensor codes, torch::Tensor scales, int64_t e, int64_t tile, int64_t nsub, int64_t scale_int, torch::Tensor out) {
    const int64_t tile_codes = codes.size(2) * codes.size(3);
    const int64_t tile_scales = scales.size(2) * scales.size(3);
    const uint8_t* c = codes.data_ptr<uint8_t>() + (e * codes.size(1) + tile) * tile_codes;
    const uint8_t* s = scales.data_ptr<uint8_t>() + (e * scales.size(1) + tile) * tile_scales;
    muse_probe_launch(c, s, (int)nsub, (int)scale_int, out.data_ptr(), at::cuda::getCurrentCUDAStream().stream());
}
"""

_EXT = None
_EXT_ERROR = None
_LAYERS_BUILT = 0


def _ext():
    """Build the extension once per process (one build directory per device, see build_directory). A failed build is
    remembered, so the remaining layers fall back to Marlin at once instead of rebuilding."""
    global _EXT, _EXT_ERROR
    if _EXT_ERROR is not None:
        raise RuntimeError(f"Muse W4A16 MoE extension build failed earlier: {_EXT_ERROR}")
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        t0 = time.time()
        try:
            _EXT = _build(load_inline)
        except Exception as exc:
            _EXT_ERROR = f"{type(exc).__name__}: {str(exc)[-2000:]}"
            raise
        _EXT.init_attrs()   # cudaFuncSetAttribute for >48 KB dynamic smem, outside any graph capture
        logger.info("Muse W4A16 MoE extension ready in %.1f s", time.time() - t0)
    return _EXT


def build_directory(name: str) -> str:
    """One JIT build directory per device. load_inline writes its sources before it takes torch's build lock, so with
    one shared directory a late TP rank can rewrite cuda.cu while another rank's nvcc reads it."""
    import os

    from torch.utils.cpp_extension import get_default_build_root

    root = os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root()
    path = os.path.join(root, name, f"dev{torch.cuda.current_device()}")
    os.makedirs(path, exist_ok=True)
    return path


def _build(load_inline):
    return load_inline(
        name="muse_spark_w4a16_moe",
        build_directory=build_directory("muse_spark_w4a16_moe"),
        cpp_sources=[_CPP_SRC],
        cuda_sources=[_CUDA_SRC],
        functions=["init_attrs", "route", "finalize_split", "pgemm", "pfused", "finalize_reset", "pf_max_ctas",
                   "wgemm", "wgather"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
        extra_cflags=["-O3"],
    )


def note_layer_built() -> None:
    """Load-time log: layers on the W4A16 kernels so far and the GPU's free memory (every 10th layer)."""
    global _LAYERS_BUILT
    _LAYERS_BUILT += 1
    if _LAYERS_BUILT == 1 or _LAYERS_BUILT % 10 == 0:
        free, total = torch.cuda.mem_get_info()
        logger.info("Muse W4A16 MoE: %d layers on the W4A16 kernels; GPU memory free %.2f / %.2f GiB",
                    _LAYERS_BUILT, free / 2**30, total / 2**30)


def supported(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (9, 0)


# ------------------------------------------------------------------------------------------------
# Weight images: tile-major, fragment-ordered repack (lossless: same 4-bit codes, same E4M3 bytes)
# ------------------------------------------------------------------------------------------------
def _repack_matrix(w_packed: torch.Tensor, sf: torch.Tensor):
    """w_packed uint8 [N, K/2] (low nibble = even k), sf float8_e4m3fn [N, K/16], K == 4096.

    Returns (codes uint8 [N/16, NSU, 8 units, 32 lanes, 16 B], scales uint8 [N/16, NSU, 32 lanes, 16 B]).
    Lane (g, t) = g*4 + t owns rows 16*blk + g and + g + 8. Its 16 B for unit u are 4 little-endian
    words, word s = mma step s, holding its 8 codes (rows g / g+8, true k = 16t + 4s + 0..3) bit-permuted
    per _dest_bit. Its scale bytes for unit u are byte 2u = row g, 2u+1 = row g+8 (E4M3 block t).
    """
    N, K2 = w_packed.shape
    K = 2 * K2
    assert K == K_DIM and N % 16 == 0 and sf.shape == (N, K // 16)
    nblk = N // 16
    p = w_packed.view(torch.uint8)
    nib = torch.stack((p & 0x0F, p >> 4), dim=-1).reshape(N, K)                    # element 2i low nibble first
    # [blk, h (row g / g+8), g, su, u, t, s, kk]: k = su*512 + u*64 + t*16 + s*4 + kk
    nib = nib.reshape(nblk, 2, 8, NSU, UNITS_PER_SU, 4, 4, 4)
    planes = [torch.zeros((nblk, 8, NSU, UNITS_PER_SU, 4, 4), dtype=torch.uint8, device=w_packed.device)
              for _ in range(4)]                                                   # byte planes of the word
    for h in range(2):
        for kk in range(4):
            i = (kk >> 1) * 2 + h
            ab = kk & 1
            c = nib[:, h, :, :, :, :, :, kk]                                       # [blk, g, su, u, t, s]
            for b in range(4):
                d = _dest_bit(i, ab, b)
                planes[d // 8] |= ((c >> b) & 1) << (d % 8)
    word = torch.stack(planes, dim=-1)                                             # [blk, g, su, u, t, s, byte] LE
    word = word.permute(0, 2, 3, 1, 4, 5, 6).contiguous()                          # [blk, su, u, g, t, s, byte]
    codes = word.reshape(nblk, NSU, UNITS_PER_SU, 32, 16)
    # scales: k/16 index = su*32 + u*4 + t
    sfb = sf.view(torch.uint8).reshape(nblk, 2, 8, NSU, UNITS_PER_SU, 4)           # [blk, h, g, su, u, t]
    scales = sfb.permute(0, 3, 2, 5, 4, 1).contiguous().reshape(nblk, NSU, 32, 16)  # [blk, su, (g,t), (u,h)]
    return codes, scales


def _wimg(w_packed: torch.Tensor, sf: torch.Tensor, interleave: bool) -> torch.Tensor:
    """One expert's matrix (uint8 [R, 2048] packed E2M1, E4M3 [R, 256]) -> uint8 [R/256, 8 stages, 73728]: per
    (256-row block, 512-k stage) the RS-wgmma kernel's weight image. It is _repack_matrix's output re-tiled:
    codes [warp 16][64-k block 8][lane 32][4 words], word s of lane (g, t) = rows g / g+8 at true k 64b + 16t + 4s +
    0..3 (the wgmma step s of block b reads it as logical pairs 8s + 4h + t); scales [warp 16][lane 32][16 B],
    byte 2b = row g, 2b + 1 = row g + 8 of E4M3 block 4b + t. interleave: 16-row block b = gate rows 8b..8b+7
    then up rows R/2 + 8b..; lossless (a permutation of the same bytes and nibbles)."""
    R = w_packed.shape[0]
    dev = w_packed.device
    p = w_packed.view(torch.uint8)
    sfb = sf.view(torch.uint8)
    if interleave:
        b = torch.arange(R // 16, device=dev).view(-1, 1, 1)
        h = torch.arange(2, device=dev).view(1, 2, 1)
        g = torch.arange(8, device=dev).view(1, 1, 8)
        idx = (h * (R // 2) + b * 8 + g).reshape(-1)
        p = p.index_select(0, idx)
        sfb = sfb.index_select(0, idx)
    codes, scales = _repack_matrix(p, sfb.view(torch.float8_e4m3fn))    # [R/16, 8, 8, 32, 16], [R/16, 8, 32, 16]
    nrb = R // 256
    codes = codes.reshape(nrb, 16, NSU, UNITS_PER_SU * 32 * 16).permute(0, 2, 1, 3).reshape(nrb, NSU, 256 * W_SK // 2)
    scales = scales.reshape(nrb, 16, NSU, 32 * 16).permute(0, 2, 1, 3).reshape(nrb, NSU, 256 * W_SK // 16)
    return torch.cat((codes, scales), dim=2).contiguous()


@torch.no_grad()
def build_state(w13: torch.Tensor, w13_sf: torch.Tensor, w13_gs: torch.Tensor, w2: torch.Tensor,
                w2_sf: torch.Tensor, w2_gs: torch.Tensor) -> dict:
    """The resident state of one layer-rank's 32 local experts, from the checkpoint tensors.

    w13 uint8 [32, 2I, H/2] (gate rows, then up rows), w13_sf E4M3 [32, 2I, H/16], w13_gs FP32 [32] (gate column);
    w2 uint8 [32, H, I/2], w2_sf E4M3 [32, H, I/16], w2_gs FP32 [32]. The images are written expert by expert into
    preallocated outputs, so the transient is one expert's repack. The caller frees the checkpoint tensors.
    """
    E = w13.shape[0]
    assert E == N_LOCAL, f"the W4A16 MoE kernels hold {N_LOCAL} local experts per rank, got {E}"
    assert tuple(w13.shape[1:]) == (2 * D_EXPERT, D_HIDDEN // 2) and tuple(w2.shape[1:]) == (D_HIDDEN, D_EXPERT // 2)
    ext = _ext()
    dev = w13.device
    w13img = torch.empty((E, 2 * D_EXPERT // 256, NSU, W_IMG_BYTES), dtype=torch.uint8, device=dev)
    w2img = torch.empty((E, D_HIDDEN // 256, NSU, W_IMG_BYTES), dtype=torch.uint8, device=dev)
    for e in range(E):
        w13img[e] = _wimg(w13[e], w13_sf[e], True)
        w2img[e] = _wimg(w2[e], w2_sf[e], False)
    # Integer E4M3 -> BF16 scale conversion is exact for normal, non-negative scales (byte in [0x08, 0x7F)). Any
    # zero, subnormal or negative scale byte selects the FP conversion path instead (a property of the weights,
    # decided once here; one host sync at load).
    ok = torch.ones((), dtype=torch.bool, device=dev)
    for sf in (w13_sf, w2_sf):
        b = sf.view(torch.uint8)
        ok &= ((b >= 0x08) & (b < 0x7F)).all()
    return {
        # Global scales rounded to BF16, as Marlin stores them (its outputs are what ours must agree with).
        "w13_gs": w13_gs.float().to(torch.bfloat16).float().contiguous(),
        "w2_gs": w2_gs.float().to(torch.bfloat16).float().contiguous(),
        # T <= 32 fused path: per-job count of finished GEMM1 units (the finalize puts them back to 0 every call).
        "p_done": torch.zeros(64 * 32, dtype=torch.int32, device=dev),   # one 128-B line per job
        # T > 32: per-unit arrival counters of the stream-K parts (one row per GEMM, reset by each unit's last
        # arriver in the call)
        "g_ctr": torch.zeros((2, G_CTR_UNITS), dtype=torch.int32, device=dev),
        "w13img": w13img,
        "w2img": w2img,
        # one CTA per SM must fit for the cooperative launch (checked once; else the same kernels as two launches)
        "p_fused_ok": int(ext.pf_max_ctas(5, 1) >= 1),
        "scale_int": int(bool(ok)),
    }


# ------------------------------------------------------------------------------------------------
# Forward (graph-capturable: no host syncs; scratch sized from the shapes only)
# ------------------------------------------------------------------------------------------------
def _num_sms() -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _NUM_SMS


def _run(x, ids, tw, st, norm_w1, eps, out):
    ext = _EXT
    T = x.shape[0]
    P = T * TOP_K
    dev = x.device
    nsm = _num_sms()
    si = st["scale_int"]
    pair_pos = torch.empty(P, dtype=torch.int32, device=dev)
    y = torch.empty((P, D_HIDDEN), dtype=torch.float32, device=dev)
    ss_part = torch.empty((P, 256), dtype=torch.float32, device=dev)   # per-(pair, 16-row tile) sums of squares
    if T <= P_MAX_T:
        # The weight-streaming kernel (GEMM1 + GEMM2 in one cooperative launch, one CTA per SM), then the split
        # finalize, which also puts the per-job counters back to 0.
        inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=dev)   # rows [0, local pairs) written
        if st["p_fused_ok"]:
            ext.pfused(P_NS, 1, si, st["w13img"], st["w13img"], st["w13_gs"], st["w2img"], st["w2img"], st["w2_gs"],
                       x, inter, y, ids, pair_pos, norm_w1, ss_part, st["p_done"], nsm)
            ext.finalize_reset(y, pair_pos, tw, norm_w1, ss_part, out, eps, st["p_done"])
            return
        ext.pgemm(1, P_NS, 1, si, st["w13img"], st["w13img"], st["w13_gs"], x, inter, ids, pair_pos, norm_w1, ss_part, nsm)
        ext.pgemm(2, P_NS, 1, si, st["w2img"], st["w2img"], st["w2_gs"], inter, y, ids, pair_pos, norm_w1, ss_part, nsm)
        ext.finalize_split(y, pair_pos, tw, norm_w1, ss_part, out, eps)
        return
    # T > 32: the RS-wgmma kernels. Routing into jobs of <= 32 tokens (heaviest expert first), activations gathered
    # once into the wgmma B image (GEMM1 writes inter straight into GEMM2's image), stream-K over 512-k stages.
    meta = torch.empty(136, dtype=torch.int32, device=dev)
    sorted_pair = torch.empty(P, dtype=torch.int32, device=dev)
    njmax = 32 + (P + 31) // 32                                       # jobs of <= 32 tokens, any routing
    xg1 = torch.empty(njmax * 32 * K_DIM * 2, dtype=torch.uint8, device=dev)   # per job: 32 rows x 4096 k BF16
    xg2 = torch.empty(njmax * 32 * K_DIM * 2, dtype=torch.uint8, device=dev)
    wsp = torch.empty(nsm * 2 * 8192, dtype=torch.float32, device=dev)          # one part slot per range end
    ext.route(ids, 0, N_LOCAL, 32, 1, meta, sorted_pair, pair_pos)
    ext.wgather(x, meta, sorted_pair, xg1, xg2, njmax)
    ext.wgemm(1, si, st["w13img"], st["w13_gs"], xg1, xg2, meta, norm_w1, ss_part, wsp, st["g_ctr"][0], nsm)
    ext.wgemm(2, si, st["w2img"], st["w2_gs"], xg2, y, meta, norm_w1, ss_part, wsp, st["g_ctr"][1], nsm)
    ext.finalize_split(y, pair_pos, tw, norm_w1, ss_part, out, eps)


def forward(x: torch.Tensor, local_ids: torch.Tensor, topk_weights: torch.Tensor, state: dict,
            norm_w1: torch.Tensor, eps: float) -> torch.Tensor:
    """sum_s topk_weights[t, s] * rms_norm(y_s * norm_w1, eps) over the slots s whose local_ids[t, s] is in [0, 32),
    y_s = W2[e] (silu(W1g[e] x) * W1u[e] x); BF16 [T, 4096]. Other slots (another rank's experts, -1) add nothing.

    x BF16 [T, 4096] (already pre-expert normed), local_ids int32 [T, 8], topk_weights FP32 [T, 8],
    norm_w1 FP32 [4096] = the post-expert norm's effective weight (1 + w).
    """
    T = x.shape[0]
    out = torch.empty((T, D_HIDDEN), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out
    x = x.contiguous()
    ids = local_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    # Tokens are independent: larger T runs in slices of <= T_CHUNK tokens (sizes the per-unit counters).
    for t0 in range(0, T, T_CHUNK):
        t1 = min(T, t0 + T_CHUNK)
        _run(x[t0:t1], ids[t0:t1], tw[t0:t1], state, norm_w1, eps, out[t0:t1])
    return out
