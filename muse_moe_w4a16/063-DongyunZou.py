# okc: problem=muse_moe_w4a16
"""Routed experts, NVFP4 weights x BF16 activations, from-scratch CUDA (sm_90a) via load_inline.

T <= 32 tokens: one persistent kernel with wide full-K work units (moe_r3_s1): every CTA routes topk_ids itself,
GEMM1 units of 64 rows x the full K are split statically (four warpgroups split K, an epilogue warp sums them,
applies SwiGLU and publishes inter words), GEMM2 pieces of 256 rows x 256 K are claimed dynamically, and
token-owner CTAs apply the post-expert RMSNorm and the weighted sum. FP4 -> BF16 dequant in registers feeds mma.sync.
T > 32: the large-T path (large/moe_large_v3.cuh, layout v2 image).
Weights stay NVFP4: prepare() only permutes code nibbles, scale bytes, rows and 16-row tiles (lossless, same bytes)."""

import hashlib

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#define MOE_R3L_EI 1
#define MOE_R3L_GEARLY 1
#define MOE_R3L_MIX 2
#define MOE_R3L_MIXF2 1000
#define MOE_R3L_CMB3 1
// Routed experts (muse_moe_w4a16), large-T path, FROZEN v3 (2026-11-03; lean poster). T >= 64; correct for any T <= 1024, sm_90a.
//
// Host entry: moe_large_s1::launch(x, topk_ids, topk_w, T, local_start, d_local_start, n_local, w13p, w2p, gs13, gs2,
// post_w, out, workspace, max_pairs, max_tokens, stream) -- raw device pointers + stream, CUDA-graph capturable;
// workspace = moe_large_s1::workspace_bytes(max_pairs, max_tokens) bytes, zeroed once (the kernels keep y and their
// counters zero between calls). Weights: moe_layout_s1.cuh images (shared with the small-T path).
// Default kernels per call (PDL-chained):
//   prep    (132 CTAs)    routing (every CTA, deterministic; warp scans) -> token tiles, LPT order, slot_pair, and
//                          the gather of x into GEMM1's B layout (bt1)
//   fused   (persistent)  GEMM1 + SwiGLU and GEMM2 in one kernel: GEMM1 units (128 / G features x full K) are claimed
//                          first in LPT order; GEMM1 epilogues write inter (BF16) straight into GEMM2's B layout and
//                          publish per-tile done1 counters; GEMM2 items (K quarters of 256 / G output rows) of tiles
//                          whose GEMM1 is complete fill the rest of the call; y += by fp32 red
//   combine (1 CTA/token) out[t] = sum_j w[t,j] * rmsnorm(y[pair(t,j)] * (1 + post_w)); zeroes y and the counters
// Roles of a fused CTA (640 threads): 4 consumer warpgroups; scheduler + publisher warp (claims ITQ items ahead,
// publishes done1 after a fence.acq_rel.gpu, off the consumers' path); poster lane (circular smem arena of stage
// images, variable size, NSLOT barrier slots); 2 issuer warps (bulk copies: one lane issues only ~1 copy / 640 clk).
// Alternatives kept behind macros: gemm_kernel<1>/<2> (MOEL_FUSED 0), fused2 (routing in the prologue: slower).
//
// GEMM: weights are the M side, tokens N. W <= 16 tokens: mma.sync m16n8k16 (B fragments by ldmatrix); W = 24..96:
// wgmma.mma_async m64nWk16 RS (A = the dequantized weights from registers, B = token tile in smem), every 4-wgmma
// batch drained (wait_group 0; ptxas serializes multi-width kernels otherwise, C7512). One token tile per expert
// (<= 256 tokens): every weight is dequantized once per tile.
//   G = 1 (tile <= 96 tokens): a stage is 256 rows x 128 K; warpgroup w takes rows 64w.. and all W tokens.
//   G = 2 (<= 192) / 4 (<= 256): a stage is 256 / G rows x 128 K (part of an image); warpgroup w takes rows
//     64 (w / G).. and tokens W (w % G) .. + W (the accumulator stays <= 48 registers: W <= 96).
// W13 image rows are interleaved gate / up 8 + 8 per 16-row warp slice, so SwiGLU happens on the accumulators.
//
// B tile image of one K stage (Np = G W token rows, 128 K): [Np / 8 row groups][8 k-steps S][2 k-halves][8 rows]
// [16 B] (wgmma K-major, no swizzle: LBO 128 B along K, SBO 2048 B along N, k-step S at + 256 S: constant offsets).
// Logical k j (0..15) of k-step S = 4 sc + s holds physical k = 64 sc + 16 (j % 8 / 2) + 4 s + 2 (j / 8) + j % 2
// (the A fragment's permutation).
#ifndef MOE_LARGE_V3_CUH
#define MOE_LARGE_V3_CUH
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#ifndef MOEL_LAYOUT
#define MOEL_LAYOUT 2   // weight image layout version (moe_layout_s1.cuh v1 / moe_layout_v2.cuh v2)
#endif
// Shared NVFP4 weight-image layout of the muse_moe_w4a16 kernels (small-T and large-T paths, decode layer), VERSION 2.
// Owner: MoE large-T agent; v2 proposed by the dequant agent (consumer: dq/moe_dq_s1.cuh). The python side is
// moe_layout_v2.py (moe_layout_repack); both must change together. v2 = v1 + (1) XOR-encoded a3, (2) bit-permuted
// scale word, (3) 16-B half swap for lanes with (lane >> 2) & 1; see the lines marked v2 below.
//
// Image of one expert matrix with R rows (W13: R = 2I = 8192, W2: R = H = 4096) and K = 4096:
//   [rb = R/256 row blocks][ks = K/128 stages][18,432 B], one stage = 256 rows x 128 K =
//     codes  [warp w 16][lane 32][32 B]   (16,384 B)
//     scales [warp w 16][lane 32][4 B]    ( 2,048 B, at byte 16,384)
//   Lane (g = lane / 4, t = lane % 4) of warp w owns image rows 16w + g and 16w + g + 8 (the mma.sync m16n8k16 A
//   fragment, = the wgmma m64k16 A fragment of warp w % 4 of warpgroup w / 4). Its 32 B are 8 words, word 4 sc + s
//   = sub-chunk sc (64 K) x k-step s, holding the 8 codes of physical k_m = 128 ks + 64 sc + 16 t + 4 s + m:
//     a0 = {(g, k0), (g, k1)}  a1 = {(g+8, k0), (g+8, k1)}  a2 = {(g, k2), (g, k3)}  a3 = {(g+8, k2), (g+8, k3)}
//   at bit positions (code bits 0, 1, 2, sign) of the low / high element:
//     a0 (6,7,8,15) / (22,23,24,31)   a1 (2,3,4,11) / (18,19,20,27)   a2 (28,29,30,5) / (12,13,14,21)
//     a3 (0,1,10,9) / (16,17,26,25)
//   so with M = 0x81C081C0: a0 = q & M, a1 = (q << 4) & M, a2 = rotl(q, 10) & M,
//   v1: a3 = ((q << 6) & 0x80C080C0) | ((q >> 2) & 0x01000100), each reading as code * 2^-126 in bf16.
//   v2 (1): the stored word n is the v1 word o with n17 = o17^o25, n9 = o9^n17, n1 = o1^n9, n0 = o0^o8,
//   n16 = o16^o24, n10 = o10^o2, n26 = o26^o18 (other bits equal), so that a3 = ((n << 6) ^ (n >> 2)) & M;
//   a0..a2 are unchanged. Inverse: o25 = n25, o17 = n17^n25, o9 = n9^n17, o1 = n1^n9, o0 = n0^n8, o16 = n16^n24,
//   o10 = n10^n2, o26 = n26^n18.
//   v2 (3): lanes with (lane >> 2) & 1 store words 4..7 (sub-chunk 1) in their first 16 B, words 0..3 in the second.
//   Scale bytes per lane: b0 = sc0 row g, b1 = sc0 row g+8, b2 = sc1 row g, b3 = sc1 row g+8 of block
//   (128 ks + 64 sc) / 16 + t. v1: stored as bytes [b0, b1, b2, b3]. v2 (2): stored as the 32-bit word
//   w = b0 << 4 | b1 << 20 | b2 >> 4 | (b2 & 15) << 28 | b3 << 12, so w & 0x07F007F0 = {b0, b1} and
//   rotl(w, 8) & 0x07F007F0 = {b2, b3} as the bf16x2 bits of s * 2^-120 (exact for ue4m3 incl. 0 / subnormals).
//   Half images: rows 0-127 of a stage are codes bytes [0, 8192) + scales [16384, 17408); rows 128-255 are codes
//   [8192, 16384) + scales [17408, 18432).
//
// Row order (the only difference between W13 and W2):
//   W2: image row r = output row r (identity).
//   W13: gate and up rows interleaved 8 + 8 per 16-row warp slice, so that one lane's two A rows (g, g + 8) are the
//   gate and the up row of the same intermediate feature (SwiGLU inside the accumulator registers):
//     image row r = 256 u + 16 w + j  (u = 0..31, w = 0..15, j = 0..15)
//     feature f   = 128 u + 8 w + (j & 7)
//     source row  = f            (j < 8, gate)
//                   I + f        (j >= 8, up)
//   With the mma.sync / wgmma accumulator layout (rows g and g + 8 of a 16-row slice in the same lane), c[0..1] are
//   gate(f) and c[2..3] up(f) for f = 128 u + 8 w + g.
#ifndef MOE_LAYOUT_CUH
#define MOE_LAYOUT_CUH
#include <cstdint>

namespace moe_layout_s1 {

constexpr int LAYOUT_VERSION = 2;
constexpr int IMG_STAGE = 18432;   // bytes per (row block, K stage) image
constexpr int IMG_CODES = 16384;   // codes part
constexpr int IMG_ROWS = 256;      // rows per image
constexpr int IMG_K = 128;         // K per image

// source (original) row of W13 image row r, for intermediate size I
__host__ __device__ __forceinline__ int w13_src_row(int r, int I) {
  const int u = r >> 8, w = (r >> 4) & 15, j = r & 15;
  const int f = 128 * u + 8 * w + (j & 7);
  return j < 8 ? f : I + f;
}
// intermediate feature of the gate / up rows held by lane (g = lane / 4) of warp w in W13 image row block u
__host__ __device__ __forceinline__ int w13_feature(int u, int w, int g) { return 128 * u + 8 * w + g; }
// byte offset of the stage image (row block rb, K stage ks) inside one expert's image, R rows, K = 4096
__host__ __device__ __forceinline__ size_t img_offset(int rb, int ks) { return ((size_t)rb * 32 + ks) * IMG_STAGE; }

}  // namespace moe_layout_s1
#endif  // MOE_LAYOUT_CUH

// generated by gen_wg.py: WG<NT>::mma = wgmma m64n(8 NT)k16 bf16, A from registers, scale-d = 1
#ifndef MOE_LARGE_WG_CUH
#define MOE_LARGE_WG_CUH
namespace moe_large_s1 {
template <int NT> struct WG;
template <> struct WG<1> {
  __device__ __forceinline__ static void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

template <> struct WG<2> {
  __device__ __forceinline__ static void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

template <> struct WG<3> {
  __device__ __forceinline__ static void mma(float (&d)[12], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

template <> struct WG<4> {
  __device__ __forceinline__ static void mma(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

template <> struct WG<5> {
  __device__ __forceinline__ static void mma(float (&d)[20], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

template <> struct WG<6> {
  __device__ __forceinline__ static void mma(float (&d)[24], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

template <> struct WG<7> {
  __device__ __forceinline__ static void mma(float (&d)[28], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

template <> struct WG<8> {
  __device__ __forceinline__ static void mma(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

template <> struct WG<10> {
  __device__ __forceinline__ static void mma(float (&d)[40], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

template <> struct WG<12> {
  __device__ __forceinline__ static void mma(float (&d)[48], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b));
  }
};

}  // namespace moe_large_s1
#endif


namespace moe_large_s1 {

constexpr int H = 4096;          // hidden
constexpr int I = 4096;          // expert intermediate
constexpr int TOPK = 8;
constexpr int MAXE = 32;         // local experts
constexpr int NCTA = 132;
constexpr int NCW = 16;          // consumer warps (4 warpgroups)
constexpr int NTHR = (NCW + 4) * 32;  // + a producer warpgroup (one lane issues)
#ifndef MOEL_PRODFIRST
#define MOEL_PRODFIRST 0   // fused kernel: producer warpgroup = warps 0-3, consumers 4-19 (the warp schedulers favour
#endif                     // lower warps: the poster / issuer lanes then issue at once when ready)
constexpr int PW = MOEL_PRODFIRST ? 0 : NCW;   // fused kernel: first producer warp
constexpr int CW0 = MOEL_PRODFIRST ? 4 : 0;    // fused kernel: first consumer warp
constexpr int NKS = 32;          // 128-K stages per unit (K = 4096)
constexpr int MAXT = 128;        // token tiles (32 experts x <= 4 tiles: T <= 1024)
constexpr int NSLOT = 16;        // barrier slots
#ifndef MOEL_MUTANT_RDY
#define MOEL_MUTANT_RDY 0   // correctness control only: 1 = B copies do not wait for the x gather (must fail stress.py)
#endif
#ifndef MOEL_LEAN
#define MOEL_LEAN 1   // lean poster (see issuer_lean)
#endif
#ifndef MOEL_NOPOST
#define MOEL_NOPOST 0   // 2 / 3: no poster lane; 2 or 3 issuer lanes allocate the arena themselves (deterministic ring)
#endif
#ifndef MOEL_WARM
#define MOEL_WARM 0   // producer roles run one dry item before the PDL wait (their code is cold after the L2 flush)
#endif
#ifndef MOEL_EARLY
#define MOEL_EARLY 0   // fused kernel computes the routing itself and its consumer warps gather x into bt1 (no prep)
#endif
constexpr int ARENA = (MOEL_EARLY ? 212 : MOEL_LEAN ? 216 : 218) * 1024;   // EARLY: the routing tables take static shared memory
constexpr int DSMEM = ARENA + 2048;   // + barriers, descriptors, issue queue
constexpr int WIMG = moe_layout_s1::IMG_STAGE;
#ifndef MOEL_DEQ_IMAD
#define MOEL_DEQ_IMAD 0
#endif
#ifndef MOEL_MODE
#define MOEL_MODE 0   // diagnostics: 1 = consumers skip the math (delivery only), 2 = producer skips the copies (math only)
#endif
#ifndef MOEL_PROF
#define MOEL_PROF 0   // diagnostics: %globaltimer stamps per CTA and item (moel_prof)
#endif
#if MOEL_PROF
__device__ unsigned long long moel_prof[2][132][40];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define MOEL_STAMP(ph, i, v) moel_prof[(ph) - 1][blockIdx.x][i] = (v)
#else
#define MOEL_STAMP(ph, i, v)
#endif
#ifndef MOEL_XGATHER
#define MOEL_XGATHER 2   // fused2 GEMM1 B: 2 = 16-B gathers from xp (perm_kernel), 1 = 4-B gathers from x, 0 = prep's bt1
#endif
#ifndef MOEL_TAILU
#define MOEL_TAILU 132   // the last MOEL_TAILU units of each GEMM are split into MOEL_PIECES K pieces
#endif
#ifndef MOEL_PIECES
#define MOEL_PIECES 4
#endif
constexpr int TAILU = MOEL_TAILU, PIECES = MOEL_PIECES;
#ifndef MOEL_TAIL1
#define MOEL_TAIL1 0   // split GEMM1 tail units too (fixup by the publisher warp: slow, off by default)
#endif
constexpr int NPQ = 8;           // publish slots (GEMM1 piece fixups / done1 publishes)
#ifndef MOEL_ITQ
#define MOEL_ITQ 2
#endif
constexpr int ITQ = MOEL_ITQ;    // fused kernel: items claimed ahead of the poster
#ifndef MOEL_MMA_SMALL
#define MOEL_MMA_SMALL 1   // mma.sync for tiles of <= 16 tokens
#endif

// ---------------------------------------------------------------- PTX helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  uint32_t a = smem_u32(b);
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ bool mbar_test(uint64_t* b, uint32_t parity) {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return r != 0;
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// keep the compiler from moving accumulator accesses across the asynchronous wgmma window
template <int K> __device__ __forceinline__ void fence_acc(float (&d)[K]) {
#pragma unroll
  for (int i = 0; i < K; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// smem matrix descriptor: K-major, no swizzle, LBO 128 B (along K), SBO 2048 B (along N)
__device__ __forceinline__ uint64_t b_desc(uint32_t saddr) {
  return (uint64_t)(((saddr & 0x3FFFF) >> 4) | ((128 >> 4) << 16)) | ((uint64_t)(2048 >> 4) << 32);
}

// ---------------------------------------------------------------- dequant (moe_layout_s1.cuh bit layout)
// {s_lo, s_hi} e4m3 bytes (low 16 bits of v) -> bf16x2 {s_lo, s_hi} * 2^118 (exact; 0 stays 0)
__device__ __forceinline__ uint32_t scale2(uint32_t v) {
  uint32_t hs;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(hs) : "r"(v));
  uint32_t b = (hs >> 3) & 0x0FFF0FFFu;  // s * 2^-112 as bf16
  b = mul_bf16x2(b, 0x7F007F00u);         // * 2^127
  return mul_bf16x2(b, 0x73007300u);      // * 2^103
}
// 8 codes (one word) -> the 4 A-fragment registers, scaled: s0 = {s_g, s_g}, s1 = {s_g8, s_g8}
__device__ __forceinline__ void deq_word(uint32_t q, uint32_t s0, uint32_t s1, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
#if MOEL_DEQ_IMAD
  // shifts as IMAD (fmaheavy) instead of SHF (ALU): q << k = q * 2^k, q >> k = umulhi(q, 2^(32 - k))
  a[0] = mul_bf16x2(q & M, s0);
  a[1] = mul_bf16x2((q * 16u) & M, s1);
  a[2] = mul_bf16x2(((q * 1024u) | __umulhi(q, 1024u)) & M, s0);
  a[3] = mul_bf16x2(((q * 64u) & 0x80C080C0u) | (__umulhi(q, 0x40000000u) & 0x01000100u), s1);
#else
  a[0] = mul_bf16x2(q & M, s0);
  a[1] = mul_bf16x2((q << 4) & M, s1);
  a[2] = mul_bf16x2(__funnelshift_l(q, q, 10) & M, s0);
  a[3] = mul_bf16x2(((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u), s1);
#endif
}
// layout v2 (dequant agent, dq/moe_dq_s1.cuh): XOR-encoded a3, bit-permuted scale word, broadcast by HMUL2 operand halves
__device__ __forceinline__ uint32_t mul_lo2(uint32_t a, uint32_t s) {  // a * {lo(s), lo(s)}
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t mul_hi2(uint32_t a, uint32_t s) {  // a * {hi(s), hi(s)}
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ void deq_word_v2(uint32_t w, uint32_t bs, uint32_t (&r)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  r[0] = mul_lo2(w & M, bs);
  r[1] = mul_hi2((w << 4) & M, bs);
  r[2] = mul_lo2(__funnelshift_l(w, w, 10) & M, bs);
  r[3] = mul_hi2(((w << 6) ^ (w >> 2)) & M, bs);
}
// {s(row g), s(row g + 8)} * 2^118 as bf16x2 for sub-chunk sc, from the lane's scale word
__device__ __forceinline__ uint32_t sub_scales(uint32_t sw, int sc) {
#if MOEL_LAYOUT == 2
  const uint32_t x = (sc ? __funnelshift_l(sw, sw, 8) : sw) & 0x07F007F0u;   // {s, s'} * 2^-120
  return mul_bf16x2(mul_bf16x2(x, 0x7F007F00u), 0x77007700u);               // * 2^127 * 2^111
#else
  return scale2(sc ? (sw >> 16) : sw);
#endif
}
// the 4 code words of a sub-chunk -> 4 k-steps x 4 A registers
__device__ __forceinline__ void deq4(const uint4 q, uint32_t bs, uint32_t (&a)[4][4]) {
#if MOEL_LAYOUT == 2
  deq_word_v2(q.x, bs, a[0]); deq_word_v2(q.y, bs, a[1]); deq_word_v2(q.z, bs, a[2]); deq_word_v2(q.w, bs, a[3]);
#else
  const uint32_t s0 = __byte_perm(bs, 0, 0x1010), s1 = __byte_perm(bs, 0, 0x3232);
  deq_word(q.x, s0, s1, a[0]); deq_word(q.y, s0, s1, a[1]); deq_word(q.z, s0, s1, a[2]); deq_word(q.w, s0, s1, a[3]);
#endif
}
// byte offset of the lane's sub-chunk 0 / 1 words inside its warp's 1,024-B codes block (v2: halves swapped for odd g)
__device__ __forceinline__ int code_off(int lane, int sc) {
#if MOEL_LAYOUT == 2
  return lane * 32 + 16 * (sc ^ ((lane >> 2) & 1));
#else
  return lane * 32 + 16 * sc;
#endif
}
// one sub-chunk (64 K = 4 k-steps) of one warp: dequant 4 words, then 4 wgmma on B k-steps 4 sc .. 4 sc + 3
template <int NT>
__device__ __forceinline__ void sub_mma(const uint4 q, uint32_t sw, uint64_t desc0, int sc,
                                        float (&acc)[4 * NT]) {
  uint32_t a[4][4];
  deq4(q, sub_scales(sw, sc), a);
  wg_fence();
  fence_acc(acc);
#pragma unroll
  for (int s = 0; s < 4; s++) WG<NT>::mma(acc, a[s][0], a[s][1], a[s][2], a[s][3], desc0 + (uint64_t)((4 * sc + s) * 16));
  wg_commit();
  fence_acc(acc);
}

// ---------------------------------------------------------------- token tiles
#ifndef MOEL_MAXW
#define MOEL_MAXW 96   // widest per-warpgroup token width (64 or 96; WSET 2: 72 or 96)
#endif
#ifndef MOEL_DRAIN
#define MOEL_DRAIN 1
#endif
// per-warpgroup token width W (multiple of 8) of n <= MOEL_MAXW tokens
#ifndef MOEL_WSET
#define MOEL_WSET 0   // 0: W = 8, 16, ..., 64, 80, 96;  1: W = 8, 16 (mma.sync), 32, 64, 96 (wgmma)
#endif                // 2: W = 8, 16 (mma.sync), 24, 48, 72, 96 (one wgmma width n24, 1-4 accumulators)
__host__ __device__ __forceinline__ int round_w(int n) {
#if MOEL_WSET == 2
  return (MOEL_MMA_SMALL && n <= 16) ? ((n + 7) & ~7) : (n + 23) / 24 * 24;
#elif MOEL_WSET == 1
  return n <= 16 ? ((n + 7) & ~7) : n <= 32 ? 32 : n <= 64 ? 64 : 96;
#else
#if MOEL_WSET == 3
  return n <= 32 ? ((n + 7) & ~7) : n <= 48 ? 48 : n <= 64 ? 64 : n <= 80 ? 80 : 96;
#else
  return n <= 64 ? ((n + 7) & ~7) : n <= 80 ? 80 : 96;
#endif
#endif
}
// tile of sz <= 256 tokens -> cfg = G | W << 8: G token groups of W tokens (G warpgroups share a row group)
__host__ __device__ __forceinline__ int tile_cfg(int sz) {
  return sz <= MOEL_MAXW ? (1 | round_w(sz) << 8) : sz <= 2 * MOEL_MAXW ? (2 | round_w((sz + 1) / 2) << 8)
                                                                          : (4 | round_w((sz + 3) / 4) << 8);
}
__host__ __device__ __forceinline__ int cfg_G(int c) { return c & 0xFF; }
__host__ __device__ __forceinline__ int cfg_W(int c) { return c >> 8; }
__host__ __device__ __forceinline__ int cfg_np(int c) { return cfg_G(c) * cfg_W(c); }
// modelled SM cycles per weight stage (shared pipe: 32 wgmma + HMUL2; dequant floor ~850), for the LPT order only
__host__ __device__ __forceinline__ int tile_cost(int c) {
  const int w = cfg_W(c) / 2, mma = 32 * (w > 13 ? w : 13) + 288;
  return cfg_G(c) * (mma > 850 ? mma : 850);
}

// B layout in global (x tiles in bt1, inter tiles in bt2): tile with first B row brow and Np rows holds its 32 stage
// images contiguously (Np x 256 B each). Byte offset of (tile row n, physical k):
__device__ __forceinline__ size_t bt_off(int brow, int Np, int n, int k) {
  const int ks = k >> 7, kk = k & 127;
  const int sc = kk >> 6, t = (kk >> 4) & 3, sl = (kk >> 2) & 3, m = kk & 3;
  const int S = 4 * sc + sl, c = m >> 1, i = 2 * t + (m & 1);
  return ((size_t)brow * NKS + (size_t)ks * Np) * 256 + (n >> 3) * 2048 + S * 256 + c * 128 + (n & 7) * 16 + i * 2;
}
// 8 consecutive bf16 (physical k0 .. k0+7, k0 % 8 == 0) of tile row n: four 4-byte stores
__device__ __forceinline__ void bt_store8(uint8_t* bt, int brow, int Np, int n, int k0, uint4 v) {
  *(uint32_t*)(bt + bt_off(brow, Np, n, k0 + 0)) = v.x;
  *(uint32_t*)(bt + bt_off(brow, Np, n, k0 + 2)) = v.y;
  *(uint32_t*)(bt + bt_off(brow, Np, n, k0 + 4)) = v.z;
  *(uint32_t*)(bt + bt_off(brow, Np, n, k0 + 6)) = v.w;
}

struct Meta {                    // written by prep (CTA 0)
  int ntiles, pad0;
  int ctr[2];                    // work counters of the two GEMMs (zeroed by prep)
  int t_e[MAXT], t_r0[MAXT], t_n[MAXT], t_cfg[MAXT], t_brow[MAXT];  // per tile: expert, first pair, tokens, cfg, B row
  int ord[MAXT];                 // tiles by descending cost
  int up1[MAXT + 1], up2[MAXT + 1];  // unit prefix over ord (GEMM1 / GEMM2)
  // fused kernel hand-offs (zeroed by prep every call)
  int done1[MAXT];               // GEMM1 units of the tile whose inter is published
  int ctr2[MAXT];                // GEMM2 items of the tile claimed
  int ctr1;                      // GEMM1 items claimed
  int bt1_ready;                 // EARLY: CTAs whose share of the x gather into bt1 is published
};
constexpr int META_BYTES = 8192;
static_assert(sizeof(Meta) <= META_BYTES, "meta");

// ---------------------------------------------------------------- prep: routing + tiles + gather of x
// Every CTA computes the same deterministic routing (pairs ordered by expert, then entry index t*8+j); CTA 0
// publishes meta / slot_pair, and CTA b gathers the x rows of pairs p = b, b + G, ... 1024 threads.
__global__ void __launch_bounds__(1024) prep_kernel(const int* __restrict__ ids, int T, int local_start,
                                                    const int* __restrict__ d_local_start, int E,
                                                    Meta* __restrict__ meta, int* __restrict__ slot_pair,
                                                    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ bt1) {
  __shared__ int cnt[MAXE], off[MAXE + 1], base[MAXE], tp[MAXE + 1], tsz[MAXE], ecfg[MAXE], ebrow[MAXE];
  __shared__ int wc[32][MAXE];
  __shared__ int lst_t[256], lst_o[256];   // this CTA's pairs: token, bt1 byte offset of the row's stage-0 core
  __shared__ int s_rank[MAXT], s_tcfg[MAXT], s_w[4][2];
  __shared__ int nl;
#if MOEL_PROF
  if (threadIdx.x == 0) { for (int i = 0; i < 40; i++) MOEL_STAMP(2, i, 0); MOEL_STAMP(2, 0, gtime()); }
#endif
  pdl_wait();      // inputs complete; only then may the dependent (which reads them in its prologue) launch
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (d_local_start) local_start = *d_local_start;
  if (tid < MAXE) { cnt[tid] = 0; base[tid] = 0; }
  if (tid == 0) nl = 0;
  __syncthreads();
  const int n = T * TOPK;
  for (int i = tid; i < n; i += blockDim.x) {
    const int l = ids[i] - local_start;
    if (l >= 0 && l < E) atomicAdd(&cnt[l], 1);
  }
  __syncthreads();
#if MOEL_PROF
  if (tid == 0) MOEL_STAMP(2, 1, gtime());
#endif
  if (warp == 0) {  // per-expert tiling and prefix sums, one lane per expert
    const int ne = cnt[lane], nt = (ne + 255) >> 8, sz = nt ? (ne + nt - 1) / nt : 0;
    const int c = sz ? tile_cfg(sz) : 0, rows = nt * cfg_np(c);
    int a = ne, b = nt, r = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, a, o), b2 = __shfl_up_sync(0xffffffffu, b, o), r2 = __shfl_up_sync(0xffffffffu, r, o);
      if (lane >= o) { a += a2; b += b2; r += r2; }
    }
    off[lane] = a - ne; tp[lane] = b - nt; tsz[lane] = sz; ecfg[lane] = c; ebrow[lane] = r - rows;
    if (lane == 31) { off[MAXE] = a; tp[MAXE] = b; }
  }
  __syncthreads();
  const int ntl = tp[MAXE];
  if (blockIdx.x == 0) {
    for (int ti = tid; ti < ntl; ti += blockDim.x) {
      int e = 0;
      while (tp[e + 1] <= ti) e++;
      const int tc = ti - tp[e], c = ecfg[e], cost = tile_cost(c);
      meta->t_e[ti] = e; meta->t_r0[ti] = off[e] + tc * tsz[e]; meta->t_n[ti] = min(tsz[e], cnt[e] - tc * tsz[e]);
      meta->t_cfg[ti] = c; meta->t_brow[ti] = ebrow[e] + tc * cfg_np(c);
      s_tcfg[ti] = c;
      int rank = 0;  // descending cost, ties by tile index
      for (int e2 = 0; e2 < MAXE; e2++) {
        const int n2 = tp[e2 + 1] - tp[e2];
        if (!n2) continue;
        const int c2 = tile_cost(ecfg[e2]);
        if (c2 > cost) rank += n2;
        else if (c2 == cost) rank += max(0, min(ti, tp[e2 + 1]) - tp[e2]);
      }
      s_rank[rank] = ti;
    }
    __syncthreads();
    // unit prefix over the LPT order (block scan over <= 128 tiles, warps 0-3)
    int g1 = 0;
    if (tid < MAXT) {
      const int k = tid;
      const int G = k < ntl ? cfg_G(s_tcfg[s_rank[k]]) : 0;
      int v = G;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int v2 = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += v2; }
      if (lane == 31) s_w[warp][0] = v;
      g1 = v - G;
    }
    __syncthreads();
    if (tid < MAXT) {
      const int k = tid;
      int pre = 0;
      for (int w = 0; w < warp; w++) pre += s_w[w][0];
      const int ex = pre + g1;   // exclusive prefix of G
      if (k < ntl) { meta->ord[k] = s_rank[k]; meta->up1[k] = 32 * ex; meta->up2[k] = 16 * ex; }
      if (k == ntl) { meta->up1[k] = 32 * ex; meta->up2[k] = 16 * ex; meta->ntiles = ntl; meta->ctr[0] = 0; meta->ctr[1] = 0; }
    }
    if (ntl == MAXT && tid == 0) {
      int tot = 0;
      for (int w = 0; w < 4; w++) tot += s_w[w][0];
      meta->up1[MAXT] = 32 * tot; meta->up2[MAXT] = 16 * tot; meta->ntiles = ntl; meta->ctr[0] = 0; meta->ctr[1] = 0;
    }
    // (the fused kernels' counters are zeroed by combine: a fused kernel may already be running here)
  }
#if MOEL_PROF
  if (tid == 0) MOEL_STAMP(2, 2, gtime());
#endif
  const unsigned lt = (1u << lane) - 1;
  for (int c0 = 0; c0 < n; c0 += 1024) {
    const int i = c0 + tid;
    int l = -1;
    if (i < n) { l = ids[i] - local_start; if (l < 0 || l >= E) l = -1; }
    const unsigned m = __match_any_sync(0xffffffffu, l);
    if (tid < 32 * MAXE) ((int*)wc)[tid] = 0;
    __syncthreads();
    if (l >= 0 && (m & lt) == 0) wc[warp][l] = __popc(m);
    __syncthreads();
    if (tid < MAXE) {
      int sacc = base[tid];
      for (int w = 0; w < 32; w++) { const int v = wc[w][tid]; wc[w][tid] = sacc; sacc += v; }
      base[tid] = sacc;
    }
    __syncthreads();
    if (i < n) {
      int p = -1;
      if (l >= 0) {
        p = off[l] + wc[warp][l] + __popc(m & lt);
        // CTA 0 also builds the tile tables: give the gather to the other CTAs
        if (gridDim.x == 1 || 1 + p % (gridDim.x - 1) == blockIdx.x) {
          const int k = atomicAdd(&nl, 1);
          if (k < 256) {
            const int q = p - off[l], tc = q / tsz[l], r = q - tc * tsz[l], Np = cfg_np(ecfg[l]);
            lst_t[k] = i / TOPK;
            lst_o[k] = (ebrow[l] + tc * Np) * (NKS * 256) + (r >> 3) * 2048 + (r & 7) * 16;  // + ks Np 256 + ...
            lst_t[k] |= Np << 16;
          }
        }
      }
      if (blockIdx.x == 0) slot_pair[i] = p;
    }
    __syncthreads();
  }
#if MOEL_PROF
  if (tid == 0) MOEL_STAMP(2, 3, gtime());
#endif
  // gather this CTA's pairs: 512 uint4 (8 k) per row, four 4-byte stores each into the B layout
  const int cntl = min(nl, 256);
  for (int q = tid; q < cntl * 512; q += blockDim.x) {
    const int k = q >> 9, u = q & 511;
    const int tok = lst_t[k] & 0xFFFF, Np = lst_t[k] >> 16;
    const uint4 v = ((const uint4*)(x + (size_t)tok * H))[u];
    const int ks = u >> 4, kk = (u & 15) * 8, sc = kk >> 6, t = (kk >> 4) & 3, sl = (kk >> 2) & 3;
    uint8_t* d = bt1 + (size_t)lst_o[k] + (size_t)ks * Np * 256 + (4 * sc + sl) * 256 + 4 * t;
    *(uint32_t*)(d) = v.x;          // k0, k0+1   (S,     c 0)
    *(uint32_t*)(d + 128) = v.y;    // k0+2, k0+3 (S,     c 1)
    *(uint32_t*)(d + 256) = v.z;    // k0+4, k0+5 (S + 1, c 0)
    *(uint32_t*)(d + 384) = v.w;    // k0+6, k0+7 (S + 1, c 1)
  }
#if MOEL_PROF
  __syncthreads();
  if (tid == 0) MOEL_STAMP(2, 4, gtime());
#endif
}

// ---------------------------------------------------------------- persistent GEMM
struct Desc { int woff, boff, info, pad; };     // info: tile | unit << 8; < 0 = stop
struct Tabs { int e[MAXT], r0[MAXT], n[MAXT], cfg[MAXT], brow[MAXT], ord[MAXT], up[MAXT + 1], pos[MAXT]; };

// epilogue of one unit: acc = 16 rows (image warp slice ws) x W tokens (token group tg) in the mma / wgmma C layout
// epilogue of one n8 tile j of a unit (4 accumulator values of this lane), out of line so the per-variant code stays
// small (I-fetch after the judge's L2 flush is paid per distinct instruction)
#ifndef MOEL_EPI_CALL
#define MOEL_EPI_CALL 0   // 1: epilogue tiles out of line (smaller SASS; measured 2-3% slower)
#endif
#if MOEL_EPI_CALL
__device__ __noinline__
#else
__device__ __forceinline__
#endif
void epi_tile(int phase, int ti, int u, int G, int tg, int ws, int j, int W, const Tabs& tb,
                                      const float* __restrict__ gs, uint8_t* __restrict__ bt2, float* __restrict__ y,
                                      int lane, bool piece, float v0, float v1, float v2, float v3) {
  if (8 * j >= W) return;
  const int g = lane >> 2, t = lane & 3, Np = G * W;
  const int e = tb.e[ti], ntok = tb.n[ti];
  const float scl = gs[e] * 256.f;
  const int rb = u / G, part = u % G;
  const int wglob = (16 / G) * part + ws;   // warp slice of the 256-row image block
  const float v[4] = {v0, v1, v2, v3};
  if (phase == 1 && !piece) {
    const int f = 128 * rb + 8 * wglob + g, brow = tb.brow[ti];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int nn = tg * W + 8 * j + 2 * t + h;
      if (nn < ntok) {
        const float gv = v[h] * scl, uv = v[2 + h] * scl;
        *(__nv_bfloat16*)(bt2 + bt_off(brow, Np, nn, f)) = __float2bfloat16_rn(__fdividef(gv, 1.f + __expf(-gv)) * uv);
      }
    }
  } else {  // GEMM2: y (fp32 red); GEMM1 K piece of a split unit: fp32 partial of h for the fixup
    const int row = 256 * rb + 16 * wglob + g, pbase = tb.r0[ti], ld = phase == 1 ? 2 * I : H;
#pragma unroll
    for (int h = 0; h < 4; h++) {
      const int nn = tg * W + 8 * j + 2 * t + (h & 1);
      if (nn < ntok) red_add(y + (size_t)(pbase + nn) * ld + row + 8 * (h >> 1), v[h] * scl);
    }
  }
}
// epilogue of one unit: acc = 16 rows (image warp slice ws) x NT n8 tiles (token group tg) in the mma / wgmma C layout;
// only the first W / 8 tiles are valid (W = this token group's width)
template <int NT>
__device__ __forceinline__ void epilogue(const float* acc, int phase, int ti, int u, int G, int tg, int ws, const Tabs& tb,
                                         const float* __restrict__ gs, uint8_t* __restrict__ bt2,
                                         float* __restrict__ y, int lane, bool piece, int W = 8 * NT) {
#if MOEL_EPI_CALL
#pragma unroll
  for (int j = 0; j < NT; j++)
    epi_tile(phase, ti, u, G, tg, ws, j, W, tb, gs, bt2, y, lane, piece, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2],
             acc[4 * j + 3]);
#else
  const int g = lane >> 2, t = lane & 3, Np = G * W;
  const int e = tb.e[ti], ntok = tb.n[ti];
  const float scl = gs[e] * 256.f;
  const int rb = u / G, part = u % G;
  const int wglob = (16 / G) * part + ws;   // warp slice of the 256-row image block
  if (phase == 1 && !piece) {
    const int f = 128 * rb + 8 * wglob + g, brow = tb.brow[ti];
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int nn = tg * W + 8 * j + 2 * t + h;
        if (8 * j < W && nn < ntok) {
          const float gv = acc[4 * j + h] * scl, uv = acc[4 * j + 2 + h] * scl;
          *(__nv_bfloat16*)(bt2 + bt_off(brow, Np, nn, f)) = __float2bfloat16_rn(__fdividef(gv, 1.f + __expf(-gv)) * uv);
        }
      }
    }
  } else {  // GEMM2: y (fp32 red); GEMM1 K piece of a split unit: fp32 partial of h for the fixup
    const int row = 256 * rb + 16 * wglob + g, pbase = tb.r0[ti], ld = phase == 1 ? 2 * I : H;
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const int nn = tg * W + 8 * j + 2 * t + (h & 1);
        if (8 * j < W && nn < ntok) red_add(y + (size_t)(pbase + nn) * ld + row + 8 * (h >> 1), acc[4 * j + h] * scl);
      }
    }
  }
#endif
}

// one work item with mma.sync m16n8k16 (G = 1, W = 8 NT <= 16: no wgmma 13-clk floor): warp w = rows 16w.., B fragments
// by ldmatrix from the wgmma B layout (4 core matrices = 2 k-steps x 2 k-halves per ldmatrix.x4)
template <int NT>
#ifndef MOEL_ACC2
#define MOEL_ACC2 0   // (1: measured 6% slower) mma.sync path: k-steps alternate between two accumulators (two HMMA chains; dequant agent)
#endif
__device__ __forceinline__ void mma_subchunk(const uint4 q, uint32_t sw, int sc, uint32_t ba, float* acc, float* acc2) {
  uint32_t a[4][4];
  deq4(q, sub_scales(sw, sc), a);
#pragma unroll
  for (int j = 0; j < NT; j++) {
    uint32_t b0[4], b1[4];
    ldsm_x4(ba + j * 2048, b0);         // k-steps 4 sc, 4 sc + 1
    ldsm_x4(ba + j * 2048 + 512, b1);   // k-steps 4 sc + 2, 4 sc + 3
    mma_bf16(acc + 4 * j, a[0][0], a[0][1], a[0][2], a[0][3], b0[0], b0[1]);
    mma_bf16(acc2 + 4 * j, a[1][0], a[1][1], a[1][2], a[1][3], b0[2], b0[3]);
    mma_bf16(acc + 4 * j, a[2][0], a[2][1], a[2][2], a[2][3], b1[0], b1[1]);
    mma_bf16(acc2 + 4 * j, a[3][0], a[3][1], a[3][2], a[3][3], b1[2], b1[3]);
  }
}
template <int NT>
__device__ __forceinline__ void consume_mma(int phase, const uint8_t* __restrict__ smem, uint64_t* full, uint64_t* empty,
                                            const Desc* desc, int& it, int ti, int u, int nks, bool piece,
                                            const Tabs& tb, const float* __restrict__ gs, uint8_t* __restrict__ bt2,
                                            float* __restrict__ y, int warp, int lane) {
  float acc[4 * NT], acc2[MOEL_ACC2 ? 4 * NT : 1];
#pragma unroll
  for (int i = 0; i < 4 * NT; i++) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < (MOEL_ACC2 ? 4 * NT : 1); i++) acc2[i] = 0.f;
  float* const accb = MOEL_ACC2 ? acc2 : acc;
  const int lo = warp * 1024 + lane * 32, so = 16384 + warp * 128 + lane * 4;
  const int lo0 = warp * 1024 + code_off(lane, 0), lo1 = warp * 1024 + code_off(lane, 1);
  const uint32_t lb = smem_u32(smem) + (lane & 7) * 16 + ((lane >> 3) & 1) * 128 + (lane >> 4) * 256;
  it = __shfl_sync(0xffffffffu, it, 0);
  int s = it % NSLOT;
  uint32_t ph = (it / NSLOT) & 1;
  // software pipeline: the next stage's barrier wait and word loads are issued between this stage's sub-chunks
  Desc dc = desc[s];
  uint4 q0 = *(const uint4*)(smem + dc.woff + lo0), q1 = *(const uint4*)(smem + dc.woff + lo1);
  uint32_t sb = *(const uint32_t*)(smem + dc.woff + so);
  int bo = dc.boff;
  for (int k = 0; k < nks; k++) {
    int sn = s + 1;
    uint32_t phn = ph;
    if (sn == NSLOT) { sn = 0; phn ^= 1; }
    if (MOEL_MODE != 1) mma_subchunk<NT>(q0, sb, 0, lb + bo, acc, accb);
    else acc[0] += __uint_as_float(q0.x ^ sb);
    uint4 n0 = q0, n1 = q1;
    uint32_t nsb = sb;
    int nbo = bo;
    if (k + 1 < nks) {
      mbar_wait(&full[sn], phn);
      const Desc dn = desc[sn];
      n0 = *(const uint4*)(smem + dn.woff + lo0); n1 = *(const uint4*)(smem + dn.woff + lo1);
      nsb = *(const uint32_t*)(smem + dn.woff + so);
      nbo = dn.boff;
    }
    if (MOEL_MODE != 1) mma_subchunk<NT>(q1, sb, 1, lb + bo + 1024, acc, accb);
    mbar_arrive(&empty[s]);
    q0 = n0; q1 = n1; sb = nsb; bo = nbo;
    s = sn; ph = phn;
  }
  it += nks;
  if (MOEL_ACC2) {
#pragma unroll
    for (int i = 0; i < 4 * NT; i++) acc[i] += acc2[i];
  }
  epilogue<NT>(acc, phase, ti, u, 1, 0, warp, tb, gs, bt2, y, lane, piece);
}

// one work item (unit or K piece, nks stages) of one consumer warp; `it` = running stage counter of the ring
constexpr int MAXACC = 48;  // accumulator registers of the widest variant (W = 96)
#ifndef MOEL_NOINL
#define MOEL_NOINL 0
#endif
template <int NT>
#if MOEL_NOINL
__device__ __noinline__
#else
__device__ __forceinline__
#endif
void consume_item(int phase, const uint8_t* __restrict__ smem, uint64_t* full, uint64_t* empty,
                                             const Desc* desc, int& it, int ti, int u, int nks, bool piece,
                                             const Tabs& tb,
                                             const float* __restrict__ gs, uint8_t* __restrict__ bt2,
                                             float* __restrict__ y, int warp, int lane, float (&accbuf)[MAXACC]) {
  constexpr int W = 8 * NT;
  // WD = wgmma groups left in flight: 1 overlaps this warpgroup's dequant with its own MMAs; wide tiles use 0
  // (fewer live A registers; the other warpgroups keep the tensor pipe busy)
#if MOEL_DRAIN
  constexpr int WD = 0;    // drain every batch: no A registers in flight across batches (avoids ptxas C7512)
  constexpr bool PF = false;
#else
  constexpr int WD = NT >= 8 ? 0 : 1;
#ifndef MOEL_PF_MAXNT
#define MOEL_PF_MAXNT 4
#endif
  constexpr bool PF = NT <= MOEL_PF_MAXNT;  // prefetch the next stage's words during this stage's first batch
#endif  // prefetch the next stage's words during this stage's first batch
  // every variant uses the same accumulator registers (a prefix of accbuf)
#ifndef MOEL_ACCBUF
#define MOEL_ACCBUF 0
#endif
#if MOEL_NOINL || !MOEL_ACCBUF
  float acc[4 * NT];
#else
  float (&acc)[4 * NT] = *reinterpret_cast<float (*)[4 * NT]>(&accbuf[0]);
#endif
  const int g = lane >> 2, t = lane & 3;
  const int G = cfg_G(tb.cfg[ti]), Np = G * W;
  const int wg = warp >> 2, rg = wg / G, tg = wg % G, ws = 4 * rg + (warp & 3);  // row group, token group, image warp
  const int lo = ws * 1024 + lane * 32, so = (16 / G) * 1024 + ws * 128 + lane * 4;
  const int lo0 = ws * 1024 + code_off(lane, 0), lo1 = ws * 1024 + code_off(lane, 1);
  const uint32_t sbase = smem_u32(smem) + tg * W * 256;  // this token group's first row group
#pragma unroll
  for (int i = 0; i < 4 * NT; i++) acc[i] = 0.f;
  it = __shfl_sync(0xffffffffu, it, 0);
  if (MOEL_MODE == 1) {
    int s1 = it % NSLOT; uint32_t ph1 = (it / NSLOT) & 1;
    for (int k = 0; k < nks; k++) {
      if (k) mbar_wait(&full[s1], ph1);
      acc[0] += __uint_as_float(*(const uint32_t*)(smem + desc[s1].woff + lo));
            mbar_arrive(&empty[s1]);
      if (++s1 == NSLOT) { s1 = 0; ph1 ^= 1; }
    }
    it += nks;
    epilogue<NT>(acc, phase, ti, u, G, tg, ws, tb, gs, bt2, y, lane, piece);
    return;
  }
  int s = it % NSLOT, prev = s;
  uint32_t ph = (it / NSLOT) & 1;
  // The next stage's full-barrier wait and word loads are issued after this stage's first wgmma batch, so their
  // latency overlaps this warpgroup's MMAs (the caller waited for the first stage).
  Desc dc = desc[s];
  uint4 q0 = *(const uint4*)(smem + dc.woff + lo0), q1 = *(const uint4*)(smem + dc.woff + lo1);
  uint32_t sb = *(const uint32_t*)(smem + dc.woff + so);
  int bb = dc.boff;
  for (int k = 0; k < nks; k++) {
    const uint64_t d0 = b_desc(__shfl_sync(0xffffffffu, sbase + bb, 0));  // warp-uniform: descriptor in a uniform register
    int sn = s + 1;
    uint32_t phn = ph;
    if (sn == NSLOT) { sn = 0; phn ^= 1; }
    uint4 n0 = q0, n1 = q1;
    uint32_t nsb = sb;
    int nbb = bb;
    sub_mma<NT>(q0, sb, d0, 0, acc);
    if (PF && k + 1 < nks) {
      mbar_wait(&full[sn], phn);
      const Desc dn = desc[sn];
      n0 = *(const uint4*)(smem + dn.woff + lo0); n1 = *(const uint4*)(smem + dn.woff + lo1);
      nsb = *(const uint32_t*)(smem + dn.woff + so);
      nbb = dn.boff;
    }
    wg_wait<WD>();                                    // the previous stage's wgmmas are done: release it
    if (k) mbar_arrive(&empty[prev]);
    sub_mma<NT>(q1, sb, d0, 1, acc);
    wg_wait<WD>();
    if (PF) { q0 = n0; q1 = n1; sb = nsb; bb = nbb; }
    prev = s; s = sn; ph = phn;
    if (!PF && k + 1 < nks) {
      mbar_wait(&full[s], ph);
      const Desc dn = desc[s];
      q0 = *(const uint4*)(smem + dn.woff + lo0); q1 = *(const uint4*)(smem + dn.woff + lo1);
      sb = *(const uint32_t*)(smem + dn.woff + so);
      bb = dn.boff;
    }
  }
  it += nks;
  wg_wait<0>();
  fence_acc(acc);
    mbar_arrive(&empty[prev]);
  epilogue<NT>(acc, phase, ti, u, G, tg, ws, tb, gs, bt2, y, lane, piece);
}

// one sub-chunk (64 K = 4 k-steps) with na <= 4 accumulators of 24 tokens (wgmma m64n24k16, one width in the kernel):
// the same A registers feed every accumulator, B subtile a starts at row group 3a (+ 3a x 2048 B)
template <int NA>
__device__ __forceinline__ void sub_mma_multi(const uint4 q, uint32_t sw, uint64_t desc0, int sc, float (&acc)[12 * NA]) {
  uint32_t a[4][4];
  deq4(q, sub_scales(sw, sc), a);
  wg_fence();
  fence_acc(acc);
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint64_t d = desc0 + (uint64_t)((4 * sc + s) * 16);
#pragma unroll
    for (int j = 0; j < NA; j++)
      WG<3>::mma(*reinterpret_cast<float (*)[12]>(&acc[12 * j]), a[s][0], a[s][1], a[s][2], a[s][3], d + 384 * j);
  }
  wg_commit();
  fence_acc(acc);
}
// one work item on wgmma RS with W = 24 NA tokens per token group (G token groups)
template <int NA>
__device__ __forceinline__ void consume_wg(int phase, const uint8_t* __restrict__ smem, uint64_t* full, uint64_t* empty,
                                           const Desc* desc, int& it, int ti, int u, int nks, bool piece, const Tabs& tb,
                                           const float* __restrict__ gs, uint8_t* __restrict__ bt2,
                                           float* __restrict__ y, int warp, int lane) {
  float acc[12 * NA];
  const int G = cfg_G(tb.cfg[ti]), W = 24 * NA;
  const int wg = warp >> 2, rg = wg / G, tg = wg % G, ws = 4 * rg + (warp & 3);
  const int lo = ws * 1024 + lane * 32, so = (16 / G) * 1024 + ws * 128 + lane * 4;
  const int lo0 = ws * 1024 + code_off(lane, 0), lo1 = ws * 1024 + code_off(lane, 1);
  const uint32_t sbase = smem_u32(smem) + tg * W * 256;
#pragma unroll
  for (int i = 0; i < 12 * NA; i++) acc[i] = 0.f;
  it = __shfl_sync(0xffffffffu, it, 0);
  int s = it % NSLOT, prev = s;
  uint32_t ph = (it / NSLOT) & 1;
  for (int k = 0; k < nks; k++) {
    if (k) mbar_wait(&full[s], ph);
    const Desc dc = desc[s];
    const uint4 q0 = *(const uint4*)(smem + dc.woff + lo0), q1 = *(const uint4*)(smem + dc.woff + lo1);
    const uint32_t sb = *(const uint32_t*)(smem + dc.woff + so);
    const uint64_t d0 = b_desc(__shfl_sync(0xffffffffu, sbase + dc.boff, 0));
    if (MOEL_MODE != 1) {
      sub_mma_multi<NA>(q0, sb, d0, 0, acc);
      wg_wait<0>();
      if (k) mbar_arrive(&empty[prev]);
      sub_mma_multi<NA>(q1, sb, d0, 1, acc);
#if MOEL_DRAIN
      wg_wait<0>();   // no A registers in flight across stages (ptxas C7512 workaround)
#endif
    } else {
      acc[0] += __uint_as_float(q0.x ^ sb);
      if (k) mbar_arrive(&empty[prev]);
    }
    prev = s;
    if (++s == NSLOT) { s = 0; ph ^= 1; }
  }
  it += nks;
  wg_wait<0>();
  fence_acc(acc);
    mbar_arrive(&empty[prev]);
  epilogue<3 * NA>(acc, phase, ti, u, G, tg, ws, tb, gs, bt2, y, lane, piece, W);
}

// dispatch one work item to the variant of its token width W
__device__ __forceinline__ void consume_any(int W, int phase, const uint8_t* __restrict__ smem, uint64_t* full,
                                            uint64_t* empty, const Desc* desc, int& it, int ti, int u, int nks,
                                            bool piece, const Tabs& tb, const float* __restrict__ gs,
                                            uint8_t* __restrict__ bt2, float* __restrict__ y, int warp, int lane,
                                            float (&accbuf)[MAXACC]) {
#define MOEL_ARGS phase, smem, full, empty, desc, it, ti, u, nks, piece, tb, gs, bt2, y, warp, lane
  switch (W) {
#define MOEL_CASE(NT) case 8 * NT: consume_item<NT>(MOEL_ARGS, accbuf); break;
#if MOEL_MMA_SMALL == 2   // W = 8 on mma.sync, W = 16 on wgmma RS m64n16k16
    case 8: consume_mma<1>(MOEL_ARGS); break;
    MOEL_CASE(2)
#elif MOEL_MMA_SMALL
    case 8: consume_mma<1>(MOEL_ARGS); break;
    case 16: consume_mma<2>(MOEL_ARGS); break;
#else
    MOEL_CASE(1) MOEL_CASE(2)
#endif
#if MOEL_WSET == 2
    case 24: consume_wg<1>(MOEL_ARGS); break;
    case 48: consume_wg<2>(MOEL_ARGS); break;
#if MOEL_MAXW > 72
    case 72: consume_wg<3>(MOEL_ARGS); break;
    default: consume_wg<4>(MOEL_ARGS); break;
#else
    default: consume_wg<3>(MOEL_ARGS); break;
#endif
#elif MOEL_WSET == 1
    MOEL_CASE(4) MOEL_CASE(8)
    default: consume_item<12>(MOEL_ARGS, accbuf); break;
#else
#if MOEL_WSET == 3
    MOEL_CASE(3) MOEL_CASE(4) MOEL_CASE(6) MOEL_CASE(8) MOEL_CASE(10)
    default: consume_item<12>(MOEL_ARGS, accbuf); break;
#else
    MOEL_CASE(3) MOEL_CASE(4) MOEL_CASE(5) MOEL_CASE(6) MOEL_CASE(7)
#endif
#if MOEL_WSET != 3 && MOEL_MAXW > 64
    MOEL_CASE(8) MOEL_CASE(10)
    default: consume_item<12>(MOEL_ARGS, accbuf); break;
#elif MOEL_WSET != 3
    default: consume_item<8>(MOEL_ARGS, accbuf); break;
#endif
#endif
#undef MOEL_CASE
  }
#undef MOEL_ARGS
}

// SwiGLU of a split GEMM1 unit from its fp32 h partials (all pieces arrived): one warp; h is zeroed for the next call
__device__ __forceinline__ void swiglu_fixup(int ti, int u, const Tabs& tb, float* __restrict__ hs,
                                             uint8_t* __restrict__ bt2, int lane) {
  const int c = tb.cfg[ti], G = cfg_G(c), Np = cfg_np(c), ntok = tb.n[ti], brow = tb.brow[ti], r0 = tb.r0[ti];
  const int rb = u / G, part = u % G, nfeat = 128 / G;
  for (int idx = lane; idx < nfeat * ntok; idx += 32) {
    const int fl = idx % nfeat, n = idx / nfeat;
    const int wglob = (16 / G) * part + (fl >> 3), g = fl & 7;
    float* hp = hs + (size_t)(r0 + n) * (2 * I) + 256 * rb + 16 * wglob + g;
    const float gv = __ldcg(hp), uv = __ldcg(hp + 8);
    hp[0] = 0.f; hp[8] = 0.f;
    *(__nv_bfloat16*)(bt2 + bt_off(brow, Np, n, 128 * rb + 8 * wglob + g)) = __float2bfloat16_rn(__fdividef(gv, 1.f + __expf(-gv)) * uv);
  }
}

// ---------------------------------------------------------------- copy issue
// One lane issues bulk copies at only ~1 per 640 clk (measured), so the producer lane allocates the
// arena and posts each stage's copies to NISS issuer warps (stage it -> issuer it % NISS) through iq[slot] + post[slot].
struct IssueEnt {
  const uint8_t* wsrc; const uint8_t* ssrc; const uint8_t* bsrc;  // weight codes (or the whole image), scales, B rows
  uint32_t dst; int cb, sbb, bbytes, flags;                         // flags: 1 = proxy fence before B, 2 = stop
};
constexpr int NISS = 2;
__device__ __forceinline__ void issuer_loop(int which, const IssueEnt* iq, uint64_t* post, uint64_t* full, bool need_pdl) {
  bool waited = !need_pdl;   // GEMM2 (separate kernels): B (= inter) only after the PDL wait for GEMM1
  constexpr int NP = NSLOT / NISS;
  int npend = 0;
  uint32_t pdst[NP]; const uint8_t* psrc[NP]; int pbytes[NP], pslot[NP];
  auto flush = [&]() {
    pdl_wait();
    for (int j = 0; j < npend; j++) bulk_g2s(pdst[j], psrc[j], pbytes[j], &full[pslot[j]]);
    npend = 0;
    waited = true;
  };
  for (int st = which;; st += NISS) {
    const int s = st % NSLOT;
    const uint32_t par = (st / NSLOT) & 1;
    if (!waited && npend > 0 && !mbar_test(&post[s], par)) flush();  // nothing more to prefetch now
    mbar_wait(&post[s], par);
    const IssueEnt e = iq[s];
    if (e.flags & 2) break;
    bulk_g2s(e.dst, e.wsrc, e.cb, &full[s]);
    if (e.sbb) bulk_g2s(e.dst + e.cb, e.ssrc, e.sbb, &full[s]);
    const uint32_t bdst = e.dst + e.cb + e.sbb;
    if (e.flags & 1) asm volatile("fence.proxy.async.global;" ::: "memory");
    if (waited) {
      bulk_g2s(bdst, e.bsrc, e.bbytes, &full[s]);
    } else {
      pdst[npend] = bdst; psrc[npend] = e.bsrc; pbytes[npend] = e.bbytes; pslot[npend] = s;
      if (++npend == NP) flush();
    }
  }
  if (!waited && npend) flush();
}
// post one stage's copies (producer lane)
__device__ __forceinline__ void post_stage(IssueEnt* iq, uint64_t* post, int s, uint32_t dst, const uint8_t* img, int G,
                                           int part, const uint8_t* bsrc, int bbytes, int flags) {
  IssueEnt e;
  if (G == 1) { e.wsrc = img; e.ssrc = nullptr; e.cb = WIMG; e.sbb = 0; }
  else {
    const int cb = moe_layout_s1::IMG_CODES / G;
    e.wsrc = img + part * cb; e.ssrc = img + moe_layout_s1::IMG_CODES + part * (cb / 8); e.cb = cb; e.sbb = cb / 8;
  }
  e.bsrc = bsrc; e.dst = dst; e.bbytes = bbytes; e.flags = flags;
  iq[s] = e;
  mbar_arrive(&post[s]);
}
__device__ __forceinline__ void post_stop(IssueEnt* iq, uint64_t* post, int s) {
  iq[s].flags = 2;
  mbar_arrive(&post[s]);
}

// fused kernel: each issuer has its own queue of 8 entries (iq / post + 8 which); the entry carries its stage slot
// (flags >> 8). A PAIR entry copies two consecutive stages of a G = 1 item with one weight copy and one B copy
// (the arena holds [W_k | W_k+1 | B_k | B_k+1]; full[slot k] expects both stages' bytes, full[slot k+1] is arrived by
// the poster: consumers wait for stage k first).
#ifndef MOEL_PAIR
#define MOEL_PAIR 1
#endif
// ready != nullptr (EARLY): the B rows (bt1) are complete only when *ready >= need (every CTA published its share of
// the x gather). Until then the weight copies go out at once and the B copies of entries nb .. n-1 wait; their queue
// entries stay valid (a stage is never released before its B lands, and the poster reuses an entry only after the
// stage of the entry 16 posts earlier was released).
__device__ __forceinline__ void issuerq_loop(const IssueEnt* iq, uint64_t* post, uint64_t* full, const int* ready = nullptr,
                                             int need = 0) {
  bool rdy = ready == nullptr;
  int nb = 0;
  auto poll = [&](int n) {
    if (ld_acquire(ready) < need) return;
    rdy = true;
#if MOEL_PROF
    MOEL_STAMP(2, 12 + (int)((threadIdx.x >> 5) - PW - 2) * 2, gtime());   // 12 / 14
#endif
    asm volatile("fence.proxy.async.global;" ::: "memory");   // generic-proxy gather stores -> bulk copies
    for (; nb < n; nb++) {
      const IssueEnt& d = iq[nb % 8];
      bulk_g2s(d.dst + d.cb + d.sbb, d.bsrc, d.bbytes, &full[d.flags >> 8]);
    }
  };
#if MOEL_PROF
  unsigned long long pwait = 0, t1 = gtime();
#endif
  for (int n = 0;; n++) {
    const int q = n % 8;
#if MOEL_PROF
    const unsigned long long tw = gtime();
    if (rdy && n) {
      mbar_wait(&post[q], (n / 8) & 1);
      pwait += gtime() - tw;
    } else
#endif
    if (rdy) mbar_wait(&post[q], (n / 8) & 1);
    else
      while (!mbar_test(&post[q], (n / 8) & 1))
        if (!rdy && nb < n) poll(n);
#if MOEL_PROF
    if (n == 0) MOEL_STAMP(2, 19 + (int)((threadIdx.x >> 5) - PW - 2), gtime());   // 19 / 20: first entry seen
#endif
    const IssueEnt e = iq[q];
    if (e.flags & 2) {   // stop: the deferred B copies still have to go out
#if MOEL_PROF
      { const int w = (int)((threadIdx.x >> 5) - PW - 2); MOEL_STAMP(2, 24 + 2 * w, pwait); MOEL_STAMP(2, 25 + 2 * w, gtime() - t1); }
#endif
      while (!rdy && nb < n) poll(n);
      break;
    }
    uint64_t* bar = &full[e.flags >> 8];
#if MOEL_PROF
    if (n == 0) MOEL_STAMP(2, 11 + (int)((threadIdx.x >> 5) - PW - 2) * 2, gtime());   // 11 / 13: first weight copy
#endif
    bulk_g2s(e.dst, e.wsrc, e.cb, bar);
    if (e.sbb) bulk_g2s(e.dst + e.cb, e.ssrc, e.sbb, bar);
    if (!rdy) poll(n);

    if (rdy) {
      if (e.flags & 1) asm volatile("fence.proxy.async.global;" ::: "memory");
      bulk_g2s(e.dst + e.cb + e.sbb, e.bsrc, e.bbytes, bar);
      nb = n + 1;
    }
  }
}

// PHASE 1: units of W13 (rows interleaved gate / up), out = inter in bt2;  PHASE 2: units of W2, out = y (fp32 red).
// The last TAILU units are split into PIECES K pieces: GEMM2 pieces red into y like whole units; GEMM1 pieces red into
// the fp32 scratch hs, and the publisher warp of the CTA that completes a unit's last piece applies SwiGLU
// (release: consumers' red -> epi mbarrier (release.cta) -> publisher fence.acq_rel.gpu + atomicAdd(ucnt); the last
// arriver fences again (acquire) before reading hs). The fence stalls only the publisher warp.
template <int PHASE>
__global__ void __launch_bounds__(NTHR, 1) gemm_kernel(Meta* __restrict__ meta, const uint8_t* __restrict__ bt,
                                                       const uint8_t* __restrict__ wpk, const float* __restrict__ gs,
                                                       uint8_t* __restrict__ bt2, float* __restrict__ y,
                                                       float* __restrict__ hs, int* __restrict__ ucnt) {
  constexpr int RB = PHASE == 1 ? 2 * I / 256 : H / 256;  // image row blocks per expert
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = (uint64_t*)(smem + ARENA);
  uint64_t* empty = full + NSLOT;
  Desc* desc = (Desc*)(empty + NSLOT);
  int* pst = (int*)(desc + NSLOT);  // producer: arena start of the stage in each slot
  uint64_t* epi = (uint64_t*)(pst + NSLOT);   // GEMM1 pieces: consumers -> publisher
  uint64_t* pubfree = epi + NPQ;              // publisher -> consumers (slot free again)
  int4* pq = (int4*)(pubfree + NPQ);          // producer -> publisher: (tile, unit, tail unit) of each piece, ring of 16
  volatile int* s_np = (volatile int*)(pq + 16);  // producer: number of GEMM1 pieces of this CTA (at its end)
  uint64_t* post = (uint64_t*)(pq + 17);         // producer -> issuers
  IssueEnt* iq = (IssueEnt*)(post + NSLOT);
  __shared__ Tabs tb;
  __shared__ int s_nt;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW * 32); }
    for (int q = 0; q < NPQ; q++) { mbar_init(&epi[q], NCW); mbar_init(&pubfree[q], 1); }
    for (int q = 0; q < NSLOT; q++) mbar_init(&post[q], 1);
    *s_np = -1;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // GEMM1 waits for prep here and only then lets GEMM2 launch, so GEMM2 may read prep's tables before its own wait.
#if MOEL_PROF
  if (threadIdx.x == 0) { MOEL_STAMP(PHASE, 0, gtime()); for (int i = 1; i < 40; i++) MOEL_STAMP(PHASE, i, 0); }
#endif
  if (PHASE == 1) { pdl_wait(); pdl_trigger(); } else { pdl_trigger(); }
  if (threadIdx.x == 0) s_nt = meta->ntiles;
  __syncthreads();
  const int ntl = s_nt;
  for (int i = threadIdx.x; i < ntl; i += blockDim.x) {
    tb.e[i] = meta->t_e[i]; tb.r0[i] = meta->t_r0[i]; tb.n[i] = meta->t_n[i]; tb.cfg[i] = meta->t_cfg[i];
    tb.brow[i] = meta->t_brow[i]; tb.ord[i] = meta->ord[i];
  }
  for (int i = threadIdx.x; i <= ntl; i += blockDim.x) tb.up[i] = PHASE == 1 ? meta->up1[i] : meta->up2[i];
  __syncthreads();
  constexpr int TAILP = (PHASE == 1 && !MOEL_TAIL1) ? 0 : TAILU;
  const int U = tb.up[ntl], tailu = U < TAILP ? U : TAILP, Uw = U - tailu;
  const int nitems = Uw + tailu * PIECES;
#if MOEL_PROF
  if (threadIdx.x == 0) MOEL_STAMP(PHASE, 1, gtime());
#endif
  if (nitems == 0) return;

  if (warp >= NCW) {
    // ------------------------------------------------ producer warpgroup (one lane works); registers given away
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (PHASE == 1 && MOEL_TAIL1 && warp == NCW + 1) {
      // ---------------------------------------------- publisher warp: SwiGLU fixups of split units
      for (int k = 0;; k++) {
        const int q = k % NPQ;
        const uint32_t par = (k / NPQ) & 1;
        bool ready = false;
        while (true) {
          if (mbar_test(&epi[q], par)) { ready = true; break; }
          const int np = *s_np;
          if (np >= 0 && k >= np) break;
          __nanosleep(256);
        }
        if (!ready) break;
        const int4 ent = pq[k % 16];
        int last = 0;
        if (lane == 0) {
          __threadfence();
          last = atomicAdd(&ucnt[ent.z], 1) == PIECES - 1;
          if (last) __threadfence();
        }
        last = __shfl_sync(0xffffffffu, last, 0);
        if (last) {
          swiglu_fixup(ent.x, ent.y, tb, hs, bt2, lane);
          if (lane == 0) ucnt[ent.z] = 0;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&pubfree[q]);
      }
    }
    if (MOEL_MODE != 2 && warp >= NCW + 2 && lane == 0) issuer_loop(warp - NCW - 2, iq, post, full, PHASE == 2);
    if (warp == NCW && lane == 0) {
      int npc = 0;  // GEMM1 pieces issued by this CTA
      int* ctr = &meta->ctr[PHASE - 1];
      int item = atomicAdd(ctr, 1);
#if MOEL_PROF
      int nprof = 0;
#endif
      int it = 0, rel = 0, head = 0, tail = 0;
      const uint32_t abase = smem_u32(smem);
      auto release_one = [&]() {  // wait for the oldest in-flight stage to be consumed
        mbar_wait(&empty[rel % NSLOT], (rel / NSLOT) & 1);
        rel++;
        tail = rel < it ? pst[rel % NSLOT] : head;
      };
      auto alloc = [&](int sz) -> int {
        while (true) {
          const int inflight = it - rel;
          if (inflight < NSLOT) {
            if (inflight == 0) return 0;
            if (head > tail) {
              if (head + sz <= ARENA) return head;
              if (sz <= tail) return 0;
            } else if (head < tail) {
              if (head + sz <= tail) return head;
            }
          }
          release_one();
        }
      };
      while (true) {
        const int next = item < nitems ? atomicAdd(ctr, 1) : nitems;  // prefetch the next item
        if (item >= nitems) {  // stop marker
          *s_np = npc;
          while (it + NISS - 1 - rel >= NSLOT) release_one();
          const int s = it % NSLOT;
          desc[s] = Desc{0, 0, -1, 0};
          mbar_arrive(&full[s]);
          if (MOEL_MODE != 2)
            for (int j = 0; j < NISS; j++) post_stop(iq, post, (it + j) % NSLOT);
          break;
        }
        int uidx, ks0, nk, pc;
        if (item < Uw) { uidx = item; ks0 = 0; nk = NKS; pc = 0; }
        else { const int j = item - Uw; uidx = Uw + j / PIECES; ks0 = (j % PIECES) * (NKS / PIECES); nk = NKS / PIECES; pc = 1; }
        int k = 0;
        while (tb.up[k + 1] <= uidx) k++;
        const int ti = tb.ord[k], u = uidx - tb.up[k];
        if (PHASE == 1 && pc) { pq[npc % 16] = make_int4(ti, u, uidx - Uw, 0); npc++; }
        const int e = tb.e[ti], c = tb.cfg[ti], G = cfg_G(c), Np = cfg_np(c);
        const int rb = u / G, part = u % G;
        const int wbytes = WIMG / G, bbytes = Np * 256, sz = wbytes + bbytes;
#if MOEL_PROF
        if (nprof < 32) MOEL_STAMP(PHASE, 6 + nprof, gtime() | ((unsigned long long)ti << 56));
        nprof++;
        MOEL_STAMP(PHASE, 5, nprof);
#endif
        const uint8_t* wsrc = wpk + ((size_t)e * RB + rb) * NKS * WIMG;
        const uint8_t* bsrc = bt + (size_t)tb.brow[ti] * NKS * 256;
        for (int ks = ks0; ks < ks0 + nk; ks++, it++) {
          const int off = alloc(sz), s = it % NSLOT;
          pst[s] = off;
          head = off + sz;
          desc[s] = Desc{off, off + wbytes, ti | u << 8 | nk << 16 | pc << 23, 0};
          if (MOEL_MODE == 2) { mbar_arrive(&full[s]); continue; }
          mbar_expect_tx(&full[s], sz);
          post_stage(iq, post, s, abase + off, wsrc + (size_t)ks * WIMG, G, part, bsrc + (size_t)ks * Np * 256, bbytes, 0);
        }
        item = next;
#if MOEL_PROF
        MOEL_STAMP(PHASE, 38, gtime());
#endif
      }
    }
    return;
  }

  // -------------------------------------------------- consumers (4 warpgroups)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  int it = 0, pk = 0;
  float accbuf[MAXACC];
  while (true) {
    const int s = it % NSLOT;
    mbar_wait(&full[s], (it / NSLOT) & 1);
    const Desc d = desc[s];
#if MOEL_PROF
    if (threadIdx.x == 0 && it == 0) MOEL_STAMP(PHASE, 3, gtime());
#endif
    if (d.info < 0) {
#if MOEL_PROF
      if (threadIdx.x == 0) MOEL_STAMP(PHASE, 4, gtime());
#endif
      break;
    }
    const int ti = d.info & 0xFF, u = (d.info >> 8) & 0xFF, nks = (d.info >> 16) & 0x3F;
    const bool piece = (d.info >> 23) & 1;
    consume_any(cfg_W(tb.cfg[ti]), PHASE, smem, full, empty, desc, it, ti, u, nks, piece, tb, gs, bt2, PHASE == 1 ? hs : y,
                warp, lane, accbuf);
    if (PHASE == 1 && piece) {  // hand the piece's h partial to the publisher warp
      __syncwarp();
      if (lane == 0) {
        if (pk >= NPQ) mbar_wait(&pubfree[pk % NPQ], ((pk / NPQ) - 1) & 1);
        mbar_arrive(&epi[pk % NPQ]);
      }
      pk++;
    }
  }
}

// ---------------------------------------------------------------- fused persistent GEMM1 + GEMM2
// One kernel streams both GEMMs. Work items: GEMM1 units (claimed from meta->ctr1 in LPT order) and GEMM2 items (S2
// K pieces of each W2 unit, claimed per tile from meta->ctr2[tile] once the tile's GEMM1 is complete). The producer
// warp prefers ready GEMM2 work of the costliest tile, else the next GEMM1 unit, else waits; it stops when every
// GEMM2 item is claimed. GEMM1 completion is published per unit by the publisher warp (consumers' inter stores ->
// epi mbarrier (release.cta) -> fence.acq_rel.gpu + atomicAdd(done1[tile])); the producer that claims GEMM2 work
// re-reads done1 with ld.acquire.gpu and issues fence.proxy.async.global before its bulk copies of inter.
// Progress: a CTA waits only for GEMM1 units already claimed by running CTAs.
#ifndef MOEL_S2
#define MOEL_S2 4
#endif
constexpr int S2 = MOEL_S2;
#ifndef MOEL_S2SMALL
#define MOEL_S2SMALL 4   // finer GEMM2 pieces (8: measured 3% slower) for the cheap (W <= 16) tiles: they are the last of the call (LPT)
#endif
#ifndef MOEL_NLAST
#define MOEL_NLAST 2     // the last MOEL_NLAST tiles of the LPT order (their GEMM2 ends the call) get MOEL_S2LAST pieces
#endif
#ifndef MOEL_S2LAST
#define MOEL_S2LAST 8
#endif
__device__ __forceinline__ int s2_of(int cfg) { return cfg_W(cfg) <= 16 ? MOEL_S2SMALL : S2; }
__device__ __forceinline__ int s2_at(const Tabs& tb, int ntl, int ti) {
  return tb.pos[ti] >= ntl - MOEL_NLAST ? MOEL_S2LAST : s2_of(tb.cfg[ti]);
}
// LEAN posting (fused kernel): the poster lane only allocates the arena and posts 8-byte entries {offset, slot,
// stages, k-step, item record}; the issuer warps write the descriptors, arm the full barriers (expect_tx) and issue the
// copies from a per-item record (ring of 32: an item's record is reused only 32 items later, when at most 16 stages
// are in flight, so every stage of that item has landed). The poster shares its SM sub-partition with 4 consumer
// warps, so its per-stage instruction count bounds the stage rate.
struct ItemRec {
  const uint8_t* w;    // weight codes (G = 1: the whole image) of k-step 0 of the unit
  const uint8_t* sc;   // scales of k-step 0 (G > 1)
  const uint8_t* b;    // B rows of k-step 0
  int cb, sbb, bbytes, info, flags, wbytes;   // copy sizes, desc info, 1 = GEMM2 (proxy fence before B), cb + sbb
};
constexpr int NIREC = 32;
__device__ __forceinline__ void issuer_lean(const uint2* iq, uint64_t* post, uint64_t* full, Desc* desc,
                                            const ItemRec* irec, uint32_t abase, const int* ready, int need) {
  bool rdy = ready == nullptr;
  int nb = 0;
  auto bcopy = [&](uint2 e) {   // the B copy of entry e
    const int off = e.x & 0x3FFFF, s = (e.x >> 18) & 15, nst = 1 + ((e.x >> 22) & 1), ks = e.y & 0xFF;
    const ItemRec& r = irec[e.y >> 8];
    if (r.flags & 1) asm volatile("fence.proxy.async.global;" ::: "memory");
    bulk_g2s(abase + off + nst * r.wbytes, r.b + (size_t)ks * r.bbytes, nst * r.bbytes, &full[s]);
  };
  auto poll = [&](int n) {
    if (ld_acquire(ready) < need) return;
    rdy = true;
    asm volatile("fence.proxy.async.global;" ::: "memory");   // generic-proxy gather stores -> bulk copies
    for (; nb < n; nb++) bcopy(iq[nb % 8]);
  };
#if MOEL_PROF
  unsigned long long pwait = 0, c1 = 0;
#endif
  for (int n = 0;; n++) {
    const int q = n % 8;
#if MOEL_PROF
    const unsigned long long cw = clock64();
    if (n == 1) c1 = cw;
#endif
    if (rdy) mbar_wait(&post[q], (n / 8) & 1);
    else
      while (!mbar_test(&post[q], (n / 8) & 1))
        if (!rdy && nb < n) poll(n);
#if MOEL_PROF
    if (n >= 1) pwait += clock64() - cw;
#endif
    const uint2 e = iq[q];
    if ((e.x >> 23) & 1) {   // stop: the deferred B copies still have to go out
#if MOEL_PROF
      { const int w = (int)((threadIdx.x >> 5) - PW - 2); MOEL_STAMP(2, 24 + 2 * w, pwait); MOEL_STAMP(2, 25 + 2 * w, clock64() - c1); }
#endif
      while (!rdy && nb < n) poll(n);
      break;
    }
    const int off = e.x & 0x3FFFF, s = (e.x >> 18) & 15, nst = 1 + ((e.x >> 22) & 1), ks = e.y & 0xFF;
    const ItemRec& r = irec[e.y >> 8];
    const int s1 = (s + 1) % NSLOT;
    desc[s] = Desc{off, off + nst * r.wbytes, r.info, 0};
    if (nst == 2) desc[s1] = Desc{off + r.wbytes, off + 2 * r.wbytes + r.bbytes, r.info, 0};
    if (MOEL_MODE == 2) {
      mbar_arrive(&full[s]);
      if (nst == 2) mbar_arrive(&full[s1]);
      continue;
    }
    mbar_expect_tx(&full[s], nst * (r.wbytes + r.bbytes));
    if (nst == 2) mbar_arrive(&full[s1]);
    bulk_g2s(abase + off, r.w + (size_t)ks * WIMG, nst * r.cb, &full[s]);
    if (r.sbb) bulk_g2s(abase + off + r.cb, r.sc + (size_t)ks * WIMG, r.sbb, &full[s]);
    if (!rdy) poll(n);
    if (rdy) {
      bcopy(e);
      nb = n + 1;
    }
  }
}

// EARLY (no prep kernel): every CTA computes the routing tables itself (deterministic, as prep_kernel), CTA 0 writes
// slot_pair, and the consumer warps of CTA b gather the x rows of the pairs p with p % NCTA == b into bt1 before their
// first stage, then publish (bar + fence + atomicAdd bt1_ready). The issuers send weight copies at once and hold the
// B copies until bt1_ready == NCTA (ld.acquire + fence.proxy.async).
__global__ void __launch_bounds__(NTHR, 1) fused_kernel(Meta* __restrict__ meta, uint8_t* __restrict__ bt1,
                                                        const uint8_t* __restrict__ w13p, const uint8_t* __restrict__ w2p,
                                                        const float* __restrict__ gs13, const float* __restrict__ gs2,
                                                        uint8_t* __restrict__ bt2, float* __restrict__ y,
                                                        const int* __restrict__ ids, int T, int local_start,
                                                        const int* __restrict__ d_local_start, int E,
                                                        const __nv_bfloat16* __restrict__ x, int* __restrict__ slot_pair) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = (uint64_t*)(smem + ARENA);
  uint64_t* empty = full + NSLOT;
  Desc* desc = (Desc*)(empty + NSLOT);
  int* pst = (int*)(desc + NSLOT);
  uint64_t* epi = (uint64_t*)(pst + NSLOT);
  uint64_t* pubfree = epi + NPQ;
  int* pq = (int*)(pubfree + NPQ);               // producer -> publisher: tile of each GEMM1 unit, ring of 16
  volatile int* s_np = (volatile int*)(pq + 16); // producer: GEMM1 units issued by this CTA (at its end)
  uint64_t* post = (uint64_t*)(pq + 18);         // poster -> issuers
  IssueEnt* iq = (IssueEnt*)(post + NSLOT);
  uint64_t* itq_full = (uint64_t*)(iq + NSLOT);  // scheduler -> poster: claimed items, ring of ITQ
  uint64_t* itq_empty = itq_full + ITQ;
  int* itq = (int*)(itq_empty + ITQ);            // 3 ints per entry: kind, tile, index
  __shared__ Tabs tb;
  __shared__ int s_up2[MAXT + 1];
  __shared__ int s_nt;
#if MOEL_LEAN
  __shared__ ItemRec irec[NIREC];
  uint2* iq2 = (uint2*)iq;   // LEAN: 8-byte entries, issuer w uses iq2[8 w .. 8 w + 7]
#endif
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], NCW * 32); }
    for (int q = 0; q < NPQ; q++) { mbar_init(&epi[q], NCW); mbar_init(&pubfree[q], 1); }
    for (int q = 0; q < NSLOT; q++) mbar_init(&post[q], 1);
    for (int q = 0; q < ITQ; q++) { mbar_init(&itq_full[q], 1); mbar_init(&itq_empty[q], MOEL_NOPOST ? MOEL_NOPOST : 1); }
    *s_np = -1;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#if MOEL_PROF
  if (threadIdx.x == 0) { MOEL_STAMP(1, 0, gtime()); for (int i = 1; i < 40; i++) MOEL_STAMP(1, i, 0); }
#endif
#if MOEL_EARLY || !MOEL_WARM
  pdl_wait();
  pdl_trigger();
#endif
#if MOEL_EARLY
#if MOEL_PROF
  if (threadIdx.x == 0) { for (int i = 0; i < 40; i++) MOEL_STAMP(2, i, 0); MOEL_STAMP(2, 0, gtime()); }
#endif
  constexpr int NW = NTHR / 32, MAXL = 128;   // pairs gathered per CTA: <= 8192 / 132 < 64
  __shared__ int cnt[MAXE], off[MAXE + 1], base[MAXE], tp[MAXE + 1], tsz[MAXE], ecfg[MAXE], ebrow[MAXE];
  __shared__ int wc[NW][MAXE];
  __shared__ int s_rank[MAXT];
  __shared__ int lst_t[MAXL], lst_o[MAXL], s_nl;
  const int tid = threadIdx.x;
  if (d_local_start) local_start = *d_local_start;
  if (tid < MAXE) { cnt[tid] = 0; base[tid] = 0; }
  if (tid == 0) s_nl = 0;
  __syncthreads();
  const int nent = T * TOPK;
  for (int i = tid; i < nent; i += NTHR) {
    const int l = ids[i] - local_start;
    if (l >= 0 && l < E) atomicAdd(&cnt[l], 1);
  }
  __syncthreads();
#if MOEL_PROF
  if (threadIdx.x == 0) MOEL_STAMP(2, 1, gtime());
#endif
  if (warp == 0) {  // per-expert tiling and prefix sums, one lane per expert
    const int ne = cnt[lane], nt = (ne + 255) >> 8, sz = nt ? (ne + nt - 1) / nt : 0;
    const int c = sz ? tile_cfg(sz) : 0, rows = nt * cfg_np(c);
    int a = ne, b = nt, r = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, a, o), b2 = __shfl_up_sync(0xffffffffu, b, o), r2 = __shfl_up_sync(0xffffffffu, r, o);
      if (lane >= o) { a += a2; b += b2; r += r2; }
    }
    off[lane] = a - ne; tp[lane] = b - nt; tsz[lane] = sz; ecfg[lane] = c; ebrow[lane] = r - rows;
    if (lane == 31) { off[MAXE] = a; tp[MAXE] = b; }
  }
  __syncthreads();
  const int ntl = tp[MAXE];
  for (int ti = tid; ti < ntl; ti += NTHR) {
    int e = 0;
    while (tp[e + 1] <= ti) e++;
    const int tc = ti - tp[e], c = ecfg[e], cost = tile_cost(c);
    tb.e[ti] = e; tb.r0[ti] = off[e] + tc * tsz[e]; tb.n[ti] = min(tsz[e], cnt[e] - tc * tsz[e]);
    tb.cfg[ti] = c; tb.brow[ti] = ebrow[e] + tc * cfg_np(c);
    int rank = 0;  // descending cost, ties by tile index
    for (int e2 = 0; e2 < MAXE; e2++) {
      const int n2 = tp[e2 + 1] - tp[e2];
      if (!n2) continue;
      const int c2 = tile_cost(ecfg[e2]);
      if (c2 > cost) rank += n2;
      else if (c2 == cost) rank += max(0, min(ti, tp[e2 + 1]) - tp[e2]);
    }
    s_rank[rank] = ti;
  }
  __syncthreads();
#if MOEL_PROF
  if (threadIdx.x == 0) MOEL_STAMP(2, 2, gtime());
#endif
  if (warp == 0) {  // unit prefix over the LPT order: 4 tiles per lane, one warp scan
    int g[4], sum = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) { const int k = 4 * lane + j; g[j] = k < ntl ? cfg_G(tb.cfg[s_rank[k]]) : 0; sum += g[j]; }
    int inc = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    int ex = inc - sum;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int k = 4 * lane + j;
      if (k < ntl) { const int t = s_rank[k]; tb.ord[k] = t; tb.pos[t] = k; tb.up[k] = 32 * ex; s_up2[k] = 16 * ex; }
      ex += g[j];
    }
    if (lane == 31) { tb.up[ntl] = 32 * inc; s_up2[ntl] = 16 * inc; }
  }
  // pair slots (pairs ordered by expert, then entry index) and this CTA's share of the gather
  const unsigned lt = (1u << lane) - 1;
  for (int c0 = 0; c0 < nent; c0 += NTHR) {
    const int i = c0 + tid;
    int l = -1;
    if (i < nent) { l = ids[i] - local_start; if (l < 0 || l >= E) l = -1; }
    const unsigned m = __match_any_sync(0xffffffffu, l);
    ((int*)wc)[tid] = 0;   // NW x MAXE == NTHR
    __syncthreads();
    if (l >= 0 && (m & lt) == 0) wc[warp][l] = __popc(m);
    __syncthreads();
    if (tid < MAXE) {
      int sacc = base[tid];
      for (int w = 0; w < NW; w++) { const int v = wc[w][tid]; wc[w][tid] = sacc; sacc += v; }
      base[tid] = sacc;
    }
    __syncthreads();
    if (i < nent) {
      int p = -1;
      if (l >= 0) {
        p = off[l] + wc[warp][l] + __popc(m & lt);
        if (p % NCTA == blockIdx.x) {
          const int k = atomicAdd(&s_nl, 1);
          if (k < MAXL) {
            const int q = p - off[l], tc = q / tsz[l], r = q - tc * tsz[l], Np = cfg_np(ecfg[l]);
            lst_t[k] = (i / TOPK) | Np << 16;
            lst_o[k] = (ebrow[l] + tc * Np) * (NKS * 256) + (r >> 3) * 2048 + (r & 7) * 16;
          }
        }
      }
      if (blockIdx.x == 0) slot_pair[i] = p;
    }
    __syncthreads();
  }
  static_assert(NW * MAXE == NTHR, "wc clear");
#if MOEL_PROF
  if (threadIdx.x == 0) MOEL_STAMP(2, 3, gtime());
#endif
  int nit1 = tb.up[ntl];
#if MOEL_PROF
  if (threadIdx.x == 0) MOEL_STAMP(1, 1, gtime());
#endif
  constexpr bool warm = false;
  auto load_tables = [&]() {};
#else
  int ntl = 0, nit1 = 0;
  // the routing tables of prep (after the PDL wait); every thread of the CTA calls this once
  auto load_tables = [&]() {
#if MOEL_WARM
    pdl_wait();
    pdl_trigger();
#endif
    if (threadIdx.x == 0) s_nt = meta->ntiles;
    __syncthreads();
    ntl = s_nt;
    for (int i = threadIdx.x; i < ntl; i += blockDim.x) {
      tb.e[i] = meta->t_e[i]; tb.r0[i] = meta->t_r0[i]; tb.n[i] = meta->t_n[i]; tb.cfg[i] = meta->t_cfg[i];
      tb.brow[i] = meta->t_brow[i]; tb.ord[i] = meta->ord[i];
    }
    for (int i = threadIdx.x; i <= ntl; i += blockDim.x) { tb.up[i] = meta->up1[i]; s_up2[i] = meta->up2[i]; }
    __syncthreads();
    for (int i = threadIdx.x; i < ntl; i += blockDim.x) tb.pos[tb.ord[i]] = i;
    __syncthreads();
    nit1 = tb.up[ntl];
#if MOEL_PROF
    if (threadIdx.x == 0) MOEL_STAMP(1, 1, gtime());
#endif
  };
#if MOEL_WARM
  // WARM: a one-tile fake table for the dry items of the scheduler and the poster (overwritten by load_tables)
  constexpr bool warm = true;
  if (threadIdx.x == 0) {
    tb.e[0] = 0; tb.r0[0] = 0; tb.n[0] = 8; tb.cfg[0] = tile_cfg(8); tb.brow[0] = 0; tb.ord[0] = 0; tb.pos[0] = 0;
    tb.up[0] = 0; tb.up[1] = 32;
  }
  __syncthreads();
  ntl = 1; nit1 = 32;
#else
  constexpr bool warm = false;
  load_tables();
#endif
#endif
  if (!warm && nit1 == 0) return;
  int* done1 = meta->done1;
  int* ctr2 = meta->ctr2;
  int* ctr1 = &meta->ctr1;

  if (warp >= PW && warp < PW + 4) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
#if MOEL_PROF
    if (lane == 0) MOEL_STAMP(2, 5 + (warp - PW), gtime());   // 5 poster, 6 scheduler, 7 / 8 issuers
#endif
    if (warp == PW + 1) {
      // ---------------------------------------------- scheduler + publisher warp
      // Claims items ahead of the poster (ITQ deep) and publishes done1 of every GEMM1 unit of this CTA.
      // WARM: pass 0 is a dry claim on the fake table (no atomics, no barriers), then the tables are loaded.
     for (int pass = warm ? 0 : 1; pass < 2; pass++) {
      const bool dry = pass == 0;
#ifndef MOEL_MUTANT
#define MOEL_MUTANT 0   // correctness control only: 1 = GEMM2 may start one GEMM1 unit early (must fail stress.py)
#endif
      // kind 2 = ready GEMM2 work of the costliest tile, 1 = the next GEMM1 unit, 3 = nothing claimable yet, 0 = done
      bool g1_done = false;
#if MOEL_PROF
      bool ctr_first = true;
#endif
      auto decide = [&](int& ti, int& idx) -> int {
#ifndef MOEL_G1FIRST
#define MOEL_G1FIRST 1   // claim every GEMM1 unit first: the end of the call is then filled by fine GEMM2 pieces
#endif
        if (MOEL_G1FIRST && !g1_done) {
          int g = 0;
#if MOEL_PROF
          if (lane == 0 && !g1_done && ctr_first) MOEL_STAMP(2, 15, gtime());
#endif
          if (lane == 0) g = dry ? 0 : atomicAdd(ctr1, 1);   // one round trip; overshoot is harmless (combine zeroes it)
#if MOEL_PROF
          if (lane == 0 && ctr_first) { MOEL_STAMP(2, 16, gtime()); ctr_first = false; }
#endif
          g = __shfl_sync(0xffffffffu, g, 0);
          if (g >= nit1) g1_done = true;
          if (g < nit1) {
            int k = 0;
            while (tb.up[k + 1] <= g) k++;
            ti = tb.ord[k]; idx = MOEL_LEAN ? g - tb.up[k] : g;   // LEAN: unit within the tile
            return 1;
          }
        }
        while (true) {
          int best = 0x7fffffff;
          bool pending = false;
          for (int k = lane; k < ntl; k += 32) {
            const int t = tb.ord[k], G = cfg_G(tb.cfg[t]);
            const int c2 = ld_relaxed(&ctr2[t]), d1 = ld_relaxed(&done1[t]);   // one round trip
            if (c2 < 16 * G * s2_at(tb, ntl, t)) {
              pending = true;
              if (best == 0x7fffffff && d1 >= 32 * G - MOEL_MUTANT) best = k;
            }
          }
          best = __reduce_min_sync(0xffffffffu, best);
          if (best != 0x7fffffff) {
            const int t = tb.ord[best];
            int c = 0;
            if (lane == 0) c = atomicAdd(&ctr2[t], 1);
            c = __shfl_sync(0xffffffffu, c, 0);
            if (c < 16 * cfg_G(tb.cfg[t]) * s2_at(tb, ntl, t)) {
              // acquire the tile's inter here (lane 0 passes it on through the itq / post barriers, release-acquire)
              if (MOEL_LEAN && lane == 0) (void)ld_acquire(&done1[t]);
              __syncwarp();
              ti = t; idx = c; return 2;
            }
            continue;   // lost the race for the tile's last item: scan again
          }
          int g = 0;
          if (lane == 0) g = ld_relaxed(ctr1) < nit1 ? atomicAdd(ctr1, 1) : nit1;
          g = __shfl_sync(0xffffffffu, g, 0);
          if (g < nit1) {
            int k = 0;
            while (tb.up[k + 1] <= g) k++;
            ti = tb.ord[k]; idx = MOEL_LEAN ? g - tb.up[k] : g;   // LEAN: unit within the tile
            return 1;
          }
          return __any_sync(0xffffffffu, pending) ? 3 : 0;
        }
      };
      int qk = 0, nunits = 0, pk = 0;
      bool done = false;
      while (true) {
        // publish every GEMM1 unit the consumers have finished
        while (pk < nunits && mbar_test(&epi[pk % NPQ], (pk / NPQ) & 1)) {
          if (lane == 0) {
            const int t = pq[pk % 16];
#ifndef MOEL_NOFENCE
            __threadfence();
#endif
            atomicAdd(&done1[t], 1);
            mbar_arrive(&pubfree[pk % NPQ]);
          }
          __syncwarp();
          pk++;
        }
        if (done) {
          if (pk >= nunits) break;
          __nanosleep(128);
          continue;
        }
        // keep the item queue full
        if (qk >= ITQ && !mbar_test(&itq_empty[qk % ITQ], ((qk / ITQ) - 1) & 1)) { __nanosleep(64); continue; }
        int ti = 0, idx = 0;
        const int kind = decide(ti, idx);
        if (kind == 3) { __nanosleep(256); continue; }
        if (lane == 0) {
#if MOEL_PROF
          if (qk == 0) MOEL_STAMP(1, 39, gtime());
#endif
          if (kind == 1) pq[nunits % 16] = ti;
          itq[3 * (qk % ITQ)] = kind; itq[3 * (qk % ITQ) + 1] = ti; itq[3 * (qk % ITQ) + 2] = idx;
          if (!dry) mbar_arrive(&itq_full[qk % ITQ]);
        }
        __syncwarp();
        if (dry) break;
        if (kind == 1) nunits++;
        qk++;
        if (kind == 0) done = true;
      }
      if (dry) {
        load_tables();
        if (nit1 == 0) return;
      }
     }
    } else if (MOEL_NOPOST && (warp >= PW + 2 || (MOEL_NOPOST == 3 && warp == PW))) {
#if MOEL_NOPOST
      // ---------------------------------------------- NOPOST issuers: every issuer walks every item and stage with the
      // same deterministic ring allocation (off = head if the stage fits before the arena end, else 0), so all agree on
      // every stage's offset and slot; entry j (one stage or a pair) is issued by issuer j % NI, which first waits until
      // its slots and its bytes are free (releases are in order: the oldest in-flight stage starts at pstw[w][rel]).
      // Consumers hold stage k until stage k + 1 is full, so 3 x (largest entry) <= ARENA keeps this deadlock-free.
      static_assert(!MOEL_EARLY && MOEL_LEAN, "NOPOST: LEAN item protocol, no EARLY");
      constexpr int NI = MOEL_NOPOST;
      __shared__ int pstw[NI][2 * NSLOT];   // stage start offsets, ring of 32 (local release count lags <= 20)
      if (lane == 0) {
        const int w = warp == PW ? 2 : warp - PW - 2;
        int* pw = pstw[w];
        const uint32_t abase = smem_u32(smem);
        int it = 0, rel = 0, head = 0, nent = 0;
        auto release_one = [&]() { mbar_wait(&empty[rel % NSLOT], (rel / NSLOT) & 1); rel++; };
        for (int qk = 0;; qk++) {
          mbar_wait(&itq_full[qk % ITQ], (qk / ITQ) & 1);
          const int kind = itq[3 * (qk % ITQ)], ti = itq[3 * (qk % ITQ) + 1], idx = itq[3 * (qk % ITQ) + 2];
          mbar_arrive(&itq_empty[qk % ITQ]);
          if (kind == 0) {  // stop marker: the issuer of the next entry posts the consumers' stop descriptor
            if (nent % NI == w) {
              while (it - rel >= NSLOT) release_one();
              const int s = it % NSLOT;
              desc[s] = Desc{0, 0, -1, 0};
              mbar_arrive(&full[s]);
            }
            break;
          }
          int u, ks0, nk;
          const uint8_t* wpk; const uint8_t* bt; int RB;
          if (kind == 1) {
            u = idx; ks0 = 0; nk = NKS;   // the scheduler sends the unit within the tile (LEAN)
            wpk = w13p; bt = bt1; RB = 2 * I / 256;
          } else {
            { const int s2 = s2_at(tb, ntl, ti); u = idx / s2; ks0 = (idx % s2) * (NKS / s2); nk = NKS / s2; }
            wpk = w2p; bt = bt2; RB = H / 256;
            (void)ld_acquire(&done1[ti]);   // acquire the tile's inter (complete when claimed)
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          const int e = tb.e[ti], c = tb.cfg[ti], G = cfg_G(c), Np = cfg_np(c);
          const int rb = u / G, part = u % G;
          const int wbytes = WIMG / G, bbytes = Np * 256, sz = wbytes + bbytes;
          const uint8_t* wsrc = wpk + ((size_t)e * RB + rb) * NKS * WIMG;
          const uint8_t* bsrc = bt + (size_t)tb.brow[ti] * NKS * 256;
          const int cb = G == 1 ? WIMG : moe_layout_s1::IMG_CODES / G, sbb = G == 1 ? 0 : cb / 8;
          const uint8_t* wcode = G == 1 ? wsrc : wsrc + part * cb;
          const uint8_t* wsc = wsrc + moe_layout_s1::IMG_CODES + part * (cb / 8);
          const int info = ti | u << 8 | nk << 16 | (kind == 2) << 24;
          const bool pairs = MOEL_PAIR && (MOEL_PAIR == 1 || MOEL_PAIR == 1 + kind) && G == 1 && 6 * sz <= ARENA;
          for (int ks = ks0; ks < ks0 + nk;) {
            const int nst = pairs && ks + 1 < ks0 + nk ? 2 : 1, len = nst * sz;
            const int hp = head, off = head + len <= ARENA ? head : 0, s = it % NSLOT;
            head = off + len;
            // every issuer keeps its release count within 16 stages of the allocation (the slot ring): waiting on an
            // empty barrier more than one phase behind would alias
            while (it + nst - 1 - rel >= NSLOT) release_one();
            if (nent % NI == w) {
              // catch up first: stages released (possibly re-covered by newer stages that their issuers checked) must
              // leave the view, so that the unreleased stages rel .. it-1 form one circular interval [tail, hp)
              while (rel < it && mbar_test(&empty[rel % NSLOT], (rel / NSLOT) & 1)) rel++;
              while (rel < it) {   // bytes still held by in-flight stages rel .. it-1: [tail, hp) circularly
                const int tail = pw[rel % (2 * NSLOT)];
                const bool clash = tail < hp ? (off < hp && tail < off + len) : (off < hp || off + len > tail);
                if (!clash) break;
                release_one();
              }
              desc[s] = Desc{off, off + nst * wbytes, info, 0};
              const int s1 = (s + 1) % NSLOT;
              if (nst == 2) desc[s1] = Desc{off + wbytes, off + 2 * wbytes + bbytes, info, 0};
              if (MOEL_MODE == 2) {
                mbar_arrive(&full[s]);
                if (nst == 2) mbar_arrive(&full[s1]);
              } else {
                mbar_expect_tx(&full[s], len);
                if (nst == 2) mbar_arrive(&full[s1]);
                bulk_g2s(abase + off, wcode + (size_t)ks * WIMG, nst * cb, &full[s]);
                if (sbb) bulk_g2s(abase + off + cb, wsc + (size_t)ks * WIMG, sbb, &full[s]);
                bulk_g2s(abase + off + nst * wbytes, bsrc + (size_t)ks * bbytes, nst * bbytes, &full[s]);
              }
            }
            pw[it % (2 * NSLOT)] = off;
            if (nst == 2) pw[(it + 1) % (2 * NSLOT)] = off;
            it += nst; ks += nst; nent++;
          }
        }
      }
#endif
    } else if (warp >= PW + 2) {
      if (warm) {
        load_tables();
        if (nit1 == 0) return;
      }
#if MOEL_LEAN
      if (lane == 0)
        issuer_lean(iq2 + 8 * (warp - PW - 2), post + 8 * (warp - PW - 2), full, desc, irec, smem_u32(smem),
                    MOEL_EARLY && !MOEL_MUTANT_RDY ? &meta->bt1_ready : nullptr, NCTA);
#else
      if (MOEL_MODE != 2 && lane == 0)
        issuerq_loop(iq + 8 * (warp - PW - 2), post + 8 * (warp - PW - 2), full,
                     MOEL_EARLY && !MOEL_MUTANT_RDY ? &meta->bt1_ready : nullptr, NCTA);
#endif
    } else if (!MOEL_NOPOST && warp == PW) {
     // WARM: pass 0 posts a dry 3-stage item of the fake table (no barrier operations), then the tables are loaded
     for (int pass = warm ? 0 : 1; pass < 2; pass++) {
      const bool dry = pass == 0;
      if (lane == 0) {
      // ---------------------------------------------- poster: arena allocation and stage posting of claimed items
      int it = 0, rel = 0, head = 0, tail = 0;
#if MOEL_PROF
      int nprof = 0;
#endif
      const uint32_t abase = smem_u32(smem);
      int nq0 = 0, nq1 = 0, nxt = 0;   // entries posted to issuer 0 / 1, next issuer
      auto post_q = [&](const IssueEnt& en) {
        int& nq = nxt ? nq1 : nq0;
        const int q = 8 * nxt + nq % 8;
        iq[q] = en;
        if (!dry) mbar_arrive(&post[q]);
#if MOEL_PROF
        if (nq0 + nq1 == 0) MOEL_STAMP(2, 18, gtime());
#endif
        nq++;
        nxt ^= 1;
      };
#if MOEL_LEAN
      int nitem = 0;
      int npost = 0;   // entries posted; entry j goes to issuer j % 2, its queue position (j / 2) % 8
      auto post_q2 = [&](uint32_t x, uint32_t y) {
        const int q = (npost & 1) * 8 + ((npost >> 1) & 7);
        iq2[q] = make_uint2(x, y);
        if (!dry) mbar_arrive(&post[q]);
#if MOEL_PROF
        if (npost == 0) MOEL_STAMP(2, 18, gtime());
#endif
        npost++;
      };
#endif
#if MOEL_PROF
      unsigned long long rwait = 0, itwait = 0, pc0 = 0;   // poster cycles blocked on consumers (empty) / on the scheduler (itq)
#endif
      auto release_one = [&]() {
#if MOEL_PROF
        const unsigned long long t0 = clock64();
#endif
        mbar_wait(&empty[rel % NSLOT], (rel / NSLOT) & 1);
#if MOEL_PROF
        rwait += clock64() - t0;
#endif
        rel++;
        tail = rel < it ? pst[rel % NSLOT] : head;
      };
      auto alloc = [&](int sz) -> int {
        while (true) {
          const int inflight = it - rel;
          if (inflight < NSLOT) {
            if (inflight == 0) return 0;
            if (head > tail) {
              if (head + sz <= ARENA) return head;
              if (sz <= tail) return 0;
            } else if (head < tail) {
              if (head + sz <= tail) return head;
            }
          }
          release_one();
        }
      };
      for (int qk = 0;; qk++) {
#if MOEL_PROF
        const unsigned long long ti0 = clock64();
#endif
        if (!dry) mbar_wait(&itq_full[qk % ITQ], (qk / ITQ) & 1);
#if MOEL_PROF
        if (qk) itwait += clock64() - ti0;
        if (qk == 0) pc0 = clock64();
#endif
        const int kind = dry ? 1 : itq[3 * (qk % ITQ)], ti = dry ? 0 : itq[3 * (qk % ITQ) + 1],
                  idx = dry ? 0 : itq[3 * (qk % ITQ) + 2];
#if MOEL_PROF
        if (qk == 0) MOEL_STAMP(2, 9, gtime());
#endif
        if (!dry) mbar_arrive(&itq_empty[qk % ITQ]);
        if (kind == 0) {  // stop marker
          while (it + NISS - 1 - rel >= NSLOT) release_one();
          const int s = it % NSLOT;
          desc[s] = Desc{0, 0, -1, 0};
          mbar_arrive(&full[s]);
#if MOEL_LEAN
          post_q2(1u << 23, 0);   // one stop entry for each issuer
          post_q2(1u << 23, 0);
#else
          if (MOEL_MODE != 2) {
            iq[nq0 % 8].flags = 2; mbar_arrive(&post[nq0 % 8]);
            iq[8 + nq1 % 8].flags = 2; mbar_arrive(&post[8 + nq1 % 8]);
          }
#endif
          break;
        }
        int u, ks0, nk;
        const uint8_t* wpk; const uint8_t* bt; int RB;
        if (kind == 1) {
          if (MOEL_LEAN) u = idx;   // the scheduler sends the unit within the tile
          else {
            int k = 0;
            while (tb.up[k + 1] <= idx) k++;
            u = idx - tb.up[k];
          }
          ks0 = 0; nk = dry ? 3 : NKS;
          wpk = w13p; bt = bt1; RB = 2 * I / 256;
        } else {
          { const int l2 = s2_at(tb, ntl, ti) == 8 ? 3 : 2; u = idx >> l2; nk = NKS >> l2; ks0 = (idx & ((1 << l2) - 1)) * nk; }
          wpk = w2p; bt = bt2; RB = H / 256;
          if (!MOEL_LEAN) (void)ld_acquire(&done1[ti]);  // acquire the tile's inter (complete when claimed); the
                                                         // issuers fence the async proxy (flags 1) before copying it
        }
        const int e = tb.e[ti], c = tb.cfg[ti], G = cfg_G(c), Np = cfg_np(c);
        const int lg = G == 4 ? 2 : G == 2 ? 1 : 0;
        const int rb = u >> lg, part = u & (G - 1);
        const int wbytes = WIMG >> lg, bbytes = Np * 256, sz = wbytes + bbytes;
#if MOEL_PROF
        if (nprof < 32 && !dry)   // ns since this CTA's entry stamp | tile (+128: GEMM2) << 56
          MOEL_STAMP(1, 6 + nprof, (gtime() - moel_prof[0][blockIdx.x][0]) | ((unsigned long long)(ti + (kind == 2 ? 128 : 0)) << 56));
        nprof++;
        MOEL_STAMP(1, 5, nprof);
#endif
        const uint8_t* wsrc = wpk + ((size_t)e * RB + rb) * NKS * WIMG;
        const uint8_t* bsrc = bt + (size_t)tb.brow[ti] * NKS * 256;
        const int info = ti | u << 8 | nk << 16 | (kind == 2) << 24;
#if MOEL_LEAN
        const int irs = nitem++ % NIREC;
        {
          ItemRec& r = irec[irs];
          if (G == 1) { r.w = wsrc; r.sc = nullptr; r.cb = WIMG; r.sbb = 0; }
          else {
            const int cb = moe_layout_s1::IMG_CODES / G;
            r.w = wsrc + part * cb; r.sc = wsrc + moe_layout_s1::IMG_CODES + part * (cb / 8); r.cb = cb; r.sbb = cb / 8;
          }
          r.b = bsrc; r.bbytes = bbytes; r.info = info; r.flags = kind == 2 ? 1 : 0; r.wbytes = wbytes;
        }
        const bool pairs = MOEL_PAIR && (MOEL_PAIR == 1 || MOEL_PAIR == 1 + kind) && G == 1 && 6 * sz <= ARENA;
        for (int ks = ks0; ks < ks0 + nk;) {
          const int nst = pairs && ks + 1 < ks0 + nk ? 2 : 1;
          if (nst == 2) while (it + 1 - rel >= NSLOT) release_one();
          const int off = alloc(nst * sz), s = it % NSLOT;
#if MOEL_PROF
          if (it == 0) { MOEL_STAMP(1, 2, gtime()); MOEL_STAMP(2, 17, gtime()); }
#endif
          pst[s] = off;
          if (nst == 2) pst[(it + 1) % NSLOT] = off;
          head = off + nst * sz;
          post_q2((uint32_t)off | (uint32_t)s << 18 | (uint32_t)(nst - 1) << 22, (uint32_t)ks | (uint32_t)irs << 8);
          it += nst; ks += nst;
        }
#else
        for (int ks = ks0; ks < ks0 + nk;) {
#if MOEL_PROF
          if (it == 0) MOEL_STAMP(1, 2, gtime());
#endif
          IssueEnt en;
          en.bsrc = bsrc + (size_t)ks * Np * 256;
          // Pairs only while 3 x (2 sz) <= ARENA: consumers hold stage k until stage k + 1 is full, so the poster must
          // always find 2 sz contiguous bytes beside the one held region (2 sz) without a release (else deadlock).
          if (MOEL_PAIR && (MOEL_PAIR == 1 || MOEL_PAIR == 1 + kind) && G == 1 && 6 * sz <= ARENA &&
              ks + 1 < ks0 + nk) {  // two stages, two copies
            while (it + 1 - rel >= NSLOT) release_one();
            const int off = alloc(2 * sz), s = it % NSLOT, s1 = (it + 1) % NSLOT;
#if MOEL_PROF
            if (it == 0) MOEL_STAMP(2, 17, gtime());
#endif
            pst[s] = off; pst[s1] = off;
            head = off + 2 * sz;
            desc[s] = Desc{off, off + 2 * wbytes, info, 0};
            desc[s1] = Desc{off + wbytes, off + 2 * wbytes + bbytes, info, 0};
            if (MOEL_MODE == 2) { if (!dry) { mbar_arrive(&full[s]); mbar_arrive(&full[s1]); } }
            else {
              if (!dry) {
                mbar_expect_tx(&full[s], 2 * sz);
                mbar_arrive(&full[s1]);
              }
              en.wsrc = wsrc + (size_t)ks * WIMG; en.ssrc = nullptr; en.cb = 2 * WIMG; en.sbb = 0;
              en.dst = abase + off; en.bbytes = 2 * bbytes; en.flags = (kind == 2 ? 1 : 0) | s << 8;
              post_q(en);
            }
            it += 2; ks += 2;
          } else {
            const int off = alloc(sz), s = it % NSLOT;
#if MOEL_PROF
            if (it == 0) MOEL_STAMP(2, 17, gtime());
#endif
            pst[s] = off;
            head = off + sz;
            desc[s] = Desc{off, off + wbytes, info, 0};
            if (MOEL_MODE == 2) { if (!dry) mbar_arrive(&full[s]); }
            else {
              if (!dry) mbar_expect_tx(&full[s], sz);
              const uint8_t* img = wsrc + (size_t)ks * WIMG;
              if (G == 1) { en.wsrc = img; en.ssrc = nullptr; en.cb = WIMG; en.sbb = 0; }
              else {
                const int cb = moe_layout_s1::IMG_CODES / G;
                en.wsrc = img + part * cb; en.ssrc = img + moe_layout_s1::IMG_CODES + part * (cb / 8); en.cb = cb; en.sbb = cb / 8;
              }
              en.dst = abase + off; en.bbytes = bbytes; en.flags = (kind == 2 ? 1 : 0) | s << 8;
              post_q(en);
            }
            it += 1; ks += 1;
          }
        }
#endif
        if (dry) break;
      }
#if MOEL_PROF
      if (!dry) {
        MOEL_STAMP(1, 38, gtime());
        MOEL_STAMP(2, 21, rwait); MOEL_STAMP(2, 22, itwait); MOEL_STAMP(2, 23, it); MOEL_STAMP(2, 28, clock64() - pc0);
      }
#endif
      }  // lane 0
      __syncwarp();
      if (dry) {
        load_tables();
        if (nit1 == 0) return;
      }
     }  // pass
    }
    return;
  }

  // -------------------------------------------------- consumers (4 warpgroups)
  const int cwarp = warp - CW0;   // consumer warp 0 .. 15
  if (warm) {
    load_tables();
    if (nit1 == 0) return;
  }
#if MOEL_EARLY
  {  // this CTA's share of the x gather into bt1 (B layout: 4-byte stores at fixed deltas), then publish it
    const int cntl = min(s_nl, MAXL);
    for (int q = tid - CW0 * 32; q < cntl * 512; q += NCW * 32) {
      const int k = q >> 9, u = q & 511;
      const int tok = lst_t[k] & 0xFFFF, Np = lst_t[k] >> 16;
      const uint4 v = ((const uint4*)(x + (size_t)tok * H))[u];
      const int ks = u >> 4, kk = (u & 15) * 8, sc = kk >> 6, t = (kk >> 4) & 3, sl = (kk >> 2) & 3;
      uint8_t* d = bt1 + (size_t)lst_o[k] + (size_t)ks * Np * 256 + (4 * sc + sl) * 256 + 4 * t;
      *(uint32_t*)(d) = v.x;
      *(uint32_t*)(d + 128) = v.y;
      *(uint32_t*)(d + 256) = v.z;
      *(uint32_t*)(d + 384) = v.w;
    }
    asm volatile("bar.sync 1, %0;" :: "r"(NCW * 32) : "memory");
    if (tid == CW0 * 32) { __threadfence(); atomicAdd(&meta->bt1_ready, 1); }
#if MOEL_PROF
    if (tid == CW0 * 32) MOEL_STAMP(2, 4, gtime());
#endif
  }
#endif
#if MOEL_PROF
  if (threadIdx.x == CW0 * 32) MOEL_STAMP(2, 10, gtime());
#endif
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  int it = 0, pk = 0;
  float accbuf[MAXACC];
  while (true) {
    const int s = it % NSLOT;
    mbar_wait(&full[s], (it / NSLOT) & 1);
    const Desc d = desc[s];
#if MOEL_PROF
    if (threadIdx.x == CW0 * 32 && it == 0) MOEL_STAMP(1, 3, gtime());
#endif
    if (d.info < 0) {
#if MOEL_PROF
      if (threadIdx.x == CW0 * 32) MOEL_STAMP(1, 4, gtime());
#endif
      break;
    }
    const int ti = d.info & 0xFF, u = (d.info >> 8) & 0xFF, nks = (d.info >> 16) & 0x3F, phase = (d.info >> 24) & 1 ? 2 : 1;
    consume_any(cfg_W(tb.cfg[ti]), phase, smem, full, empty, desc, it, ti, u, nks, false, tb, phase == 1 ? gs13 : gs2,
                bt2, y, cwarp, lane, accbuf);
    if (phase == 1) {  // hand the unit's inter to the publisher warp
      __syncwarp();
      if (lane == 0) {
        if (pk >= NPQ) mbar_wait(&pubfree[pk % NPQ], ((pk / NPQ) - 1) & 1);
        mbar_arrive(&epi[pk % NPQ]);
      }
      pk++;
    }
  }
}

// ---------------------------------------------------------------- fused2: routing in the prologue, x tiles built in smem
// As fused_kernel, but every CTA computes the routing itself (no prep kernel) and the GEMM1 B tiles are gathered from x
// straight into the stage (4-byte cp.async by the issuer warps into the wgmma B layout): no x gather pass, no bt1.
// The full barrier of a stage takes 1 (expect_tx) + 32 (issuer lanes) arrivals. T <= 256 (pair_tok in shared memory).
constexpr int MAXP2 = 2048;
constexpr int ARENA2 = 206 * 1024;
constexpr int DSMEM2 = ARENA2 + 3072 + MAXP2 * 4;
struct IssueEnt2 {
  const uint8_t* wsrc; const uint8_t* ssrc; const uint8_t* bsrc;
  uint32_t dst; int cb, sbb, bbytes, flags;   // flags: 1 = proxy fence + bulk copy of B, 2 = stop, 4 = B gathered from x
  int r0, ntok, np, ks;                       // x gather: first pair, rows, tile rows, K stage
};
__device__ __forceinline__ void mbar_arrive_cnt(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
// x [T][H] -> xp [T][NKS][256 B]: every 128-K stage of a token row in the B-row order of the wgmma tile (16 chunks of
// 16 B, chunk 2 S + c = logical k 8c .. 8c+7 of k-step S), so a GEMM1 B tile is gathered with 16-byte copies.
// 128 threads x 32 registers per CTA: it fits beside a fused CTA (launched with PDL right after it).
__global__ void __launch_bounds__(128) perm_kernel(const __nv_bfloat16* __restrict__ x, int T, uint8_t* __restrict__ xp) {
  pdl_wait();
  pdl_trigger();
  const int nvec = T * (H / 8);
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < nvec; v += gridDim.x * blockDim.x) {
    const int tok = v / (H / 8), k0 = (v % (H / 8)) * 8;
    const uint4 q = *(const uint4*)(x + (size_t)tok * H + k0);
    const int ks = k0 >> 7, kk = k0 & 127;
    uint8_t* row = xp + ((size_t)tok * NKS + ks) * 256;
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int k = kk + 2 * i, sc = k >> 6, t = (k >> 4) & 3, sl = (k >> 2) & 3, c = (k >> 1) & 1;
      *(uint32_t*)(row + ((4 * sc + sl) * 2 + c) * 16 + 4 * t) = w[i];
    }
  }
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void post_stage2(IssueEnt2* iq, uint64_t* post, int s, uint32_t dst, const uint8_t* img, int G,
                                            int part, const uint8_t* bsrc, int bbytes, int flags, int r0, int ntok,
                                            int np, int ks) {
  IssueEnt2 e;
  if (G == 1) { e.wsrc = img; e.ssrc = nullptr; e.cb = WIMG; e.sbb = 0; }
  else {
    const int cb = moe_layout_s1::IMG_CODES / G;
    e.wsrc = img + part * cb; e.ssrc = img + moe_layout_s1::IMG_CODES + part * (cb / 8); e.cb = cb; e.sbb = cb / 8;
  }
  e.bsrc = bsrc; e.dst = dst; e.bbytes = bbytes; e.flags = flags; e.r0 = r0; e.ntok = ntok; e.np = np; e.ks = ks;
  iq[s] = e;
  mbar_arrive(&post[s]);
}
__device__ __forceinline__ void post_stop2(IssueEnt2* iq, uint64_t* post, int s) {
  iq[s].flags = 2;
  mbar_arrive(&post[s]);
}
// issuer warp (all lanes): weight bulk copies (lane 0); GEMM1 B tiles gathered from x with 4-byte cp.async (each lane
// one bf16 pair of a token row per step; the warp reads 128 contiguous bytes), one commit group per stage, signalled
// one stage later (or as soon as no new stage is posted) after cp.async.wait + fence.proxy.async; GEMM2 B by bulk copy.
__device__ __forceinline__ void issuer2_loop(int which, const IssueEnt2* iq, uint64_t* post, uint64_t* full,
                                             uint64_t* ranks_ready, const int* pair_tok, const __nv_bfloat16* x,
                                             int lane) {
  bool have_ranks = false, waited = false;
  int pend = -1;
  auto finish = [&](bool all) {
    if (pend < 0) return;
    if (all) asm volatile("cp.async.wait_all;" ::: "memory");
    else asm volatile("cp.async.wait_group 1;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_arrive(&full[pend]);
    pend = -1;
  };
  for (int st = which;; st += NISS) {
    const int s = st % NSLOT;
    const uint32_t par = (st / NSLOT) & 1;
    if (pend >= 0 && !mbar_test(&post[s], par)) finish(true);   // never sit on a finished gather
    mbar_wait(&post[s], par);
    const IssueEnt2 e = iq[s];
    if (e.flags & 2) break;
    if (lane == 0) {
      bulk_g2s(e.dst, e.wsrc, e.cb, &full[s]);
      if (e.sbb) bulk_g2s(e.dst + e.cb, e.ssrc, e.sbb, &full[s]);
    }
    const uint32_t bdst = e.dst + e.cb + e.sbb;
    if (e.flags & 16) {  // GEMM1 B gathered from xp (perm_kernel, waited once) with 16-byte cp.async
      if (!waited) { pdl_wait(); waited = true; }
      if (!have_ranks) { mbar_wait(ranks_ready, 0); have_ranks = true; }
      const uint8_t* src0 = e.bsrc + (size_t)e.ks * 256;
      for (int idx = lane; idx < e.ntok * 16; idx += 32) {
        const int n = idx >> 4, ch = idx & 15;
        cp_async16(bdst + (n >> 3) * 2048 + ch * 128 + (n & 7) * 16, src0 + (size_t)pair_tok[e.r0 + n] * (NKS * 256) + ch * 16);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      finish(false);
      pend = s;
    } else if (e.flags & 8) {  // GEMM1 B from prep's gathered x tiles (bt1): only after prep has completed
      if (!waited) { pdl_wait(); waited = true; }
      if (lane == 0) bulk_g2s(bdst, e.bsrc, e.bbytes, &full[s]);
      finish(true);
      mbar_arrive(&full[s]);
    } else if (e.flags & 4) {
      if (!have_ranks) { mbar_wait(ranks_ready, 0); have_ranks = true; }
      for (int idx = lane; idx < e.ntok * 64; idx += 32) {
        const int n = idx >> 6, kk = 2 * (idx & 63);
        const int sc = kk >> 6, t = (kk >> 4) & 3, sl = (kk >> 2) & 3, c = (kk >> 1) & 1;
        const uint32_t d = bdst + (n >> 3) * 2048 + (4 * sc + sl) * 256 + c * 128 + (n & 7) * 16 + 4 * t;
        cp_async4(d, x + (size_t)pair_tok[e.r0 + n] * H + e.ks * 128 + kk);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      finish(false);   // the previous stage's group is complete: signal it
      pend = s;
    } else {
      if (lane == 0) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        bulk_g2s(bdst, e.bsrc, e.bbytes, &full[s]);
      }
      finish(true);
      mbar_arrive(&full[s]);
    }
  }
  finish(true);
}

__global__ void __launch_bounds__(NTHR, 1) fused2_kernel(const int* __restrict__ ids, int T, int local_start,
                                                         const int* __restrict__ d_local_start, int E,
                                                         const __nv_bfloat16* __restrict__ x, Meta* __restrict__ meta,
                                                         int* __restrict__ slot_pair,
                                                         const uint8_t* __restrict__ w13p, const uint8_t* __restrict__ w2p,
                                                         const float* __restrict__ gs13, const float* __restrict__ gs2,
                                                         uint8_t* __restrict__ bt2, float* __restrict__ y,
                                                         const uint8_t* __restrict__ bt1) {
  // bt1 != nullptr: a prep kernel (launched just before, few CTAs) gathers x into bt1 and writes slot_pair; this
  // kernel does not wait for it except in the issuers before their first bt1 copy (griddepcontrol.wait).
  constexpr int ARENA = ARENA2;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = (uint64_t*)(smem + ARENA);
  uint64_t* empty = full + NSLOT;
  Desc* desc = (Desc*)(empty + NSLOT);
  int* pst = (int*)(desc + NSLOT);
  uint64_t* epi = (uint64_t*)(pst + NSLOT);
  uint64_t* pubfree = epi + NPQ;
  int* pq = (int*)(pubfree + NPQ);               // producer -> publisher: tile of each GEMM1 unit, ring of 16
  volatile int* s_np = (volatile int*)(pq + 16); // producer: GEMM1 units issued by this CTA (at its end)
  uint64_t* post = (uint64_t*)(pq + 18);         // poster -> issuers
  IssueEnt2* iq = (IssueEnt2*)(post + NSLOT);
  uint64_t* itq_full = (uint64_t*)(iq + NSLOT);  // scheduler -> poster: claimed items, ring of ITQ
  uint64_t* itq_empty = itq_full + ITQ;
  uint64_t* ranks_ready = itq_empty + ITQ;       // consumers -> issuers: pair_tok complete
  int* itq = (int*)(ranks_ready + 1);            // 3 ints per entry: kind, tile, index
  int* pair_tok = (int*)(smem + ARENA + 3072);   // token of every pair
  __shared__ Tabs tb;
  __shared__ int s_up2[MAXT + 1];
  __shared__ int cnt[MAXE], off[MAXE + 1], base[MAXE], tp[MAXE + 1], tsz[MAXE], ecfg[MAXE], ebrow[MAXE];
  __shared__ int wc[NCW][MAXE];
  __shared__ int s_rank[MAXT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(&full[s], 1 + 32); mbar_init(&empty[s], NCW * 32); }
    for (int q = 0; q < NPQ; q++) { mbar_init(&epi[q], NCW); mbar_init(&pubfree[q], 1); }
    for (int q = 0; q < NSLOT; q++) mbar_init(&post[q], 1);
    for (int q = 0; q < ITQ; q++) { mbar_init(&itq_full[q], 1); mbar_init(&itq_empty[q], 1); }
    mbar_init(ranks_ready, 1);
    *s_np = -1;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#if MOEL_PROF
  if (threadIdx.x == 0) { MOEL_STAMP(2, 0, gtime()); for (int i = 1; i < 40; i++) MOEL_STAMP(2, i, 0); }
#endif
  const bool with_prep = bt1 && MOEL_XGATHER != 2;
  if (!with_prep && MOEL_XGATHER != 2) pdl_wait();  // x / topk_ids come from the predecessor (prep / perm waited for it)
  pdl_trigger();          // the counters were zeroed by the last call's combine
  // ---- routing, identical in every CTA (prep_kernel's tables, in shared memory)
  const int tid = threadIdx.x;
  if (d_local_start) local_start = *d_local_start;
  if (tid < MAXE) { cnt[tid] = 0; base[tid] = 0; }
  __syncthreads();
  const int nent = T * TOPK;
  for (int i = tid; i < nent; i += NTHR) {
    const int l = ids[i] - local_start;
    if (l >= 0 && l < E) atomicAdd(&cnt[l], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int sacc = 0, q = 0, br = 0;
    for (int e = 0; e < MAXE; e++) {
      const int ne = cnt[e], nt = (ne + 255) >> 8, sz = nt ? (ne + nt - 1) / nt : 0;
      const int c = sz ? tile_cfg(sz) : 0;
      off[e] = sacc; tp[e] = q; tsz[e] = sz; ecfg[e] = c; ebrow[e] = br;
      sacc += ne; q += nt; br += nt * cfg_np(c);
    }
    off[MAXE] = sacc; tp[MAXE] = q;
  }
  __syncthreads();
  const int ntl = tp[MAXE];
  for (int ti = tid; ti < ntl; ti += NTHR) {
    int e = 0;
    while (tp[e + 1] <= ti) e++;
    const int tc = ti - tp[e], c = ecfg[e], cost = tile_cost(c);
    tb.e[ti] = e; tb.r0[ti] = off[e] + tc * tsz[e]; tb.n[ti] = min(tsz[e], cnt[e] - tc * tsz[e]);
    tb.cfg[ti] = c; tb.brow[ti] = ebrow[e] + tc * cfg_np(c);
    int rank = 0;  // descending cost, ties by tile index
    for (int e2 = 0; e2 < MAXE; e2++) {
      const int n2 = tp[e2 + 1] - tp[e2];
      if (!n2) continue;
      const int c2 = tile_cost(ecfg[e2]);
      if (c2 > cost) rank += n2;
      else if (c2 == cost) rank += max(0, min(ti, tp[e2 + 1]) - tp[e2]);
    }
    s_rank[rank] = ti;
  }
  __syncthreads();
  if (tid == 0) {
    int a = 0, b = 0;
    for (int k = 0; k < ntl; k++) {
      const int ti = s_rank[k], G = cfg_G(tb.cfg[ti]);
      tb.ord[k] = ti; tb.up[k] = a; s_up2[k] = b;
      a += 32 * G; b += 16 * G;
    }
    tb.up[ntl] = a; s_up2[ntl] = b;
  }
  __syncthreads();
  const int nit1 = tb.up[ntl];
#if MOEL_PROF
  if (threadIdx.x == 0) MOEL_STAMP(2, 1, gtime());
#endif
  if (nit1 == 0) {
    if (blockIdx.x == 0 && !with_prep)
      for (int i = tid; i < nent; i += NTHR) slot_pair[i] = -1;
    return;
  }
  int* done1 = meta->done1;
  int* ctr2 = meta->ctr2;
  int* ctr1 = &meta->ctr1;

  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (warp == NCW + 1) {
      // ---------------------------------------------- scheduler + publisher warp
      // Claims items ahead of the poster (ITQ deep) and publishes done1 of every GEMM1 unit of this CTA.
#ifndef MOEL_MUTANT
#define MOEL_MUTANT 0   // correctness control only: 1 = GEMM2 may start one GEMM1 unit early (must fail stress.py)
#endif
      // kind 2 = ready GEMM2 work of the costliest tile, 1 = the next GEMM1 unit, 3 = nothing claimable yet, 0 = done
      bool g1_done = false;
      auto decide = [&](int& ti, int& idx) -> int {
        if (MOEL_G1FIRST && !g1_done) {
          int g = 0;
          if (lane == 0) g = atomicAdd(ctr1, 1);   // one round trip; overshoot is harmless (combine zeroes it)
          g = __shfl_sync(0xffffffffu, g, 0);
          if (g >= nit1) g1_done = true;
          if (g < nit1) {
            int k = 0;
            while (tb.up[k + 1] <= g) k++;
            ti = tb.ord[k]; idx = g;
            return 1;
          }
        }
        while (true) {
          int best = 0x7fffffff;
          bool pending = false;
          for (int k = lane; k < ntl; k += 32) {
            const int t = tb.ord[k], G = cfg_G(tb.cfg[t]);
            const int c2 = ld_relaxed(&ctr2[t]), d1 = ld_relaxed(&done1[t]);   // one round trip
            if (c2 < 16 * G * s2_of(tb.cfg[t])) {
              pending = true;
              if (best == 0x7fffffff && d1 >= 32 * G - MOEL_MUTANT) best = k;
            }
          }
          best = __reduce_min_sync(0xffffffffu, best);
          if (best != 0x7fffffff) {
            const int t = tb.ord[best];
            int c = 0;
            if (lane == 0) c = atomicAdd(&ctr2[t], 1);
            c = __shfl_sync(0xffffffffu, c, 0);
            if (c < 16 * cfg_G(tb.cfg[t]) * s2_of(tb.cfg[t])) { ti = t; idx = c; return 2; }
            continue;   // lost the race for the tile's last item: scan again
          }
          int g = 0;
          if (lane == 0) g = ld_relaxed(ctr1) < nit1 ? atomicAdd(ctr1, 1) : nit1;
          g = __shfl_sync(0xffffffffu, g, 0);
          if (g < nit1) {
            int k = 0;
            while (tb.up[k + 1] <= g) k++;
            ti = tb.ord[k]; idx = g;
            return 1;
          }
          return __any_sync(0xffffffffu, pending) ? 3 : 0;
        }
      };
      int qk = 0, nunits = 0, pk = 0;
      bool done = false;
      while (true) {
        // publish every GEMM1 unit the consumers have finished
        while (pk < nunits && mbar_test(&epi[pk % NPQ], (pk / NPQ) & 1)) {
          if (lane == 0) {
            const int t = pq[pk % 16];
#ifndef MOEL_NOFENCE
            __threadfence();
#endif
            atomicAdd(&done1[t], 1);
            mbar_arrive(&pubfree[pk % NPQ]);
          }
          __syncwarp();
          pk++;
        }
        if (done) {
          if (pk >= nunits) break;
          __nanosleep(128);
          continue;
        }
        // keep the item queue full
        if (qk >= ITQ && !mbar_test(&itq_empty[qk % ITQ], ((qk / ITQ) - 1) & 1)) { __nanosleep(64); continue; }
        int ti = 0, idx = 0;
        const int kind = decide(ti, idx);
        if (kind == 3) { __nanosleep(256); continue; }
        if (lane == 0) {
          if (kind == 1) pq[nunits % 16] = ti;
          itq[3 * (qk % ITQ)] = kind; itq[3 * (qk % ITQ) + 1] = ti; itq[3 * (qk % ITQ) + 2] = idx;
          mbar_arrive(&itq_full[qk % ITQ]);
        }
        __syncwarp();
        if (kind == 1) nunits++;
        qk++;
        if (kind == 0) done = true;
      }
    } else if (warp >= NCW + 2) {
      if (MOEL_MODE != 2) issuer2_loop(warp - NCW - 2, iq, post, full, ranks_ready, pair_tok, x, lane);
    } else if (warp == NCW && lane == 0) {
      // ---------------------------------------------- poster: arena allocation and stage posting of claimed items
      int it = 0, rel = 0, head = 0, tail = 0;
#if MOEL_PROF
      int nprof = 0;
#endif
      const uint32_t abase = smem_u32(smem);
      auto release_one = [&]() {
        mbar_wait(&empty[rel % NSLOT], (rel / NSLOT) & 1);
        rel++;
        tail = rel < it ? pst[rel % NSLOT] : head;
      };
      auto alloc = [&](int sz) -> int {
        while (true) {
          const int inflight = it - rel;
          if (inflight < NSLOT) {
            if (inflight == 0) return 0;
            if (head > tail) {
              if (head + sz <= ARENA) return head;
              if (sz <= tail) return 0;
            } else if (head < tail) {
              if (head + sz <= tail) return head;
            }
          }
          release_one();
        }
      };
      for (int qk = 0;; qk++) {
        mbar_wait(&itq_full[qk % ITQ], (qk / ITQ) & 1);
        const int kind = itq[3 * (qk % ITQ)], ti = itq[3 * (qk % ITQ) + 1], idx = itq[3 * (qk % ITQ) + 2];
        mbar_arrive(&itq_empty[qk % ITQ]);
        if (kind == 0) {  // stop marker
          while (it + NISS - 1 - rel >= NSLOT) release_one();
          const int s = it % NSLOT;
          desc[s] = Desc{0, 0, -1, 0};
          mbar_arrive_cnt(&full[s], 33);
          if (MOEL_MODE != 2)
            for (int j = 0; j < NISS; j++) post_stop2(iq, post, (it + j) % NSLOT);
          break;
        }
        int u, ks0, nk;
        const uint8_t* wpk; const uint8_t* bt; int RB;
        if (kind == 1) {
          int k = 0;
          while (tb.up[k + 1] <= idx) k++;
          u = idx - tb.up[k]; ks0 = 0; nk = NKS;
          wpk = w13p; bt = bt1; RB = 2 * I / 256;
        } else {
          { const int s2 = s2_of(tb.cfg[ti]); u = idx / s2; ks0 = (idx % s2) * (NKS / s2); nk = NKS / s2; }
          wpk = w2p; bt = bt2; RB = H / 256;
          (void)ld_acquire(&done1[ti]);  // acquire the tile's inter (complete when claimed); the issuers fence the
                                         // async proxy (flags 1) before their bulk copies of it
        }
        const int e = tb.e[ti], c = tb.cfg[ti], G = cfg_G(c), Np = cfg_np(c);
        const int rb = u / G, part = u % G;
        const int wbytes = WIMG / G, bbytes = Np * 256, sz = wbytes + bbytes;
#if MOEL_PROF
        if (nprof < 32) MOEL_STAMP(2, 6 + nprof, gtime() | ((unsigned long long)(ti + (kind == 2 ? 128 : 0)) << 56));
        nprof++;
        MOEL_STAMP(2, 5, nprof);
#endif
        const uint8_t* wsrc = wpk + ((size_t)e * RB + rb) * NKS * WIMG;
        const uint8_t* bsrc = bt ? bt + (size_t)tb.brow[ti] * NKS * 256 : nullptr;
        for (int ks = ks0; ks < ks0 + nk; ks++, it++) {
          const int off = alloc(sz), s = it % NSLOT;
          pst[s] = off;
          head = off + sz;
          desc[s] = Desc{off, off + wbytes, ti | u << 8 | nk << 16 | (kind == 2) << 24, 0};
          if (MOEL_MODE == 2) { mbar_arrive_cnt(&full[s], 33); continue; }
          const int fl = kind == 2 ? 1 : (MOEL_XGATHER == 2 ? 16 : (bt1 ? 8 : 4));
          mbar_expect_tx(&full[s], (fl & 9) ? sz : wbytes);   // gathered GEMM1 B arrives by cp.async (issuer arrivals)
          post_stage2(iq, post, s, abase + off, wsrc + (size_t)ks * WIMG, G, part,
                      fl == 16 ? bt1 : (bsrc ? bsrc + (size_t)ks * Np * 256 : nullptr), bbytes, fl, tb.r0[ti],
                      tb.n[ti], Np, ks);
        }
      }
#if MOEL_PROF
      MOEL_STAMP(2, 38, gtime());
#endif
    }
    return;
  }

  // -------------------------------------------------- consumers (4 warpgroups)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  {  // pair ranks (pairs ordered by expert, then entry index) -> pair_tok; CTA 0 also writes slot_pair for combine
    const unsigned lt = (1u << lane) - 1;
    for (int c0 = 0; c0 < nent; c0 += NCW * 32) {
      const int i = c0 + tid;
      int l = -1;
      if (i < nent) { l = ids[i] - local_start; if (l < 0 || l >= E) l = -1; }
      const unsigned m = __match_any_sync(0xffffffffu, l);
      ((int*)wc)[tid] = 0;
      asm volatile("bar.sync 1, 512;" ::: "memory");
      if (l >= 0 && (m & lt) == 0) wc[warp][l] = __popc(m);
      asm volatile("bar.sync 1, 512;" ::: "memory");
      if (tid < MAXE) {
        int sacc = base[tid];
        for (int w = 0; w < NCW; w++) { const int v = wc[w][tid]; wc[w][tid] = sacc; sacc += v; }
        base[tid] = sacc;
      }
      asm volatile("bar.sync 1, 512;" ::: "memory");
      if (i < nent) {
        int p = -1;
        if (l >= 0) { p = off[l] + wc[warp][l] + __popc(m & lt); pair_tok[p] = i / TOPK; }
        if (blockIdx.x == 0 && !with_prep) slot_pair[i] = p;
      }
      asm volatile("bar.sync 1, 512;" ::: "memory");
    }
    if (tid == 0) mbar_arrive(ranks_ready);
  }
  int it = 0, pk = 0;
  float accbuf[MAXACC];
  while (true) {
    const int s = it % NSLOT;
    mbar_wait(&full[s], (it / NSLOT) & 1);
    const Desc d = desc[s];
#if MOEL_PROF
    if (threadIdx.x == 0 && it == 0) MOEL_STAMP(2, 3, gtime());
#endif
    if (d.info < 0) {
#if MOEL_PROF
      if (threadIdx.x == 0) MOEL_STAMP(2, 4, gtime());
#endif
      break;
    }
    const int ti = d.info & 0xFF, u = (d.info >> 8) & 0xFF, nks = (d.info >> 16) & 0x3F, phase = (d.info >> 24) & 1 ? 2 : 1;
    consume_any(cfg_W(tb.cfg[ti]), phase, smem, full, empty, desc, it, ti, u, nks, false, tb, phase == 1 ? gs13 : gs2,
                bt2, y, warp, lane, accbuf);
    if (phase == 1) {  // hand the unit's inter to the publisher warp
      __syncwarp();
      if (lane == 0) {
        if (pk >= NPQ) mbar_wait(&pubfree[pk % NPQ], ((pk / NPQ) - 1) & 1);
        mbar_arrive(&epi[pk % NPQ]);
      }
      pk++;
    }
  }
}

// ---------------------------------------------------------------- combine (and clear y)
// 1 CTA per token, 512 threads x 8 columns. The token's local slots are compacted first and all their y loads are
// issued at once (unconditional loads from a clamped row), so the CTA pays one memory latency, not one per slot.
__global__ void __launch_bounds__(512) combine_kernel(const int* __restrict__ slot_pair, const float* __restrict__ topk_w,
                                                      float* __restrict__ y, const __nv_bfloat16* __restrict__ post_w,
                                                      __nv_bfloat16* __restrict__ out, Meta* __restrict__ meta) {
  const int t = blockIdx.x, tid = threadIdx.x, c0 = tid * 8;
  __shared__ float red[16][TOPK];
  pdl_trigger();
  float wv[8];
  {
    const uint4 pw = *(const uint4*)(post_w + c0);
    const __nv_bfloat162* b = (const __nv_bfloat162*)&pw;
#pragma unroll
    for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(b[i]); wv[2 * i] = 1.f + f.x; wv[2 * i + 1] = 1.f + f.y; }
  }
  pdl_wait();
  if (meta && t == 0 && tid < MAXT) {  // fused kernels' counters for the next call (all their readers are done)
    meta->done1[tid] = 0; meta->ctr2[tid] = 0;
    if (tid == 0) { meta->ctr1 = 0; meta->bt1_ready = 0; }
  }
  int pl[TOPK]; float gw[TOPK]; int nloc = 0;
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    const int p = slot_pair[t * TOPK + j];
    const float w = topk_w[t * TOPK + j];
    pl[j] = 0; gw[j] = 0.f;
    if (p >= 0) {
#pragma unroll
      for (int k = 0; k < TOPK; k++) if (k == nloc) { pl[k] = p; gw[k] = w; }
      nloc++;
    }
  }
  float4 qa[TOPK], qb[TOPK];
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    const float4* yp = (const float4*)(y + (size_t)pl[j] * H + c0);
    if (j < nloc) { qa[j] = __ldcg(yp); qb[j] = __ldcg(yp + 1); } else { qa[j] = make_float4(0, 0, 0, 0); qb[j] = qa[j]; }
  }
  float ss[TOPK];
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    qa[j].x *= wv[0]; qa[j].y *= wv[1]; qa[j].z *= wv[2]; qa[j].w *= wv[3];
    qb[j].x *= wv[4]; qb[j].y *= wv[5]; qb[j].z *= wv[6]; qb[j].w *= wv[7];
    ss[j] = qa[j].x * qa[j].x + qa[j].y * qa[j].y + qa[j].z * qa[j].z + qa[j].w * qa[j].w +
            qb[j].x * qb[j].x + qb[j].y * qb[j].y + qb[j].z * qb[j].z + qb[j].w * qb[j].w;
  }
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    if (j < nloc) {
      float4* yp = (float4*)(y + (size_t)pl[j] * H + c0);
      yp[0] = make_float4(0, 0, 0, 0); yp[1] = make_float4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (int j = 0; j < TOPK; j++)
#pragma unroll
    for (int o = 16; o; o >>= 1) ss[j] += __shfl_xor_sync(0xffffffffu, ss[j], o);
  if ((tid & 31) == 0)
#pragma unroll
    for (int j = 0; j < TOPK; j++) red[tid >> 5][j] = ss[j];
  __syncthreads();
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    if (j >= nloc) continue;
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 16; w++) tot += red[w][j];
    const float r = rsqrtf(tot / H + 1e-8f) * gw[j];
    acc[0] += qa[j].x * r; acc[1] += qa[j].y * r; acc[2] += qa[j].z * r; acc[3] += qa[j].w * r;
    acc[4] += qb[j].x * r; acc[5] += qb[j].y * r; acc[6] += qb[j].z * r; acc[7] += qb[j].w * r;
  }
  uint4 o;
  uint32_t* ow = (uint32_t*)&o;
#pragma unroll
  for (int i = 0; i < 4; i++) { __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]); ow[i] = *(uint32_t*)&b; }
  *(uint4*)(out + (size_t)t * H + c0) = o;
}

// ---------------------------------------------------------------- host side
// Workspace (zero it once; every call leaves y, hs and ucnt zero again): meta | slot_pair | y | bt1 | bt2 | hs | ucnt.
struct Workspace { Meta* meta; int* slot_pair; float* y; uint8_t* bt1; uint8_t* bt2; float* hs; int* ucnt; };
inline size_t align256(size_t b) { return (b + 255) / 256 * 256; }
inline size_t bt_rows(int max_pairs) { return (size_t)max_pairs + 32 * MAXT; }
inline size_t workspace_bytes(int max_pairs, int max_tokens) {
  return META_BYTES + align256((size_t)max_tokens * TOPK * 4) + (size_t)max_pairs * H * 4 + 2 * bt_rows(max_pairs) * NKS * 256 +
         (size_t)max_pairs * 2 * I * 4 + align256(TAILU * 4);
}
inline Workspace carve(void* base, int max_pairs, int max_tokens) {
  uint8_t* p = (uint8_t*)base; Workspace w;
  w.meta = (Meta*)p; p += META_BYTES;
  w.slot_pair = (int*)p; p += align256((size_t)max_tokens * TOPK * 4);
  w.y = (float*)p; p += (size_t)max_pairs * H * 4;
  w.bt1 = p; p += bt_rows(max_pairs) * NKS * 256;
  w.bt2 = p; p += bt_rows(max_pairs) * NKS * 256;
  w.hs = (float*)p; p += (size_t)max_pairs * 2 * I * 4;
  w.ucnt = (int*)p;
  return w;
}

template <typename K, typename... A>
inline cudaError_t launch_pdl(K kernel, int grid, int block, size_t smem, cudaStream_t st, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, args...);
}

// x [T][H] bf16, topk_ids [T][8] int32 global ids, topk_w [T][8] fp32. Local experts are
// [local_start, local_start + n_local) (local_start read from d_local_start if non-null); w13p / w2p (moe_layout_s1
// images, W13 interleaved, one expert after another) and gs13 / gs2 (fp32 per expert) are indexed by the local
// expert id. out [T][H] bf16. workspace: workspace_bytes(max_pairs, max_tokens) bytes, zeroed once before the first
// call; max_pairs >= 8 T, max_tokens >= T, T <= 1024.
inline cudaError_t launch(const __nv_bfloat16* x, const int* topk_ids, const float* topk_w, int T, int local_start,
                          const int* d_local_start, int n_local, const uint8_t* w13p, const uint8_t* w2p,
                          const float* gs13, const float* gs2, const __nv_bfloat16* post_w, __nv_bfloat16* out,
                          void* workspace, int max_pairs, int max_tokens, cudaStream_t stream, int debug_stop = 99,
                          bool pdl_prep = true) {
  if (n_local > MAXE || T > max_tokens || T * TOPK > max_pairs || T > 1024) return cudaErrorInvalidValue;
  if (T == 0) return cudaSuccess;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DSMEM);
    cudaFuncSetAttribute(fused2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DSMEM2);
    cudaFuncSetAttribute(gemm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, DSMEM);
    cudaFuncSetAttribute(gemm_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, DSMEM);
    attr = true;
  }
  Workspace w = carve(workspace, max_pairs, max_tokens);
  cudaError_t err;
#ifndef MOEL_FUSED
#define MOEL_FUSED 1
#endif
#ifndef MOEL_FUSED2
#define MOEL_FUSED2 0
#endif
#ifndef MOEL_NPREP
#define MOEL_NPREP 32    // prep CTAs beside the fused kernel
#endif
  const bool f2 = MOEL_FUSED2 && T <= MAXP2 / TOPK;
#ifndef MOEL_NPREP1
#define MOEL_NPREP1 NCTA   // prep CTAs before the fused / separate GEMM kernels
#endif
  // prep reads the routing only after griddepcontrol.wait, so with pdl_prep it may launch under its predecessor (the
  // layer's routing kernel, or the previous call's combine); all of its writes also follow that wait.
  const bool early = MOEL_EARLY && MOEL_FUSED && !f2;
  if (!f2 && !early) {
    if (pdl_prep) {
      if ((err = launch_pdl(prep_kernel, MOEL_NPREP1, 1024, 0, stream, topk_ids, T, local_start, d_local_start, n_local,
                            w.meta, w.slot_pair, x, w.bt1))) return err;
    } else {
      prep_kernel<<<MOEL_NPREP1, 1024, 0, stream>>>(topk_ids, T, local_start, d_local_start, n_local, w.meta, w.slot_pair, x, w.bt1);
    }
  }
  else if (MOEL_XGATHER == 0)
    prep_kernel<<<MOEL_NPREP, 1024, 0, stream>>>(topk_ids, T, local_start, d_local_start, n_local, w.meta, w.slot_pair, x, w.bt1);
  else if (MOEL_XGATHER == 2)
    perm_kernel<<<NCTA, 128, 0, stream>>>(x, T, w.bt1);   // xp in the bt1 area (T x 8 KB <= bt rows x 8 KB)
  if (f2) {
    if ((err = launch_pdl(fused2_kernel, NCTA, NTHR, (size_t)DSMEM2, stream, topk_ids, T, local_start, d_local_start,
                          n_local, x, w.meta, w.slot_pair, w13p, w2p, gs13, gs2, w.bt2, w.y,
                          (const uint8_t*)(MOEL_XGATHER == 1 ? nullptr : w.bt1)))) return err;
    if ((err = launch_pdl(combine_kernel, T, 512, 0, stream, (const int*)w.slot_pair, topk_w, w.y, post_w, out, w.meta))) return err;
    return cudaGetLastError();
  }
  if (MOEL_FUSED) {
    // EARLY: the fused kernel reads the routing and x only after griddepcontrol.wait (as prep does)
    if ((err = launch_pdl(fused_kernel, NCTA, NTHR, (size_t)DSMEM, stream, w.meta, w.bt1, w13p, w2p, gs13, gs2, w.bt2, w.y,
                          topk_ids, T, local_start, d_local_start, n_local, x, w.slot_pair))) return err;
    if ((err = launch_pdl(combine_kernel, T, 512, 0, stream, (const int*)w.slot_pair, topk_w, w.y, post_w, out, w.meta))) return err;
    return cudaGetLastError();
  }
  if ((err = launch_pdl(gemm_kernel<1>, NCTA, NTHR, (size_t)DSMEM, stream, w.meta, (const uint8_t*)w.bt1, w13p, gs13, w.bt2, w.y, w.hs, w.ucnt))) return err;
  if (debug_stop <= 1) return cudaGetLastError();
  if ((err = launch_pdl(gemm_kernel<2>, NCTA, NTHR, (size_t)DSMEM, stream, w.meta, (const uint8_t*)w.bt2, w2p, gs2, w.bt2, w.y, (float*)nullptr, (int*)nullptr))) return err;
  if ((err = launch_pdl(combine_kernel, T, 512, 0, stream, (const int*)w.slot_pair, topk_w, w.y, post_w, out, w.meta))) return err;
  return cudaGetLastError();
}

}  // namespace moe_large_s1
#endif  // MOE_LARGE_V3_CUH

// moe_dq_s1: the NVFP4 x BF16 consumer of the muse_moe_w4a16 kernels (sm_90a, mma.sync m16n8k16, FP32 accumulate).
// Owner: dequant agent. Image layout: dq/moe_layout_v2.py (repack) / dq/moe_layout_v2.cuh. Measured in dq/bench.cu.
//
// WEIGHT IMAGE (one 256-row x 128-K stage, 18,432 B; v2 = v1 + three lossless changes):
//   codes  [warp 16][lane 32][32 B] at w * 1024 + lane * 32: 8 words, word 4 sc + s = sub-chunk sc, k-step s
//          (same code bits as v1), BUT lanes with (lane >> 2) & 1 store sub-chunk 1's 16 B first (no bank conflict
//          between lanes L and L + 4), and 8 bits of each word are XOR-encoded so that the 4th A register needs one
//          LOP3:  a0 = q & M, a1 = (q << 4) & M, a2 = rotl(q, 10) & M, a3 = ((q << 6) ^ (q >> 2)) & M,
//          M = 0x81C081C0, each reading as code * 2^-126 in bf16 (sign 15, magnitude 6..8, +16 for the high half).
//   scales [warp 16][lane 32][4 B] at 16384 + w * 128 + lane * 4: the lane's 4 ue4m3 bytes s0g, s0g8, s1g, s1g8
//          (sub-chunk sc, rows g / g + 8) bit-permuted into one word: s0g at bits 4..11, s0g8 at 20..27,
//          s1g at bits 28..31 + 0..3, s1g8 at 12..19, so  w & 0x07F007F0 = {s0g, s0g8} * 2^-120 and
//          rotl(w, 8) & 0x07F007F0 = {s1g, s1g8} * 2^-120 as bf16x2 (exact, e4m3 subnormals and 0 included).
// Result: acc += (W * 2^-8) * B; multiply by 256 * global scale in the epilogue (as v1).
//
// RING (consumer side; the producer must match): stage buffers of STG bytes (multiple of 16) at base + s * STG,
// NS even, used in PAIRS (2p, 2p + 1):
//   [0, 18432)  the weight image stage        [18432, ...)  B tile: token row n at 18432 + n * XSTRIDE (natural K)
//   [STG - 64, STG) tail: +0 full mbarrier, +8 empty mbarrier (both used in the pair's FIRST stage only),
//                         +16 u32 descriptor (every stage; a bit of `last_mask` ends a work item)
//   full(pair) completes when both stages (weights + B) have landed: expect_tx = both stages' bytes (+ the B
//   loaders' arrivals for both stages); empty(pair) has count 16 (one arrive per consumer warp after both stages).
//   Both stages' descriptors must be written before the pair's full barrier completes (release before it).
// Why pairs: one try_wait + one arrive per 2 stages (-64 clk/stage at NT = 1). Why the tail: one running offset
// addresses everything with LDS [R + imm]; with separate barrier / descriptor arrays ptxas rematerializes S2R /
// LEA / lane offsets inside the loop (+23 instr / warp-stage).
//
// v2 (2026-11-03): WHICH FORM PER TOKEN-TILE COUNT (microbench clk per 32,768-weight stage, 1.79-1.80 GHz, items of
// length 3,1,2,5,7,4 so that items end mid-pair; mma.sync consume_item in brackets):
//   NT = 1      consume_item<1, XSTRIDE>       (mma.sync m16n8k16)   753
//   NT = 2      consume_item_wg<2, 1>          (wgmma RS m64n16k16)  870   [943]   +8%
//   NT = 3      consume_item_wg<3, 1>          (m64n24k16)           928   [1102]  +19%
//   NT = 4      consume_item_wg<4, 1>          (m64n32k16)           993   [1343]  +35%
//   The wgmma form needs the B tile of each stage in the permuted core-matrix layout described at stage_wg (the
//   large-T path's B layout); the weight image, ring, tail and descriptors are the same as consume_item's. All 16
//   consumer warps (4 warpgroups of 64 rows) call it together. Its ring offset and B descriptors stay in uniform
//   registers because the offset passes through a lane-0 SHFL each pair (without it: +60 instr/pair of R2UR/IMAD.X).
#pragma once
#include <cstdint>

namespace moe_dq_s1 {

constexpr uint32_t M = 0x81C081C0u;
constexpr int STAGE_W = 18432;                                  // weight bytes per stage
constexpr int TAIL_FULL = 64, TAIL_EMPTY = 56, TAIL_DESC = 48;  // tail offsets, counted back from the stage's end

// ---------------------------------------------------------------- primitives
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ uint32_t mul_lo(uint32_t a, uint32_t s) {  // a * {lo(s), lo(s)} (HMUL2 ... .H0_H0)
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t mul_hi(uint32_t a, uint32_t s) {  // a * {hi(s), hi(s)} (HMUL2 ... .H1_H1)
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// shared loads on 32-bit addresses (volatile: they stay after the barrier wait, a volatile asm with "memory")
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nDQW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra DQW_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}

// ---------------------------------------------------------------- dequant (per 8 weights: 4 LOP3 + 4 shifts + 4 HMUL2)
// one code word -> the 4 A registers of one k-step, scaled by bs = {s(row g), s(row g + 8)} * 2^118
__device__ __forceinline__ void deq_word(uint32_t w, uint32_t bs, uint32_t (&r)[4]) {
  r[0] = mul_lo(w & M, bs);
  r[1] = mul_hi((w << 4) & M, bs);
  r[2] = mul_lo(__funnelshift_l(w, w, 10) & M, bs);
  r[3] = mul_hi(((w << 6) ^ (w >> 2)) & M, bs);
}
// the lane's scale word -> bs of sub-chunk 0 / 1 (7 instr: 2 LOP3, 1 SHF, 4 HMUL2; exact, 0 stays 0)
__device__ __forceinline__ uint32_t scale_bf16(uint32_t x) {  // x = {s, s'} * 2^-120 as bf16 bits (masked)
  return hmul2(hmul2(x, 0x7F007F00u), 0x77007700u);           // * 2^127 * 2^111 -> * 2^118
}
__device__ __forceinline__ void scales(uint32_t sw, uint32_t& bs0, uint32_t& bs1) {
  bs0 = scale_bf16(sw & 0x07F007F0u);
  bs1 = scale_bf16(__funnelshift_l(sw, sw, 8) & 0x07F007F0u);
}

// ---------------------------------------------------------------- one warp-stage (16 rows x 128 K = 2,048 weights)
// q0 / q1: the lane's sub-chunk 0 / 1 words, sw: its scale word, xb: shared address of its B bytes (token row g,
// byte 32 t of the stage's B tile; token tile nt at + nt * 8 * XSTRIDE). k-steps alternate between acc and acc2
// (two accumulate chains of 4 HMMAs per stage instead of one of 8): the result is acc + acc2.
// scale prep for the mapped bytes b' = s + 0x70 (normal E4M3 s = 8..126): bf16(s * 2^118) = 0x7000 | (b' << 4)
// (= 0x7700 + (s << 4)); one LOP3 per sub-chunk pair. Exact for normal s only: other experts keep raw bytes + scales().
__device__ __forceinline__ void scales_fast(uint32_t sw, uint32_t& bs0, uint32_t& bs1) {
  uint32_t r0, r1;
  asm("lop3.b32 %0, %1, 0x0FF00FF0, 0x70007000, 0xEA;" : "=r"(r0) : "r"(sw));
  asm("lop3.b32 %0, %1, 0x0FF00FF0, 0x70007000, 0xEA;" : "=r"(r1) : "r"(__funnelshift_l(sw, sw, 8)));
  bs0 = r0; bs1 = r1;
}
template <int NT, int XSTRIDE, bool FAST = false>
__device__ __forceinline__ void stage(const uint4 q0, const uint4 q1, uint32_t sw, uint32_t xb,
                                      float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t bs0, bs1;
  if (FAST) scales_fast(sw, bs0, bs1); else scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4];
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const uint4 b0 = lds128(xb + 128 * sc + nt * 8 * XSTRIDE), b1 = lds128(xb + 128 * sc + nt * 8 * XSTRIDE + 16);
      mma(acc[nt], r[0][0], r[0][1], r[0][2], r[0][3], b0.x, b0.y);
      mma(acc2[nt], r[1][0], r[1][1], r[1][2], r[1][3], b0.z, b0.w);
      mma(acc[nt], r[2][0], r[2][1], r[2][2], r[2][3], b1.x, b1.y);
      mma(acc2[nt], r[3][0], r[3][1], r[3][2], r[3][3], b1.z, b1.w);
    }
  }
}

// ---------------------------------------------------------------- wgmma RS form (NT >= 3): the same A registers
// One warpgroup (4 consecutive warps = 64 rows) per wgmma m64n(8 NT)k16; B from shared memory, K-major core matrices
// (8 tokens x 16 B), LBO 128 B, SBO 2048 B, PERMUTED K: k-step j = 4 sc + s occupies chunks 2 j, 2 j + 1 and its
// logical k = 2 t + e (e = 0, 1) / 8 + 2 t + e hold the activation of physical k 64 sc + 16 t + 4 s + e / + 2 + e.
// bdesc0 = descriptor of the stage's B tile; acc[4 NT] = the m64nN f32 fragment (same per-n-tile layout as mma.sync).
__device__ __forceinline__ uint64_t wg_bdesc(uint32_t saddr) {
  return (uint64_t)(((saddr & 0x3FFFF) >> 4) | ((128 >> 4) << 16)) | ((uint64_t)(2048 >> 4) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int NT> struct WGB;
template <> struct WGB<1> {
  __device__ __forceinline__ static void mma(float (&d)[4], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WGB<2> {
  __device__ __forceinline__ static void mma(float (&d)[8], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WGB<3> {
  __device__ __forceinline__ static void mma(float (&d)[12], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WGB<4> {
  __device__ __forceinline__ static void mma(float (&d)[16], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <int NT> __device__ __forceinline__ void wg_fence_acc(float (&acc)[4 * NT]) {
#pragma unroll
  for (int i = 0; i < 4 * NT; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
}
// one warp-stage in wgmma form: per sub-chunk a batch of 4 wgmmas (one per k-step), drained before the next batch
template <int NT>
__device__ __forceinline__ void stage_wg(const uint4 q0, const uint4 q1, uint32_t sw, uint64_t bdesc0, float (&acc)[4 * NT]) {
  uint32_t bs0, bs1;
  scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4];
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
    wg_fence(); wg_fence_acc<NT>(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WGB<NT>::mma(acc, r[s], bdesc0 + (uint64_t)((4 * sc + s) * 16));
    wg_commit(); wg_fence_acc<NT>(acc); wg_wait0(); wg_fence_acc<NT>(acc);
  }
}

__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
// A PAIR of stages in wgmma form with one batch in flight: batch k + 1's dequant overlaps batch k's wgmmas
// (wait_group 1 before an A register set is rewritten); drained (wait_group 0) at the end, so the caller may release
// the pair's buffers right after. qa / qb: stage A / B words (sub-chunk 0, 1), swa / swb scale words, da / db the
// stages' B descriptors.
template <int NT>
__device__ __forceinline__ void pair_wg(const uint4 qa0, const uint4 qa1, uint32_t swa, uint64_t da,
                                        const uint4 qb0, const uint4 qb1, uint32_t swb, uint64_t db, float (&acc)[4 * NT]) {
  uint32_t s00, s01, s10, s11;
  scales(swa, s00, s01); scales(swb, s10, s11);
  uint32_t r0[4][4], r1[4][4];
#pragma unroll
  for (int k = 0; k < 4; k++) {  // batch k = stage k / 2, sub-chunk k % 2
    const uint4 q = k == 0 ? qa0 : k == 1 ? qa1 : k == 2 ? qb0 : qb1;
    const uint32_t bs = k == 0 ? s00 : k == 1 ? s01 : k == 2 ? s10 : s11;
    const uint64_t d = (k < 2 ? da : db) + (uint64_t)((k & 1) * 64);
    uint32_t (&r)[4][4] = (k & 1) ? r1 : r0;
    if (k >= 2) wg_wait1();  // batch k - 2 (same register set) has completed
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
    wg_fence(); wg_fence_acc<NT>(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WGB<NT>::mma(acc, r[s], d + (uint64_t)(s * 16));
    wg_commit(); wg_fence_acc<NT>(acc);
  }
  wg_wait0(); wg_fence_acc<NT>(acc);
}

// ---------------------------------------------------------------- the ring consumer
// Per-lane addresses (shared space) and the ring geometry; build once per kernel. Everything comes out of a SHFL
// so that ptxas cannot rematerialize it (S2R / LEA / LDC) inside the loop. step = STG, end = NS * STG (NS even).
struct Lane { uint32_t c0, c1, sc, b, base, step, end; bool leader; };
__device__ __forceinline__ uint32_t pin(uint32_t x) {  // identity through a SHFL: ptxas cannot rematerialize it
  return __shfl_sync(0xffffffffu, x, threadIdx.x & 31);
}
template <int XSTRIDE>
__device__ __forceinline__ Lane lane_setup(uint32_t ring_base, int warp, uint32_t step, uint32_t end) {
  const uint32_t ln = threadIdx.x & 31, tp = (uint32_t)warp * 32 + ln, g = ln >> 2, t = ln & 3, h = (ln >> 2) & 1;
  Lane L;
  L.base = __shfl_sync(0xffffffffu, ring_base, 0);  // warp-uniform values: SHFL from lane 0 (uniform registers)
  L.c0 = pin(ring_base + tp * 32 + 16 * h); L.c1 = pin(ring_base + tp * 32 + 16 - 16 * h);
  L.sc = pin(ring_base + 16384 + tp * 4);
  L.b = pin(ring_base + STAGE_W + g * XSTRIDE + 32 * t);
  L.step = __shfl_sync(0xffffffffu, step, 0); L.end = __shfl_sync(0xffffffffu, end, 0);
  L.leader = pin(ln) == 0;
  return L;
}
// Ring position, kept by the caller across work items: o = offset of the current pair's first stage,
// ph = parity of its barriers, half = 1 when the pair's first stage was the last stage of the previous item,
// ready = 1 when the current pair's full barrier was already seen complete (consume_item_tw). {0, 0, 0} or
// {0, 0, 0, 0} starts the ring.
struct RingPos { uint32_t o, ph, half, ready; };
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {  // non-blocking, acquire
  uint32_t ok;
  asm volatile("{.reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
template <int NT, int XSTRIDE>
__device__ __forceinline__ void stage_at(const Lane& L, uint32_t so, float (&acc)[NT][4], float (&acc2)[NT][4]) {
  stage<NT, XSTRIDE>(lds128(L.c0 + so), lds128(L.c1 + so), lds32(L.sc + so), L.b + so, acc, acc2);
}
// PADDING (NOP) STAGES. A stage whose B readiness depends on this CTA's consumers having finished earlier stages
// (e.g. GEMM2 stages validated against inter rows that this CTA's own GEMM1 head pieces write) must never share a pair
// with those stages, or the pair's full barrier closes a cycle. So when a phase must start on a pair boundary and
// the previous phase ended on a pair's FIRST stage, the producer issues a NOP stage as the pair's second stage:
// descriptor with a nop_mask bit, no copy, the producer's arrival only (a plain arrive, no expect_tx), the B loaders'
// arrivals without rows. The consumer's outer loop calls skip_nop BEFORE peeking the next item's descriptor (the
// peek picks the consumer form / NT): if the pair's second stage is a NOP, the warp releases the pair (its full wait
// was done when the first stage was consumed) and moves to the next pair. consume_item / consume_item_wg never see
// a NOP when skip_nop is called first. Returns true when it skipped.
__device__ __forceinline__ bool skip_nop(uint32_t ring_base, uint32_t step, uint32_t end, RingPos& rp, unsigned nop_mask,
                                         bool leader) {
  if (!rp.half) return false;
  const unsigned d = lds32(ring_base + rp.o + 2 * step - TAIL_DESC);
  if (!(d & nop_mask)) return false;
  if (leader) mbar_arrive(ring_base + rp.o + step - TAIL_EMPTY);
  rp.o += 2 * step;
  if (rp.o == end) { rp.o = 0; rp.ph ^= 1; }
  rp.half = 0; rp.ready = 0;
  return true;
}
// Consume one work item (stages until a descriptor has a bit of last_mask); returns that descriptor.
// acc / acc2 accumulate (zero both at the item's start, use acc + acc2). The hot path is one basic block per
// pair (both descriptors read after the pair's wait); an item that ends on a pair's first stage leaves half = 1.
template <int NT, int XSTRIDE>
__device__ __forceinline__ unsigned consume_item(const Lane& L, RingPos& rp, unsigned last_mask,
                                                 float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t o = rp.o, ph = rp.ph;
  const uint32_t step = L.step;
  if (rp.half) {  // the pair's first stage belonged to the previous item (its full wait is done)
    const unsigned d = lds32(L.base + o + 2 * step - TAIL_DESC);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    rp.half = 0;
    if (d & last_mask) { rp.o = o; rp.ph = ph; return d; }
  }
  for (;;) {
    mbar_wait(L.base + o + step - TAIL_FULL, ph);
    const unsigned d0 = lds32(L.base + o + step - TAIL_DESC), d1 = lds32(L.base + o + 2 * step - TAIL_DESC);
    if (d0 & last_mask) {  // the item ends on the pair's first stage
      stage_at<NT, XSTRIDE>(L, o, acc, acc2);
      rp.o = o; rp.ph = ph; rp.half = 1;
      return d0;
    }
    stage_at<NT, XSTRIDE>(L, o, acc, acc2);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);  // after the pair's last mma.sync.aligned
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    if (d1 & last_mask) { rp.o = o; rp.ph = ph; return d1; }
  }
}
// consume_item with the NEXT pair's full barrier tested (test_wait, non-blocking) between the two stages of the
// current pair, so its latency hides under the second stage; the blocking try_wait runs only if it was not complete.
template <int NT, int XSTRIDE>
__device__ __forceinline__ unsigned consume_item_tw(const Lane& L, RingPos& rp, unsigned last_mask,
                                                    float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t o = rp.o, ph = rp.ph, ready = rp.ready;
  const uint32_t step = L.step;
  if (rp.half) {  // the pair's first stage belonged to the previous item (its full wait is done)
    const unsigned d = lds32(L.base + o + 2 * step - TAIL_DESC);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    rp.half = 0; ready = 0;
    if (d & last_mask) { rp.o = o; rp.ph = ph; rp.ready = 0; return d; }
  }
  for (;;) {
    if (!ready) mbar_wait(L.base + o + step - TAIL_FULL, ph);
    const unsigned d0 = lds32(L.base + o + step - TAIL_DESC), d1 = lds32(L.base + o + 2 * step - TAIL_DESC);
    if (d0 & last_mask) {  // the item ends on the pair's first stage
      stage_at<NT, XSTRIDE>(L, o, acc, acc2);
      rp.o = o; rp.ph = ph; rp.half = 1; rp.ready = 1;
      return d0;
    }
    stage_at<NT, XSTRIDE>(L, o, acc, acc2);
    uint32_t on = o + 2 * step, phn = ph;
    if (on == L.end) { on = 0; phn ^= 1; }
    ready = mbar_test(L.base + on + step - TAIL_FULL, phn);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);  // after the pair's last mma.sync.aligned
    o = on; ph = phn;
    if (d1 & last_mask) { rp.o = o; rp.ph = ph; rp.ready = ready; return d1; }
  }
}
// consume_item in wgmma RS form (NT >= 2; the B tile of each stage in the permuted core-matrix layout at STAGE_W, see
// stage_wg). acc = the m64n(8 NT) fragment (acc[4 nt + j] == mma.sync's acc[nt][j]); zero it at the item's start.
// OVL = 1: the hot path overlaps a pair's 4 wgmma batches with the next batch's dequant (pair_wg).
template <int NT, int OVL>
__device__ __forceinline__ unsigned consume_item_wg(const Lane& L, RingPos& rp, unsigned last_mask, float (&acc)[4 * NT]) {
  uint32_t o = rp.o, ph = rp.ph;
  const uint32_t step = L.step;
  if (rp.half) {
    const unsigned d = lds32(L.base + o + 2 * step - TAIL_DESC);
    const uint32_t so = o + step;
    stage_wg<NT>(lds128(L.c0 + so), lds128(L.c1 + so), lds32(L.sc + so), wg_bdesc(L.base + so + STAGE_W), acc);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);  // stage_wg drained its wgmmas
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    rp.half = 0;
    if (d & last_mask) { rp.o = o; rp.ph = ph; return d; }
  }
  for (;;) {
    o = __shfl_sync(0xffffffffu, o, 0);  // warp-uniform: keeps the wgmma descriptors in uniform registers
    mbar_wait(L.base + o + step - TAIL_FULL, ph);
    // the B tiles may have been written by generic-proxy stores / non-bulk cp.async (B loaders): order them before
    // this thread's wgmma (async-proxy) reads (writes -> loaders' arrive (release) -> this wait (acquire) -> fence)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const unsigned d0 = lds32(L.base + o + step - TAIL_DESC), d1 = lds32(L.base + o + 2 * step - TAIL_DESC);
    if (d0 & last_mask) {
      stage_wg<NT>(lds128(L.c0 + o), lds128(L.c1 + o), lds32(L.sc + o), wg_bdesc(L.base + o + STAGE_W), acc);
      rp.o = o; rp.ph = ph; rp.half = 1;
      return d0;
    }
    const uint32_t o2 = o + step;
    if (OVL) {
      pair_wg<NT>(lds128(L.c0 + o), lds128(L.c1 + o), lds32(L.sc + o), wg_bdesc(L.base + o + STAGE_W),
                  lds128(L.c0 + o2), lds128(L.c1 + o2), lds32(L.sc + o2), wg_bdesc(L.base + o2 + STAGE_W), acc);
    } else {
      stage_wg<NT>(lds128(L.c0 + o), lds128(L.c1 + o), lds32(L.sc + o), wg_bdesc(L.base + o + STAGE_W), acc);
      stage_wg<NT>(lds128(L.c0 + o2), lds128(L.c1 + o2), lds32(L.sc + o2), wg_bdesc(L.base + o2 + STAGE_W), acc);
    }
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);  // every wgmma of the pair has completed
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    if (d1 & last_mask) { rp.o = o; rp.ph = ph; return d1; }
  }
}
// Fallback ring with one full / empty barrier PER STAGE (each stage's own tail; NS any): same contract, rp.half
// unused. ~8% slower than the pair ring at NT <= 2 in the microbench, but the first stage of a burst does not wait
// for its partner's bytes.
template <int NT, int XSTRIDE>
__device__ __forceinline__ unsigned consume_item_1(const Lane& L, RingPos& rp, unsigned last_mask,
                                                   float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t o = rp.o, ph = rp.ph;
  const uint32_t step = L.step;
  for (;;) {
    mbar_wait(L.base + o + step - TAIL_FULL, ph);
    const unsigned d = lds32(L.base + o + step - TAIL_DESC);
    stage_at<NT, XSTRIDE>(L, o, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += step;
    if (o == L.end) { o = 0; ph ^= 1; }
    if (d & last_mask) { rp.o = o; rp.ph = ph; return d; }
  }
}

}  // namespace moe_dq_s1

// Routed experts for few tokens (T <= 32), NVFP4 weights x BF16 activations, sm_90a: one persistent kernel.
// Needs moe_dq_s1.cuh (the dequant + mma.sync consumer) included before this file.
//
// Work (per instance = one local expert and up to 8 of its tokens):
//   GEMM1 unit u (0..127), WIDE: 64 image rows (32 gate + 32 up features, interleaved 8 + 8 per 16-row slice) x the
//     full K = 4096, as 8 stages of 64 rows x 512 K (18,432 B). Warpgroup g of the CTA owns K quarter g of every
//     stage, warp 4g + w' its 16-row slice w'. The epilogue warp sums the 4 quarters, applies SwiGLU and stores the
//     32 inter features of the unit's tokens. No cross-CTA partials.
//   GEMM2 piece (kp, rb2), TALL: 256 output rows (rb2) x 256 K (stages 2kp, 2kp + 1 of the layout-v2 image, 128 K
//     each); y += piece (fp32 red.add). The B operand of a tall stage is 256 B per token.
// Schedule: GEMM1 units split statically, unit k to CTA k % 132 (wave order); GEMM2 pieces claimed from a counter
// (the next claim taken ahead), instance-major then K-major, so a piece needs only GEMM1 units finished long before.
//
// Hand-offs:
//   ring of stage pairs: full (W issuer arrive.expect_tx + 32 B-loader arrivals; for a GEMM1 pair the B loader's lane 0
//     arrives with expect_tx and copies one 2 KB x row slice per token in bulk), empty (16 consumer warps),
//     dbar (the pair's descriptors are written; W issuer -> B loaders);
//   unit partials: smem slots (2), red_full (16 consumer warps) / red_empty (epilogue warp);
//   inter (GEMM1 -> GEMM2, across CTAs): every 32-bit word is written once per call with st.relaxed.gpu and read
//     with ld.relaxed.gpu (single-copy atomic on both sides); the reader re-reads a 16-byte chunk while any of its
//     words is still the sentinel 0xFFFFFFFF, which cvt.rn.bf16x2.f32 never produces (NaN is canonical 0x7FFF).
//     No gpu-scope fence on the stream path. Two parity buffers: a call uses parity gen & 1 and puts the sentinel
//     back into the rows the previous call wrote in the other parity;
//   y (GEMM2 -> combine): red.add into a zero buffer of parity gen & 1; the epilogue warp of each CTA (the only
//     writer of inter and y), after its last item, fences and adds 1 to the done counter; the consumer warps of CTA
//     t < T wait for 132 x gen and combine token t. The next call zeroes the y rows this call used (with the inter
//     sentinel reset, after its first epilogue item, off the startup and the tail).
// Per-call state: gen = atomicAdd(start, 1) / 132 + 1 (each call adds exactly 132; taken by the epilogue warp and
// published through an mbarrier, so that the first weight copies do not wait for it); done grows by 132 per call;
// the claim counter of parity gen & 1 was zeroed by the previous call.
#pragma once
#ifndef MOE_R3_MUTANT  // correctness controls only: 1 = GEMM2 B words not validated, 2 = y not re-zeroed,
#define MOE_R3_MUTANT 0  // 3 = combine does not wait for the done counter, 4 = inter sentinels not reset,
#endif                   // 5 = the previous call's claim counter not zeroed
#ifndef MOE_R3_DELAY_US  // order probe only: CTA 7's epilogue warp waits this long before its first GEMM1 unit
#define MOE_R3_DELAY_US 0
#endif
#ifndef MOE_R3_HEAD_NS  // the W issuer waits this long after its first (half) item before filling the rest of the ring,
#define MOE_R3_HEAD_NS 300  // so that every CTA's first item is ahead of the ring fill in the HBM queues
#endif
#ifndef MOE_R3_DIAG  // diagnostics only: phase stamps and the dbg switches
#define MOE_R3_DIAG 0
#endif
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace moe_r3_s1 {
constexpr bool SCMAP = false;
constexpr int G4MIN = 16;   // 4-pair GEMM2 pieces from this T on

constexpr int H = 4096, I = 4096, TOPK = 8, MAXE = 32, NCTA = 132, NCW = 16, NTHR = 640;
constexpr int MAXT = 32, MAXP = MAXT * TOPK, MAXI = 64;  // instances: sum over experts of ceil(cnt / 8) <= 64
constexpr int STAGE_W = 18432;
// B tile of a pair, one row per token (16 B of padding per row: rows land 16 B apart in the banks):
//   wide (GEMM1): XS1 = 2,064 B per row = the token's K 1024 jp .. 1024 jp + 1023 (stage s at 1024 s, quarter g at 256 g)
//   tall (GEMM2): XS2 = 528 B per row = the token's K 256 kp .. 256 kp + 255 (stage s at 256 s)
constexpr int XS1 = 2064, XS2 = 528;
// ring of stage PAIRS: [weights stage 0][weights stage 1] (one contiguous bulk copy) [B tile] [tail]
constexpr int PB0 = 2 * STAGE_W, PBB = 8 * XS1, PTAIL = PB0 + PBB, PAIRB = PTAIL + 128;   // 53,504 B per pair
constexpr int U1 = 2 * I / 64, JST = 8, RB2 = H / 256, KS2 = I / 128, PIECES2 = RB2 * (KS2 / 2);
constexpr unsigned SENT = 0xFFFFFFFFu;
constexpr int SLOTB = NCW * 32 * 16;                               // one partial slot: [warp][lane] float4
// item descriptor: inst (6 bits) | unit or rb2 (7) << 6 | first stage j0 or kp (4) << 13 | G2 << 17 | LAST << 18 |
// STOP << 19 | HALF << 20. A GEMM1 item is wide stages j0, j0 + 1, or j0 only if HALF: a CTA's first unit is split
// (0) (1 2) (3 4) (5 6) (7) so that its first item lands early; other units (0 1) (2 3) (4 5) (6 7). A GEMM2 item
// is tall stages 2 kp, 2 kp + 1.
constexpr unsigned D_G2 = 1u << 17, D_LAST = 1u << 18, D_STOP = 1u << 19, D_HALF = 1u << 20, D_EXACT = 1u << 21;
__host__ __device__ __forceinline__ unsigned dsc(int i, int u, int jp, bool g2) {
  return (unsigned)i | ((unsigned)u << 6) | ((unsigned)jp << 13) | (g2 ? D_G2 : 0u);
}
__device__ __forceinline__ int d_i(unsigned d) { return d & 63; }
__device__ __forceinline__ int d_u(unsigned d) { return (d >> 6) & 127; }
__device__ __forceinline__ int d_jp(unsigned d) { return (d >> 13) & 15; }

struct Ctl {
  unsigned start; unsigned pad0[31];
  unsigned done; unsigned pad1[31];
  unsigned claim[2]; unsigned Pprev[2]; unsigned pad2[28];
};
constexpr size_t CTL_BYTES = ((sizeof(Ctl) + 255) / 256) * 256;
inline size_t workspace_bytes() { return CTL_BYTES + 2 * (size_t)MAXP * H * 2 + 2 * (size_t)MAXP * H * 4; }
struct Workspace { Ctl* ctl; unsigned* inter; float* y; };
inline Workspace carve(void* base) {
  uint8_t* p = (uint8_t*)base; Workspace w;
  w.ctl = (Ctl*)p; p += CTL_BYTES;
  w.inter = (unsigned*)p; p += 2 * (size_t)MAXP * H * 2;   // [2][MAXP][2048] bf16x2 words, natural feature order
  w.y = (float*)p;                                          // [2][MAXP][4096] fp32
  return w;
}

struct Smem {
  int cnt[MAXE], off[MAXE + 1];
  int wc[8][MAXE], wpre[8][MAXE];  // routing: per (warp of entries, expert) group counts and earlier-warp prefixes
  int pair_tok[MAXP];
  int slot_pair[MAXP];             // routing entry t * 8 + j -> pair (or -1)
  float pair_w[MAXP];
  int inst_e[MAXI], inst_pb[MAXI], inst_n[MAXI];
  float gsc1[MAXE], gsc2[MAXE];
  float rs[16][8];                 // combine: per-warp partial sums of squares
  float rq[8];
  int ninst, P;
  unsigned gen;
};

struct Args {
  const __nv_bfloat16* x; const int* ids; const float* tw; int T; int local_start; int E;
  const uint8_t* w13w; const uint8_t* w2t; const float* gs13; const float* gs2; const __nv_bfloat16* post_w;
  const uint8_t* exact13; const uint8_t* exact2;   // per local expert: 1 = raw scale bytes (exact HMUL2 path)
  __nv_bfloat16* out; Ctl* ctl; unsigned* inter; float* y;
  int NS;                          // ring stages (even)
  unsigned long long* stamps;      // diagnostics: [NCTA][32] globaltimer stamps and counters (MOE_R3_DIAG builds)
  int dbg;                         // diagnostics: 1 = consumers skip the math, 2 = B loaders load nothing,
                                   // 4 = GEMM2 pieces statically assigned (no claims) (MOE_R3_DIAG builds)
};

// ---------------------------------------------------------------- primitives
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 ld_strong4(const unsigned* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_strong(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void sts32(uint32_t a, unsigned v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ unsigned lds32u(uint32_t a) { unsigned v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ float4 lds4f(uint32_t a) {
  float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ void red_v4(float* p, float a0, float a1, float a2, float a3) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a0), "f"(a1), "f"(a2), "f"(a3) : "memory");
}
__device__ __forceinline__ float lds1f(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#if MOE_R3_DIAG
constexpr int NSTAMP = 32;
__device__ __forceinline__ void stamp(unsigned long long* s, int k) { if (s) s[blockIdx.x * NSTAMP + k] = gtime(); }
#define R3_STAMP(k) stamp(a.stamps, k)
#define R3_DBG(bit) (a.dbg & (bit))
#else
#define R3_STAMP(k) do {} while (0)
#define R3_DBG(bit) 0
#endif
__device__ __forceinline__ float silu_mul(float g, float u) { return g / (1.f + __expf(-g)) * u; }

// ---------------------------------------------------------------- prologue: routing, pairs, instances
// Deterministic (every CTA must derive the same pair order): pairs of expert e in routing-entry order. Entry
// tid < 8 T sits in warp w = tid / 32 (w < 8): per-warp group counts by match_any, per-(warp, expert) prefix by
// independent loads (no serial chain), expert totals and offsets by warp 0.
__device__ void route(const Args& a, Smem& sm) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = a.T * TOPK, nw = (n + 31) >> 5;
  int l = -1;
  float wv = 0.f;
  if (tid < n) { l = (__ldg(a.ids + tid) - a.local_start) & 255; wv = __ldg(a.tw + tid); if (l >= a.E) l = -1; }
  if (tid < 8 * MAXE) ((int*)sm.wc)[tid] = 0;
  asm volatile("bar.sync 5, %0;" :: "n"(NTHR - 32) : "memory");   // r5: all but warp 16 (the early W issuer)
  if (tid == 0) R3_STAMP(23);
  const unsigned m = __match_any_sync(0xffffffffu, l), lt = (1u << lane) - 1;
  if (l >= 0 && (m & lt) == 0) sm.wc[warp][l] = __popc(m);
  asm volatile("bar.sync 5, %0;" :: "n"(NTHR - 32) : "memory");   // r5: all but warp 16 (the early W issuer)
  if (tid == 0) R3_STAMP(24);
  if (warp < nw) {   // entries of earlier warps for expert `lane`
    int s = 0;
    for (int w = 0; w < warp; w++) s += sm.wc[w][lane];
    sm.wpre[warp][lane] = s;
  }
  if (warp == 0) {   // expert totals, offsets and the instance list (8-token tiles)
    int c = 0;
    for (int w = 0; w < nw; w++) c += sm.wc[w][lane];
    sm.cnt[lane] = c;
    const int nt = (c + 7) >> 3;
    int incl = c, ti = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o), w = __shfl_up_sync(0xffffffffu, ti, o);
      if (lane >= o) { incl += v; ti += w; }
    }
    const int off = incl - c, ib = ti - nt;
    sm.off[lane] = off;
    for (int k = 0; k < nt; k++) { sm.inst_e[ib + k] = lane; sm.inst_pb[ib + k] = off + 8 * k; sm.inst_n[ib + k] = min(8, c - 8 * k); }
    if (lane == 31) { sm.off[MAXE] = incl; sm.P = incl; sm.ninst = ti; }
  }
  asm volatile("bar.sync 5, %0;" :: "n"(NTHR - 32) : "memory");   // r5: all but warp 16 (the early W issuer)
  if (tid < n) {
    int p = -1;
    if (l >= 0) { p = sm.off[l] + sm.wpre[warp][l] + __popc(m & lt); sm.pair_tok[p] = tid / TOPK; sm.pair_w[p] = wv; }
    sm.slot_pair[tid] = p;
  }
}

// ---------------------------------------------------------------- the kernel
__global__ void __launch_bounds__(NTHR, 1) moe_r3_kernel(const Args a) {
  extern __shared__ __align__(1024) uint8_t dsm[];
  __shared__ Smem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = blockIdx.x;
  const int NP = a.NS / 2;
  const uint32_t ring = sa(dsm), rend = ring + NP * PAIRB;
  const uint32_t dbar = rend;                         // NP x 8 B: pair p's barrier at dbar + 8 p
  const uint32_t rfull = dbar + NP * 8, rempty = rfull + 16, genbar = rempty + 16;
  const uint32_t slots = (genbar + 8 + 127) & ~127u;  // 2 x SLOTB
  const uint32_t hdr = slots + 2 * SLOTB;             // 2 x u32 item headers
  // pair at ring offset o: full at o + PTAIL, empty at + 8, descriptors at + 16 / + 20

  if (tid == 0) R3_STAMP(0);
  bool early = false;   // r5: this CTA's first item was issued before the routing (W issuer lane only)
  if (warp == NCW) {   // r5: barrier inits by the W issuer's warp, then (b < 128) the first item at once
    int emin = 255;
    if (b < 128)
      for (int e = lane; e < a.T * TOPK; e += 32) { const int l = (__ldg(a.ids + e) - a.local_start) & 255; if (l < a.E) emin = min(emin, l); }
    if (lane < NP) {
      mb_init(ring + lane * PAIRB + PTAIL, 1 + 32); mb_init(ring + lane * PAIRB + PTAIL + 8, NCW); mb_init(dbar + 8 * lane, 1);
    } else if (lane >= 8 && lane < 10) {
      mb_init(rfull + 8 * (lane - 8), NCW); mb_init(rempty + 8 * (lane - 8), 1);
    } else if (lane == 10) {
      mb_init(genbar, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    emin = __reduce_min_sync(0xffffffffu, emin);
    if (b < 128 && emin < a.E && lane == 0) {   // instance 0 = expert emin's first <= 8 tokens; CTA b's unit u = b
      const unsigned d = dsc(0, b, 0, false) | D_HALF | (a.exact13[emin] ? D_EXACT : 0u);
      sts32(ring + PTAIL + 16, d); sts32(ring + PTAIL + 20, d);
      mb_arrive(dbar);
      mb_expect(ring + PTAIL, STAGE_W);
      bulk(ring, a.w13w + ((size_t)emin * U1 + b) * JST * STAGE_W, STAGE_W, ring + PTAIL);
      if (tid == NCW * 32) R3_STAMP(2);
      early = true;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");   // wait-first (no-op without a PDL launch)
  if (tid == 0) R3_STAMP(25);
  unsigned g0 = 0;
  if (tid == (NCW + 3) * 32) g0 = atomicAdd(&a.ctl->start, 1u);   // epilogue warp, lane 0
  if (warp >= NCW + 2) {   // x into L2 early (the first GEMM1 stages read it right after the first weights)
    const int nbytes = a.T * H * 2, per = (nbytes + NCTA - 1) / NCTA;
    for (int o = b * per + (tid - (NCW + 2) * 32) * 128; o < min(nbytes, (b + 1) * per); o += 64 * 128)
      asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)a.x + o));
  }
  if (warp != NCW) route(a, sm);   // r5: warp 16 issues the first item meanwhile
  __syncthreads();
  if (tid == 0) R3_STAMP(1);
  const int NI = sm.ninst, nu1 = NI * U1, npc = NI * PIECES2;

  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
    if (warp == NCW) {
      if (lane == 0) {
        // ---------------------------------------- W issuer: GEMM1 units (static), GEMM2 pieces (claimed), STOP
        uint32_t o = early ? (uint32_t)PAIRB : 0u, ph = 0, k = early ? 1u : 0u, pidx = early ? 1u : 0u;
        auto issue = [&](unsigned d0, unsigned d1, const uint8_t* src) {
          if (k >= (uint32_t)NP) mb_wait(ring + o + PTAIL + 8, ph ^ 1);
          sts32(ring + o + PTAIL + 16, d0); sts32(ring + o + PTAIL + 20, d1);
          mb_arrive(dbar + 8 * pidx);
          if (src) {
            const uint32_t nb = (d0 & D_HALF) ? STAGE_W : 2 * STAGE_W;
            mb_expect(ring + o + PTAIL, nb);
            bulk(ring + o, src, nb, ring + o + PTAIL);
          } else {
            mb_arrive(ring + o + PTAIL);
          }
          if (k == 0) R3_STAMP(2);
          k++; o += PAIRB; pidx++;
          if (o == (uint32_t)(NP * PAIRB)) { o = 0; ph ^= 1; pidx = 0; }
        };
        unsigned c = 0xFFFFFFFFu;
        bool claimed = false;
        unsigned* ctr = nullptr;
        auto claim = [&]() -> unsigned {
          if (!ctr) { mb_wait(genbar, 0); ctr = &a.ctl->claim[sm.gen & 1]; }
          return atomicAdd(ctr, 1u);
        };
        for (int ku = b; ku < nu1; ku += NCTA) {
          const int i = ku >> 7, u = ku & 127;
          const uint8_t* src = a.w13w + ((size_t)sm.inst_e[i] * U1 + u) * JST * STAGE_W;
          const bool first = ku == b;   // the CTA's first unit: items (0) (1 2) (3 4) (5 6) (7)
          for (int j0 = 0; j0 < JST; j0 += 2) {
            if (first && j0 == 0) {
              if (early) { j0 = -1; continue; }   // r5: issued before the routing
              const unsigned d = dsc(i, u, 0, false) | D_HALF | (a.exact13[sm.inst_e[i]] ? D_EXACT : 0u);
              issue(d, d, src);
              if (MOE_R3_HEAD_NS > 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < MOE_R3_HEAD_NS) {} }
              j0 = -1;
              continue;
            }
            const bool half = first && j0 == JST - 1, last = j0 + (half ? 1 : 2) == JST;
            const unsigned d = dsc(i, u, j0, false) | (half ? D_HALF : 0u) | (a.exact13[sm.inst_e[i]] ? D_EXACT : 0u);
            issue(d, d | (last ? D_LAST : 0u), src + (size_t)j0 * STAGE_W);
            if (!claimed && k >= (uint32_t)NP) { c = claim(); claimed = true; }  // after the ring's first fill
          }
        }
        R3_STAMP(4);
        const bool stat2 = R3_DBG(4);
        bool g2first = true;
        if (stat2) c = b;
        else if (!claimed) c = claim();
        // GEMM2 pieces: (instance, K quarter kq) groups of 16 row blocks; coarse pieces = 4 pairs (256 rows x 1024 K,
        // one epilogue item), the last GT groups as 1-pair pieces (fine LPT tail). Claimed in group order.
        const int NG = NI * 4, GT = (NG < 5 || a.T < G4MIN) ? NG : 5, NC = (NG - GT) * 16, NPC2 = NC + GT * 64;   // T < G4MIN: v78's 1-pair order
        while (c < (unsigned)NPC2) {
          const unsigned cn = stat2 ? c + NCTA : claim();   // the next claim, taken ahead
          int g, rb2, kp0, np;
          if ((int)c < NC) { g = c >> 4; rb2 = c & 15; kp0 = 4 * (g & 3); np = 4; }
          else { const int f = (int)c - NC; g = NG - GT + (f >> 6); rb2 = f & 15; kp0 = 4 * (g & 3) + ((f >> 4) & 3); np = 1; }
          const int i = g >> 2;
          const unsigned xf = a.exact2[sm.inst_e[i]] ? D_EXACT : 0u;
          if (g2first) { R3_STAMP(8); g2first = false; }
          for (int j = 0; j < np; j++) {
            const int kp = kp0 + j;
            const uint8_t* src = a.w2t + (((size_t)sm.inst_e[i] * RB2 + rb2) * KS2 + 2 * kp) * STAGE_W;
            const unsigned d = dsc(i, rb2, kp, true) | xf;
            issue(d, d | (j == np - 1 ? D_LAST : 0u), src);
          }
          c = cn;
        }
        R3_STAMP(5);
        issue(D_STOP, D_STOP, nullptr);   // one STOP per B-loader warp (each sees the pairs of its parity)
        issue(D_STOP, D_STOP, nullptr);
      }
    } else if (warp == NCW + 1 || warp == NCW + 2) {
      // ---------------------------------------- B loaders: warp q handles pairs q, q + 2, q + 4, ...
      const int q = warp - NCW - 1;
      uint32_t pidx = q, ph = 0;
      const unsigned* inter_c = nullptr;   // this call's inter parity, known from the first GEMM2 pair on
      for (;;) {
        const uint32_t o = ring + pidx * PAIRB;
        mb_wait(dbar + 8 * pidx, ph);
        if (q == 0 && pidx == 0 && ph == 0 && lane == 0) R3_STAMP(19);
        const unsigned d = lds32u(o + PTAIL + 16);
        if (d & D_STOP) { mb_arrive(o + PTAIL); break; }
        const int i = d_i(d), n = sm.inst_n[i], pb = sm.inst_pb[i];
        if (!(d & D_G2)) {
          // x of the instance's tokens for wide stages j0 (, j0 + 1): one 1 or 2 KB bulk copy per token (K 512 j0 ..)
          if (lane == 0) {
            const int nb = R3_DBG(2) ? 0 : n, j0 = d_jp(d);
            const uint32_t by = (d & D_HALF) ? 1024u : 2048u;
            mb_expect(o + PTAIL, (uint32_t)nb * by);   // this lane's arrival, with the bytes of its copies
            for (int nn = 0; nn < nb; nn++)
              bulk(o + PB0 + nn * XS1, a.x + (size_t)sm.pair_tok[pb + nn] * H + 512 * j0, by, o + PTAIL);
          } else {
            mb_arrive(o + PTAIL);
          }
        } else {
          // inter words of the instance's pairs for tall stages 2 kp, 2 kp + 1: per token 512 B = 32 chunks of 16 B,
          // token r8's chunk `lane` (one round of up to 8 strong loads per lane)
          const int nr = R3_DBG(2) ? 0 : n;
          if (!inter_c) { mb_wait(genbar, 0); inter_c = a.inter + (size_t)(sm.gen & 1) * MAXP * (H / 2); }
          const unsigned* src0 = inter_c + (size_t)pb * (H / 2) + 128 * d_jp(d) + 4 * lane;
          uint4 v[8];
#pragma unroll
          for (int r8 = 0; r8 < 8; r8++)
            if (r8 < nr) v[r8] = ld_strong4(src0 + (size_t)r8 * (H / 2));
#pragma unroll
          for (int r8 = 0; r8 < 8; r8++)
            if (r8 < nr) {
#if MOE_R3_MUTANT != 1
              while (v[r8].x == SENT || v[r8].y == SENT || v[r8].z == SENT || v[r8].w == SENT) v[r8] = ld_strong4(src0 + (size_t)r8 * (H / 2));
#endif
              sts4(o + PB0 + r8 * XS2 + 16 * lane, v[r8]);
            }
          mb_arrive(o + PTAIL);
        }
        pidx += 2;
        if (pidx >= (uint32_t)NP) { pidx -= NP; ph ^= 1; }
      }
    } else {
      // ---------------------------------------- epilogue warp (19): call generation, global scales, reset of the
      // previous call's rows (inter sentinels, y zeros), then the unit / piece epilogues
      const unsigned gen = __shfl_sync(0xffffffffu, g0, 0) / NCTA + 1;
      if (lane == 0) {
        sm.gen = gen;
#if MOE_R3_MUTANT != 5
        if (b == 0) a.ctl->claim[(gen & 1) ^ 1] = 0;   // used by the previous call, which is complete
#endif
        mb_arrive(genbar);
        R3_STAMP(22);
      }
      unsigned* const inter_c = a.inter + (size_t)(gen & 1) * MAXP * (H / 2);
      float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;
      for (int k = lane; k < 2 * MAXE; k += 32) {
        const int e = k & (MAXE - 1);
        (k < MAXE ? sm.gsc1 : sm.gsc2)[e] = e < a.E ? (k < MAXE ? a.gs13 : a.gs2)[e] * 256.f : 0.f;
      }
      __syncwarp();
      bool reset_done = false;
      auto reset_prev = [&]() {   // the previous call's rows of the other parity: inter sentinels, y zeros
        const unsigned par = (gen & 1) ^ 1;
        const int pp = (int)*(volatile unsigned*)&a.ctl->Pprev[par];
        uint4* base = (uint4*)(a.inter + (size_t)par * MAXP * (H / 2));
        const uint4 sv = make_uint4(SENT, SENT, SENT, SENT);
#if MOE_R3_MUTANT != 4
        for (int r = b; r < pp; r += NCTA)
          for (int c = lane; c < H / 8; c += 32) base[(size_t)r * (H / 8) + c] = sv;
#endif
#if MOE_R3_MUTANT != 2
        float4* const yo = (float4*)(a.y + (size_t)par * MAXP * H);
        for (int r = b; r < pp; r += NCTA)
          for (int c = lane; c < H / 4; c += 32) yo[(size_t)r * (H / 4) + c] = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
        reset_done = true;
      };
      for (uint32_t it = 0;; it++) {
        const int s = it & 1;
        mb_wait(rfull + 8 * s, (it >> 1) & 1);
        const unsigned d = lds32u(hdr + 4 * s);
        if (d & D_STOP) { if (!reset_done) reset_prev(); break; }
        const int i = d_i(d), n = sm.inst_n[i], pb = sm.inst_pb[i], e = sm.inst_e[i];
        const uint32_t sl = slots + s * SLOTB;
        if (!(d & D_G2)) {
          // 64 tasks (w', gp, t2): features f, f + 1 = 32 u + 8 w' + 2 gp + {0, 1}; tokens 2 t2, 2 t2 + 1
          if (MOE_R3_DELAY_US > 0 && b == 7 && it == 0) {
            const unsigned long long t0 = gtime();
            while (gtime() - t0 < 1000ull * MOE_R3_DELAY_US) {}
          }
          const float sc = sm.gsc1[e];
          const int u = d_u(d);
#pragma unroll
          for (int tk = 0; tk < 2; tk++) {
            const int task = lane + 32 * tk, w_ = task >> 4, gp = (task >> 2) & 3, t2 = task & 3;
            float ge[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, up[2][2] = {{0.f, 0.f}, {0.f, 0.f}};   // [feature][token]
#pragma unroll
            for (int g = 0; g < 4; g++)
#pragma unroll
              for (int ff = 0; ff < 2; ff++) {
                const float4 v = lds4f(sl + ((4 * g + w_) * 32 + 4 * (2 * gp + ff) + t2) * 16);
                ge[ff][0] += v.x; ge[ff][1] += v.y; up[ff][0] += v.z; up[ff][1] += v.w;
              }
            const int f = 32 * u + 8 * w_ + 2 * gp;
#pragma unroll
            for (int h = 0; h < 2; h++) {
              const int col = 2 * t2 + h;
              if (col < n) {
                const __nv_bfloat162 pk = __floats2bfloat162_rn(silu_mul(ge[0][h] * sc, up[0][h] * sc),
                                                                silu_mul(ge[1][h] * sc, up[1][h] * sc));
                st_strong(inter_c + (size_t)(pb + col) * (H / 2) + f / 2, *(const unsigned*)&pk);
              }
            }
          }
        } else {
          // tall piece: warp w holds rows 256 rb2 + 16 w + {rr, rr + 8}, lane 4 rr + t2 tokens 2 t2, 2 t2 + 1.
          // Task (column c, row quad q): rows 4 q .. 4 q + 3 of the block = warp q / 4, slice rows 4 (q % 4) + 0..3
          // (component x / y for rows < 8, z / w for rows >= 8; y / w for odd c): one red.add.v4 per task.
          const float sc = sm.gsc2[e];
          const int rb2 = d_u(d);
          for (int task = lane; task < 64 * n; task += 32) {
            const int c = task >> 6, q = task & 63, w_ = q >> 2, r0 = 4 * (q & 3);
            const int comp = (r0 >= 8 ? 2 : 0) + (c & 1), rr0 = r0 & 7, t2 = c >> 1;
            const uint32_t base = sl + (w_ * 32 + 4 * rr0 + t2) * 16 + 4 * comp;
            const float v0 = lds1f(base), v1 = lds1f(base + 64), v2 = lds1f(base + 128), v3 = lds1f(base + 192);
            red_v4(y_c + (size_t)(pb + c) * H + 256 * rb2 + 4 * q, v0 * sc, v1 * sc, v2 * sc, v3 * sc);
          }
        }
        __syncwarp();
        if (lane == 0) mb_arrive(rempty + 8 * s);
        if (!reset_done) reset_prev();
      }
      // this warp wrote all of the CTA's inter words and y adds: fence them, then release the CTA's done count
      if (lane == 0 && b == 0) a.ctl->Pprev[gen & 1] = (unsigned)sm.P;
      __threadfence();
      __syncwarp();
      if (lane == 0) {
        R3_STAMP(9);
        atomicAdd(&a.ctl->done, 1u);
        R3_STAMP(3);
      }
    }
    return;   // producer warps are done
  } else {
    // ---------------------------------------- consumers (16 warps): dequant + mma.sync, NT = 1
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
    const uint32_t ln = lane, tp = (uint32_t)warp * 32 + ln, gq = ln >> 2, t = ln & 3, hh = (ln >> 2) & 1;
    const uint32_t c0 = moe_dq_s1::pin(ring + tp * 32 + 16 * hh), c1 = moe_dq_s1::pin(ring + tp * 32 + 16 - 16 * hh);
    const uint32_t scw = moe_dq_s1::pin(ring + 16384 + tp * 4);
    const uint32_t bbw = moe_dq_s1::pin(ring + PB0 + gq * XS1 + (uint32_t)(warp >> 2) * 256 + 32 * t);  // wide: own K quarter
    const uint32_t bbt = moe_dq_s1::pin(ring + PB0 + gq * XS2 + 32 * t);                                 // tall: all rows
    const bool leader = moe_dq_s1::pin(ln) == 0;
    const uint32_t endo = (uint32_t)(NP * PAIRB);
    float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}}, acc2[1][4] = {{0.f, 0.f, 0.f, 0.f}};
    uint32_t it = 0, so = 0, ph = 0;
#if MOE_R3_DIAG
    if (tp == 0) { mb_wait(ring + PTAIL, 0); R3_STAMP(6); }
#endif
#if MOE_R3_DIAG
    long long cw = 0, cl0 = clock64(), cg1 = 0; int npairs = 0, ng1 = 0;
#endif
    for (;;) {
#if MOE_R3_DIAG
      const long long cwa = clock64();
#endif
      mb_wait(ring + so + PTAIL, ph);
      const unsigned d0 = lds32u(ring + so + PTAIL + 16), d1 = lds32u(ring + so + PTAIL + 20);
#if MOE_R3_DIAG
      cw += clock64() - cwa; npairs++;
      if (!(d0 & D_G2) && !(d0 & D_STOP)) { ng1++; cg1 = clock64() - cl0; }
#endif
      if (d0 & D_STOP) break;
      const bool g2 = d0 & D_G2;
      const uint32_t bb = (g2 ? bbt : bbw) + so, bs2 = g2 ? 256u : 1024u;   // second stage of the pair: + bs2
      if (!R3_DBG(1)) {
        if (!SCMAP || (d0 & D_EXACT)) {   // raw scale bytes: exact HMUL2 scale prep
          moe_dq_s1::stage<1, XS2>(moe_dq_s1::lds128(c0 + so), moe_dq_s1::lds128(c1 + so), moe_dq_s1::lds32(scw + so), bb, acc, acc2);
          if (!(d0 & D_HALF))
            moe_dq_s1::stage<1, XS2>(moe_dq_s1::lds128(c0 + so + STAGE_W), moe_dq_s1::lds128(c1 + so + STAGE_W),
                                  moe_dq_s1::lds32(scw + so + STAGE_W), bb + bs2, acc, acc2);
        } else {                          // mapped bytes: one-LOP3 scale prep
          moe_dq_s1::stage<1, XS2, true>(moe_dq_s1::lds128(c0 + so), moe_dq_s1::lds128(c1 + so), moe_dq_s1::lds32(scw + so), bb, acc, acc2);
          if (!(d0 & D_HALF))
            moe_dq_s1::stage<1, XS2, true>(moe_dq_s1::lds128(c0 + so + STAGE_W), moe_dq_s1::lds128(c1 + so + STAGE_W),
                                        moe_dq_s1::lds32(scw + so + STAGE_W), bb + bs2, acc, acc2);
        }
      }
      __syncwarp();
      if (leader) mb_arrive(ring + so + PTAIL + 8);
      so += PAIRB;
      if (so == endo) { so = 0; ph ^= 1; }
      if (d1 & D_LAST) {
        const int s = it & 1;
        if (it >= 2) mb_wait(rempty + 8 * s, ((it >> 1) - 1) & 1);
        sts4(slots + s * SLOTB + tp * 16, make_uint4(__float_as_uint(acc[0][0] + acc2[0][0]), __float_as_uint(acc[0][1] + acc2[0][1]),
                                                     __float_as_uint(acc[0][2] + acc2[0][2]), __float_as_uint(acc[0][3] + acc2[0][3])));
        if (tp == 0) sts32(hdr + 4 * s, d1);
        __syncwarp();
        if (leader) mb_arrive(rfull + 8 * s);
#pragma unroll
        for (int r = 0; r < 4; r++) { acc[0][r] = 0.f; acc2[0][r] = 0.f; }
        it++;
      }
    }
    if (tp == 0) R3_STAMP(7);
#if MOE_R3_DIAG
    if (tp == 0 && a.stamps) {   // consumer warp 0: cycles waiting on full, total loop cycles, pairs, GEMM1 pairs, GEMM1 span
      a.stamps[b * NSTAMP + 12] = cw; a.stamps[b * NSTAMP + 13] = clock64() - cl0;
      a.stamps[b * NSTAMP + 14] = (unsigned long long)npairs | ((unsigned long long)ng1 << 32); a.stamps[b * NSTAMP + 15] = cg1;
    }
#endif
    {  // hand the STOP to the epilogue warp
      const int s = it & 1;
      if (it >= 2) mb_wait(rempty + 8 * s, ((it >> 1) - 1) & 1);
      if (tp == 0) sts32(hdr + 4 * s, D_STOP);
      __syncwarp();
      if (leader) mb_arrive(rfull + 8 * s);
    }
  }
  // ---------------------------------------- combine: CTA t < T owns token t (warps 0-15, 8 columns per thread)
  // One pass: the token's 8 y rows stay in registers; sums of squares of (1 + w) y per pair (shuffle transpose, then
  // across warps); out = sum_j w_j r_j (1 + w) y_j. (The next call zeroes the y rows.)
  if (b >= a.T) return;
  mb_wait(genbar, 0);              // long complete: makes the epilogue warp's sm.gen visible here
  const unsigned gen = sm.gen;
  const int t0 = b, c8 = 8 * tid;
  float pw[8];
  {  // an input: loaded before the wait
    const uint4 r = *(const uint4*)(a.post_w + c8);
    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&r;
#pragma unroll
    for (int q2 = 0; q2 < 4; q2++) { const float2 f2 = __bfloat1622float2(h2[q2]); pw[2 * q2] = 1.f + f2.x; pw[2 * q2 + 1] = 1.f + f2.y; }
  }
  if (tid == 0) {
    R3_STAMP(10);
#if MOE_R3_MUTANT != 3
    const unsigned target = NCTA * gen;
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(&a.ctl->done) : "memory"); } while ((int)(v - target) < 0);
#endif
    R3_STAMP(16);
  }
  asm volatile("bar.sync 1, 512;" ::: "memory");
  const float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;
  float4 ya[TOPK], yb[TOPK];
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    const int p = sm.slot_pair[t0 * TOPK + j];
    if (p >= 0) { const float4* yp = (const float4*)(y_c + (size_t)p * H + c8); ya[j] = yp[0]; yb[j] = yp[1]; }
    else { ya[j] = make_float4(0.f, 0.f, 0.f, 0.f); yb[j] = ya[j]; }
  }
  {
    float x[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
      float ss = 0.f;
#pragma unroll
      for (int q2 = 0; q2 < 8; q2++) { const float z = vv[q2] * pw[q2]; ss += z * z; }
      x[j] = ss;
    }
    // transpose-reduce 8 values over 32 lanes: lane l ends with the warp sum of pair (l >> 2) & 7
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
    for (int j = 0; j < 4; j++) x[j] = (b4 ? x[j + 4] : x[j]) + __shfl_xor_sync(0xffffffffu, b4 ? x[j] : x[j + 4], 16);
#pragma unroll
    for (int j = 0; j < 2; j++) x[j] = (b3 ? x[j + 2] : x[j]) + __shfl_xor_sync(0xffffffffu, b3 ? x[j] : x[j + 2], 8);
    x[0] = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
    x[0] += __shfl_xor_sync(0xffffffffu, x[0], 2);
    x[0] += __shfl_xor_sync(0xffffffffu, x[0], 1);
    if ((lane & 3) == 0) sm.rs[warp][(lane >> 2) & 7] = x[0];
  }
  asm volatile("bar.sync 1, 512;" ::: "memory");
  if (tid < TOPK) {
    float s = 0.f;
    for (int w = 0; w < NCW; w++) s += sm.rs[w][tid];
    sm.rq[tid] = rsqrtf(s / (float)H + 1e-8f);
  }
  asm volatile("bar.sync 1, 512;" ::: "memory");
  if (tid == 0) R3_STAMP(17);
  float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < TOPK; j++) {
    const int p = sm.slot_pair[t0 * TOPK + j];
    if (p >= 0) {
      const float cf = sm.pair_w[p] * sm.rq[j];
      const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
#pragma unroll
      for (int q2 = 0; q2 < 8; q2++) o8[q2] += cf * vv[q2] * pw[q2];
    }
  }
  uint4 ob;
  __nv_bfloat162* o2 = (__nv_bfloat162*)&ob;
#pragma unroll
  for (int q2 = 0; q2 < 4; q2++) o2[q2] = __floats2bfloat162_rn(o8[2 * q2], o8[2 * q2 + 1]);
  *(uint4*)(a.out + (size_t)t0 * H + c8) = ob;
  if (tid == 0) R3_STAMP(11);
}

// ---------------------------------------------------------------- host
inline size_t smem_bytes(int NS) { return (size_t)(NS / 2) * PAIRB + (NS / 2) * 8 + 32 + 8 + 128 + 2 * SLOTB + 16; }
inline cudaError_t init_workspace(void* ws, cudaStream_t s) {
  Workspace w = carve(ws);
  cudaError_t e = cudaMemsetAsync(w.ctl, 0, CTL_BYTES, s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.inter, 0xFF, 2 * (size_t)MAXP * H * 2, s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.y, 0, 2 * (size_t)MAXP * H * 4, s);
  return e;
}
inline cudaError_t launch(const __nv_bfloat16* x, const int* ids, const float* tw, int T, int local_start, int E,
                          const uint8_t* w13w, const uint8_t* w2t, const float* gs13, const float* gs2,
                          const __nv_bfloat16* post_w, __nv_bfloat16* out, void* ws, cudaStream_t stream, bool pdl,
                          int NS = 6, unsigned long long* stamps = nullptr, int dbg = 0,
                          const uint8_t* exact13 = nullptr, const uint8_t* exact2 = nullptr) {
  if (T < 1 || T > MAXT || E > MAXE || (NS & 1) || NS < 4) return cudaErrorInvalidValue;
  Workspace w = carve(ws);
  Args a{x, ids, tw, T, local_start, E, w13w, w2t, gs13, gs2, post_w, exact13, exact2, out, w.ctl, w.inter, w.y, NS, stamps, dbg};
  const size_t smem = smem_bytes(NS);
  static size_t attr_set = 0;
  if (attr_set < smem) {
    cudaFuncSetAttribute(moe_r3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(moe_r3_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NCTA); cfg.blockDim = dim3(NTHR); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, moe_r3_kernel, a);
}

}  // namespace moe_r3_s1


#define MOE_R3L_W0K 1
#define MOE_R3L_G2K 16
#define MOE_R3L_PF 1

// ======== r3L large-class kernel (33 <= T <= 256) ========
// moe_dq: the NVFP4 x BF16 consumer of the muse_moe_w4a16 kernels (sm_90a, mma.sync m16n8k16, FP32 accumulate).
// Owner: dequant agent. Image layout: dq/moe_layout_v2.py (repack) / dq/moe_layout_v2.cuh. Measured in dq/bench.cu.
//
// WEIGHT IMAGE (one 256-row x 128-K stage, 18,432 B; v2 = v1 + three lossless changes):
//   codes  [warp 16][lane 32][32 B] at w * 1024 + lane * 32: 8 words, word 4 sc + s = sub-chunk sc, k-step s
//          (same code bits as v1), BUT lanes with (lane >> 2) & 1 store sub-chunk 1's 16 B first (no bank conflict
//          between lanes L and L + 4), and 8 bits of each word are XOR-encoded so that the 4th A register needs one
//          LOP3:  a0 = q & M, a1 = (q << 4) & M, a2 = rotl(q, 10) & M, a3 = ((q << 6) ^ (q >> 2)) & M,
//          M = 0x81C081C0, each reading as code * 2^-126 in bf16 (sign 15, magnitude 6..8, +16 for the high half).
//   scales [warp 16][lane 32][4 B] at 16384 + w * 128 + lane * 4: the lane's 4 ue4m3 bytes s0g, s0g8, s1g, s1g8
//          (sub-chunk sc, rows g / g + 8) bit-permuted into one word: s0g at bits 4..11, s0g8 at 20..27,
//          s1g at bits 28..31 + 0..3, s1g8 at 12..19, so  w & 0x07F007F0 = {s0g, s0g8} * 2^-120 and
//          rotl(w, 8) & 0x07F007F0 = {s1g, s1g8} * 2^-120 as bf16x2 (exact, e4m3 subnormals and 0 included).
// Result: acc += (W * 2^-8) * B; multiply by 256 * global scale in the epilogue (as v1).
//
// RING (consumer side; the producer must match): stage buffers of STG bytes (multiple of 16) at base + s * STG,
// NS even, used in PAIRS (2p, 2p + 1):
//   [0, 18432)  the weight image stage        [18432, ...)  B tile: token row n at 18432 + n * XSTRIDE (natural K)
//   [STG - 64, STG) tail: +0 full mbarrier, +8 empty mbarrier (both used in the pair's FIRST stage only),
//                         +16 u32 descriptor (every stage; a bit of `last_mask` ends a work item)
//   full(pair) completes when both stages (weights + B) have landed: expect_tx = both stages' bytes (+ the B
//   loaders' arrivals for both stages); empty(pair) has count 16 (one arrive per consumer warp after both stages).
//   Both stages' descriptors must be written before the pair's full barrier completes (release before it).
// Why pairs: one try_wait + one arrive per 2 stages (-64 clk/stage at NT = 1). Why the tail: one running offset
// addresses everything with LDS [R + imm]; with separate barrier / descriptor arrays ptxas rematerializes S2R /
// LEA / lane offsets inside the loop (+23 instr / warp-stage).
//
// v2 (2026-11-03): WHICH FORM PER TOKEN-TILE COUNT (microbench clk per 32,768-weight stage, 1.79-1.80 GHz, items of
// length 3,1,2,5,7,4 so that items end mid-pair; mma.sync consume_item in brackets):
//   NT = 1      consume_item<1, XSTRIDE>       (mma.sync m16n8k16)   753
//   NT = 2      consume_item_wg<2, 1>          (wgmma RS m64n16k16)  870   [943]   +8%
//   NT = 3      consume_item_wg<3, 1>          (m64n24k16)           928   [1102]  +19%
//   NT = 4      consume_item_wg<4, 1>          (m64n32k16)           993   [1343]  +35%
//   The wgmma form needs the B tile of each stage in the permuted core-matrix layout described at stage_wg (the
//   large-T path's B layout); the weight image, ring, tail and descriptors are the same as consume_item's. All 16
//   consumer warps (4 warpgroups of 64 rows) call it together. Its ring offset and B descriptors stay in uniform
//   registers because the offset passes through a lane-0 SHFL each pair (without it: +60 instr/pair of R2UR/IMAD.X).
#pragma once
#include <cstdint>

namespace moe_dq {

constexpr uint32_t M = 0x81C081C0u;
constexpr int STAGE_W = 18432;                                  // weight bytes per stage
constexpr int TAIL_FULL = 64, TAIL_EMPTY = 56, TAIL_DESC = 48;  // tail offsets, counted back from the stage's end

// ---------------------------------------------------------------- primitives
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ uint32_t mul_lo(uint32_t a, uint32_t s) {  // a * {lo(s), lo(s)} (HMUL2 ... .H0_H0)
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t mul_hi(uint32_t a, uint32_t s) {  // a * {hi(s), hi(s)} (HMUL2 ... .H1_H1)
  uint32_t d;
  asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// shared loads on 32-bit addresses (volatile: they stay after the barrier wait, a volatile asm with "memory")
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nDQW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra DQW_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}

// ---------------------------------------------------------------- dequant (per 8 weights: 4 LOP3 + 4 shifts + 4 HMUL2)
// one code word -> the 4 A registers of one k-step, scaled by bs = {s(row g), s(row g + 8)} * 2^118
__device__ __forceinline__ void deq_word(uint32_t w, uint32_t bs, uint32_t (&r)[4]) {
  r[0] = mul_lo(w & M, bs);
  r[1] = mul_hi((w << 4) & M, bs);
  r[2] = mul_lo(__funnelshift_l(w, w, 10) & M, bs);
  r[3] = mul_hi(((w << 6) ^ (w >> 2)) & M, bs);
}
// the lane's scale word -> bs of sub-chunk 0 / 1 (7 instr: 2 LOP3, 1 SHF, 4 HMUL2; exact, 0 stays 0)
__device__ __forceinline__ uint32_t scale_bf16(uint32_t x) {  // x = {s, s'} * 2^-120 as bf16 bits (masked)
  return hmul2(hmul2(x, 0x7F007F00u), 0x77007700u);           // * 2^127 * 2^111 -> * 2^118
}
__device__ __forceinline__ void scales(uint32_t sw, uint32_t& bs0, uint32_t& bs1) {
  bs0 = scale_bf16(sw & 0x07F007F0u);
  bs1 = scale_bf16(__funnelshift_l(sw, sw, 8) & 0x07F007F0u);
}

// ---------------------------------------------------------------- one warp-stage (16 rows x 128 K = 2,048 weights)
// q0 / q1: the lane's sub-chunk 0 / 1 words, sw: its scale word, xb: shared address of its B bytes (token row g,
// byte 32 t of the stage's B tile; token tile nt at + nt * 8 * XSTRIDE). k-steps alternate between acc and acc2
// (two accumulate chains of 4 HMMAs per stage instead of one of 8): the result is acc + acc2.
template <int NT, int XSTRIDE>
__device__ __forceinline__ void stage(const uint4 q0, const uint4 q1, uint32_t sw, uint32_t xb,
                                      float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t bs0, bs1;
  scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4];
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const uint4 b0 = lds128(xb + 128 * sc + nt * 8 * XSTRIDE), b1 = lds128(xb + 128 * sc + nt * 8 * XSTRIDE + 16);
      mma(acc[nt], r[0][0], r[0][1], r[0][2], r[0][3], b0.x, b0.y);
      mma(acc2[nt], r[1][0], r[1][1], r[1][2], r[1][3], b0.z, b0.w);
      mma(acc[nt], r[2][0], r[2][1], r[2][2], r[2][3], b1.x, b1.y);
      mma(acc2[nt], r[3][0], r[3][1], r[3][2], r[3][3], b1.z, b1.w);
    }
  }
}

// ---------------------------------------------------------------- wgmma RS form (NT >= 3): the same A registers
// One warpgroup (4 consecutive warps = 64 rows) per wgmma m64n(8 NT)k16; B from shared memory, K-major core matrices
// (8 tokens x 16 B), LBO 128 B, SBO 2048 B, PERMUTED K: k-step j = 4 sc + s occupies chunks 2 j, 2 j + 1 and its
// logical k = 2 t + e (e = 0, 1) / 8 + 2 t + e hold the activation of physical k 64 sc + 16 t + 4 s + e / + 2 + e.
// bdesc0 = descriptor of the stage's B tile; acc[4 NT] = the m64nN f32 fragment (same per-n-tile layout as mma.sync).
__device__ __forceinline__ uint64_t wg_bdesc(uint32_t saddr) {
  return (uint64_t)(((saddr & 0x3FFFF) >> 4) | ((128 >> 4) << 16)) | ((uint64_t)(2048 >> 4) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int NT> struct WGB;
template <> struct WGB<1> {
  __device__ __forceinline__ static void mma(float (&d)[4], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WGB<2> {
  __device__ __forceinline__ static void mma(float (&d)[8], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WGB<3> {
  __device__ __forceinline__ static void mma(float (&d)[12], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WGB<4> {
  __device__ __forceinline__ static void mma(float (&d)[16], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <int NT> __device__ __forceinline__ void wg_fence_acc(float (&acc)[4 * NT]) {
#pragma unroll
  for (int i = 0; i < 4 * NT; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
}
// one warp-stage in wgmma form: per sub-chunk a batch of 4 wgmmas (one per k-step), drained before the next batch
template <int NT>
__device__ __forceinline__ void stage_wg(const uint4 q0, const uint4 q1, uint32_t sw, uint64_t bdesc0, float (&acc)[4 * NT]) {
  uint32_t bs0, bs1;
  scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4];
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
    wg_fence(); wg_fence_acc<NT>(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WGB<NT>::mma(acc, r[s], bdesc0 + (uint64_t)((4 * sc + s) * 16));
    wg_commit(); wg_fence_acc<NT>(acc); wg_wait0(); wg_fence_acc<NT>(acc);
  }
}

__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
// A PAIR of stages in wgmma form with one batch in flight: batch k + 1's dequant overlaps batch k's wgmmas
// (wait_group 1 before an A register set is rewritten); drained (wait_group 0) at the end, so the caller may release
// the pair's buffers right after. qa / qb: stage A / B words (sub-chunk 0, 1), swa / swb scale words, da / db the
// stages' B descriptors.
template <int NT>
__device__ __forceinline__ void pair_wg(const uint4 qa0, const uint4 qa1, uint32_t swa, uint64_t da,
                                        const uint4 qb0, const uint4 qb1, uint32_t swb, uint64_t db, float (&acc)[4 * NT]) {
  uint32_t s00, s01, s10, s11;
  scales(swa, s00, s01); scales(swb, s10, s11);
  uint32_t r0[4][4], r1[4][4];
#pragma unroll
  for (int k = 0; k < 4; k++) {  // batch k = stage k / 2, sub-chunk k % 2
    const uint4 q = k == 0 ? qa0 : k == 1 ? qa1 : k == 2 ? qb0 : qb1;
    const uint32_t bs = k == 0 ? s00 : k == 1 ? s01 : k == 2 ? s10 : s11;
    const uint64_t d = (k < 2 ? da : db) + (uint64_t)((k & 1) * 64);
    uint32_t (&r)[4][4] = (k & 1) ? r1 : r0;
    if (k >= 2) wg_wait1();  // batch k - 2 (same register set) has completed
    deq_word(q.x, bs, r[0]); deq_word(q.y, bs, r[1]); deq_word(q.z, bs, r[2]); deq_word(q.w, bs, r[3]);
    wg_fence(); wg_fence_acc<NT>(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WGB<NT>::mma(acc, r[s], d + (uint64_t)(s * 16));
    wg_commit(); wg_fence_acc<NT>(acc);
  }
  wg_wait0(); wg_fence_acc<NT>(acc);
}

// ---------------------------------------------------------------- the ring consumer
// Per-lane addresses (shared space) and the ring geometry; build once per kernel. Everything comes out of a SHFL
// so that ptxas cannot rematerialize it (S2R / LEA / LDC) inside the loop. step = STG, end = NS * STG (NS even).
struct Lane { uint32_t c0, c1, sc, b, base, step, end; bool leader; };
__device__ __forceinline__ uint32_t pin(uint32_t x) {  // identity through a SHFL: ptxas cannot rematerialize it
  return __shfl_sync(0xffffffffu, x, threadIdx.x & 31);
}
template <int XSTRIDE>
__device__ __forceinline__ Lane lane_setup(uint32_t ring_base, int warp, uint32_t step, uint32_t end) {
  const uint32_t ln = threadIdx.x & 31, tp = (uint32_t)warp * 32 + ln, g = ln >> 2, t = ln & 3, h = (ln >> 2) & 1;
  Lane L;
  L.base = __shfl_sync(0xffffffffu, ring_base, 0);  // warp-uniform values: SHFL from lane 0 (uniform registers)
  L.c0 = pin(ring_base + tp * 32 + 16 * h); L.c1 = pin(ring_base + tp * 32 + 16 - 16 * h);
  L.sc = pin(ring_base + 16384 + tp * 4);
  L.b = pin(ring_base + STAGE_W + g * XSTRIDE + 32 * t);
  L.step = __shfl_sync(0xffffffffu, step, 0); L.end = __shfl_sync(0xffffffffu, end, 0);
  L.leader = pin(ln) == 0;
  return L;
}
// Ring position, kept by the caller across work items: o = offset of the current pair's first stage,
// ph = parity of its barriers, half = 1 when the pair's first stage was the last stage of the previous item,
// ready = 1 when the current pair's full barrier was already seen complete (consume_item_tw). {0, 0, 0} or
// {0, 0, 0, 0} starts the ring.
struct RingPos { uint32_t o, ph, half, ready; };
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {  // non-blocking, acquire
  uint32_t ok;
  asm volatile("{.reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
template <int NT, int XSTRIDE>
__device__ __forceinline__ void stage_at(const Lane& L, uint32_t so, float (&acc)[NT][4], float (&acc2)[NT][4]) {
  stage<NT, XSTRIDE>(lds128(L.c0 + so), lds128(L.c1 + so), lds32(L.sc + so), L.b + so, acc, acc2);
}
// PADDING (NOP) STAGES. A stage whose B readiness depends on this CTA's consumers having finished earlier stages
// (e.g. GEMM2 stages validated against inter rows that this CTA's own GEMM1 head pieces write) must never share a pair
// with those stages, or the pair's full barrier closes a cycle. So when a phase must start on a pair boundary and
// the previous phase ended on a pair's FIRST stage, the producer issues a NOP stage as the pair's second stage:
// descriptor with a nop_mask bit, no copy, the producer's arrival only (a plain arrive, no expect_tx), the B loaders'
// arrivals without rows. The consumer's outer loop calls skip_nop BEFORE peeking the next item's descriptor (the
// peek picks the consumer form / NT): if the pair's second stage is a NOP, the warp releases the pair (its full wait
// was done when the first stage was consumed) and moves to the next pair. consume_item / consume_item_wg never see
// a NOP when skip_nop is called first. Returns true when it skipped.
__device__ __forceinline__ bool skip_nop(uint32_t ring_base, uint32_t step, uint32_t end, RingPos& rp, unsigned nop_mask,
                                         bool leader) {
  if (!rp.half) return false;
  const unsigned d = lds32(ring_base + rp.o + 2 * step - TAIL_DESC);
  if (!(d & nop_mask)) return false;
  if (leader) mbar_arrive(ring_base + rp.o + step - TAIL_EMPTY);
  rp.o += 2 * step;
  if (rp.o == end) { rp.o = 0; rp.ph ^= 1; }
  rp.half = 0; rp.ready = 0;
  return true;
}
// Consume one work item (stages until a descriptor has a bit of last_mask); returns that descriptor.
// acc / acc2 accumulate (zero both at the item's start, use acc + acc2). The hot path is one basic block per
// pair (both descriptors read after the pair's wait); an item that ends on a pair's first stage leaves half = 1.
template <int NT, int XSTRIDE>
__device__ __forceinline__ unsigned consume_item(const Lane& L, RingPos& rp, unsigned last_mask,
                                                 float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t o = rp.o, ph = rp.ph;
  const uint32_t step = L.step;
  if (rp.half) {  // the pair's first stage belonged to the previous item (its full wait is done)
    const unsigned d = lds32(L.base + o + 2 * step - TAIL_DESC);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    rp.half = 0;
    if (d & last_mask) { rp.o = o; rp.ph = ph; return d; }
  }
  for (;;) {
    mbar_wait(L.base + o + step - TAIL_FULL, ph);
    const unsigned d0 = lds32(L.base + o + step - TAIL_DESC), d1 = lds32(L.base + o + 2 * step - TAIL_DESC);
    if (d0 & last_mask) {  // the item ends on the pair's first stage
      stage_at<NT, XSTRIDE>(L, o, acc, acc2);
      rp.o = o; rp.ph = ph; rp.half = 1;
      return d0;
    }
    stage_at<NT, XSTRIDE>(L, o, acc, acc2);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);  // after the pair's last mma.sync.aligned
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    if (d1 & last_mask) { rp.o = o; rp.ph = ph; return d1; }
  }
}
// consume_item with the NEXT pair's full barrier tested (test_wait, non-blocking) between the two stages of the
// current pair, so its latency hides under the second stage; the blocking try_wait runs only if it was not complete.
template <int NT, int XSTRIDE>
__device__ __forceinline__ unsigned consume_item_tw(const Lane& L, RingPos& rp, unsigned last_mask,
                                                    float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t o = rp.o, ph = rp.ph, ready = rp.ready;
  const uint32_t step = L.step;
  if (rp.half) {  // the pair's first stage belonged to the previous item (its full wait is done)
    const unsigned d = lds32(L.base + o + 2 * step - TAIL_DESC);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    rp.half = 0; ready = 0;
    if (d & last_mask) { rp.o = o; rp.ph = ph; rp.ready = 0; return d; }
  }
  for (;;) {
    if (!ready) mbar_wait(L.base + o + step - TAIL_FULL, ph);
    const unsigned d0 = lds32(L.base + o + step - TAIL_DESC), d1 = lds32(L.base + o + 2 * step - TAIL_DESC);
    if (d0 & last_mask) {  // the item ends on the pair's first stage
      stage_at<NT, XSTRIDE>(L, o, acc, acc2);
      rp.o = o; rp.ph = ph; rp.half = 1; rp.ready = 1;
      return d0;
    }
    stage_at<NT, XSTRIDE>(L, o, acc, acc2);
    uint32_t on = o + 2 * step, phn = ph;
    if (on == L.end) { on = 0; phn ^= 1; }
    ready = mbar_test(L.base + on + step - TAIL_FULL, phn);
    stage_at<NT, XSTRIDE>(L, o + step, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);  // after the pair's last mma.sync.aligned
    o = on; ph = phn;
    if (d1 & last_mask) { rp.o = o; rp.ph = ph; rp.ready = ready; return d1; }
  }
}
// consume_item in wgmma RS form (NT >= 2; the B tile of each stage in the permuted core-matrix layout at STAGE_W, see
// stage_wg). acc = the m64n(8 NT) fragment (acc[4 nt + j] == mma.sync's acc[nt][j]); zero it at the item's start.
// OVL = 1: the hot path overlaps a pair's 4 wgmma batches with the next batch's dequant (pair_wg).
template <int NT, int OVL>
__device__ __forceinline__ unsigned consume_item_wg(const Lane& L, RingPos& rp, unsigned last_mask, float (&acc)[4 * NT]) {
  uint32_t o = rp.o, ph = rp.ph;
  const uint32_t step = L.step;
  if (rp.half) {
    const unsigned d = lds32(L.base + o + 2 * step - TAIL_DESC);
    const uint32_t so = o + step;
    stage_wg<NT>(lds128(L.c0 + so), lds128(L.c1 + so), lds32(L.sc + so), wg_bdesc(L.base + so + STAGE_W), acc);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);  // stage_wg drained its wgmmas
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    rp.half = 0;
    if (d & last_mask) { rp.o = o; rp.ph = ph; return d; }
  }
  for (;;) {
    o = __shfl_sync(0xffffffffu, o, 0);  // warp-uniform: keeps the wgmma descriptors in uniform registers
    mbar_wait(L.base + o + step - TAIL_FULL, ph);
    // the B tiles may have been written by generic-proxy stores / non-bulk cp.async (B loaders): order them before
    // this thread's wgmma (async-proxy) reads (writes -> loaders' arrive (release) -> this wait (acquire) -> fence)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const unsigned d0 = lds32(L.base + o + step - TAIL_DESC), d1 = lds32(L.base + o + 2 * step - TAIL_DESC);
    if (d0 & last_mask) {
      stage_wg<NT>(lds128(L.c0 + o), lds128(L.c1 + o), lds32(L.sc + o), wg_bdesc(L.base + o + STAGE_W), acc);
      rp.o = o; rp.ph = ph; rp.half = 1;
      return d0;
    }
    const uint32_t o2 = o + step;
    if (OVL) {
      pair_wg<NT>(lds128(L.c0 + o), lds128(L.c1 + o), lds32(L.sc + o), wg_bdesc(L.base + o + STAGE_W),
                  lds128(L.c0 + o2), lds128(L.c1 + o2), lds32(L.sc + o2), wg_bdesc(L.base + o2 + STAGE_W), acc);
    } else {
      stage_wg<NT>(lds128(L.c0 + o), lds128(L.c1 + o), lds32(L.sc + o), wg_bdesc(L.base + o + STAGE_W), acc);
      stage_wg<NT>(lds128(L.c0 + o2), lds128(L.c1 + o2), lds32(L.sc + o2), wg_bdesc(L.base + o2 + STAGE_W), acc);
    }
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);  // every wgmma of the pair has completed
    o += 2 * step;
    if (o == L.end) { o = 0; ph ^= 1; }
    if (d1 & last_mask) { rp.o = o; rp.ph = ph; return d1; }
  }
}
// Fallback ring with one full / empty barrier PER STAGE (each stage's own tail; NS any): same contract, rp.half
// unused. ~8% slower than the pair ring at NT <= 2 in the microbench, but the first stage of a burst does not wait
// for its partner's bytes.
template <int NT, int XSTRIDE>
__device__ __forceinline__ unsigned consume_item_1(const Lane& L, RingPos& rp, unsigned last_mask,
                                                   float (&acc)[NT][4], float (&acc2)[NT][4]) {
  uint32_t o = rp.o, ph = rp.ph;
  const uint32_t step = L.step;
  for (;;) {
    mbar_wait(L.base + o + step - TAIL_FULL, ph);
    const unsigned d = lds32(L.base + o + step - TAIL_DESC);
    stage_at<NT, XSTRIDE>(L, o, acc, acc2);
    if (L.leader) mbar_arrive(L.base + o + step - TAIL_EMPTY);
    o += step;
    if (o == L.end) { o = 0; ph ^= 1; }
    if (d & last_mask) { rp.o = o; rp.ph = ph; return d; }
  }
}

}  // namespace moe_dq

// wgmma RS wrappers m64n(8 NT)k16 bf16 (A from registers, B by smem descriptor, accumulate), NT = 2..16 (generated)
#pragma once
namespace moe_r3L {
template <int NT> struct WG;
template <> struct WG<2> {
  __device__ __forceinline__ static void mma(float (&d)[8], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<3> {
  __device__ __forceinline__ static void mma(float (&d)[12], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<4> {
  __device__ __forceinline__ static void mma(float (&d)[16], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<5> {
  __device__ __forceinline__ static void mma(float (&d)[20], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<6> {
  __device__ __forceinline__ static void mma(float (&d)[24], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<7> {
  __device__ __forceinline__ static void mma(float (&d)[28], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<8> {
  __device__ __forceinline__ static void mma(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<9> {
  __device__ __forceinline__ static void mma(float (&d)[36], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<10> {
  __device__ __forceinline__ static void mma(float (&d)[40], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %44, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<11> {
  __device__ __forceinline__ static void mma(float (&d)[44], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, {%44,%45,%46,%47}, %48, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<12> {
  __device__ __forceinline__ static void mma(float (&d)[48], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %52, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<13> {
  __device__ __forceinline__ static void mma(float (&d)[52], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, {%52,%53,%54,%55}, %56, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<14> {
  __device__ __forceinline__ static void mma(float (&d)[56], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%56,%57,%58,%59}, %60, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<15> {
  __device__ __forceinline__ static void mma(float (&d)[60], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59}, {%60,%61,%62,%63}, %64, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
template <> struct WG<16> {
  __device__ __forceinline__ static void mma(float (&d)[64], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
  }
};
}  // namespace moe_r3L

// Routed experts for 33 <= T <= 256 tokens (the large class), NVFP4 weights x BF16 activations, sm_90a: one
// persistent kernel. Needs moe_dq.cuh (dequant helpers) and r3L_wg.cuh (wgmma wrappers) included before this file.
//
// Tiles: each local expert's tokens in tiles of <= 64 (Np = tokens rounded up to 8, NT = Np / 8 token n-tiles).
// Work, on the layout-v2 TALL images (stage = 256 rows x 128 K = 18,432 B):
//   GEMM1 unit (tile, rb 0..31): 256 image rows (128 features; gate / up interleaved 8 + 8 per 16-row warp slice) x
//     the full K (32 stages). Each consumer warp owns its 16-row slice over the whole K, so SwiGLU happens on the
//     accumulators and the consumers store the unit's inter words themselves (no partials, no reduction).
//   GEMM2 piece (tile, kc, rb2 0..15): 256 output rows x a K chunk; y += piece (fp32 red.add.v4 after a 4-lane
//     transpose) by the consumers. K chunk 2,048 (kc 0..1) for every tile but the last TAILT in LPT order, whose
//     pieces are 512 K (kc 0..7): fine pieces only at the end of the call, where they balance the CTAs' finish.
// L2: the weight copies carry an evict_first policy, the B copies evict_last, so the B rows (re-read 16-32 times)
// stay resident beside the weight stream.
//   Ring items: stage pairs (B = 2 x Np x 256 B <= 32 KB). A CTA's first GEMM1 unit is issued (0) (1 2) .. (29 30)
//   (31): its first item is one stage.
// Consumers: NT = 1 mma.sync m16n8k16 (B by ldmatrix), NT = 2..8 wgmma m64n(8 NT)k16 RS.
// B operands live in global memory in the permuted core-matrix layout of a stage (bt_off; the A fragment's k order):
// bt = x of every tile (gathered once per call by the consumer warps during the ring fill) and inter (GEMM1
// epilogues). Every 32-bit word is written once per call with st.relaxed.gpu. The W issuer bulk-copies an item's B
// bytes into the ring right after its weights (own barrier per slot); a B loader checks the copy for 0xFFFF halves (the sentinel: the SwiGLU's cvt never makes one, and the
// gather turns x's 0xFFFF halves into 0xFFFE, also NaN) and re-loads any flagged chunk with strong loads until it is
// complete. So a GEMM2 piece waits only for the GEMM1 units it reads: no global barrier between the GEMMs.
// Schedule: one work list [GEMM1 units of the tiles in LPT order (NT descending), rb order] [GEMM2 pieces in the same
// tile order, kc-major]; item b is CTA b's, later items are claimed from a counter (the next claim taken ahead).
// Per-call state: gen = a word the previous call's last CTA wrote (no atomic on the start path); parity gen & 1 for
// bt / inter / y and the claim counter; the next call puts the sentinel / zeros back into the rows this call used.
#pragma once
#ifndef MOE_R3L_MUTANT  // correctness controls only: 1 = B not validated, 2 = y not re-zeroed, 3 = combine without
#define MOE_R3L_MUTANT 0  // the done wait, 4 = bt / inter sentinels not reset, 5 = claim counter not zeroed
#endif
#ifndef MOE_R3L_DELAY_US  // order probe only: CTA 7's first GEMM1 epilogue waits this long before storing
#define MOE_R3L_DELAY_US 0
#endif
#ifndef MOE_R3L_HEAD_NS
#define MOE_R3L_HEAD_NS 300
#endif
#ifndef MOE_R3L_DIAG
#define MOE_R3L_DIAG 0
#endif
#ifndef MOE_R3L_TAILT   // tiles (last in LPT order) whose GEMM2 pieces are 512 K
#define MOE_R3L_TAILT 3
#endif
#ifndef MOE_R3L_ROT   // 1: each unit / big piece starts at a rotated stage (concurrent CTAs at different offsets)
#define MOE_R3L_ROT 1
#endif
#ifndef MOE_R3L_L2POL   // 1: evict_first on weight copies, evict_last on B copies
#define MOE_R3L_L2POL 1
#endif
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace moe_r3L {

constexpr int H = 4096, I = 4096, TOPK = 8, MAXE = 32, NCTA = 132, NCW = 16, NTHR = 640;
#ifndef MOE_R3L_PF   // v103: 1 = producer warpgroup in warps 0-3 (the schedulers favour low warps), consumers 4-19
#define MOE_R3L_PF 0
#endif
constexpr int PW0 = MOE_R3L_PF ? 0 : NCW, CW0 = MOE_R3L_PF ? 4 : 0;   // first producer / consumer warp
constexpr int MAXT = 256, MAXP = MAXT * TOPK, MAXTILE = 64, TILEN = 64;
constexpr int MAXR = MAXP + 7 * MAXTILE;          // B rows: tiles padded to multiples of 8
constexpr int STAGE_W = 18432, NKS = 32, ROWB = NKS * 256;   // one B row = 4096 K = 8 KB
#ifndef MOE_R3L_PBB   // B bytes per slot: 32 KB = every tile in pairs (3 slots fit); 16 KB = tiles with Np > 32 in single
#define MOE_R3L_PBB 32768   // stages (4 slots fit)
#endif
#ifndef MOE_R3L_CFENCE   // 1: consumers fence the async proxy after every full wait; 0: the B loader fences after a fix-up
#define MOE_R3L_CFENCE 0
#endif
constexpr int PB0 = 2 * STAGE_W, PBB = MOE_R3L_PBB, PTAIL = PB0 + PBB, PAIRB = PTAIL + 128;
constexpr unsigned SENT = 0xFFFFFFFFu;
// item descriptor: tile (6) | rb or rb2 (5) << 6 | first K stage (5) << 11 | G2 << 16 | LAST << 17 | STOP << 18 |
// SINGLE << 19
constexpr unsigned D_G2 = 1u << 16, D_LAST = 1u << 17, D_STOP = 1u << 18, D_SINGLE = 1u << 19;
__device__ __forceinline__ int d_t(unsigned d) { return d & 63; }
__device__ __forceinline__ int d_rb(unsigned d) { return (d >> 6) & 31; }
__device__ __forceinline__ int d_ks(unsigned d) { return (d >> 11) & 31; }

struct Ctl {
  unsigned gen; unsigned pad0[31];   // generation of the next call (1 after init; the last CTA of a call adds 1)
  unsigned done; unsigned pad1[31];
  unsigned claim[2]; unsigned Rprev[2]; unsigned Pprev[2]; unsigned pad2[26];
};
constexpr size_t CTL_BYTES = ((sizeof(Ctl) + 255) / 256) * 256;
inline size_t workspace_bytes() { return CTL_BYTES + 4 * (size_t)MAXR * ROWB + 2 * (size_t)MAXP * H * 4; }
struct Workspace { Ctl* ctl; uint8_t* bt; uint8_t* inter; float* y; };
inline Workspace carve(void* base) {
  uint8_t* p = (uint8_t*)base; Workspace w;
  w.ctl = (Ctl*)p; p += CTL_BYTES;
  w.bt = p; p += 2 * (size_t)MAXR * ROWB;      // [2][MAXR][8 KB]
  w.inter = p; p += 2 * (size_t)MAXR * ROWB;   // [2][MAXR][8 KB]
  w.y = (float*)p;                             // [2][MAXP][4096] fp32
  return w;
}

struct Smem {
  int cnt[MAXE], off[MAXE + 1];
  int t_e[MAXTILE], t_pb[MAXTILE], t_n[MAXTILE], t_np[MAXTILE], t_brow[MAXTILE], ord[MAXTILE];
  int ngpre[MAXTILE + 1];          // 8-row groups of the tiles before LPT rank k (the gather's order)
  unsigned char g2rk[MAXR / 8 + 8];  // v203: LPT rank of each 8-row group (the gather's tile lookup)
  signed char rowmap[2][TOPK];      // v203: combine: staged y row of (token k2, slot j), -1 = none
  short sl_p[TOPK]; signed char sl_k2[TOPK], sl_j[TOPK]; int nsl;   // v206: combine: the CTA's present slots (both tokens)
  short pair_tok[MAXP];
  short slot_pair[MAXP];
  float rs[2][16][8];               // combine: per-warp partial sums of squares, double-buffered over tokens
  float twc[2][8];                  // combine: routing weights of the CTA's tokens
  float rq2[2][8];                  // v96: combine: per-pair norm factor x routing weight, double-buffered
  float gsc1[MAXE], gsc2[MAXE];     // v90: global scales x 256 (no dependent global load in the epilogues)
  int ntiles, P, R;
  unsigned gen;
};

struct Args {
  const __nv_bfloat16* x; const int* ids; const float* tw; int T; int local_start; int E;
  const uint8_t* w13; const uint8_t* w2; const float* gs13; const float* gs2; const __nv_bfloat16* post_w;
  __nv_bfloat16* out; Ctl* ctl; uint8_t* bt; uint8_t* inter; float* y;
  int NS;
  unsigned long long* stamps;
  int dbg;
};

// ---------------------------------------------------------------- primitives
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_pol(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint64_t pol_evict_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void red4(float* p, float a0, float a1, float a2, float a3) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(a0), "f"(a1), "f"(a2), "f"(a3) : "memory");
}
__device__ __forceinline__ uint4 ld_strong4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_strong(void* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_strong4(void* p, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void sts4(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void sts32(uint32_t a, unsigned v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ unsigned lds32u(uint32_t a) { unsigned v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ uint4 lds4u(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ unsigned max_u16x2(unsigned a, unsigned b) { unsigned d; asm("max.u16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ bool has_sent(unsigned m) { return (m & 0xFFFFu) == 0xFFFFu || (m >> 16) == 0xFFFFu; }
__device__ __forceinline__ unsigned chunk_max(uint4 v) { return max_u16x2(max_u16x2(v.x, v.y), max_u16x2(v.z, v.w)); }
__device__ __forceinline__ void red1(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#ifndef MOE_R3L_TL   // timeline build: per-unit globaltimer stamps (issuer / consumer warp 0), stall sums; stride TLS
#define MOE_R3L_TL 0
#endif
#ifndef MOE_R3L_SLEEPW   // startup waits (consumers' w0bar, reset warp's gobar) as test_wait + nanosleep (no MIO pressure)
#define MOE_R3L_SLEEPW 0
#endif
__device__ __forceinline__ bool mb_try(uint32_t b, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(b), "r"(par) : "memory");
  return ok != 0;
}
#if MOE_R3L_TL
constexpr int TLS = 512, TLU0 = 40, TLU = 78;   // per CTA: [0, 40) fixed stamps / counters, [40 + 6 u, +6) unit u
#define RL_STAMP(k) do { if (a.stamps) a.stamps[blockIdx.x * TLS + (k)] = gtime(); } while (0)
#define TL_SET(k, v) do { if (a.stamps) a.stamps[blockIdx.x * TLS + (k)] = (unsigned long long)(v); } while (0)
#define RL_DBG(bit) 0
#elif MOE_R3L_DIAG
constexpr int NSTAMP = 32;
__device__ __forceinline__ void stamp(unsigned long long* s, int k) { if (s) s[blockIdx.x * NSTAMP + k] = gtime(); }
#define RL_STAMP(k) stamp(a.stamps, k)
#define RL_DBG(bit) (a.dbg & (bit))
#else
#define RL_STAMP(k) do {} while (0)
#define RL_DBG(bit) 0
#endif
__device__ __forceinline__ float silu_mul(float g, float u) { return g / (1.f + __expf(-g)) * u; }

// B layout of a tile (bt and inter): its 32 stage images back to back (Np x 256 B each, Np rows), first B row brow.
// Byte offset of (tile row n, physical k): stage image [n / 8][k-step S][k-half c][n % 8][16 B].
__device__ __forceinline__ size_t bt_off(int brow, int Np, int n, int k) {
  const int ks = k >> 7, kk = k & 127;
  const int sc = kk >> 6, t = (kk >> 4) & 3, sl = (kk >> 2) & 3, m = kk & 3;
  const int S = 4 * sc + sl, c = m >> 1, i = 2 * t + (m & 1);
  return ((size_t)brow * NKS + (size_t)ks * Np) * 256 + (n >> 3) * 2048 + S * 256 + c * 128 + (n & 7) * 16 + i * 2;
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {   // K-major, no swizzle, LBO 128 B (K), SBO 2048 B (N)
  return (uint64_t)(((saddr & 0x3FFFF) >> 4) | ((128 >> 4) << 16)) | ((uint64_t)(2048 >> 4) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
template <int K> __device__ __forceinline__ void fence_acc(float (&d)[K]) {
#pragma unroll
  for (int i = 0; i < K; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
// one stage in wgmma form: per sub-chunk a batch of 4 wgmmas, drained before the next
template <int NT>
__device__ __forceinline__ void stage_wg(const uint4 q0, const uint4 q1, uint32_t sw, uint64_t bd, float (&acc)[4 * NT]) {
  uint32_t bs0, bs1;
  moe_dq::scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4];
    moe_dq::deq_word(q.x, bs, r[0]); moe_dq::deq_word(q.y, bs, r[1]); moe_dq::deq_word(q.z, bs, r[2]); moe_dq::deq_word(q.w, bs, r[3]);
    wg_fence(); fence_acc(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WG<NT>::mma(acc, r[s], bd + (uint64_t)((4 * sc + s) * 16));
    wg_commit(); fence_acc(acc); wg_wait0(); fence_acc(acc);
  }
}
// a pair of stages in wgmma form, one batch in flight (batch k + 1's dequant overlaps batch k's wgmmas)
template <int NT>
__device__ __forceinline__ void pair_wg(const uint4 qa0, const uint4 qa1, uint32_t swa, uint64_t da,
                                        const uint4 qb0, const uint4 qb1, uint32_t swb, uint64_t db, float (&acc)[4 * NT]) {
  uint32_t s00, s01, s10, s11;
  moe_dq::scales(swa, s00, s01); moe_dq::scales(swb, s10, s11);
  uint32_t r0[4][4], r1[4][4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint4 q = k == 0 ? qa0 : k == 1 ? qa1 : k == 2 ? qb0 : qb1;
    const uint32_t bs = k == 0 ? s00 : k == 1 ? s01 : k == 2 ? s10 : s11;
    const uint64_t d = (k < 2 ? da : db) + (uint64_t)((k & 1) * 64);
    uint32_t (&r)[4][4] = (k & 1) ? r1 : r0;
    if (k >= 2) wg_wait1();
    moe_dq::deq_word(q.x, bs, r[0]); moe_dq::deq_word(q.y, bs, r[1]); moe_dq::deq_word(q.z, bs, r[2]); moe_dq::deq_word(q.w, bs, r[3]);
    wg_fence(); fence_acc(acc);
#pragma unroll
    for (int s = 0; s < 4; s++) WG<NT>::mma(acc, r[s], d + (uint64_t)(s * 16));
    wg_commit(); fence_acc(acc);
  }
  wg_wait0(); fence_acc(acc);
}
// one stage in mma.sync form (NT = 1): B fragments of k-steps (S, S + 1) by one ldmatrix.x4 (core matrices
// (S, 0) (S, 1) (S + 1, 0) (S + 1, 1)); bl = the lane's ldmatrix row address for S = 0
__device__ __forceinline__ void stage_ms(const uint4 q0, const uint4 q1, uint32_t sw, uint32_t bl, float (&acc)[4], float (&acc2)[4]) {
  uint32_t bs0, bs1;
  moe_dq::scales(sw, bs0, bs1);
#pragma unroll
  for (int sc = 0; sc < 2; sc++) {
    const uint4 q = sc ? q1 : q0;
    const uint32_t bs = sc ? bs1 : bs0;
    uint32_t r[4][4], b0[4], b1[4];
    moe_dq::deq_word(q.x, bs, r[0]); moe_dq::deq_word(q.y, bs, r[1]); moe_dq::deq_word(q.z, bs, r[2]); moe_dq::deq_word(q.w, bs, r[3]);
    ldsm_x4(bl + (4 * sc) * 256, b0);
    ldsm_x4(bl + (4 * sc + 2) * 256, b1);
    moe_dq::mma(acc, r[0][0], r[0][1], r[0][2], r[0][3], b0[0], b0[1]);
    moe_dq::mma(acc2, r[1][0], r[1][1], r[1][2], r[1][3], b0[2], b0[3]);
    moe_dq::mma(acc, r[2][0], r[2][1], r[2][2], r[2][3], b1[0], b1[1]);
    moe_dq::mma(acc2, r[3][0], r[3][1], r[3][2], r[3][3], b1[2], b1[3]);
  }
}

// ---------------------------------------------------------------- prologue: routing, tiles, LPT order
// Deterministic (every CTA derives the same pair order): pairs of expert e in routing-entry order. Entry e sits in
// block e / 32 (64 blocks; round r of thread tid handles entry tid + 640 r = block warp + 20 r). Per-(block, expert)
// counts by match_any, prefixes in two levels (8 groups of 8 blocks), expert totals, tiles, B rows, LPT ranks.
// scratch: >= 17 KB of shared memory that is free until the first copy (the ring).
#ifndef MOE_R3L_MIX
#define MOE_R3L_MIX 0
#endif
#ifndef MOE_R3L_CMB2
#define MOE_R3L_CMB2 0
#endif
#ifndef MOE_R3L_MIXF1
#define MOE_R3L_MIXF1 1000
#endif
#ifndef MOE_R3L_MIXF2
#define MOE_R3L_MIXF2 850
#endif
#ifndef MOE_R3L_MIXT
#define MOE_R3L_MIXT 192
#endif
// v205: GEMM1 claim c -> LPT-list index (the mixed order spreads the nH1 heavy units evenly over the first span1 claims)
__device__ __forceinline__ unsigned g1_index(unsigned c, bool mix, unsigned nH1, unsigned span1) {
  if (!mix) return c;
  const unsigned hc = c < span1 ? c * nH1 / span1 : nH1;
  const bool heavy = c < span1 && (c + 1) * nH1 / span1 > hc;
  return heavy ? hc : nH1 + (c - hc);
}
#ifndef MOE_R3L_CMB3   // v206: 1 = at T > 132 the combine reduces both of the CTA's tokens in one pass when they have
#define MOE_R3L_CMB3 0  // <= 8 local pairs together (one load round trip and one pair of CTA barriers instead of two)
#endif
#ifndef MOE_R3L_EI   // v204: 1 = the routing warp that builds the LPT order (warp 8) issues CTA b's first two items (single
#define MOE_R3L_EI 0  // stages rot, rot + 1 of its first GEMM1 unit) the moment the order exists; the W issuer starts at item 2.
                      // v205: also with the mixed order (warp 8 decodes claim b the same way as the W issuer).
#endif                // The routing scratch moves to ring slot 2 (free until the W issuer's first issue).
__device__ __forceinline__ void early_issue(const Args& a, const Smem& sm, uint32_t ring, uint32_t dbar, uint32_t bbar, int tile,
                                         int rb, unsigned c) {
  const unsigned gen = sm.gen;
  const uint8_t* bt_c = a.bt + (size_t)(gen & 1) * MAXR * ROWB;
  const uint64_t polW = pol_evict_first(), polB = pol_evict_last();
  const uint32_t bstage = (uint32_t)sm.t_np[tile] * 256u;
  const uint8_t* bsrc = bt_c + (size_t)sm.t_brow[tile] * ROWB;
  const uint8_t* base = a.w13 + ((size_t)(sm.t_e[tile] * 32 + rb) * NKS) * STAGE_W;
  const int rot = MOE_R3L_ROT ? (int)((c * 7u) & 30u) : 0;
  const unsigned dbase = (unsigned)tile | ((unsigned)rb << 6);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int j = rot + i;
    const uint32_t o = (uint32_t)i * PAIRB;
    sts32(ring + o + PTAIL + 16, dbase | ((unsigned)j << 11) | D_SINGLE);
    mb_arrive(dbar + 8 * i);
    mb_expect(bbar + 8 * i, bstage);
    bulk_pol(ring + o + PB0, bsrc + (size_t)j * bstage, bstage, bbar + 8 * i, polB);
    mb_expect(ring + o + PTAIL, STAGE_W);
    bulk_pol(ring + o, base + (size_t)j * STAGE_W, STAGE_W, ring + o + PTAIL, polW);
    if (i == 0) RL_STAMP(2);
  }
}
__device__ void route(const Args& a, Smem& sm, int* scratch, uint32_t ring, uint32_t dbar, uint32_t bbar, bool eiok) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = a.T * TOPK;
  int (*wc)[MAXE] = (int (*)[MAXE])scratch;               // [64][32]
  int (*wpre)[MAXE] = (int (*)[MAXE])(scratch + 64 * 32); // [64][32]
  int (*gsum)[MAXE] = (int (*)[MAXE])(scratch + 128 * 32);// [8][32]
  int lv[4];
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int e = tid + NTHR * r;
    int l = -1;
    if (e < n) { l = (__ldg(a.ids + e) - a.local_start) & 255; if (l >= a.E) l = -1; }
    lv[r] = l;
  }
  unsigned g0 = 0;
  if (tid == (PW0 + 3) * 32) g0 = *(volatile unsigned*)&a.ctl->gen;   // the previous call (complete) wrote it
#pragma unroll
  for (int r = 0; r < 4; r++) if (tid + NTHR * r < 64 * MAXE) ((int*)wc)[tid + NTHR * r] = 0;
  __syncthreads();
  if (tid == (PW0 + 3) * 32) sm.gen = g0;
  const unsigned lt = (1u << lane) - 1;
  unsigned mm[4];
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const unsigned m = __match_any_sync(0xffffffffu, lv[r]);
    mm[r] = m;
    if (lv[r] >= 0 && (m & lt) == 0) wc[warp + 20 * r][lv[r]] = __popc(m);
  }
  __syncthreads();
  if (tid == 0) RL_STAMP(8);
  if (tid < 256) {
    const int g = tid >> 5;
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) s += wc[8 * g + k][lane];
    gsum[g][lane] = s;
  }
  __syncthreads();
  if (tid == 0) RL_STAMP(15);
  if (tid < 256) {   // block prefixes within the expert
    const int g = tid >> 5;
    int pre = 0;
    for (int k = 0; k < g; k++) pre += gsum[k][lane];
#pragma unroll
    for (int k = 0; k < 8; k++) { wpre[8 * g + k][lane] = pre; pre += wc[8 * g + k][lane]; }
  } else if (warp == 8) {   // expert totals, offsets, tiles, B rows, LPT ranks
    int c = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) c += gsum[k][lane];
    sm.cnt[lane] = c;
    const int ntl = (c + TILEN - 1) / TILEN, q = ntl ? (c + ntl - 1) / ntl : 0;
    int incl = c, ti = ntl;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o), w = __shfl_up_sync(0xffffffffu, ti, o);
      if (lane >= o) { incl += v; ti += w; }
    }
    const int off = incl - c, tb = ti - ntl;
    sm.off[lane] = off;
    for (int k = 0; k < ntl; k++) {
      const int nn = min(q, c - k * q);
      sm.t_e[tb + k] = lane; sm.t_pb[tb + k] = off + k * q; sm.t_n[tb + k] = nn; sm.t_np[tb + k] = (nn + 7) & ~7;
    }
    const int ntiles = __shfl_sync(0xffffffffu, ti, 31);
    __syncwarp();
    // B rows: exclusive prefix of Np over tiles (lane j: tiles 2 j, 2 j + 1)
    const int np0 = 2 * lane < ntiles ? sm.t_np[2 * lane] : 0, np1 = 2 * lane + 1 < ntiles ? sm.t_np[2 * lane + 1] : 0;
    int s2 = np0 + np1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, s2, o); if (lane >= o) s2 += v; }
    const int ex = s2 - np0 - np1;
    if (2 * lane < ntiles) sm.t_brow[2 * lane] = ex;
    if (2 * lane + 1 < ntiles) sm.t_brow[2 * lane + 1] = ex + np0;
    // LPT ranks: NT descending, then tile index (lane j: tiles j, j + 32)
    const int nt0 = lane < ntiles ? sm.t_np[lane] >> 3 : 0, nt1 = lane + 32 < ntiles ? sm.t_np[lane + 32] >> 3 : 0;
    int run = 0, rk0 = 0, rk1 = 0;
#pragma unroll
    for (int v = TILEN / 8; v >= 1; v--) {
      const unsigned b0 = __ballot_sync(0xffffffffu, nt0 == v), b1 = __ballot_sync(0xffffffffu, nt1 == v);
      if (nt0 == v) rk0 = run + __popc(b0 & lt);
      if (nt1 == v) rk1 = run + __popc(b0) + __popc(b1 & lt);
      run += __popc(b0) + __popc(b1);
    }
    if (lane < ntiles) sm.ord[rk0] = lane;
    if (lane + 32 < ntiles) sm.ord[rk1] = lane + 32;
    __syncwarp();
    {  // 8-row groups before each LPT rank (lane j: ranks 2 j, 2 j + 1)
      const int g0 = 2 * lane < ntiles ? sm.t_np[sm.ord[2 * lane]] >> 3 : 0;
      const int g1 = 2 * lane + 1 < ntiles ? sm.t_np[sm.ord[2 * lane + 1]] >> 3 : 0;
      int sg = g0 + g1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, sg, o); if (lane >= o) sg += v; }
      const int exg = sg - g0 - g1;
      if (2 * lane <= ntiles) sm.ngpre[2 * lane] = exg;
      if (2 * lane + 1 <= ntiles) sm.ngpre[2 * lane + 1] = exg + g0;
    }
    if (lane == 31) { sm.off[MAXE] = incl; sm.P = incl; sm.ntiles = ntiles; sm.R = s2; }
    if (MOE_R3L_EI && eiok && blockIdx.x < 32u * (unsigned)ntiles) {   // the first unit is GEMM1 claim c = b
      const bool mix = MOE_R3L_MIX > 0 && a.T >= MOE_R3L_MIXT;
      // heavy tiles (NT >= MIX) are the first in LPT order (NT descending): count them (lane j: ranks j, j + 32)
      const unsigned hv = __popc(__ballot_sync(0xffffffffu, lane < ntiles && sm.t_np[sm.ord[lane]] >= 8 * MOE_R3L_MIX)) +
                          __popc(__ballot_sync(0xffffffffu, lane + 32 < ntiles && sm.t_np[sm.ord[lane + 32]] >= 8 * MOE_R3L_MIX));
      const unsigned U1 = 32u * (unsigned)ntiles, nH1 = mix ? 32u * hv : 0u, span1 = max(nH1, U1 * MOE_R3L_MIXF1 / 1000u);
      const unsigned ix = g1_index(blockIdx.x, mix, nH1, span1);
      __syncwarp();
#ifndef MOE_R3L_EIDELAY_US   // order probe only: CTA 7's early issue waits this long
#define MOE_R3L_EIDELAY_US 0
#endif
      if (MOE_R3L_EIDELAY_US > 0 && blockIdx.x == 7 && lane == 0) {
        const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * MOE_R3L_EIDELAY_US) {}
      }
      if (lane == 0) early_issue(a, sm, ring, dbar, bbar, sm.ord[ix >> 5], (int)(ix & 31), blockIdx.x);
    }
#if MOE_R3L_TL
    if (lane == 0) RL_STAMP(34);
#endif
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int e = tid + NTHR * r;
    if (e < n) {
      int p = -1;
      const int l = lv[r];
      if (l >= 0) { p = sm.off[l] + wpre[warp + 20 * r][l] + __popc(mm[r] & lt); sm.pair_tok[p] = (short)(e / TOPK); }
      sm.slot_pair[e] = (short)p;
    }
  }
  {   // v203: LPT rank of each 8-row group (binary search over ngpre; the gather looked it up linearly)
    const int nt = sm.ntiles, ng = sm.ngpre[nt];
    for (int gq = tid; gq < ng; gq += NTHR) {
      int lo = 0, hi = nt - 1;
      while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (sm.ngpre[mid] <= gq) lo = mid; else hi = mid - 1; }
      sm.g2rk[gq] = (unsigned char)lo;
    }
  }
  // v205: the scratch (ring slot 0, or slot 2 under EI) was read by the generic proxy; the W issuer's bulk copies write
  // it next (after the caller's __syncthreads): order the reads before those async-proxy writes
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// ---------------------------------------------------------------- consumer: one unit / piece of tile width NT
struct CLane { uint32_t c0, c1, scw, bl; bool leader; };
// v93: the epilogue's clock64 reads stay in plain builds: with them ptxas keeps the pair loop's wgmma descriptors in
// uniform registers (UIADD3); without them it rebuilds them in vector registers (+30 R2UR, +41 instr per NT = 2 pair, ~8%).
struct Acct { long long cw, cb[9]; int items; };
template <int NT>
__device__ __forceinline__ void run_unit(const Args& a, Smem& sm, const CLane& L, uint32_t ring, uint32_t endo,
                                         uint32_t& o, uint32_t& ph, unsigned d, uint8_t* inter_c, float* y_c, Acct& ac) {
  const int tid = (int)threadIdx.x - CW0 * 32, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  constexpr int NA = NT == 1 ? 4 : 4 * NT;
  float acc[NA], acc2[4];
#pragma unroll
  for (int i = 0; i < NA; i++) acc[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) acc2[i] = 0.f;
  const int tile = d_t(d), Np = 8 * NT;
  for (;;) {   // the item at o has been waited for
#if MOE_R3L_DIAG
    const long long cb0 = clock64();
#endif
    const bool single = d & D_SINGLE;
    const uint32_t so = o;
    const uint32_t bimg = ring + so + PB0;
    if (!RL_DBG(1)) {
      if constexpr (NT == 1) {
        stage_ms(moe_dq::lds128(L.c0 + so), moe_dq::lds128(L.c1 + so), moe_dq::lds32(L.scw + so), L.bl + so, acc, acc2);
        if (!single)
          stage_ms(moe_dq::lds128(L.c0 + so + STAGE_W), moe_dq::lds128(L.c1 + so + STAGE_W), moe_dq::lds32(L.scw + so + STAGE_W),
                   L.bl + so + Np * 256, acc, acc2);
      } else {
        if (single) {
          stage_wg<NT>(moe_dq::lds128(L.c0 + so), moe_dq::lds128(L.c1 + so), moe_dq::lds32(L.scw + so), wg_desc(bimg), acc);
        } else {
          pair_wg<NT>(moe_dq::lds128(L.c0 + so), moe_dq::lds128(L.c1 + so), moe_dq::lds32(L.scw + so), wg_desc(bimg),
                      moe_dq::lds128(L.c0 + so + STAGE_W), moe_dq::lds128(L.c1 + so + STAGE_W), moe_dq::lds32(L.scw + so + STAGE_W),
                      wg_desc(bimg + Np * 256), acc);
        }
      }
    }
    __syncwarp();
    if (L.leader) mb_arrive(ring + so + PTAIL + 8);
#if MOE_R3L_DIAG
    ac.cb[NT] += clock64() - cb0; ac.items++;
#endif
    o += PAIRB;
    if (o == endo) { o = 0; ph ^= 1; }
    if (d & D_LAST) break;
    o = __shfl_sync(0xffffffffu, o, 0);
#if MOE_R3L_DIAG
    const long long cw0 = clock64();
#endif
#if MOE_R3L_TL
    if (!mb_try(ring + o + PTAIL, ph)) {
      const unsigned long long tw0 = gtime();
      mb_wait(ring + o + PTAIL, ph);
      if (tid == 0) { ac.cw += (long long)(gtime() - tw0); ac.cb[1]++; }
    }
#else
    mb_wait(ring + o + PTAIL, ph);
#endif
#if MOE_R3L_DIAG
    ac.cw += clock64() - cw0;
#endif
    if (MOE_R3L_CFENCE) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    d = lds32u(ring + o + PTAIL + 16);
  }
  if constexpr (NT == 1) {
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i] += acc2[i];
  }
  const long long ce0 = clock64();   // v93: also in plain builds (see the note at Acct)
  const int e = sm.t_e[tile], rb = d_rb(d);
  if (!(d & D_G2)) {
    // GEMM1 epilogue: rows g / g + 8 of the warp's slice = gate / up of feature f = 128 rb + 8 warp + g
    if (MOE_R3L_DELAY_US > 0 && blockIdx.x == 7) {   // order probe: every GEMM1 epilogue of CTA 7 stores late
      if (tid == 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * MOE_R3L_DELAY_US) {} }
      asm volatile("bar.sync 3, 512;" ::: "memory");
    }
    const float sc = sm.gsc1[e];
    const int brow = sm.t_brow[tile], f = 128 * rb + 8 * warp + g, fe = f & ~1;
    const bool odd = g & 1;
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const float v0 = silu_mul(acc[4 * j + 0] * sc, acc[4 * j + 2] * sc), v1 = silu_mul(acc[4 * j + 1] * sc, acc[4 * j + 3] * sc);
      const float x = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
      const int tok = 8 * j + 2 * t + (odd ? 1 : 0);
      const __nv_bfloat162 pk = odd ? __floats2bfloat162_rn(x, v1) : __floats2bfloat162_rn(v0, x);
      st_strong(inter_c + bt_off(brow, Np, tok, fe), *(const unsigned*)&pk);
    }
  } else {
    // GEMM2 epilogue: y[pair][row] += acc * gs2 for the tile's real tokens
    // lanes g = 4 q + s (s = 0..3, same t) hold rows 4 q + s and 4 q + s + 8 of tokens 2 t, 2 t + 1: a 4 x 4
    // transpose over s gives lane s the 4 consecutive rows of target s = (row half (s >> 1), token 2 t + (s & 1))
    const float sc = sm.gsc2[e];
    const int nreal = sm.t_n[tile], pb = sm.t_pb[tile], s4 = g & 3;
    const int row = 256 * rb + 16 * warp + 4 * (g >> 2) + 8 * (s4 >> 1);
    if (!RL_DBG(8))
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float v[4] = {acc[4 * j + 0] * sc, acc[4 * j + 1] * sc, acc[4 * j + 2] * sc, acc[4 * j + 3] * sc};
      // v[x] = (rows {g, g + 8}[x >> 1], token 2 t + (x & 1)); target index x of lane s' -> element s' of target x
      float w[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {   // round r: send v[s4 ^ r] to lane s4 ^ r, receive its v[s4]
        const int ix = s4 ^ r;
        const float sv = ix == 0 ? v[0] : ix == 1 ? v[1] : ix == 2 ? v[2] : v[3];
        w[r] = __shfl_xor_sync(0xffffffffu, sv, 4 * r);
      }
      // w[r] came from lane s4 ^ r and is its row (4 q + (s4 ^ r)) of target s4: element (s4 ^ r)
      float o4[4];
#pragma unroll
      for (int x = 0; x < 4; x++) { const int ix = x ^ s4; o4[x] = ix == 0 ? w[0] : ix == 1 ? w[1] : ix == 2 ? w[2] : w[3]; }
      const int tok = 2 * t + 8 * j + (s4 & 1);
      if (tok < nreal) red4(y_c + (size_t)(pb + tok) * H + row, o4[0], o4[1], o4[2], o4[3]);
    }
  }
  ac.cb[0] += clock64() - ce0;
}

// ---------------------------------------------------------------- the kernel
__global__ void __launch_bounds__(NTHR, 1) moe_r3L_kernel(const Args a) {
  extern __shared__ __align__(1024) uint8_t dsm[];
  __shared__ Smem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = blockIdx.x;
  const int NP = a.NS / 2;
  const uint32_t ring = sa(dsm), endo = (uint32_t)(NP * PAIRB);
  const uint32_t dbar = ring + endo, bbar = dbar + NP * 8;   // per slot: descriptors written / B bytes landed
  const uint32_t gobar = bbar + NP * 8;                      // consumer warp 0 has seen the first item (-> warp 19)
  const uint32_t rbar = gobar + 8;                           // [2]: B loader q's re-copy of a stale B tile
  const uint32_t w0bar = rbar + 16;                          // the W issuer's first items are out (-> the gather)
  const uint32_t cbar = w0bar + 8;                           // v203: the combine's staged y rows have landed
  // slot at ring offset o: full at o + PTAIL (W issuer expect_tx + 32 B-loader lanes), empty at + 8 (16 consumer
  // warps), descriptor at + 16

  if (tid == 0) RL_STAMP(0);
  if (warp == PW0 + 3) {
    if (lane < NP) {
      mb_init(ring + lane * PAIRB + PTAIL, 1 + 32); mb_init(ring + lane * PAIRB + PTAIL + 8, NCW);
      mb_init(dbar + 8 * lane, 1); mb_init(bbar + 8 * lane, 1);
    }
    if (lane == 31) mb_init(gobar, 1);
    if (lane == 30) { mb_init(rbar, 1); mb_init(rbar + 8, 1); mb_init(w0bar, 1); mb_init(cbar, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#ifndef MOE_R3L_EREG   // v202: 1 = register split (producers dec 64, consumers inc 104) at entry, off the W issuer's path
#define MOE_R3L_EREG 0  // to its first copy (the dec there cost ~0.5 us); the routing then runs at <= 64 / 104 registers
#endif
  if (MOE_R3L_EREG) {
    if (warp >= PW0 && warp < PW0 + 4) asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  }
  if (warp >= PW0 + 2 && warp < PW0 + 4) {   // x into L2 early (the gather reads it right after the routing)
    const int nbytes = a.T * H * 2, per = (nbytes + NCTA - 1) / NCTA;
    for (int o = b * per + (tid - (PW0 + 2) * 32) * 128; o < min(nbytes, (b + 1) * per); o += 64 * 128)
      asm volatile("prefetch.global.L2 [%0];" :: "l"((const char*)a.x + o));
  }
  if (tid < 2 * MAXE) { const int e = tid & (MAXE - 1); const float* gp = tid < MAXE ? a.gs13 : a.gs2;
    (tid < MAXE ? sm.gsc1 : sm.gsc2)[e] = e < a.E ? __ldg(gp + e) * 256.f : 0.f; }
#if MOE_R3L_TL && defined(MOE_R3L_RT2)   // probe: route twice (i-cache / data warm), stamps 24 / 25 for the first pass
  route(a, sm, (int*)dsm, ring, dbar, bbar, false);
  __syncthreads();
  if (tid == 0) { RL_STAMP(32); }
  if (tid == 0) RL_STAMP(33);
#endif
  const bool eiok = MOE_R3L_EI && NP >= 3;
  route(a, sm, (int*)(dsm + (eiok ? 2 * PAIRB : 0)), ring, dbar, bbar, eiok);
  __syncthreads();
  if (tid == 0) RL_STAMP(1);
  const unsigned gen = sm.gen;
#ifndef MOE_R3L_G2K   // v95: K stages per big GEMM2 piece (16 = 2,048 K, 32 = the full K: half the epilogues)
#define MOE_R3L_G2K 16
#endif
  constexpr int G2PER = NKS / MOE_R3L_G2K;   // big pieces per (tile, rb2)
  const int ntiles = sm.ntiles, U1 = 32 * ntiles, TT = min(MOE_R3L_TAILT, ntiles), UB = 16 * G2PER * (ntiles - TT);
  const int NW = U1 + UB + 128 * TT;   // GEMM1 units | big GEMM2 pieces (G2K stages) | fine GEMM2 pieces (512 K)
  uint8_t* const bt_c = a.bt + (size_t)(gen & 1) * MAXR * ROWB;
  uint8_t* const inter_c = a.inter + (size_t)(gen & 1) * MAXR * ROWB;
  float* const y_c = a.y + (size_t)(gen & 1) * MAXP * H;

  if (warp >= PW0 && warp < PW0 + 4) {
#if MOE_R3L_TL
    if (warp == PW0 && lane == 0) RL_STAMP(19);
#endif
    if (!MOE_R3L_EREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
    if (warp == PW0) {
      if (lane == 0) {
        // ---------------------------------------- W issuer
        const bool ei = eiok && b < (unsigned)U1;   // items 0, 1 were issued by the routing warp
        uint32_t o = ei ? 2 * PAIRB : 0, ph = 0, k = ei ? 2 : 0, pidx = ei ? 2 : 0;
        if (o == endo) { o = 0; ph ^= 1; pidx = 0; }
        if (ei) mb_arrive(w0bar);
        RL_STAMP(4);
        const uint64_t polW = pol_evict_first(), polB = pol_evict_last();
#if MOE_R3L_TL
        RL_STAMP(12);
#endif
#if MOE_R3L_DIAG
        long long iw = 0, il0 = clock64();   // W issuer: cycles waiting for an empty slot, loop cycles
#endif
        // per item: the B rows first (small, from L2: they land and are checked while the weights are in flight),
        // then the weights. bsrc / bstage: the unit's B source and bytes per stage (registers, set per unit).
        const uint8_t* bsrc = nullptr;
        uint32_t bstage = 0;
        bool w0done = ei;
#if MOE_R3L_TL
        unsigned long long tl_iw = 0; unsigned tl_niw = 0, tl_u = 0;
#endif
        auto issue = [&](unsigned d, const uint8_t* src, const uint8_t* bs) {
#if MOE_R3L_DIAG
          const long long iw0 = clock64();
#endif
#if MOE_R3L_TL
          if (k >= (uint32_t)NP && !mb_try(ring + o + PTAIL + 8, ph ^ 1)) {
            const unsigned long long tw0 = gtime();
            mb_wait(ring + o + PTAIL + 8, ph ^ 1);
            tl_iw += gtime() - tw0; tl_niw++;
          }
#else
          if (k >= (uint32_t)NP) mb_wait(ring + o + PTAIL + 8, ph ^ 1);
#endif
#if MOE_R3L_DIAG
          iw += clock64() - iw0;
#endif
          sts32(ring + o + PTAIL + 16, d);
          mb_arrive(dbar + 8 * pidx);
          if (src) {
            const bool one = d & D_SINGLE;
            if (RL_DBG(2)) { mb_arrive(bbar + 8 * pidx); }
            else {
              const uint32_t bb = one ? bstage : 2 * bstage;
              mb_expect(bbar + 8 * pidx, bb);
              if (MOE_R3L_L2POL) bulk_pol(ring + o + PB0, bs, bb, bbar + 8 * pidx, polB);
              else bulk(ring + o + PB0, bs, bb, bbar + 8 * pidx);
            }
            const uint32_t nb = one ? STAGE_W : 2 * STAGE_W;
            mb_expect(ring + o + PTAIL, nb);
            if (MOE_R3L_L2POL) bulk_pol(ring + o, src, nb, ring + o + PTAIL, polW);
            else bulk(ring + o, src, nb, ring + o + PTAIL);
          } else {
            mb_arrive(ring + o + PTAIL);
          }
          if (k == 0) RL_STAMP(2);
#if MOE_R3L_TL
          if (k == 1) RL_STAMP(18);
#endif
#ifndef MOE_R3L_W0K
#define MOE_R3L_W0K NP
#endif
          if (!w0done && k + 1 == (uint32_t)(MOE_R3L_W0K)) { mb_arrive(w0bar); w0done = true; }   // v94: the gather starts after W0K items
          k++; o += PAIRB; pidx++;
          if (o == endo) { o = 0; ph ^= 1; pidx = 0; }
        };
        unsigned* const ctr = &a.ctl->claim[gen & 1];
        // v202: mixed claim order. Tiles with NT >= MIX ("heavy": consumer / tensor-bound) have their GEMM1 units spread
        // evenly over the first MIXF1 permille of the GEMM1 claims and their big GEMM2 pieces over the first MIXF2
        // permille of the big-piece claims; light tiles fill the rest (both lists keep LPT tile order). The heavy
        // tiles' HBM-light work then overlaps the light tiles' HBM-heavy work instead of running first, alone, below
        // the HBM rate. v203: only for T >= MIXT.
        const bool mix = MOE_R3L_MIX > 0 && a.T >= MOE_R3L_MIXT;
        unsigned nHt = 0;
        if (mix)
          for (int k = 0; k < ntiles; k++) nHt += (sm.t_np[sm.ord[k]] >= 8 * MOE_R3L_MIX) ? 1u : 0u;   // LPT: heavy first
        const unsigned nHb = min(nHt, (unsigned)(ntiles - TT));
        const unsigned nH1 = 32u * nHt, span1 = max(nH1, (unsigned)U1 * MOE_R3L_MIXF1 / 1000u);
        const unsigned nH2 = 16u * G2PER * nHb, span2 = max(nH2, (unsigned)UB * MOE_R3L_MIXF2 / 1000u);
        unsigned c = b, cn = 0;
        bool have_next = false;
        bool first = true;
        while (c < (unsigned)NW) {
          int tile, rb, ks0, nst;
          const uint8_t* base;
          bool g2;
          if (c < (unsigned)U1) {
#ifndef MOE_R3L_ILV   // v101 (moe): 1 = units interleaved over the tiles (each claim wave mixes hot and cold tiles), GEMM2 kc-major
#define MOE_R3L_ILV 0
#endif
            if (MOE_R3L_ILV) { tile = sm.ord[c % (unsigned)ntiles]; rb = c / (unsigned)ntiles; }
            else if (mix) {
              const unsigned ix = g1_index(c, mix, nH1, span1);   // heavy units are the first nH1 of the LPT list
              tile = sm.ord[ix >> 5]; rb = ix & 31;
            }
            else { tile = sm.ord[c >> 5]; rb = c & 31; }
            ks0 = 0; nst = NKS; g2 = false;
            base = a.w13 + ((size_t)(sm.t_e[tile] * 32 + rb) * NKS) * STAGE_W;
          } else if (c < (unsigned)(U1 + UB)) {
            const unsigned c2 = c - U1;
            if (MOE_R3L_ILV) {   // kc-major, then (rb2, tile) interleaved over the first ntiles - TT tiles
              const unsigned NB = (unsigned)(ntiles - TT), kc = c2 / (16u * NB), rem = c2 % (16u * NB);
              tile = sm.ord[rem % NB]; rb = rem / NB; ks0 = MOE_R3L_G2K * kc;
            } else {
              unsigned ix = c2;
              if (mix) {
                const unsigned hc = c2 < span2 ? c2 * nH2 / span2 : nH2;
                const bool heavy = c2 < span2 && (c2 + 1) * nH2 / span2 > hc;
                ix = heavy ? hc : nH2 + (c2 - hc);
              }
              const unsigned r = ix % (16u * G2PER);
              tile = sm.ord[ix / (16u * G2PER)]; rb = r & 15; ks0 = MOE_R3L_G2K * (r >> 4);
            }
            nst = MOE_R3L_G2K; g2 = true;
            base = a.w2 + ((size_t)(sm.t_e[tile] * 16 + rb) * NKS + ks0) * STAGE_W;
          } else {
            const unsigned c2 = c - U1 - UB, r = c2 & 127;
            tile = sm.ord[ntiles - TT + (c2 >> 7)]; rb = r & 15; ks0 = 4 * (r >> 4); nst = 4; g2 = true;
            base = a.w2 + ((size_t)(sm.t_e[tile] * 16 + rb) * NKS + ks0) * STAGE_W;
          }
#if MOE_R3L_TL
          if (first) RL_STAMP(13);
#endif
          const bool sing = sm.t_np[tile] * 512 > PBB;   // a pair's B (2 x Np x 256 B) must fit the slot
          const unsigned dbase = (unsigned)tile | ((unsigned)rb << 6) | (g2 ? D_G2 : 0u);
          {
            const int Np = sm.t_np[tile];
            bstage = (uint32_t)Np * 256u;
            bsrc = (g2 ? inter_c : bt_c) + (size_t)sm.t_brow[tile] * ROWB + (size_t)ks0 * bstage;
          }
          // stage order of the unit: from an even rotation rot (units of a wave start at different offsets), pairs
          // (rot + 2 i) mod nst; the CTA's first unit starts with two single stages (the head start)
          const int rot = (MOE_R3L_ROT && nst >= 16) ? (int)((c * 7u) & (unsigned)(nst - 2)) : 0;
          int done_st = 0;
#if MOE_R3L_TL
          if (tl_u < (unsigned)TLU) {
            TL_SET(TLU0 + 6 * tl_u, (unsigned)c | ((unsigned)nst << 16) | ((g2 ? 1u : 0u) << 24) | ((unsigned)(sm.t_np[tile] >> 3) << 25));
            RL_STAMP(TLU0 + 6 * tl_u + 1);
          }
          tl_u++;
#endif
          if (first && ei) { done_st = 2; first = false; }
          if (first) {   // the CTA's first items: single stages, then a head start for every CTA's first item
            issue(dbase | ((unsigned)(ks0 + rot) << 11) | D_SINGLE, base + (size_t)rot * STAGE_W, bsrc + (size_t)rot * bstage);
            if (MOE_R3L_HEAD_NS > 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < MOE_R3L_HEAD_NS) {} }
            const int j1 = rot + 1;
            issue(dbase | ((unsigned)(ks0 + j1) << 11) | D_SINGLE | (nst == 2 ? D_LAST : 0u), base + (size_t)j1 * STAGE_W,
                  bsrc + (size_t)j1 * bstage);
            done_st = 2;
            first = false;
          }
          while (done_st < nst) {
            const int j = (rot + done_st) & (nst - 1);
            const bool one = sing || j == nst - 1;
            const int step = one ? 1 : 2;
            const unsigned dd = dbase | ((unsigned)(ks0 + j) << 11) | (one ? D_SINGLE : 0u) | (done_st + step == nst ? D_LAST : 0u);
            issue(dd, base + (size_t)j * STAGE_W, bsrc + (size_t)j * bstage);
            if (!have_next) { cn = NCTA + atomicAdd(ctr, 1u); have_next = true; }   // the next claim, taken ahead
            done_st += step;
          }
          c = cn; have_next = false;
        }
        RL_STAMP(5);
#if MOE_R3L_TL
        TL_SET(23, tl_iw); TL_SET(24, tl_niw); TL_SET(28, tl_u);
#endif
#if MOE_R3L_DIAG
        if (a.stamps) { a.stamps[b * NSTAMP + 18] = iw; a.stamps[b * NSTAMP + 19] = clock64() - il0; a.stamps[b * NSTAMP + 30] = k; }
#endif
        if (!w0done) { mb_arrive(w0bar); w0done = true; }   // (fewer items than slots)
        issue(D_STOP, nullptr, nullptr);   // one STOP per B-loader warp
        issue(D_STOP, nullptr, nullptr);
      }
    } else if (warp == PW0 + 1 || warp == PW0 + 2) {
      // ---------------------------------------- B loaders: warp q handles slots of items q, q + 2, ...
      const int q = warp - PW0 - 1;
      uint32_t pidx = q, ph = 0, rph = 0;
#if MOE_R3L_TL
      unsigned tl_rc = 0, tl_rcg2 = 0;
#endif
      for (;;) {
        const uint32_t o = ring + pidx * PAIRB;
#if MOE_R3L_SLEEPW
        while (!mb_try(dbar + 8 * pidx, ph)) __nanosleep(MOE_R3L_SLEEPW);
#else
        mb_wait(dbar + 8 * pidx, ph);
#endif
        const unsigned d = lds32u(o + PTAIL + 16);
        if (d & D_STOP) {
#if MOE_R3L_TL
          if (lane == 0) { TL_SET(25 + q, tl_rc | ((unsigned long long)tl_rcg2 << 32)); }
#endif
          mb_arrive(o + PTAIL); break; }
        const int tile = d_t(d), Np = sm.t_np[tile];
        const uint32_t bytes = ((d & D_SINGLE) ? 1u : 2u) * (uint32_t)Np * 256u;
        const uint8_t* src = ((d & D_G2) ? inter_c : bt_c) + (size_t)sm.t_brow[tile] * ROWB + (size_t)d_ks(d) * Np * 256;
        mb_wait(bbar + 8 * pidx, ph);
        if (!RL_DBG(2)) {
#if MOE_R3L_MUTANT != 1
          // validate: any 0xFFFF half in the copy -> re-load those chunks with strong loads, 8 per lane at a time,
          // until complete
          const int nch = bytes / 16;
          unsigned mx = 0;
          for (int ch = lane; ch < nch; ch += 32) mx = max_u16x2(mx, chunk_max(lds4u(o + PB0 + 16 * ch)));
          // stale words (a producer has not written them yet): re-copy the whole tile and check again, until clean.
          // A word read by the bulk copy is a 4-byte aligned unit of one 32-bit producer store, so a copy never
          // mixes halves of an old and a new word; a stale word is the sentinel (both halves 0xFFFF).
          while (__any_sync(0xffffffffu, has_sent(mx))) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // our reads before the async rewrite
            __syncwarp();
            if (lane == 0) { mb_expect(rbar + 8 * q, bytes); bulk(o + PB0, src, bytes, rbar + 8 * q); }
            mb_wait(rbar + 8 * q, rph);
            rph ^= 1;
#if MOE_R3L_TL
            tl_rc++; if (d & D_G2) tl_rcg2++;
#endif
            mx = 0;
            for (int ch = lane; ch < nch; ch += 32) mx = max_u16x2(mx, chunk_max(lds4u(o + PB0 + 16 * ch)));
          }
#endif
          __syncwarp();
        }
        mb_arrive(o + PTAIL);
        pidx += 2;
        if (pidx >= (uint32_t)NP) { pidx -= NP; ph ^= 1; }
      }
    } else {
      // ---------------------------------------- warp 19: claim counter of the previous call, then (after the first
      // item has landed) the previous call's rows of the other parity: bt / inter sentinels, y zeros
      const unsigned par = (gen & 1) ^ 1;
#if MOE_R3L_MUTANT != 5
      if (lane == 0 && b == 0) a.ctl->claim[par] = 0;
#endif
#if MOE_R3L_SLEEPW
      while (!mb_try(gobar, 0)) __nanosleep(MOE_R3L_SLEEPW);
#else
      mb_wait(gobar, 0);
#endif
      const int rp = (int)*(volatile unsigned*)&a.ctl->Rprev[par], pp = (int)*(volatile unsigned*)&a.ctl->Pprev[par];
#if MOE_R3L_MUTANT != 4
      {
        const uint4 sv = make_uint4(SENT, SENT, SENT, SENT);
        uint4* const b0 = (uint4*)(a.bt + (size_t)par * MAXR * ROWB);
        uint4* const i0 = (uint4*)(a.inter + (size_t)par * MAXR * ROWB);
        for (int r = b; r < rp; r += NCTA)
          for (int c = lane; c < ROWB / 16; c += 32) { b0[(size_t)r * (ROWB / 16) + c] = sv; i0[(size_t)r * (ROWB / 16) + c] = sv; }
      }
#endif
#if MOE_R3L_MUTANT != 2
      {
        float4* const yo = (float4*)(a.y + (size_t)par * MAXP * H);
        for (int r = b; r < pp; r += NCTA)
          for (int c = lane; c < H / 4; c += 32) yo[(size_t)r * (H / 4) + c] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
#endif
      __threadfence();
      asm volatile("bar.arrive 2, 544;" ::: "memory");   // with the consumers' end barrier
    }
    return;
  }

  // ---------------------------------------- consumers (16 warps)
  {   // v103: consumer-relative thread / warp ids (consumers are warps CW0 .. CW0 + 15)
  const int tid = (int)threadIdx.x - CW0 * 32, warp = tid >> 5;
  if (!MOE_R3L_EREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  if (tid == 0) RL_STAMP(31);
#if MOE_R3L_TL
  if (tid == 0) TL_SET(29, clock64());
#endif
#ifndef MOE_R3L_GEARLY   // v202: 1 = the gather starts right after the routing (no wait for the W issuer's first copy)
#define MOE_R3L_GEARLY 0
#endif
#if MOE_R3L_SLEEPW
  while (!mb_try(w0bar, 0)) __nanosleep(MOE_R3L_SLEEPW);
#else
  if (!MOE_R3L_GEARLY) mb_wait(w0bar, 0);   // the W issuer first (the gather's loads and stores would delay its first copies)
#endif
#if MOE_R3L_TL
  if (tid == 0) RL_STAMP(14);
#endif
  {  // gather x into bt (the permuted B layout), coalesced: a warp task = (8-row group, stage ks, sub-chunk sc) =
     // 64 output rows of 16 B, contiguous (1 KB); output row rho = n + 8 c + 16 sl holds words t = 0..3 of physical
     // k = 128 ks + 64 sc + 16 t + 4 sl + 2 c (+1) of token row n. Tasks b + 132 (warp + 16 i).
    const int ntask = sm.ngpre[ntiles] * 64;   // in LPT tile order: the first tiles' rows are ready first
#ifndef MOE_R3L_GDELAY_US   // order probe only: CTA 7's gather stores late (its rows are other CTAs' GEMM1 B)
#define MOE_R3L_GDELAY_US 0
#endif
    if (MOE_R3L_GDELAY_US > 0 && b == 7) {
      if (tid == 0) { const unsigned long long t0 = gtime(); while (gtime() - t0 < 1000ull * MOE_R3L_GDELAY_US) {} }
      asm volatile("bar.sync 3, 512;" ::: "memory");
    }
    for (int t0k = b + NCTA * warp; t0k < ntask; t0k += 2 * NCTA * NCW) {   // two tasks per round: 16 loads in flight
      unsigned w8[2][2][4];
      uint8_t* dst[2] = {nullptr, nullptr};
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int task = t0k + u * NCTA * NCW;
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int t = 0; t < 4; t++) w8[u][h][t] = 0u;
        if (task < ntask) {
          const int ngl = task >> 6, ks = (task >> 1) & 31, sc = task & 1;
          const int rk = sm.g2rk[ngl];
          const int tl = sm.ord[rk];
          const int Np = sm.t_np[tl], nin = 8 * (ngl - sm.ngpre[rk]), nreal = sm.t_n[tl], pb = sm.t_pb[tl];
          dst[u] = bt_c + ((size_t)sm.t_brow[tl] * NKS + (size_t)ks * Np) * 256 + (nin >> 3) * 2048 + 1024 * sc;
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int rho = lane + 32 * h, n = rho & 7, c = (rho >> 3) & 1, sl = rho >> 4;
            const int nn = nin + n;
            if (nn < nreal) {
              const unsigned* xr = (const unsigned*)(a.x + (size_t)sm.pair_tok[pb + nn] * H + 128 * ks + 64 * sc + 4 * sl + 2 * c);
#pragma unroll
              for (int t = 0; t < 4; t++) w8[u][h][t] = __ldg(xr + 8 * t);
            }
          }
        }
      }
#pragma unroll
      for (int u = 0; u < 2; u++) {
        if (!dst[u]) continue;
#pragma unroll
        for (int h = 0; h < 2; h++) {
          unsigned* w4 = w8[u][h];
#pragma unroll
          for (int t = 0; t < 4; t++) {   // 0xFFFF halves -> 0xFFFE (NaN stays NaN): no word looks like the sentinel
            if ((w4[t] & 0xFFFFu) == 0xFFFFu) w4[t] ^= 1u;
            if ((w4[t] >> 16) == 0xFFFFu) w4[t] ^= 0x10000u;
          }
          st_strong4(dst[u] + 16 * (lane + 32 * h), make_uint4(w4[0], w4[1], w4[2], w4[3]));
        }
      }
    }
  }
  if (tid == 0) RL_STAMP(17);
  const uint32_t ln = lane, tp = (uint32_t)warp * 32 + ln, hh = (ln >> 2) & 1;
  CLane L;
  L.c0 = moe_dq::pin(ring + tp * 32 + 16 * hh); L.c1 = moe_dq::pin(ring + tp * 32 + 16 - 16 * hh);
  L.scw = moe_dq::pin(ring + 16384 + tp * 4);
  L.bl = moe_dq::pin(ring + PB0 + (ln >> 4) * 256 + ((ln >> 3) & 1) * 128 + (ln & 7) * 16);
  L.leader = moe_dq::pin(ln) == 0;
  uint32_t o = 0, ph = 0;
  bool go = true;
#if MOE_R3L_TL
  unsigned tl_uc = 0;
#endif
  Acct ac;
  ac.cw = 0; ac.items = 0;
#pragma unroll
  for (int k = 0; k < 9; k++) ac.cb[k] = 0;
#if MOE_R3L_DIAG
  const long long cl0 = clock64();
#endif
  for (;;) {
    o = __shfl_sync(0xffffffffu, o, 0);
#if MOE_R3L_DIAG
    const long long cw0 = clock64();
#endif
    mb_wait(ring + o + PTAIL, ph);
#if MOE_R3L_DIAG
    if (!go) ac.cw += clock64() - cw0;
#endif
    if (go) { go = false; if (tp == 0) { mb_arrive(gobar); RL_STAMP(6); } }
    if (MOE_R3L_CFENCE) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const unsigned d = lds32u(ring + o + PTAIL + 16);
    if (d & D_STOP) break;
#if MOE_R3L_TL
    if (tp == 0 && tl_uc < (unsigned)TLU) RL_STAMP(TLU0 + 6 * tl_uc + 2);
#endif
    switch (sm.t_np[d_t(d)] >> 3) {
      case 1: run_unit<1>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 2: run_unit<2>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 3: run_unit<3>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 4: run_unit<4>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 5: run_unit<5>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 6: run_unit<6>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      case 7: run_unit<7>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
      default: run_unit<8>(a, sm, L, ring, endo, o, ph, d, inter_c, y_c, ac); break;
    }
#if MOE_R3L_TL
    if (tp == 0 && tl_uc < (unsigned)TLU) { RL_STAMP(TLU0 + 6 * tl_uc + 3); TL_SET(TLU0 + 6 * tl_uc + 4, ac.cw); TL_SET(TLU0 + 6 * tl_uc + 5, ac.cb[1]); }
    tl_uc++;
#endif
  }
  if (tp == 0) RL_STAMP(7);
#if MOE_R3L_TL
  if (tp == 0) { TL_SET(30, clock64()); TL_SET(21, ac.cw); TL_SET(22, ac.cb[1]); TL_SET(27, tl_uc); }
#endif
#if !MOE_R3L_DIAG
  if (tp == 0 && ac.cb[0] == 0x7fffffffffffffffll) sm.ntiles = 0;   // v93: keeps the epilogue clock reads (never true)
#endif
#if MOE_R3L_DIAG
  if (tp == 0 && a.stamps) {
    unsigned long long* s = a.stamps + b * NSTAMP;
    s[12] = ac.cw; s[13] = clock64() - cl0; s[14] = ac.items;
    for (int k = 1; k <= 8; k++) s[20 + k - 1 + 1] = ac.cb[k];
    s[29] = ac.cb[0];
  }
#endif
  // every global write of this CTA (gather, inter, y adds, warp 19's resets) is fenced before the done release
  if (MOE_R3L_CMB2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // v203: ring reads before the combine's bulk writes
  __threadfence();
  asm volatile("bar.sync 2, 544;" ::: "memory");
  if (tid == 0) {
    if (b == 0) { a.ctl->Rprev[gen & 1] = (unsigned)sm.R; a.ctl->Pprev[gen & 1] = (unsigned)sm.P; }
    __threadfence();
    const unsigned old = atomicAdd(&a.ctl->done, 1u);
    if (old + 1 == NCTA * gen) a.ctl->gen = gen + 1;   // the last CTA: the next call's generation
    RL_STAMP(3);
  }
  // ---------------------------------------- combine: CTA b owns tokens b, b + 132 (warps 0-15, 8 columns per thread)
  if (b >= a.T) return;
  // before the wait: the post-norm weights, the routing weights of this CTA's tokens, and the token's y rows into L2
  // (a prefetch is coherent: a later red.add updates the L2 line in place)
  const int c8 = 8 * tid;
  float pw[8];
  {
    const uint4 r = *(const uint4*)(a.post_w + c8);
    const __nv_bfloat162* h2 = (const __nv_bfloat162*)&r;
#pragma unroll
    for (int q2 = 0; q2 < 4; q2++) { const float2 f2 = __bfloat1622float2(h2[q2]); pw[2 * q2] = 1.f + f2.x; pw[2 * q2 + 1] = 1.f + f2.y; }
  }
  if (tid < 2 * TOPK) {   // routing weights of this CTA's tokens (an input: before the wait)
    const int t0 = b + NCTA * (tid >> 3), j = tid & 7;
    float wv = 0.f;
    if (t0 < a.T && sm.slot_pair[t0 * TOPK + j] >= 0) wv = __ldg(a.tw + t0 * TOPK + j);
    sm.twc[tid >> 3][j] = wv;
  }
#ifndef MOE_R3L_CMB2   // v203: 1 = after the done wait one thread bulk-copies every y row of the CTA's tokens into the
#define MOE_R3L_CMB2 0  // (now idle) ring; the reduction reads shared memory (one L2 round trip for both tokens)
#endif
  constexpr int NRMAX = 12;   // 12 x 16 KB rows fit the 3-slot ring (209 KB)
  int nrows = 0;
  if (MOE_R3L_CMB2 && NP * PAIRB >= NRMAX * H * 4) {
#pragma unroll 1
    for (int k2 = 0; k2 < 2; k2++) {
      const int t0 = b + NCTA * k2;
#pragma unroll 1
      for (int j = 0; j < TOPK; j++) {
        const int p = t0 < a.T ? sm.slot_pair[t0 * TOPK + j] : -1;
        if (tid == 0) sm.rowmap[k2][j] = (signed char)(p >= 0 && nrows < NRMAX ? nrows : -1);
        nrows += p >= 0;
      }
    }
  }
  const bool staged = MOE_R3L_CMB2 && nrows > 0 && nrows <= NRMAX && NP * PAIRB >= NRMAX * H * 4;
  for (int k2 = 0; k2 < 2; k2++) {   // the token's y rows into L2 (coherent: a later red.add updates the line in place)
    const int t0 = b + NCTA * k2;
    if (!staged && t0 < a.T && (tid & 3) == 0)
      for (int j = 0; j < TOPK; j++) {
        const int p = sm.slot_pair[t0 * TOPK + j];
        if (p >= 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(y_c + (size_t)p * H + c8));
      }
  }
  if (MOE_R3L_CMB3 && a.T > NCTA && tid == 0) {
    int n = 0;
#pragma unroll 1
    for (int k2 = 0; k2 < 2; k2++) {
      const int t0 = b + NCTA * k2;
      if (t0 >= a.T) break;
#pragma unroll 1
      for (int j = 0; j < TOPK; j++) {
        const int p = sm.slot_pair[t0 * TOPK + j];
        if (p >= 0) { if (n < TOPK) { sm.sl_p[n] = (short)p; sm.sl_k2[n] = (signed char)k2; sm.sl_j[n] = (signed char)j; } n++; }
      }
    }
    sm.nsl = n;
  }
  if (tid == 0) {
    RL_STAMP(10);
#if MOE_R3L_MUTANT != 3
    const unsigned target = NCTA * gen;
    unsigned v;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(&a.ctl->done) : "memory"); } while ((int)(v - target) < 0);
#endif
    RL_STAMP(16);
    if (staged) {   // right after the acquire, before the CTA barrier (no warp spins on cbar while these issue)
      asm volatile("fence.proxy.async.global;" ::: "memory");   // the acquired y rows (generic red.adds) before the async reads
#if MOE_R3L_TL
      RL_STAMP(36);
#endif
      mb_expect(cbar, (uint32_t)nrows * H * 4);
#pragma unroll 1
      for (int k2 = 0; k2 < 2; k2++)
#pragma unroll 1
        for (int j = 0; j < TOPK; j++) {
          const int r = sm.rowmap[k2][j];
          if (r >= 0) bulk(ring + (uint32_t)r * H * 4, y_c + (size_t)sm.slot_pair[(b + NCTA * k2) * TOPK + j] * H, H * 4, cbar);
        }
    }
  }
  asm volatile("bar.sync 1, 512;" ::: "memory");
  if (staged) mb_wait(cbar, 0);
#if MOE_R3L_TL
  if (tid == 0) RL_STAMP(35);
#endif
#if MOE_R3L_TL && defined(MOE_R3L_CRT2)
  for (int rep = 0; rep < 2; rep++) {
  if (tid == 0) RL_STAMP(37 + rep);
#endif
  const bool one_pass = MOE_R3L_CMB3 && a.T > NCTA && sm.nsl <= TOPK;
  if (one_pass) {   // v206: both tokens' present slots (<= 8) in one reduction
    const int nsl = sm.nsl;
    float4 ya[TOPK], yb[TOPK];
#pragma unroll
    for (int i = 0; i < TOPK; i++) {
      if (i < nsl) { const float4* yp = (const float4*)(y_c + (size_t)sm.sl_p[i] * H + c8); ya[i] = yp[0]; yb[i] = yp[1]; }
      else { ya[i] = make_float4(0.f, 0.f, 0.f, 0.f); yb[i] = ya[i]; }
    }
    {
      float x[TOPK];
#pragma unroll
      for (int i = 0; i < TOPK; i++) {
        const float vv[8] = {ya[i].x, ya[i].y, ya[i].z, ya[i].w, yb[i].x, yb[i].y, yb[i].z, yb[i].w};
        float ss = 0.f;
#pragma unroll
        for (int q2 = 0; q2 < 8; q2++) { const float z = vv[q2] * pw[q2]; ss += z * z; }
        x[i] = ss;
      }
      const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
      for (int j = 0; j < 4; j++) x[j] = (b4 ? x[j + 4] : x[j]) + __shfl_xor_sync(0xffffffffu, b4 ? x[j] : x[j + 4], 16);
#pragma unroll
      for (int j = 0; j < 2; j++) x[j] = (b3 ? x[j + 2] : x[j]) + __shfl_xor_sync(0xffffffffu, b3 ? x[j] : x[j + 2], 8);
      x[0] = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
      x[0] += __shfl_xor_sync(0xffffffffu, x[0], 2);
      x[0] += __shfl_xor_sync(0xffffffffu, x[0], 1);
      if ((lane & 3) == 0) sm.rs[0][warp][(lane >> 2) & 7] = x[0];
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    if (tid < TOPK) {
      float s2 = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) s2 += sm.rs[0][w][tid];
      sm.rq2[0][tid] = tid < nsl ? sm.twc[sm.sl_k2[tid]][sm.sl_j[tid]] * rsqrtf(s2 / (float)H + 1e-8f) : 0.f;
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    if (tid == 0) RL_STAMP(9);
    float o8[2][8] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int i = 0; i < TOPK; i++) {
      const float cf = sm.rq2[0][i], ca = sm.sl_k2[i] == 0 ? cf : 0.f, cb = cf - ca;   // (cf = 0 for i >= nsl)
      const float vv[8] = {ya[i].x, ya[i].y, ya[i].z, ya[i].w, yb[i].x, yb[i].y, yb[i].z, yb[i].w};
#pragma unroll
      for (int q2 = 0; q2 < 8; q2++) { const float z = vv[q2] * pw[q2]; o8[0][q2] += ca * z; o8[1][q2] += cb * z; }
    }
#pragma unroll
    for (int k2 = 0; k2 < 2; k2++) {
      const int t0 = b + NCTA * k2;
      if (t0 < a.T) {
        uint4 ob;
        __nv_bfloat162* o2 = (__nv_bfloat162*)&ob;
#pragma unroll
        for (int q2 = 0; q2 < 4; q2++) o2[q2] = __floats2bfloat162_rn(o8[k2][2 * q2], o8[k2][2 * q2 + 1]);
        *(uint4*)(a.out + (size_t)t0 * H + c8) = ob;
      }
    }
    if (tid == 0) RL_STAMP(20);
  }
#pragma unroll 1
  for (int k2 = 0; k2 < (one_pass ? 0 : 2); k2++) {
    const int t0 = b + NCTA * k2;
    if (t0 >= a.T) break;
    float4 ya[TOPK], yb[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      const int p = sm.slot_pair[t0 * TOPK + j];
      if (p >= 0) {
        if (staged) {
          const uint32_t ra = ring + (uint32_t)sm.rowmap[k2][j] * H * 4 + c8 * 4;
          const uint4 u0 = lds4u(ra), u1 = lds4u(ra + 16);
          ya[j] = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
          yb[j] = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
        } else { const float4* yp = (const float4*)(y_c + (size_t)p * H + c8); ya[j] = yp[0]; yb[j] = yp[1]; }
      }
      else { ya[j] = make_float4(0.f, 0.f, 0.f, 0.f); yb[j] = ya[j]; }
    }
    {
      float x[TOPK];
#pragma unroll
      for (int j = 0; j < TOPK; j++) {
        const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
        float ss = 0.f;
#pragma unroll
        for (int q2 = 0; q2 < 8; q2++) { const float z = vv[q2] * pw[q2]; ss += z * z; }
        x[j] = ss;
      }
      const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
      for (int j = 0; j < 4; j++) x[j] = (b4 ? x[j + 4] : x[j]) + __shfl_xor_sync(0xffffffffu, b4 ? x[j] : x[j + 4], 16);
#pragma unroll
      for (int j = 0; j < 2; j++) x[j] = (b3 ? x[j + 2] : x[j]) + __shfl_xor_sync(0xffffffffu, b3 ? x[j] : x[j + 2], 8);
      x[0] = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
      x[0] += __shfl_xor_sync(0xffffffffu, x[0], 2);
      x[0] += __shfl_xor_sync(0xffffffffu, x[0], 1);
      if ((lane & 3) == 0) sm.rs[k2][warp][(lane >> 2) & 7] = x[0];
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");   // rs is double-buffered
    if (tid < TOPK) {   // v96: 8 threads reduce the 16 warp partials once (not every thread 128 LDS)
      float s2 = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; w++) s2 += sm.rs[k2][w][tid];
      sm.rq2[k2][tid] = sm.twc[k2][tid] * rsqrtf(s2 / (float)H + 1e-8f);
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    if (tid == 0 && k2 == 0) RL_STAMP(9);
    float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < TOPK; j++) {
      const int p = sm.slot_pair[t0 * TOPK + j];
      if (p >= 0) {
        const float cf = sm.rq2[k2][j];
        const float vv[8] = {ya[j].x, ya[j].y, ya[j].z, ya[j].w, yb[j].x, yb[j].y, yb[j].z, yb[j].w};
#pragma unroll
        for (int q2 = 0; q2 < 8; q2++) o8[q2] += cf * vv[q2] * pw[q2];
      }
    }
    uint4 ob;
    __nv_bfloat162* o2 = (__nv_bfloat162*)&ob;
#pragma unroll
    for (int q2 = 0; q2 < 4; q2++) o2[q2] = __floats2bfloat162_rn(o8[2 * q2], o8[2 * q2 + 1]);
    *(uint4*)(a.out + (size_t)t0 * H + c8) = ob;
    if (tid == 0 && k2 == 0) RL_STAMP(20);
  }
#if MOE_R3L_TL && defined(MOE_R3L_CRT2)
  }
#endif
  if (tid == 0) RL_STAMP(11);
  }
}

// ---------------------------------------------------------------- host
inline size_t smem_bytes(int NS) { return (size_t)(NS / 2) * PAIRB + (NS / 2) * 16 + 16 + 24 + 128; }
inline cudaError_t init_workspace(void* ws, cudaStream_t s) {
  Workspace w = carve(ws);
  cudaError_t e = cudaMemsetAsync(w.ctl, 0, CTL_BYTES, s);
  const unsigned one = 1;
  if (e == cudaSuccess) e = cudaMemcpyAsync(&w.ctl->gen, &one, 4, cudaMemcpyHostToDevice, s);
  if (e == cudaSuccess) e = cudaStreamSynchronize(s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.bt, 0xFF, 2 * (size_t)MAXR * ROWB, s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.inter, 0xFF, 2 * (size_t)MAXR * ROWB, s);
  if (e == cudaSuccess) e = cudaMemsetAsync(w.y, 0, 2 * (size_t)MAXP * H * 4, s);
  return e;
}
inline cudaError_t launch(const __nv_bfloat16* x, const int* ids, const float* tw, int T, int local_start, int E,
                          const uint8_t* w13, const uint8_t* w2, const float* gs13, const float* gs2,
                          const __nv_bfloat16* post_w, __nv_bfloat16* out, void* ws, cudaStream_t stream, bool pdl,
                          int NS = 6, unsigned long long* stamps = nullptr, int dbg = 0) {
  if (T < 1 || T > MAXT || E > MAXE || (NS & 1) || NS < 4) return cudaErrorInvalidValue;
  Workspace w = carve(ws);
  Args a{x, ids, tw, T, local_start, E, w13, w2, gs13, gs2, post_w, out, w.ctl, w.bt, w.inter, w.y, NS, stamps, dbg};
  const size_t smem = smem_bytes(NS);
  static size_t attr_set = 0;
  if (attr_set < smem) {
    cudaFuncSetAttribute(moe_r3L_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(moe_r3L_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NCTA); cfg.blockDim = dim3(NTHR); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, moe_r3L_kernel, a);
}

}  // namespace moe_r3L

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void run_big(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, int64_t local_start, int64_t n_local,
             torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor post_w,
             torch::Tensor out, torch::Tensor ws, int64_t max_pairs, int64_t max_tokens) {
  const int T = x.size(0);
  const size_t s13 = (size_t)w13p.stride(0), s2 = (size_t)w2p.stride(0);
  auto err = moe_large_s1::launch(
      (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), tw.data_ptr<float>(), T, (int)local_start, nullptr,
      (int)n_local, w13p.data_ptr<uint8_t>() + s13 * local_start, w2p.data_ptr<uint8_t>() + s2 * local_start,
      gs13.data_ptr<float>() + local_start, gs2.data_ptr<float>() + local_start,
      (const __nv_bfloat16*)post_w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), ws.data_ptr(), (int)max_pairs,
      (int)max_tokens, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "moe_large_s1 launch failed: ", cudaGetErrorString(err));
}
int64_t big_ws_bytes(int64_t max_pairs, int64_t max_tokens) { return (int64_t)moe_large_s1::workspace_bytes((int)max_pairs, (int)max_tokens); }

void run_r3(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, int64_t local_start, int64_t n_local,
            torch::Tensor w13w, torch::Tensor w2t, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor post_w,
            torch::Tensor out, torch::Tensor ws, torch::Tensor stamps, int64_t ns, int64_t dbg,
            torch::Tensor ex13, torch::Tensor ex2) {
  const size_t s13 = (size_t)w13w.stride(0), s2 = (size_t)w2t.stride(0);
  auto err = moe_r3_s1::launch(
      (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), tw.data_ptr<float>(), (int)x.size(0), (int)local_start,
      (int)n_local, w13w.data_ptr<uint8_t>() + s13 * local_start, w2t.data_ptr<uint8_t>() + s2 * local_start,
      gs13.data_ptr<float>() + local_start, gs2.data_ptr<float>() + local_start,
      (const __nv_bfloat16*)post_w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), ws.data_ptr(),
      at::cuda::getCurrentCUDAStream(), false, (int)ns,
      stamps.numel() ? (unsigned long long*)stamps.data_ptr<int64_t>() : nullptr, (int)dbg,
      ex13.data_ptr<uint8_t>() + local_start, ex2.data_ptr<uint8_t>() + local_start);
  TORCH_CHECK(err == cudaSuccess, "moe_r3_s1 launch failed: ", cudaGetErrorString(err));
}
int64_t r3_ws_bytes() { return (int64_t)moe_r3_s1::workspace_bytes(); }
void r3_ws_init(torch::Tensor ws) {
  TORCH_CHECK(moe_r3_s1::init_workspace(ws.data_ptr(), at::cuda::getCurrentCUDAStream()) == cudaSuccess);
}

void run_r3L(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, int64_t local_start, int64_t n_local,
             torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor post_w,
             torch::Tensor out, torch::Tensor ws, torch::Tensor stamps, int64_t ns, int64_t dbg) {
  const size_t s13 = (size_t)w13p.stride(0), s2 = (size_t)w2p.stride(0);
  auto err = moe_r3L::launch(
      (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), tw.data_ptr<float>(), (int)x.size(0), (int)local_start,
      (int)n_local, w13p.data_ptr<uint8_t>() + s13 * local_start, w2p.data_ptr<uint8_t>() + s2 * local_start,
      gs13.data_ptr<float>() + local_start, gs2.data_ptr<float>() + local_start,
      (const __nv_bfloat16*)post_w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), ws.data_ptr(),
      at::cuda::getCurrentCUDAStream(), false, (int)ns,
      stamps.numel() ? (unsigned long long*)stamps.data_ptr<int64_t>() : nullptr, (int)dbg);
  TORCH_CHECK(err == cudaSuccess, "moe_r3L launch failed: ", cudaGetErrorString(err));
}
int64_t r3L_ws_bytes() { return (int64_t)moe_r3L::workspace_bytes(); }
void r3L_ws_init(torch::Tensor ws) {
  TORCH_CHECK(moe_r3L::init_workspace(ws.data_ptr(), at::cuda::getCurrentCUDAStream()) == cudaSuccess);
}
"""
CPP_SRC = """
void run_big(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, int64_t local_start, int64_t n_local,
             torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor post_w,
             torch::Tensor out, torch::Tensor ws, int64_t max_pairs, int64_t max_tokens);
int64_t big_ws_bytes(int64_t max_pairs, int64_t max_tokens);
void run_r3(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, int64_t local_start, int64_t n_local,
            torch::Tensor w13w, torch::Tensor w2t, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor post_w,
            torch::Tensor out, torch::Tensor ws, torch::Tensor stamps, int64_t ns, int64_t dbg,
            torch::Tensor ex13, torch::Tensor ex2);
int64_t r3_ws_bytes();
void r3_ws_init(torch::Tensor ws);
void run_r3L(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, int64_t local_start, int64_t n_local,
             torch::Tensor w13p, torch::Tensor w2p, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor post_w,
             torch::Tensor out, torch::Tensor ws, torch::Tensor stamps, int64_t ns, int64_t dbg);
int64_t r3L_ws_bytes();
void r3L_ws_init(torch::Tensor ws);
"""

_mod = None


def _ext():
    global _mod
    if _mod is None:
        tag = hashlib.sha1((CUDA_SRC + CPP_SRC).encode()).hexdigest()[:12]
        _mod = load_inline(name=f"r5moe_{tag}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["run_big", "big_ws_bytes", "run_r3", "r3_ws_bytes", "r3_ws_init", "run_r3L", "r3L_ws_bytes", "r3L_ws_init"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                                              "-Xcompiler=-fno-gnu-unique"],
                           extra_cflags=["-fno-gnu-unique"],
                           verbose=False)
    return _mod


# ---------------------------------------------------------------- weight images
# (copy of moe_layout_v2.py with the names prefixed moe_layout2_ / _ml2_: the large path image beside the v1 image of the small path)
# Shared NVFP4 weight-image repack of the muse_moe_w4a16 kernels, LAYOUT v2 (layout: moe_layout2_v2.cuh; owner: MoE large-T
# agent; v2 proposed by the dequant agent, consumer: dq/moe_dq_s1.cuh). v2 = v1 + three lossless, data-independent changes:
#  (1) 8 bits of each 32-bit code word are XOR-encoded (a fixed bijection per word) so that the 4th A register needs one
#      LOP3: a3 = ((q << 6) ^ (q >> 2)) & 0x81C081C0 (v1: ((q << 6) & 0x80C080C0) | ((q >> 2) & 0x01000100)).
#      v1 word o -> v2 word n:  n17 = o17^o25, n9 = o9^n17, n1 = o1^n9, n0 = o0^o8, n16 = o16^o24, n10 = o10^o2,
#      n26 = o26^o18, every other bit n = o.  Inverse: o25 = n25, o17 = n17^n25, o9 = n9^n17, o1 = n1^n9,
#      o0 = n0^n8, o16 = n16^n24, o10 = n10^n2, o26 = n26^n18.
#  (2) the lane's 4 scale bytes (b0 = sc0 row g, b1 = sc0 row g+8, b2 = sc1 row g, b3 = sc1 row g+8) are bit-permuted into
#      its 32-bit scale word: b0 at bits 4..11, b1 at 20..27, b2 at 28..31 + 0..3, b3 at 12..19, i.e.
#      w = b0 << 4 | b1 << 20 | rotr(b2 << 4 | b3 << 20, 8); then w & 0x07F007F0 = {b0, b1} and
#      rotl(w, 8) & 0x07F007F0 = {b2, b3} as bf16x2 bits of s * 2^-120.
#  (3) lanes with (lane >> 2) & 1 (= odd g) store sub-chunk 1's 16 B before sub-chunk 0's (no smem bank conflict between
#      lanes L and L + 4 of the 2 x LDS.128).
# Pull it into a submission source at top level with an at-include line of this file (tools/bundle.py inlines it).
#   moe_layout2_repack(codes, sf, perm=None) -> uint8 [E, R/256, K/128, 18432]   (lossless bit / byte permutation)
#   moe_layout2_w13_perm(R, device)          -> source row of each W13 image row (gate / up interleave 8 + 8)
#   moe_layout2_prepare(weights)             -> {"w13p", "w2p"} images of every expert in `weights`
import torch as _ml2_torch

ML2_LAYOUT_VERSION = 2

# word (lane, sub-chunk sc, k-step s) entries: (row offset, k offset, bit positions of code bits 0,1,2, sign)
_ML2_ENTRIES = (
    (0, 0, (6, 7, 8), 15), (0, 1, (22, 23, 24), 31),     # a0 = {(g,k0),(g,k1)}:     q & M
    (8, 0, (2, 3, 4), 11), (8, 1, (18, 19, 20), 27),     # a1 = {(g+8,k0),(g+8,k1)}: (q << 4) & M
    (0, 2, (28, 29, 30), 5), (0, 3, (12, 13, 14), 21),   # a2 = {(g,k2),(g,k3)}:     rotl(q, 10) & M
    (8, 2, (0, 1, 10), 9), (8, 3, (16, 17, 26), 25),     # a3 = {(g+8,k2),(g+8,k3)}: (q<<6 & 0x80C080C0) | (q>>2 & 0x01000100)
)


def moe_layout2_xor_encode(o):
    """v1 code words -> v2 (int64 tensor of 32-bit values)."""
    x = o
    x = x ^ ((x >> 8) & (1 << 17))
    x = x ^ ((x >> 8) & (1 << 9))
    x = x ^ ((x >> 8) & (1 << 1))
    x = x ^ ((x >> 8) & ((1 << 0) | (1 << 16)))
    x = x ^ ((x << 8) & ((1 << 10) | (1 << 26)))
    return x


def moe_layout2_xor_decode(n):
    """v2 code words -> v1 (the inverse of moe_layout2_xor_encode)."""
    x = n
    x = x ^ ((x << 8) & ((1 << 10) | (1 << 26)))
    x = x ^ ((x >> 8) & ((1 << 0) | (1 << 16)))
    x = x ^ ((x >> 8) & (1 << 1))
    x = x ^ ((x >> 8) & (1 << 9))
    x = x ^ ((x >> 8) & (1 << 17))
    return x


def moe_layout2_scale_word(b0, b1, b2, b3):
    """the lane's 4 scale bytes (int64 tensors) -> its v2 scale word (int64, 32-bit value)."""
    return (b0 << 4) | (b1 << 20) | (b2 >> 4) | ((b2 & 15) << 28) | (b3 << 12)


def _ml2_ar(n, dim, nd, dev):
    shape = [1] * nd
    shape[dim] = n
    return _ml2_torch.arange(n, device=dev).view(shape)


def moe_layout2_w13_perm(R, device):
    """Source row of each W13 image row r = 256u + 16w + j: feature f = 128u + 8w + (j & 7), gate f (j < 8) or up I + f."""
    r = _ml2_torch.arange(R, device=device)
    u, w, j = r // 256, (r // 16) % 16, r % 16
    f = 128 * u + 8 * w + (j % 8)
    return _ml2_torch.where(j < 8, f, R // 2 + f)


def moe_layout2_repack(codes, sf, perm=None):
    """codes uint8 [E, R, K/2] (low nibble first), sf e4m3 [E, R, K/16] -> uint8 [E, R/256, K/128, 18432] (layout v2).
    perm: optional int64 [R], source row of each image row (None = identity)."""
    E, R, K2 = codes.shape
    K = 2 * K2
    dev = codes.device
    RB, NKS = R // 256, K // 128
    if perm is None:
        perm = _ml2_torch.arange(R, device=dev)
    nd = 7  # rb, ks, w, g, t, sc, s
    rb, ks, w, g, t, sc, s = (_ml2_ar(n, i, nd, dev) for i, n in enumerate((RB, NKS, 16, 8, 4, 2, 4)))
    row0 = rb * 256 + w * 16 + g
    k0 = ks * 128 + sc * 64 + t * 16 + s * 4
    idx = [perm[row0 + ra] * K + (k0 + ka) for ra, ka, _, _ in _ML2_ENTRIES]
    nd2 = 6  # scales: [rb, ks, w, g, t, (sc, b)]
    rb2, ks2, w2, g2, t2, j2 = (_ml2_ar(n, i, nd2, dev) for i, n in enumerate((RB, NKS, 16, 8, 4, 4)))
    srow = perm[rb2 * 256 + w2 * 16 + g2 + 8 * (j2 % 2)]
    sblk = ks2 * 8 + 4 * (j2 // 2) + t2
    sidx = (srow * (K // 16) + sblk).reshape(RB, NKS, -1)
    out = _ml2_torch.empty((E, RB, NKS, 18432), dtype=_ml2_torch.uint8, device=dev)
    for e in range(E):
        q = codes[e]
        nib = _ml2_torch.stack((q & 0xF, q >> 4), dim=-1).reshape(-1).to(_ml2_torch.int64)
        word = _ml2_torch.zeros(idx[0].shape, dtype=_ml2_torch.int64, device=dev)
        for (ra, ka, mpos, spos), ix in zip(_ML2_ENTRIES, idx):
            c = nib[ix]
            for b in range(3):
                word |= ((c >> b) & 1) << mpos[b]
            word |= ((c >> 3) & 1) << spos
        word = moe_layout2_xor_encode(word)                                         # (1)
        word = word.reshape(RB, NKS, 16, 8, 4, 2, 4)                               # rb, ks, w, g, t, sc, s
        word = _ml2_torch.cat((word[:, :, :, 0::2].unsqueeze(4), word[:, :, :, 1::2].flip(5).unsqueeze(4)), dim=4)
        word = word.reshape(RB, NKS, 16, 8, 4, 2, 4)                               # (3): odd g: sub-chunk 1 first
        wb = word.to(_ml2_torch.int32).reshape(RB, NKS, -1).contiguous().view(_ml2_torch.uint8)  # little endian
        out[e, :, :, :16384] = wb
        sb = sf[e].view(_ml2_torch.uint8).reshape(-1)[sidx].reshape(RB, NKS, 512, 4).to(_ml2_torch.int64)
        sw = moe_layout2_scale_word(sb[..., 0], sb[..., 1], sb[..., 2], sb[..., 3])  # (2)
        out[e, :, :, 16384:] = sw.to(_ml2_torch.int32).contiguous().view(_ml2_torch.uint8).reshape(RB, NKS, 2048)
    return out


def moe_layout2_prepare(weights):
    """Images of every expert in `weights` (keys w13, w13_sf, w2, w2_sf): W13 interleaved, W2 identity."""
    w13 = weights["w13"]
    perm = moe_layout2_w13_perm(w13.shape[1], w13.device)
    return {"w13p": moe_layout2_repack(w13, weights["w13_sf"], perm),
            "w2p": moe_layout2_repack(weights["w2"], weights["w2_sf"])}



def wide_from_tall(img):
    """Layout-v2 image [E, RB, 32, 18432] (256-row x 128-K stages) -> wide image [E, 4 RB, 8, 18432]: unit u = 64 rows,
    stage j = 512 K, 16-row tile 4 g + w' = K quarter g, row slice w'. A pure permutation of 1,152-byte tiles."""
    E, RB, NKS, SB = img.shape
    out = torch.empty((E, RB * 4, NKS // 4, SB), dtype=torch.uint8, device=img.device)
    for e0 in range(0, E, 16):
        x = img[e0:e0 + 16]
        n = x.shape[0]
        codes = x[..., :16384].reshape(n, RB, NKS // 4, 4, 4, 4, 1024).permute(0, 1, 4, 2, 3, 5, 6)
        out[e0:e0 + n, :, :, :16384] = codes.reshape(n, RB * 4, NKS // 4, 16384)
        sc = x[..., 16384:].reshape(n, RB, NKS // 4, 4, 4, 4, 128).permute(0, 1, 4, 2, 3, 5, 6)
        out[e0:e0 + n, :, :, 16384:] = sc.reshape(n, RB * 4, NKS // 4, 2048)
    return out


SCALE_MAP = False


def _sc_bytes(w):
    """layout-v2 scale word (int64, 32-bit value) -> its 4 scale bytes (b0, b1, b2, b3)."""
    return (w >> 4) & 255, (w >> 20) & 255, ((w & 15) << 4) | ((w >> 28) & 15), (w >> 12) & 255


def map_scales_(img):
    """In place on an image [E, ..., 18432]: scale bytes s -> s + 0x70 (lossless bijection) for every expert whose
    scale bytes are all normal E4M3 (8..126); returns uint8 [E] = 1 where the expert keeps raw bytes (exact path)."""
    E = img.shape[0]
    flags = torch.zeros(E, dtype=torch.uint8, device=img.device)
    for e in range(E):
        reg = img[e].reshape(-1, 18432)[:, 16384:]
        w = reg.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        bs = _sc_bytes(w)
        if any(bool(((b < 8) | (b > 126)).any()) for b in bs):
            flags[e] = 1
            continue
        nw = moe_layout2_scale_word(*[(b + 0x70) & 255 for b in bs]) & 0xFFFFFFFF
        if e == 0:   # round trip of the bit permutation
            assert all(bool((x == ((y + 0x70) & 255)).all()) for x, y in zip(_sc_bytes(nw), bs))
        nw = torch.where(nw >= 2 ** 31, nw - 2 ** 32, nw).to(torch.int32)
        reg.copy_(nw.view(torch.uint8).reshape(reg.shape))
    return flags


SMALL_T = 32
MID_T = 256
MAX_TOKENS = 1024


def prepare(weights):
    dev = weights["w13"].device
    img2 = moe_layout2_prepare(weights)                     # layout v2: the large path, and the source of the wide one
    st = {
        "w13p_L": img2["w13p"], "w2p_L": img2["w2p"],
        "w13w": wide_from_tall(img2["w13p"]),
        "w2s": img2["w2p"].clone(),
        "gs13": weights["w13_gs"].float().contiguous(),
        "gs2": weights["w2_gs"].float().contiguous(),
        "post_w": weights["post_norm_w"].contiguous(),
        "ns": 6, "dbg": 0,
    }
    if SCALE_MAP:
        st["ex13"] = map_scales_(st["w13w"]); st["ex2"] = map_scales_(st["w2s"])
    else:
        st["ex13"] = torch.ones(st["w13w"].shape[0], dtype=torch.uint8, device=dev)
        st["ex2"] = torch.ones(st["w2s"].shape[0], dtype=torch.uint8, device=dev)
    m = _ext()
    st["ws_r3"] = torch.empty(int(m.r3_ws_bytes()), dtype=torch.uint8, device=dev)
    m.r3_ws_init(st["ws_r3"])
    st["ws_r3L"] = torch.empty(int(m.r3L_ws_bytes()), dtype=torch.uint8, device=dev)
    m.r3L_ws_init(st["ws_r3L"])
    st["stampsL"] = torch.zeros(0, dtype=torch.int64, device=dev)
    st["stamps"] = torch.zeros(0, dtype=torch.int64, device=dev)   # debug: an int64 [132 * 8] tensor
    st["max_tokens"] = MAX_TOKENS
    st["ws"] = torch.zeros(int(m.big_ws_bytes(8 * MAX_TOKENS, MAX_TOKENS)), dtype=torch.uint8, device=dev)
    torch.cuda.synchronize()
    return st


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    T = x.shape[0]
    out = torch.empty_like(x)
    ids, tw = data["topk_ids"].contiguous(), data["topk_weights"].contiguous()
    ls, nl = int(cfg["local_start"]), int(cfg["local_count"])
    if T <= SMALL_T:
        _ext().run_r3(x, ids, tw, ls, nl, state["w13w"], state["w2s"], state["gs13"], state["gs2"], state["post_w"],
                      out, state["ws_r3"], state["stamps"], state["ns"], state["dbg"], state["ex13"], state["ex2"])
        return out
    if T <= MID_T:
        _ext().run_r3L(x, ids, tw, ls, nl, state["w13p_L"], state["w2p_L"], state["gs13"], state["gs2"], state["post_w"],
                       out, state["ws_r3L"], state["stampsL"], state["ns"], state["dbg"])
        return out
    assert T <= state["max_tokens"]
    mt = state["max_tokens"]
    _ext().run_big(x, ids, tw, ls, nl, state["w13p_L"], state["w2p_L"], state["gs13"], state["gs2"],
                   state["post_w"], out, state["ws"], mt * 8, mt)
    return out
