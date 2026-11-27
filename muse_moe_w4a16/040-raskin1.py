# okc: problem=muse_moe_w4a16
"""Swap-AB grouped W4A16 MoE in CUDA (wgmma m64nNk16 and mma.sync m16n8k16, bf16 x dequantized NVFP4).

Weight rows are the MMA's M dimension and each expert's tokens are N, padded only to a
multiple of 8. Each CTA owns one 128-row weight tile of one expert and up to NT of its tokens,
streams the tile's E2M1 codes and E4M3 scales once through a cp.async pipeline, and dequantizes
in registers. At bs > 32 an expert with more than 48 tokens takes chunks of up to 72, so its
weights go through dequant once per 72 tokens. Three launches per call at bs 1 and with the staged
rows (bs > 1); the steps:

  route    topk_ids -> per-expert counts, offsets and pair lists (one CTA)
  gemm13   h = x @ W13^T for gate and up rows of the same columns, epilogue silu(gate) * up
  gemm2    y = inter @ W2^T
  finalize out[t] = sum over local slots of w * rmsnorm(y * (1 + post_norm_w))

At bs > 1 gemm13 and gemm2 run in one staged launch: a gemm2 item starts once the gemm13 items that
write its K range of the intermediate are done, so gemm2 fills gemm13's last wave.

The GEMMs at bs >= 8 run on wgmma.m64nNk16: the dequantized weights are register A (their
mma.sync fragment layout is also wgmma's) and the tokens are B in swizzled smem. At bs 2-32, most
gemm2 items with at most 8 tokens run the same fragments on per-warp mma.sync m16n8k16 instead,
which measured faster in the staged launch's low-occupancy tail (see wgsplit_body_mma_sync).
At bs 8-32, when the items underfill the GPU, each item's K range splits over 2-8 CTAs, and
the last to finish adds the others' fp32 partials. At bs 1 the GEMMs use bs1_gemm_kernel instead
(mma.sync): X is one token, so one smem row per stage, and each CTA streams whole 32-row units
of the active experts. Every CTA reads the routing from topk_ids itself, so there is no route launch.
The last three launch with programmatic dependent launch, so each starts during the previous
kernel's tail; gemm2 issues its first weight stages before gemm13 finishes. Weight loads carry an
L2 evict-first policy so the streamed weights don't evict X and inter.

prepare() repacks the weights losslessly into the kernel's fragment layout:
- codes: K permuted inside every 128-k block (lane-private scale groups, see lps_k), so each
  lane's columns of a k-step share one scale group of their own and a lane decodes 4 scale words
  per stage instead of 16; each lane's 8 nibbles of one m16k16 A fragment in one uint32, bits
  arranged so a bf16x2 register comes out of one rotate and one mask (see _BITPOS);
- scales: each E4M3 scale re-encoded as the E5M3 byte of fp16(scale * 2^7), which a shift and an
  OR turn into bf16(scale * 2^119). The 2^-126 of the raw E2M1 bit pattern and the 2^119 cancel to
  2^-7, which the epilogue folds into the global scale. A lane's 16 scale bytes alternate its rows
  g and g + 8 per scale group, so one prmt picks both rows' scales (see scale_word);
- rows: permuted inside each 128-row tile, so a thread's accumulator values of one token are adjacent
  in the output (see _row_orders): a W13 thread stores rows g and g + 8 as one 4-byte store, a W2
  thread both m16 groups' rows g and g + 8 as one 8-byte store, so each warp store writes whole
  32-byte sectors.
The B operands follow the same K order: W13 reads a permuted copy of hidden_states (written by
route's extra CTAs, or by bs1_gemm_kernel's own X copies at bs 1), and W13's epilogue stores inter
permuted for W2.

bs 2-8 run moe_bs8_kernel (BS8_SRC) instead: one persistent cooperative kernel per call, one CTA per SM.
Every local expert sees at most the 8 tokens of the step, so each active expert's weights stream once
against all 8 token rows (mma.m16n8k16, weights as A, tokens as N = 8) in tiles of one m16 group over
the full K (36 KB), through a 4-stage ring. It reads the packed weights above: a tile's 32 k-stage chunks
lie 9216 B apart there, and one TMA copy gathers them. Phase 1 keeps 3 of the 4 stages in flight, phase 2 all 4
from 7 active experts on (TN_MIN).
  phase 1  W13 items (a gate group, then the up group of the same inter columns: two tiles) of the
           active experts, dealt round-robin over the grid in expert order; silu(gate) * up -> inter
  phase 2  W2 tiles, reloading inter only for the tokens routed to each tile's expert (zeros for the others);
           y * gs * (1 + w) -> ybuf, per-(expert, token) sums of squares. No grid
           barrier before it: per-expert counters tell each CTA when its W2 tiles' inter is complete.
  barrier  grid-wide, then out[t] = sum over t's local routes of weight * y' * rsqrt(mean(y'^2) + eps)
8 consumer warps each compute K / 8 of every tile and leave partials in shared memory; 4 reducer
warps sum them, refill the ring and run the epilogues. The kernel needs every CTA resident at once
(the grid barrier and the W2 readiness waits), which prepare() checks: otherwise bs 2-8 run the rows
above.

The kernels build as four load_inline modules, one per shape class (MODULES: bs 1, bs 2-32 on the staged kernel,
bs > 32; and moe_bs8_kernel's), each compiling only its own kernels. Neither source includes torch: the CUDA side has
raw-pointer launchers, the C++ side is a Python.h binding (BIND_CPP), and Python allocates the buffers. torch's
headers cost about 80 s of compile per module; without them the four build in about 20 s.
"""

import hashlib
import os
from typing import TypedDict

import torch

N_EXPERTS = 256
TOP_K = 8
LOCAL = 32
D = 4096
POST_NORM_EPS = 1e-8
# GEMM configs (tokens per item, warps per k-group, k-groups, pipeline stages, kernel) for W13
# and W2, by bs upper bound, tuned on H100 and checked on the H200 judge. Kernel 0 is the wgmma
# kernel with device-side K splits (k-groups field = the largest split), 3 the bs 1 kernel. Experts
# average 1-15 tokens on the busiest GPU; larger token tiles cost smem. bs > 32 runs kernel 0
# unsplit on a grid of only the items with tokens: 48 tokens per item at 3 stages beat 32 and 64
# (64 drops to 2 CTAs per SM). Kernel 0's optional sixth and seventh fields are the tokens per item
# and stages for experts above the first field: their balanced chunks of up to 72 tokens run 2
# stages, the most that keeps 3 CTAs per SM (160 registers, 64.7 KB smem). bs 8-32 use kernel 0, picked
# on a local H200: wgmma costs about 10% less per weight byte than iteration 1's mma.sync tile kernel
# (24 experts), and the K splits keep 2-12 experts from underfilling the GPU. 8-token tiles at 3
# stages fit 6 CTAs per SM (80 registers), 16-token tiles at 3 stages 5 (88 registers). At bs <= 8
# the K split goes to 8 when the CTAs would fill under 3/4 of the slots: with 2 stages in flight
# per CTA, 1-4 experts need the extra CTAs to keep as many bytes in flight as 4 stages did. Kernel 5
# runs both GEMMs of bs 8-32 in staged_gemm_kernel, with kernel 0's bodies and split rule. There
# 8-token tiles run 4 stages at 5 CTAs/SM (3 stages at 6 lost 3% dense and 6-7% with 2 forced experts,
# but won 3% on natural sparse inputs), and 16-token tiles split up to 8 ways (2 forced experts: x1.04
# against x0.95 at 4). bs > 32 run kernel 0's row in the staged kernel too, hot chunks included
# (164 registers, 3 CTAs/SM): x1.03 / x1.02 at bs 128 / 256, since W2 fills W13's 24-26 us tail, and
# x1.03 at bs 257-512 over kernel 0 itself.
# The staged row's optional eighth field TAIL runs W2's last TAIL light items as two K halves, so the call's
# last wave drains sooner: TAIL = 48 reads x1.007 / x1.002 at bs 128 / 256 (66: x1.006 / x1.001), with the
# bs > 32 instance at 166 registers (164 without).
# Decode 1 has 2-4 local experts. For kernel 3 the second field is the CTAs per SM, which sets
# the padded smem and the register budget. W13 runs 4 k-groups and 4 stages at 4 CTAs per SM, one
# 32-row unit per CTA at 2 experts; W2 runs 8 k-groups at 2 CTAs per SM. The block scheduler
# favours the CTAs it dispatched first, which take W2's extra units at larger n (W13's start at CTA
# W13_SHIFT). 6 W13 CTAs per SM won at 3 experts before W13_SHIFT but lose 15% at 2 (85 registers);
# 2 W2 CTAs per SM beat 3 by 8% / 10% at 2 / 4 experts and lose 2% at 3.
# Only the bs16/bs32 selective two-way W2 tail is varied; zero retains the champion plan. The tail's
# ninth field TS = K-split of the tail items (2: two K halves), uniform across the light bs16/32 rows.
_TS = int(os.environ.get("OKC_MOE_TAIL_SPLIT", "4"))
# Refine arm: bs 1 W13 cp.async ring depth (4 = champion). Deeper is not free: the cold-start burst
# across 528 CTAs grows with ST.
_D1_ST = int(os.environ.get("OKC_MOE_D1_ST", "3"))
# Refine arm: 1 keeps the staged W2 per-warp mma.sync body for NFU=1 units; 0 forces the wgmma body.
_USE_MMA_TAIL = bool(int(os.environ.get("OKC_MOE_MMA_TAIL", "1")))
# Refine arm: staged mid-batch (bs 9-32) token tile and ring depth. 0 keeps the champion NT16/ST4 row.
_MID_NT, _MID_ST = {0: (16, 4), 1: (8, 4), 2: (8, 3), 3: (16, 5)}.get(
    int(os.environ.get("OKC_MOE_MID_PLAN", "0")), (16, 4))
_BS16_TAIL = int(os.environ.get("OKC_MOE_BS16_TAIL", "128"))
# Refine arm: force the mid-batch W2 K-split factor GS instead of the tail split (GS > 1 disables TAIL).
_MID_GS = int(os.environ.get("OKC_MOE_MID_GS", "1"))
_BS16_TAIL_PLAN = ((_MID_NT, 4, 1, _MID_ST, 5, 0, 2, _BS16_TAIL, _TS) if _BS16_TAIL and _MID_GS == 1
                   else (_MID_NT, 4, _MID_GS, _MID_ST, 5) if _MID_GS > 1 else (16, 4, 8, 4, 5))
_BS32_TAIL = int(os.environ.get("OKC_MOE_BS32_TAIL", "128"))
# bs 17-32: experts above NT tokens (17-32 of them) as hot chunks of up to NTH tokens at STH stages (OKC_MOE_BS32_HOT =
# "NTH:STH"; NTH 0 keeps them as NT-token chunks), so their weights stream and dequantize once instead of twice. NTH 32
# at 3 stages fits the NT 16 / 4-stage launch's shared memory.
_BS32_NTH, _BS32_STH = map(int, os.environ.get("OKC_MOE_BS32_HOT", "32:3").split(":"))
_BS32_TAIL_PLAN = ((_MID_NT, 4, 1, _MID_ST, 5, _BS32_NTH, _BS32_STH, _BS32_TAIL, _TS) if _BS32_TAIL and _MID_GS == 1
                   else (_MID_NT, 4, _MID_GS, _MID_ST, 5) if _MID_GS > 1 else (16, 4, 8, 3, 5))
# Refine arm: big-row W2 tail geometry (TAIL items, K-split TS). 0 = the stack default (96, 4).
_BIG_TAIL, _BIG_TS = ((96, 4), (128, 4), (96, 8), (128, 8), (64, 4), (96, 2))[
    int(os.environ.get("OKC_MOE_BIG_GEOM", "0"))]
CONFIG_BY_BS = (
    (1, (1, 4, 4, _D1_ST, 3), (1, 2, 8, 3, 3)),
    (8, (8, 4, 8, 4, 5), (8, 4, 8, 4, 5)),
    (16, _BS16_TAIL_PLAN, _BS16_TAIL_PLAN),
    (32, _BS32_TAIL_PLAN, _BS32_TAIL_PLAN),
    # Hot chunks: bs 33-128 ties at NTH 72 (screen 981269: 0.9989), bs 256 gains at 96 (1.0042).
    (128, (48, 4, 1, 3, 5, 72, 2, _BIG_TAIL, _BIG_TS), (48, 4, 1, 3, 5, 72, 2, _BIG_TAIL, _BIG_TS)),
    (1 << 30, (48, 4, 1, 3, 5, 96, 2, _BIG_TAIL, _BIG_TS), (48, 4, 1, 3, 5, 96, 2, _BIG_TAIL, _BIG_TS)),
)
GEMM_CONFIGS = tuple(dict.fromkeys(c for _, *cs in CONFIG_BY_BS for c in cs))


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


CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int K = 4096;
constexpr bool USE_MMA_TAIL = true;  // staged W2 NFU=1 units take the per-warp mma.sync body
constexpr int KT = 128;             // k per pipeline stage
constexpr int NKT = K / KT;
constexpr int WSTAGE = 9216;        // weight bytes per CTA per stage: 8 m16 groups x (1024 codes + 128 scales)
constexpr int GROUP = 1152;
// SCOMP: prepare() stored the scales as 5-bit offsets (_pack_scomp): a stage block is 8832 B (69 whole 128 B lines;
// 8864 B blocks off the line grid lost 2-5%), and each 128-row tile's NKT blocks are followed by its table of
// per-chunk K words (32 B per k-stage), which a unit copies to smem (KTAB) once. A ring slot keeps WSTAGE bytes (the
// swizzled X after it needs the 1024 B alignment) and the block's layout, its K words at 8832.
constexpr bool SCOMP = true;
constexpr int WGLOB = SCOMP ? 8832 : WSTAGE;     // global bytes per (128-row tile, k-stage)
constexpr int TSTR = NKT * (WGLOB + (SCOMP ? 32 : 0));  // global bytes per 128-row tile
constexpr int CPAIR = SCOMP ? 2048 : 2 * GROUP;  // one warp's two m16 groups' codes in a stage block
constexpr int CODEG = SCOMP ? 1024 : GROUP;      // m16 group stride inside them
constexpr int WTAIL = (WGLOB - 4 * 2048) / 16;   // threads with a fifth 16 B copy of a 128-thread block copy
constexpr int KTAB_OFF = 512;                     // KTAB's offset past a body's ring (and its prs)
constexpr int KTAB_BYTES = 2048;                  // two tiles' K tables (wgsplit_column_pair)

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_hint(uint32_t dst, const void* src, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "l"(policy));
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void named_sync(int nthreads) { asm volatile("bar.sync 1, %0;\n" ::"r"(nthreads) : "memory"); }
// Barrier 1 over nthreads threads that returns how many of them passed p = true.
__device__ __forceinline__ int named_popc(int nthreads, bool p) {
  int r;
  asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %1, 0;\nbar.red.popc.u32 %0, 1, %2, q;\n}\n"
               : "=r"(r) : "r"(static_cast<int>(p)), "r"(nthreads) : "memory");
  return r;
}
__device__ __forceinline__ void grid_dep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void grid_dep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ uint32_t rotr(uint32_t x, int s) { return __funnelshift_r(x, x, s); }

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 E2M1 codes -> the 4 bf16x2 registers of an m16k16 A fragment, each value times 2^-126.
// Only register 2 needs a rotate; the plain shifts can issue as IMAD on the FMA pipe, which
// leaves 6 ops per fragment on the ALU pipe, the kernel's bottleneck.
__device__ __forceinline__ void dequant8(uint32_t q, uint32_t* a) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = q & M;
  a[1] = (q << 4) & M;
  a[2] = rotr(q, 6) & M;
  a[3] = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
}

// Both rows' scales of scale group 2 j + odd in one bf16x2 {row g, row g + 8} of scale * 2^119, from word j of a
// lane's scale bytes as prepare() stores them (byte 2 group + (row g + 8)): one prmt zero-extends the byte pair, one
// IMAD copies each byte to bits 4-11 of its half and adds the 0x7000 exponent offset. A constant multiplier would
// compile to LEA on the ALU pipe, which the dequant already saturates; gridDim.y is 1 in every launch, so
// 15 + gridDim.y keeps it an IMAD on the FMA pipe. LEA keeps the constant: the tensor-heavy 72-token bodies ran 5%
// slower with the IMAD.
template <bool LEA = false>
__device__ __forceinline__ uint32_t scale_word(uint32_t w, int odd) {
  return __byte_perm(w, 0, 0x4040 + odd * 0x202 + 0x100) * (LEA ? 0x10u : 15u + gridDim.y) + 0x70007000u;
}

// Lane-private scale groups (LPS): within every 128-k block, MMA column j of k-step ks holds original
// k = lps_k(16 ks + j), so the 4 columns lane t holds in k-steps 0-3 are scale group 2t and those in k-steps 4-7 group
// 2t + 1. Each lane then decodes only word t of its rows' scale bytes (2 words per m16 group and stage), where the
// quad's 4 lanes would decode the same 16 in natural K order. prepare() permutes the codes so; the B operand gets the
// same order from a permuted copy of hidden_states (W13) and from W13's epilogue storing inter permuted (W2). Both
// maps are bit permutations of the column's 7 low bits.
__host__ __device__ __forceinline__ int lps_k(int p) {
  return ((p >> 1) & 3) << 5 | ((p >> 4) & 7) << 2 | ((p >> 3) & 1) << 1 | (p & 1);
}
__host__ __device__ __forceinline__ int lps_pos(int c) {
  return ((c >> 2) & 7) << 4 | ((c >> 1) & 1) << 3 | ((c >> 5) & 3) << 1 | (c & 1);
}

// A lane's decoded scales for one stage of its warp's 32 rows (stage bytes at wsb): m16 group 0's scale groups 2t and
// 2t + 1, then group 1's. Under LPS, word mf * 2 + (ks >> 2) scales k-step ks of m16 group mf.
template <bool LEA = false>
__device__ __forceinline__ uint4 lane_scales(const uint8_t* wsb, int g, int t) {
  const uint32_t r0 = *reinterpret_cast<const uint32_t*>(wsb + 1024 + g * 16 + t * 4);
  const uint32_t r1 = *reinterpret_cast<const uint32_t*>(wsb + GROUP + 1024 + g * 16 + t * 4);
  return make_uint4(scale_word<LEA>(r0, 0), scale_word<LEA>(r0, 1), scale_word<LEA>(r1, 0), scale_word<LEA>(r1, 1));
}

// SCOMP: the 4 words of lane_scales from the lane's A word, G byte and its two m16 groups' K words (see _pack_scomp).
// Words 0-2's 5-bit offsets sit at A bits 5k and 5k + 16; word 3's low nibbles are G's and its high bits A bits 15 and
// 31. Each (offsets * 16 + K), K = 16 base + 0x7000 per half, is scale_word's value; LOP3 / SHF plus one IMAD per word
// (on the FMA pipe, as in scale_word) instead of a PRMT.
template <bool LEA = false>
__device__ __forceinline__ uint4 scomp_words(uint32_t a, uint32_t gb, uint2 kw) {
  const uint32_t m16 = LEA ? 0x10u : 15u + gridDim.y;
  const uint32_t t3 = ((gb * (LEA ? 0x1001u : gridDim.y * 0x1001u)) & 0x000F000Fu) | ((a >> 11) & 0x00100010u);
  return make_uint4((a & 0x001F001Fu) * m16 + kw.x, ((a >> 5) & 0x001F001Fu) * m16 + kw.x,
                    ((a >> 10) & 0x001F001Fu) * m16 + kw.y, t3 * m16 + kw.y);
}
// lane_scales for a warp's pair of m16 groups in a ring slot holding a whole stage block (blk), pair = warp; kt: the
// stage's 32 B of KTAB.
template <bool LEA = false>
__device__ __forceinline__ uint4 block_scales(const uint8_t* blk, const uint8_t* kt, int warp, int lane) {
  if constexpr (SCOMP)
    return scomp_words<LEA>(*reinterpret_cast<const uint32_t*>(blk + 8192 + warp * 128 + lane * 4),
                            blk[8704 + warp * 32 + lane], *reinterpret_cast<const uint2*>(kt + warp * 8));
  else
    return lane_scales<LEA>(blk + warp * 2 * GROUP, lane >> 2, lane & 3);
}

// x * {s.lo, s.lo} and x * {s.hi, s.hi}; ptxas folds the broadcast into HMUL2's .H0_H0 / .H1_H1.
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}

// From 3 experts on, gemm13 has more units than CTAs. W13_SHIFT starts the extra units at CTA 200
// instead of CTA 0 (at 4 experts they wrap round to CTAs 0-167). On the local H200 the block
// scheduler sends blockIdx 0-7 and a few later blocks to the 8 SMs of the 4 TPCs that join no cluster
// of 4 or more, so at 3 experts those SMs got 7 units against at most 6 elsewhere; from CTA 200 on,
// the extras spread evenly over the SMs. Needs gridDim.x >= W13_SHIFT, which launch_bs1 checks;
// gridDim.x is 528 on an H200.
constexpr int W13_SHIFT = 200;

// bs 1. Each local expert gets at most the one token, so a pair is its top-k slot, and every CTA
// derives the routing from topk_ids itself (no route kernel). The work is n active experts x
// UNITS 32-row units; a unit streams its full K in S k-steps of one k-block per warp (KS warps,
// one k-group each). gemm2's unit b runs on CTA b mod gridDim.x and gemm13's on CTA
// (b + W13_SHIFT) mod gridDim.x. A CTA's k-steps run as one cp.async pipeline across its units,
// each unit's addresses computed once, a unit ahead. X is a single row per k-group and stage, so
// all eight columns of every MMA compute the token's column.
// GRID > 0 is the grid as a compile-time constant (launch_bs1 runs that instance only when the resident grid is
// GRID): the unit map's divisions fold, and ptxas schedules both GEMMs' k-loops differently (bs 1 x1.013 with the
// finalize warm-up, pooled over 19 module placements; neither alone accounts for it).
template <int KS, int ST, bool GATED, int MINB, int GRID = 0>
__global__ void __launch_bounds__(32 * KS, MINB) bs1_gemm_kernel(
    const uint8_t* __restrict__ wpack, const __nv_bfloat16* __restrict__ X, const int* __restrict__ ids, int lo,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out) {
  constexpr int NCT = GATED ? 64 : 32;  // 128-row tiles per expert
  constexpr int UNITS = NCT * 4;
  constexpr int S = NKT / KS;
  constexpr int WBYTES = 2 * GROUP;     // one warp's 32 rows of one k-block
  constexpr int SBYTES = KS * (WBYTES + 256);
  constexpr bool FIXED = S % ST == 0;   // k-step it of every unit uses ring slot it % ST
  constexpr unsigned FULL = 0xffffffffu;
  static_assert(ST - 1 <= S, "the copies run at most one unit ahead");

  // PDL: in the graph W13 is the call's first kernel and its wait is a no-op; eagerly it may follow
  // the kernels that made its inputs. W2 reads only inputs and its weights before its wait.
  if (GATED) grid_dep_wait();
  grid_dep_launch();
  const uint64_t wpol = evict_first_policy();
  const int lane = threadIdx.x & 31, kg = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  extern __shared__ uint4 smem4[];
  uint8_t* smem = reinterpret_cast<uint8_t*>(smem4);
  float* red = reinterpret_cast<float*>(smem + ST * SBYTES);  // each k-group's 32 sums of a unit
  const int G = GRID > 0 ? GRID : gridDim.x;
  const int first = GATED ? (static_cast<int>(blockIdx.x) + G - W13_SHIFT) % G : static_cast<int>(blockIdx.x);

  const int idv = ids[lane & 7] - lo;
  const unsigned local = __ballot_sync(FULL, lane < 8 && idv >= 0 && idv < 32);
  uint32_t slots = 0;  // slot of the j-th local pair in bits [4j, 4j + 4)
  for (int l = 0, j = 0; l < 8; ++l)
    if ((local >> l) & 1) slots |= l << (4 * j++);
  const int nunits = __popc(local) * UNITS;
  const int nu = first < nunits ? (nunits - 1 - first) / G + 1 : 0;  // this CTA's units

  // Unit b: this thread's weight chunk and X chunk at k-step 0, and the expert.
  // SCOMP: a unit's 32 rows of a k-stage lie in its stage block as codes at 2048 p, A at 8192 + 128 p and G at
  // 8704 + 32 p (p = u % 4), its K words in the tile's table at 8 p of the k-stage's 32 B; they land side by side in
  // the warp's slot (A at 2048, G 2176, K 2208). Lanes 0-9 copy A and G as a fifth 16 B copy (tail wt), lane 10 K.
  struct SrcP {
    const uint8_t* w;
    const __nv_bfloat16* x;
    int e;
  };
  struct SrcC {
    const uint8_t* w;
    const __nv_bfloat16* x;
    int e;
    const uint8_t* wt;
  };
  using Src = std::conditional_t<SCOMP, SrcC, SrcP>;
  auto unit_src = [&](int b) {
    const int u = b % UNITS, slot = (slots >> (4 * (b / UNITS))) & 15;
    const int e = __shfl_sync(FULL, idv, slot);
    const __nv_bfloat16* x0 = X + (GATED ? 0 : slot * K) + kg * KT + lane * 8;
    if constexpr (SCOMP) {
      const uint8_t* tile = wpack + static_cast<size_t>(e * NCT + (u >> 2)) * TSTR;
      const uint8_t* blk = tile + kg * WGLOB;
      const int p = u & 3;
      const uint8_t* wt = lane < 8    ? blk + 8192 + p * 128 + lane * 16
                          : lane < 10 ? blk + 8704 + p * 32 + (lane - 8) * 16
                                      : tile + NKT * WGLOB + kg * 32 + p * 8;
      return Src{blk + p * CPAIR + lane * 16, x0, e, wt};
    } else {
      return Src{wpack + (static_cast<size_t>(e * NCT + (u >> 2)) * NKT + kg) * WSTAGE + (u & 3) * WBYTES + lane * 16, x0, e};
    }
  };
  const uint32_t wdst = smem_u32(smem) + kg * WBYTES + lane * 16;
  const uint32_t xdst = smem_u32(smem) + KS * WBYTES + kg * 256 + lane * 16;
  auto copy_w = [&](const Src& src, int it, int slot) {
    const uint8_t* s0 = src.w + it * KS * WGLOB;
    const uint32_t d = wdst + slot * SBYTES;
#pragma unroll
    for (int j = 0; j < 4; ++j) cp_async16_hint(d + j * 512, s0 + j * 512, wpol);
    if constexpr (SCOMP) {
      if (lane < 10) cp_async16_hint(d + 4 * 512, src.wt + it * KS * WGLOB, wpol);
      else if (lane == 10) cp_async8(d + 4 * 512, src.wt + it * KS * 32);
    } else if (lane < 16) {
      cp_async16_hint(d + 4 * 512, s0 + 4 * 512, wpol);
    }
  };
  // W13's X row goes to smem in the LPS column order as 4-byte column pairs: lane copies pairs lane and lane + 32.
  // W2's X is inter, which W13 stored in that order.
  const int xk0 = lps_k(2 * lane) - lane * 8, xk1 = lps_k(2 * lane + 64) - lane * 8;
  auto copy_x = [&](const __nv_bfloat16* x, int it, int slot) {
    if constexpr (GATED) {
      const uint32_t d = xdst - lane * 12 + slot * SBYTES;
      cp_async4(d, x + it * KS * KT + xk0);
      cp_async4(d + 128, x + it * KS * KT + xk1);
    } else if (lane < 16) {
      cp_async16(xdst + slot * SBYTES, x + it * KS * KT, 16);
    }
  };

  Src cur{}, nxt{};
  if (nu > 0) cur = unit_src(first);
  if (nu > 1) nxt = unit_src(first + G);
  // Prologue: the first unit's first ST - 1 k-steps. gemm2 issues their weight copies before
  // waiting on gemm13; they land in commit group 0, ahead of every stage that needs them.
  if (!GATED && nu > 0) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) copy_w(cur, s, s);
  }
  if (!GATED) grid_dep_wait();
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (nu > 0) {
      if (GATED) copy_w(cur, s, s);
      copy_x(cur.x, s, s);
    }
    cp_async_commit();
  }

  int ls = ST - 1, cs = 0;  // ring slots of the next copy and the next multiply (when !FIXED)
  float acc[2][4] = {};
  for (int k = 0; k < nu; ++k) {
    const bool more = k + 1 < nu;
    const float gs = gscale[cur.e];
    // Kept rolled: unrolled, this loop ran about 3.8 us slower in 65 of 100 judge runs.
#pragma unroll 1
    for (int it = 0; it < S; ++it) {
      cp_async_wait<ST - 2>();
      // A k-group's warp copies and reads only its own weight and X slots, so a warp barrier orders its copies and
      // the slot reuse.
      __syncwarp();
      const int li = it + ST - 1;
      const int lsl = FIXED ? li % ST : ls;
      if (li < S) {
        copy_w(cur, li, lsl);
        copy_x(cur.x, li, lsl);
      } else if (more) {
        copy_w(nxt, li - S, lsl);
        copy_x(nxt.x, li - S, lsl);
      }
      cp_async_commit();
      const int csl = FIXED ? it % ST : cs;
      if (!FIXED) {
        ls = ls == ST - 1 ? 0 : ls + 1;
        cs = cs == ST - 1 ? 0 : cs + 1;
      }
      const uint8_t* wsb = smem + csl * SBYTES + kg * WBYTES;
      const uint32_t xsb = smem_u32(smem) + csl * SBYTES + KS * WBYTES + kg * 256;
      uint4 cv;
      if constexpr (SCOMP)
        cv = scomp_words(*reinterpret_cast<const uint32_t*>(wsb + 2048 + lane * 4), wsb[2176 + lane],
                         *reinterpret_cast<const uint2*>(wsb + 2208));
      else
        cv = lane_scales(wsb, g, t);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 cw[2];
#pragma unroll
        for (int mf = 0; mf < 2; ++mf) cw[mf] = *reinterpret_cast<const uint4*>(wsb + mf * CODEG + h * 512 + lane * 16);
#pragma unroll
        for (int kk = 0; kk < 4; kk += 2) {
          // One X row: all eight row addresses of each 8x8 matrix point at it.
          uint32_t bx[4];
          ldmatrix_x4(bx, xsb + (((h * 4 + kk) * 2 + (lane >> 3)) << 4));
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int ks = h * 4 + kk + j;
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) {
              uint32_t a[4];
              dequant8((&cw[mf].x)[kk + j], a);
              const uint32_t sr = (&cv.x)[mf * 2 + (ks >> 2)];
              a[0] = bmul2_lo(a[0], sr);
              a[2] = bmul2_lo(a[2], sr);
              a[1] = bmul2_hi(a[1], sr);
              a[3] = bmul2_hi(a[3], sr);
              mma16816(acc[mf], a, bx[2 * j], bx[2 * j + 1]);
            }
          }
        }
      }
    }

    // Unit done. Each k-group's lanes g (t = 0) store rows g and g + 8 of both m16 groups; after the
    // barrier lane c of k-group 0 sums column c over the k-groups in order and stores it. The stage
    // buffers already hold the next unit's first steps, so the sums use a buffer of their own.
    if (t == 0) *reinterpret_cast<float4*>(red + kg * 32 + g * 4) = make_float4(acc[0][0], acc[0][2], acc[1][0], acc[1][2]);
#pragma unroll
    for (int mf = 0; mf < 2; ++mf)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mf][i] = 0.f;
    __syncthreads();
    if (kg == 0) {
      const int b = first + k * G, u = b % UNITS, slot = (slots >> (4 * (b / UNITS))) & 15;
      __nv_bfloat16* o = out + slot * K;
      if (GATED) {
        // Gate and up row r = lane of the unit's 16 (lane & 7, + 8 for lane >= 8); its inter position follows
        // _row_orders, the same as in wgsplit_body.
        if (lane < 16) {
          const int gi = (lane & 7) * 4 + (lane >> 3);
          float gt = 0.f, up = 0.f;
#pragma unroll
          for (int q = 0; q < KS; ++q) {
            gt += red[q * 32 + gi];
            up += red[q * 32 + gi + 2];
          }
          gt *= gs;
          up *= gs;
          o[(u >> 2) * 64 + (u & 3) * 16 + 2 * (lane & 7) + (lane >> 3)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
        }
      } else {
        // m16 group lane >> 4, row (lane & 7) + 8 ((lane >> 3) & 1) of the unit's 32; its y column follows
        // _row_orders, the same as in wgsplit_body.
        const int vi = (lane & 7) * 4 + (lane >> 4) * 2 + ((lane >> 3) & 1);
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < KS; ++q) v += red[q * 32 + vi];
        o[(u >> 2) * 128 + (u & 3) * 32 + 4 * (lane & 7) + 2 * ((lane >> 3) & 1) + (lane >> 4)] = __float2bfloat16(v * gs);
      }
    }
    cur = nxt;
    if (k + 2 < nu) nxt = unit_src(first + (k + 2) * G);
    // k-group 0 reads every k-group's sums in red; no k-group may store the next unit's sums before it has.
    __syncthreads();
  }
}

__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void fence_operand(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// Volatile, so the compiler keeps it in program order with the wgmma asm (volatile too).
__device__ __forceinline__ uint4 lds128_volatile(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_u32(p)));
  return v;
}

// K-major B operand with the 128-byte swizzle: rows of 128 B, 8-row atoms 1024 B apart. Adding
// bytes / 16 to the descriptor moves its start address, while the address stays below 256 KB.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

// d += A (64 x 16, registers) x B (16 x 8 NF, smem). Each warp's A and D fragments are laid out
// as for mma.m16n8k16, so the packed weights and dequant8 carry over unchanged. The
// specializations for NF = 1 up to the largest token tile / 8 are generated in Python (_wgmma_specs).
template <int NF>
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t desc);
@WGMMA@

// Stage layout of wgsplit_gemm_kernel (one CTA: 128 weight rows of one expert, up to NT of its
// tokens, 4 warps = one warpgroup). Each k16 step is one wgmma.m64nNk16 per m16 group index mf:
// warp w supplies rows (w, mf) as register A, and the tokens come from smem. X rows are stored as
// two 64-wide K halves of 128 B rows, swizzled as wgmma expects.
template <int NT>
struct WgLayout {
  static constexpr int XBYTES = NT * 256;
  static constexpr int STAGE = WSTAGE + XBYTES;
  static_assert(STAGE % 1024 == 0 && (NT * 128) % 1024 == 0, "swizzle atoms need 1024 B alignment");
};

// K-split factor S (1, 2, 4 or 8, at most smax) for `total` items on `slots` resident CTAs: double S
// while the CTAs fill under 3/4 of the slots, or, below S = 4, land between 1 and 1.5 waves, where
// the second wave's few CTAs would run nearly alone. Fuller splits lost: partial waves cost little
// once the machine streams at full rate (24 experts: no split beat a 2-way split). The host sizes
// the grid with the same function.
constexpr int SPLIT_CTAS = 4096;  // the most CTAs a split launch may use: partials and counters are sized for it
constexpr int WSP_GEMM = SPLIT_CTAS * 2 * 2 * 128;  // float4s of partials per GEMM: SPLIT_CTAS CTAs of 16 tokens
// tail = false drops the 1-1.5-wave clause (the staged kernel's W13, whose last wave W2 items fill).
__host__ __device__ __forceinline__ int pick_split(int total, int slots, int smax, bool tail = true) {
  int s = 1;
  while (s < smax && total * s * 2 <= SPLIT_CTAS &&
         (total * s * 4 < slots * 3 || (tail && (smax <= 4 || s < 4) && total * s > slots && total * s * 2 < 3 * slots)))
    s *= 2;
  return s;
}

// W2's K split in the staged kernel, on the device and in launch_staged's grid. At 8-10 chunks of 8 tokens
// pick_split stops at 2, just under one wave, but W2 runs after W13's single wave there, where quarter-K
// units drain sooner: 4 reads x1.038 on those bs 8 inputs. With 16-token tiles, W2 units that fill 3/4 to 5/6 of
// the slots (16-17 chunks on an H200) stay unsplit behind W13's 1.6 waves; 4 ways read x1.022-1.027 at 16 chunks
// and x1.010-1.017 at 17 on bs 16 and 32 inputs, 2 ways less, and 18-20 chunks lose with either.
template <int NT>
__host__ __device__ __forceinline__ int staged_split2(int nchunks, int slots, int smax) {
  const int s = pick_split(32 * nchunks, slots, smax);
  if (NT == 16 && s == 1 && smax >= 4 && 32 * nchunks * 6 < 5 * slots) return 4;
  return NT == 8 && s == 2 && smax >= 4 && 32 * nchunks * 4 < 2 * slots ? 4 : s;
}

// unit: the item's slice index into the partials workspace; need: W13 items per K quarter a staged W2
// item waits for; gated: W13 (gate and up rows, silu epilogue) rather than W2, in the staged kernel.
struct WgItem {
  int e, c, nt, base, slice, item, unit, need;
  bool gated;
};

// Per-call counters of the staged kernel, zeroed by route_kernel: finished W13 items per (expert, quarter
// of W13's 64 column tiles).
constexpr int RDY_INTS = 32 * 4;

__device__ __forceinline__ void fence_acq_rel() { asm volatile("fence.acq_rel.gpu;\n" ::: "memory"); }
__device__ __forceinline__ void red_relaxed_add(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// MODE 0: W2 and 1: W13, both in kernel 0; 2: either, by w.gated, in the staged kernel, so W13 and W2
// items share one instantiation per (NFU, S). MMA_SYNC: a staged W2 unit on per-warp mma.sync (wgsplit_body_mma_sync).
template <int NFU, int S, int NT, int ST, int MODE, bool MMA_SYNC = false, bool KPAIR = false>
__device__ __forceinline__ void wgsplit_body(const WgItem& w, const uint8_t* __restrict__ wpack, int nctiles,
                                             const __nv_bfloat16* __restrict__ X, const int* __restrict__ pairs,
                                             const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out,
                                             int* __restrict__ ctr, float4* __restrict__ wsp, int* __restrict__ rdy) {
  constexpr bool STAGED = MODE == 2;
  const bool gated = MMA_SYNC ? false : STAGED ? w.gated : MODE == 1;
  constexpr int KP = KPAIR ? 2 : 1;
  constexpr int XNT = KPAIR ? NFU * 8 : NT;
  constexpr int STAGE = KP * (WSTAGE + XNT * 256);
  constexpr int PARTQ = 2 * (NT / 8) * 128;  // float4s per CTA in wsp, for any NFU
  static_assert(ST >= 2, "the prologue fills ST - 1 stages");
  static_assert(!MMA_SYNC || (STAGED && NFU == 1), "the mma.sync loop runs one n8 fragment of a staged W2 unit");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int slice = w.slice;
  // No static smem, so the dynamic base is the 1024 B-aligned start the swizzle needs. Rounding a
  // runtime base up instead made ptxas clobber the weight copies' cache-policy register.
  extern __shared__ __align__(1024) uint8_t smem[];
  int* prs = reinterpret_cast<int*>(smem + ST * STAGE);
  if (tid < NFU * 8) prs[tid] = tid < w.nt ? pairs[w.base + tid] : -1;
  const int xr = tid >> 4, xch = tid & 15;
  // The 81-96-token hot bodies pad with the chunk's last token (columns no store reads, so no -1 test and no zero
  // fill) and keep rows 9-12's offsets two to a register, 16 bits each (rows below 65,536), so the bs > 128 instance
  // needs no stack (was 72 B).
  constexpr bool PACKX = NT == 96 && NFU >= 10;
  constexpr int XU = NFU == 12 ? 8 : NFU;  // rows with an offset register of their own
  int xoff[PACKX ? XU + (NFU - XU + 1) / 2 : NFU];
  if constexpr (PACKX) {
    auto row = [&](int i) { return static_cast<uint32_t>(pairs[w.base + min(i, w.nt - 1)]) >> (gated ? 3 : 0); };
#pragma unroll
    for (int j = 0; j < XU; ++j) xoff[j] = static_cast<int>(row(xr + 8 * j) * K);
#pragma unroll
    for (int q = 0; q < (NFU - XU + 1) / 2; ++q) {
      const int j = XU + 2 * q;
      xoff[XU + q] = static_cast<int>(row(xr + 8 * j) << 16 | (j + 1 < NFU ? row(xr + 8 * j + 8) : 0u));
    }
  } else {
#pragma unroll
    for (int j = 0; j < NFU; ++j) {
      const int i = xr + 8 * j;
      xoff[j] = i < w.nt ? (pairs[w.base + i] >> (gated ? 3 : 0)) * K + xch * 8 : -1;
    }
  }

  constexpr int n = NKT / (S * KP);
  const int it0 = slice * n * KP;
  const uint8_t* wtile = wpack + static_cast<size_t>(w.e * nctiles + w.c) * TSTR;
  const uint8_t* wsrc = wtile + it0 * WGLOB + tid * 16;
  const uint32_t sbase = smem_u32(smem);
  const uint8_t* ktab = smem + ST * STAGE + KTAB_OFF;  // SCOMP: the unit's k-stages' K words, 32 B per stage
  auto load_k = [&]() {
    if (SCOMP && tid < n * KP * 2)
      cp_async16(sbase + ST * STAGE + KTAB_OFF + tid * 16, wtile + NKT * WGLOB + it0 * 32 + tid * 16, 16);
  };
  const uint32_t xdst = sbase + KP * WSTAGE + (xch >> 3) * XNT * 128 + xr * 128 + (((xch & 7) ^ xr) << 4);
  // ptxas miscompiles cp.async with both a cache hint and a uniform smem base ([R+UR0], desc[UR1]:
  // illegal instruction). An identity shuffle keeps the destination out of uniform registers.
  const uint32_t wdst = __shfl_sync(~0u, sbase + tid * 16, lane);
  const uint64_t wpol = evict_first_policy();
  const __nv_bfloat16* xsrc = X + it0 * KT + (PACKX ? xch * 8 : 0);
  // Each call copies the next K stage into buffer buf, so both run once per stage, in order. Running
  // sources keep base + stage * stride out of the k-loop, which ptxas otherwise rebuilds in 64 bits every
  // stage where registers are tight (dense bs 32 / 128 / 256 x1.007-1.014 / 1.005-1.010 / 1.014-1.015).
  auto load_w = [&](int buf) {
#pragma unroll
    for (int kh = 0; kh < KP; ++kh) {
      const uint32_t dst = wdst + buf * STAGE + kh * WSTAGE;
#pragma unroll
      for (int j = 0; j < 4; ++j) cp_async16_hint(dst + j * 2048, wsrc + j * 2048, wpol);
      if (tid < WTAIL) cp_async16_hint(dst + 4 * 2048, wsrc + 4 * 2048, wpol);
      wsrc += WGLOB;
    }
  };
  auto load_x = [&](int buf) {
#pragma unroll
    for (int kh = 0; kh < KP; ++kh) {
#pragma unroll
      for (int j = 0; j < NFU; ++j) {
        if constexpr (PACKX) {
          const int off = j < XU ? xoff[j]
                                 : static_cast<int>(((static_cast<uint32_t>(xoff[XU + ((j - XU) >> 1)]) >> ((j - XU) & 1 ? 0 : 16)) & 0xffffu) * K);
          cp_async16(xdst + buf * STAGE + kh * XNT * 256 + j * 1024, xsrc + off, 16);
        } else if (xoff[j] >= 0) {
          cp_async16(xdst + buf * STAGE + kh * XNT * 256 + j * 1024, xsrc + xoff[j], 16);
        }
      }
      xsrc += KT;
    }
  };

  load_k();
  if (!gated) {
    // W2 issues its first weight stages before it waits for its X.
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) load_w(s);
    if constexpr (STAGED) {
      // Slice s of S reads K quarter(s) 4 s / S onwards of inter (NQ of them; half of one at S = 8),
      // written by W13 column tiles 16 q to 16 q + 15 of this expert. The weight stages above stream meanwhile.
      constexpr int NQ = S >= 4 ? 1 : 4 / S;
      if (warp == 0) {
        // An acquire load orders the inter reads after the W13 items' release. It also invalidates
        // the SM's L1, so a wait spins on relaxed loads and acquires once more at the end.
        const int* r = rdy + w.e * 4 + slice * 4 / S + (lane < NQ ? lane : 0);
        if (!__all_sync(~0u, lane >= NQ || ld_acquire(r) >= w.need)) {
          while (!__all_sync(~0u, lane >= NQ || ld_relaxed(r) >= w.need)) __nanosleep(128);
          if (lane < NQ) (void)ld_acquire(r);
        }
      }
      named_sync(128);
    } else {
      grid_dep_wait();
    }
  }
  // Padding token rows (no cp.async ever writes them) would hold stale smem from earlier CTAs: zero them once per
  // stage buffer so the padded MMA columns multiply zeros (bs 128 / 256 x1.005 / x1.006 at 700 W, sweep).
  if constexpr (NT >= 48 && !PACKX) {
#pragma unroll
    for (int j = 0; j < NFU; ++j)
      if (xoff[j] < 0)
        for (int b = 0; b < ST; ++b)
#pragma unroll
          for (int kh = 0; kh < KP; ++kh)
            *reinterpret_cast<uint4*>(smem + (xdst - sbase) + b * STAGE + kh * XNT * 256 + j * 1024) = make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (gated) load_w(s);
    load_x(s);
    cp_async_commit();
  }

  float acc[2][NFU * 4];
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NFU * 4; ++i) acc[mf][i] = 0.f;

  // Stage it's copies overwrite stage it - 1's buffer, so each warp drains its own wgmma groups (wait_group covers
  // no others) before the barrier, and the copies follow it; harness/staged/order_check.py checks the SASS. The
  // bs > 32 bodies drain just before the barrier, overlapping the cp.async wait (dense bs 128 / 256 x1.014-1.016);
  // the 16-token wgmma bodies too (bs 16 / 32 x1.010 / x1.008 with their codes ahead); bs 8 and the mma.sync bodies
  // drain at the stage's end. wgmma completion fences the async proxy (PTX ISA 9.4,
  // 9.7.17.4), so the explicit fence only has to order the cp.async data. The mma.sync loop reads X with ldmatrix
  // (generic proxy), so it needs no proxy fence.
  constexpr bool DRAIN_AT_BAR = NT >= 48 || (NT == 16 && !MMA_SYNC);
  int buf = 0, lbuf = ST - 1;
  for (int it = 0; it < n; ++it) {
    cp_async_wait<ST - 2>();
    if constexpr (!MMA_SYNC) fence_proxy_async();
    if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
    __syncthreads();
    if (it + ST - 1 < n) {
      load_w(lbuf);
      load_x(lbuf);
    }
    cp_async_commit();
    lbuf = ST == 4 ? (lbuf + 1) & 3 : lbuf == ST - 1 ? 0 : lbuf + 1;
#pragma unroll
    for (int kh = 0; kh < KP; ++kh) {
    const uint8_t* wsb = smem + buf * STAGE + kh * WSTAGE + warp * CPAIR;
    const uint64_t xdesc = desc_sw128(sbase + buf * STAGE + KP * WSTAGE + kh * XNT * 256);
    const uint4 cv = block_scales<(NT > 48)>(smem + buf * STAGE + kh * WSTAGE, ktab + (it * KP + kh) * 32, warp, lane);
    // The 48- and 16-token bodies load both K halves' codes at the stage start (dense bs 128 / 256 x1.007-1.009;
    // bs 16 / 32 with the drain above). Plain loads of the second half get scheduled after the first half's wgmma wait.
    // ptxas (CUDA 13.0) keeps the volatile loads first: order_check.py counts 6 LDS.128 before a 48-token loop's
    // first HGMMA, 4 without.
    constexpr bool CODES_AHEAD = NT == 48 || NT == 16;
    uint4 cw16_second;
    if constexpr (NT == 16 && !CODES_AHEAD)
      cw16_second = lds128_volatile(wsb + 512 + lane * 16);
    uint4 cw48[2][2];
    if constexpr (CODES_AHEAD) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int mf = 0; mf < 2; ++mf) cw48[h][mf] = lds128_volatile(wsb + mf * CODEG + h * 512 + lane * 16);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 cw[2];
#pragma unroll
      for (int mf = 0; mf < 2; ++mf) {
        if constexpr (CODES_AHEAD)
          cw[mf] = cw48[h][mf];
        else if (!CODES_AHEAD && NT == 16 && h == 1 && mf == 0)
          cw[mf] = cw16_second;
        else
          cw[mf] = *reinterpret_cast<const uint4*>(wsb + mf * CODEG + h * 512 + lane * 16);
      }
      constexpr int KG = NFU >= 11 ? 1 : 2;  // k-steps per wgmma group
#pragma unroll
      for (int kk = 0; kk < 4; kk += KG) {
        uint32_t a[KG][2][4];
#pragma unroll
        for (int j = 0; j < KG; ++j) {
          const int ks = h * 4 + kk + j;
#pragma unroll
          for (int mf = 0; mf < 2; ++mf) {
            uint32_t* f = a[j][mf];
            dequant8((&cw[mf].x)[kk + j], f);
            const uint32_t sr = (&cv.x)[mf * 2 + (ks >> 2)];
            f[0] = bmul2_lo(f[0], sr);
            f[2] = bmul2_lo(f[2], sr);
            f[1] = bmul2_hi(f[1], sr);
            f[3] = bmul2_hi(f[3], sr);
          }
        }
        if constexpr (MMA_SYNC) {
          const uint32_t xb = sbase + buf * STAGE + WSTAGE;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            // Lanes 0-15 address the two 8 x 8 matrices of the unit's 8 tokens: matrix lane / 8 holds k values
            // 8 (lane / 8) to + 7 of step ks. ldmatrix .x2 ignores lanes 16-31's addresses.
            const int ks = h * 4 + kk + j;
            const int mat = lane >> 3, r = lane & 7, kc = ks * 2 + (mat & 1);
            const uint32_t ad = xb + (kc >> 3) * NT * 128 + (r + 8 * (mat >> 1)) * 128 + (((kc & 7) ^ r) << 4);
            uint32_t b[2];
            ldmatrix_x2(b, ad);
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) mma16816(acc[mf], a[j][mf], b[0], b[1]);
          }
        } else {
          wgmma_fence();
#pragma unroll
          for (int j = 0; j < KG; ++j) {
            const int ks = h * 4 + kk + j;
            const uint64_t desc = xdesc + (((ks >> 2) * XNT * 128 + (ks & 3) * 32) >> 4);
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) wgmma_rs<NFU>(acc[mf], a[j][mf], desc);
          }
          wgmma_commit();
          wgmma_wait<1>();
        }
      }
    }
    }  // adjacent 128-K blocks in the paired stage
    // The next stage's copies overwrite this stage's buffer.
    if constexpr (!MMA_SYNC && !DRAIN_AT_BAR) wgmma_wait<0>();
    buf = ST == 4 ? (buf + 1) & 3 : buf == ST - 1 ? 0 : buf + 1;
  }
  if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NFU * 4; ++i) fence_operand(acc[mf][i]);

  if constexpr (S > 1) {
    // Partial q = (mf, nf) of thread tid at float4 q * 128 + tid, kept only where the thread's
    // columns 8 nf + 2 t, + 1 hold a token. Slices 0 to S - 2 publish theirs and exit without waiting for
    // the add's result; slice S - 1, the item's highest blockIdx, waits for them and sums the slices in
    // order. It waits only on lower-numbered CTAs, as a staged W2 unit does (few-expert classes x1.02-1.05).
    if (slice != S - 1) {
      float4* part = wsp + static_cast<size_t>(w.unit) * PARTQ;
#pragma unroll
      for (int q = 0; q < 2 * NFU; ++q) {
        const float* a = &acc[q / NFU][(q % NFU) * 4];
        if ((q % NFU) * 8 + 2 * t < w.nt) __stcg(&part[q * 128 + tid], make_float4(a[0], a[1], a[2], a[3]));
      }
      named_sync(128);
      if (tid == 0) {
        fence_acq_rel();
        red_relaxed_add(&ctr[w.item], 1);
      }
      return;
    }
    if (tid == 0) {
      const int* r = ctr + w.item;
      if (ld_acquire(r) < S - 1) {
        while (ld_relaxed(r) < S - 1) __nanosleep(64);
        (void)ld_acquire(r);
      }
      ctr[w.item] = 0;
    }
    named_sync(128);
    const float4* p0 = wsp + static_cast<size_t>(w.item * S) * PARTQ;
#pragma unroll
    for (int q = 0; q < 2 * NFU; ++q) {
      if ((q % NFU) * 8 + 2 * t >= w.nt) continue;
      float* a = &acc[q / NFU][(q % NFU) * 4];
      const float4 own = make_float4(a[0], a[1], a[2], a[3]);
      float4 sum = __ldcg(&p0[q * 128 + tid]);
#pragma unroll
      for (int j = 1; j < S; ++j) {
        const float4 v = j == S - 1 ? own : __ldcg(&p0[static_cast<size_t>(j) * PARTQ + q * 128 + tid]);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      a[0] = sum.x;
      a[1] = sum.y;
      a[2] = sum.z;
      a[3] = sum.w;
    }
  }

  // Token column 8 nf + 2 t + tp: rows g and g + 8 (rh) of both m16 groups. _row_orders puts a thread's values of
  // one token side by side: W13's gate * up of rows g and g + 8 at inter positions 2 g and 2 g + 1 of the warp's 16,
  // W2's rows (g, mf 0), (g, mf 1), (g + 8, mf 0), (g + 8, mf 1) at y columns 4 g to 4 g + 3 of the warp's 32.
  const float gs = gscale[w.e];
  auto token_values = [&](int nf, int tp, float* v) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int i = tp + 2 * rh;
      if (gated) {
        const float gate = acc[0][nf * 4 + i] * gs, up = acc[1][nf * 4 + i] * gs;
        v[rh] = gate / (1.f + __expf(-gate)) * up;
      } else {
        v[2 * rh] = acc[0][nf * 4 + i] * gs;
        v[2 * rh + 1] = acc[1][nf * 4 + i] * gs;
      }
    }
  };
  if constexpr (NT >= 8) {
    // The bs 33-256 bodies compute both tokens of a pair before either store and predicate each store on its token,
    // so no branch splits the math and ptxas overlaps it across tokens (dense bs 128 / 256 x1.002 / x1.003, 11
    // held-out classes x1.002-1.023 over the per-token branch below, 700 and 650 W; k-loops byte-identical). The
    // bs 2-32 bodies keep the branch.
#pragma unroll
    for (int nf = 0; nf < NFU; ++nf) {
      const int2 pp = *reinterpret_cast<const int2*>(prs + nf * 8 + 2 * t);
      uint32_t u[2][2];
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        float v[4];
        token_values(nf, tp, v);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
        u[tp][0] = *reinterpret_cast<const uint32_t*>(&lo);
        u[tp][1] = *reinterpret_cast<const uint32_t*>(&hi);
      }
      if (gated) {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          const int p = tp ? pp.y : pp.x;
          if (p >= 0)
            *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(p) * K + w.c * 64 + warp * 16 + 2 * g) = u[tp][0];
        }
      } else {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          const int p = tp ? pp.y : pp.x;
          if (p >= 0)
            *reinterpret_cast<uint2*>(out + static_cast<size_t>(p) * K + w.c * 128 + warp * 32 + 4 * g) =
                make_uint2(u[tp][0], u[tp][1]);
        }
      }
    }
  } else {
#pragma unroll
    for (int nf = 0; nf < NFU; ++nf) {
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        const int p = prs[nf * 8 + 2 * t + tp];
        if (p < 0) continue;
        float v[4];
        token_values(nf, tp, v);
        if (gated) {
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * K + w.c * 64 + warp * 16 + 2 * g) =
              __floats2bfloat162_rn(v[0], v[1]);
        } else {
          const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
          *reinterpret_cast<uint2*>(out + static_cast<size_t>(p) * K + w.c * 128 + warp * 32 + 4 * g) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
      }
    }
  }
  if (STAGED && gated) {
    // Publish the item: the barrier orders every thread's stores before thread 0's fence, which makes
    // the relaxed add a release.
    named_sync(128);
    if (tid == 0) {
      fence_acq_rel();
      red_relaxed_add(rdy + w.e * 4 + (w.c >> 4), 1);
    }
  }
}

// Cold W13 computes two adjacent output tiles from one shared activation stage.
template <int ST>
__device__ __forceinline__ void wgsplit_column_pair(const WgItem& w, const uint8_t* __restrict__ wpack, int nctiles,
                                             const __nv_bfloat16* __restrict__ X, const int* __restrict__ pairs,
                                             const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out,
                                             int* __restrict__ ctr, float4* __restrict__ wsp, int* __restrict__ rdy) {
  constexpr int NFU = 1, S = 1, NT = 48, MODE = 2;
  constexpr bool MMA_SYNC = false, KPAIR = false;
  constexpr bool STAGED = true;
  const bool gated = true;
  constexpr int KP = KPAIR ? 2 : 1;
  constexpr int XNT = 8;
  constexpr int STAGE = 2 * WSTAGE + XNT * 256;
  constexpr int PARTQ = 2 * (NT / 8) * 128;  // float4s per CTA in wsp, for any NFU
  static_assert(ST >= 2, "the prologue fills ST - 1 stages");
  static_assert(!MMA_SYNC || (STAGED && NFU == 1), "the mma.sync loop runs one n8 fragment of a staged W2 unit");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int slice = w.slice;
  // No static smem, so the dynamic base is the 1024 B-aligned start the swizzle needs. Rounding a
  // runtime base up instead made ptxas clobber the weight copies' cache-policy register.
  extern __shared__ __align__(1024) uint8_t smem[];
  int* prs = reinterpret_cast<int*>(smem + ST * STAGE);
  if (tid < NFU * 8) prs[tid] = tid < w.nt ? pairs[w.base + tid] : -1;
  const int xr = tid >> 4, xch = tid & 15;
  int xoff[NFU];
#pragma unroll
  for (int j = 0; j < NFU; ++j) {
    const int i = xr + 8 * j;
    xoff[j] = i < w.nt ? (pairs[w.base + i] >> (gated ? 3 : 0)) * K + xch * 8 : -1;
  }

  constexpr int n = NKT / (S * KP);
  const int it0 = slice * n * KP;
  const uint8_t* wsrc[2];
#pragma unroll
  for (int col = 0; col < 2; ++col) wsrc[col] = wpack + static_cast<size_t>(w.e * nctiles + w.c + col) * TSTR + it0 * WGLOB + tid * 16;
  const uint32_t sbase = smem_u32(smem);
  // SCOMP: both tiles' K tables (n = NKT stages, 1 KB each) to KTAB.
  const uint8_t* ktab = smem + ST * STAGE + KTAB_OFF;
  if (SCOMP && tid < 2 * n * 2)
    cp_async16(sbase + ST * STAGE + KTAB_OFF + tid * 16,
               wpack + static_cast<size_t>(w.e * nctiles + w.c + tid / (n * 2)) * TSTR + NKT * WGLOB + it0 * 32 + (tid % (n * 2)) * 16, 16);
  const uint32_t xdst = sbase + 2 * WSTAGE + (xch >> 3) * XNT * 128 + xr * 128 + (((xch & 7) ^ xr) << 4);
  // ptxas miscompiles cp.async with both a cache hint and a uniform smem base ([R+UR0], desc[UR1]:
  // illegal instruction). An identity shuffle keeps the destination out of uniform registers.
  const uint32_t wdst = __shfl_sync(~0u, sbase + tid * 16, lane);
  const uint64_t wpol = evict_first_policy();
  const __nv_bfloat16* xsrc = X + it0 * KT;
  // Each call copies the next K stage into buffer buf, so both run once per stage, in order. Running
  // sources keep base + stage * stride out of the k-loop, which ptxas otherwise rebuilds in 64 bits every
  // stage where registers are tight (dense bs 32 / 128 / 256 x1.007-1.014 / 1.005-1.010 / 1.014-1.015).
  auto load_w = [&](int buf) {
#pragma unroll
    for (int col = 0; col < 2; ++col) {
      const uint32_t dst = wdst + buf * STAGE + col * WSTAGE;
#pragma unroll
      for (int j = 0; j < 4; ++j) cp_async16_hint(dst + j * 2048, wsrc[col] + j * 2048, wpol);
      if (tid < WTAIL) cp_async16_hint(dst + 4 * 2048, wsrc[col] + 4 * 2048, wpol);
      wsrc[col] += WGLOB;
    }
  };
  auto load_x = [&](int buf) {
#pragma unroll
    for (int kh = 0; kh < KP; ++kh) {
#pragma unroll
      for (int j = 0; j < NFU; ++j)
        if (xoff[j] >= 0) cp_async16(xdst + buf * STAGE + kh * XNT * 256 + j * 1024, xsrc + xoff[j], 16);
      xsrc += KT;
    }
  };

  if (!gated) {
    // W2 issues its first weight stages before it waits for its X.
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) load_w(s);
    if constexpr (STAGED) {
      // Slice s of S reads K quarter(s) 4 s / S onwards of inter (NQ of them; half of one at S = 8),
      // written by W13 column tiles 16 q to 16 q + 15 of this expert. The weight stages above stream meanwhile.
      constexpr int NQ = S >= 4 ? 1 : 4 / S;
      if (warp == 0) {
        // An acquire load orders the inter reads after the W13 items' release. It also invalidates
        // the SM's L1, so a wait spins on relaxed loads and acquires once more at the end.
        const int* r = rdy + w.e * 4 + slice * 4 / S + (lane < NQ ? lane : 0);
        if (!__all_sync(~0u, lane >= NQ || ld_acquire(r) >= w.need)) {
          while (!__all_sync(~0u, lane >= NQ || ld_relaxed(r) >= w.need)) __nanosleep(128);
          if (lane < NQ) (void)ld_acquire(r);
        }
      }
      named_sync(128);
    } else {
      grid_dep_wait();
    }
  }
  // Padding token rows (no cp.async ever writes them) would hold stale smem from earlier CTAs: zero them once per
  // stage buffer so the padded MMA columns multiply zeros (bs 128 / 256 x1.005 / x1.006 at 700 W, sweep).
  if constexpr (NT >= 48) {
#pragma unroll
    for (int j = 0; j < NFU; ++j)
      if (xoff[j] < 0)
        for (int b = 0; b < ST; ++b)
#pragma unroll
          for (int kh = 0; kh < KP; ++kh)
            *reinterpret_cast<uint4*>(smem + (xdst - sbase) + b * STAGE + kh * XNT * 256 + j * 1024) = make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (gated) load_w(s);
    load_x(s);
    cp_async_commit();
  }

  float accs[2][2][NFU * 4];
#pragma unroll
  for (int col = 0; col < 2; ++col)
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NFU * 4; ++i) accs[col][mf][i] = 0.f;

  // Stage it's copies overwrite stage it - 1's buffer, so each warp drains its own wgmma groups (wait_group covers
  // no others) before the barrier, and the copies follow it; harness/staged/order_check.py checks the SASS. The
  // bs > 32 bodies drain just before the barrier, overlapping the cp.async wait (dense bs 128 / 256 x1.014-1.016);
  // bs 8-32 drain at the stage's end (no gain there). wgmma completion fences the async proxy (PTX ISA 9.4,
  // 9.7.17.4), so the explicit fence only has to order the cp.async data. The mma.sync loop reads X with ldmatrix
  // (generic proxy), so it needs no proxy fence.
  constexpr bool DRAIN_AT_BAR = NT >= 48;
  int buf = 0, lbuf = ST - 1;
  for (int it = 0; it < n; ++it) {
    cp_async_wait<ST - 2>();
    if constexpr (!MMA_SYNC) fence_proxy_async();
    if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
    __syncthreads();
    if (it + ST - 1 < n) {
      load_w(lbuf);
      load_x(lbuf);
    }
    cp_async_commit();
    lbuf = lbuf == ST - 1 ? 0 : lbuf + 1;
    const uint64_t xdesc = desc_sw128(sbase + buf * STAGE + 2 * WSTAGE);
    uint4 scales[2], codes[2][2][2];
#pragma unroll
    for (int col = 0; col < 2; ++col) {
      const uint8_t* wsb = smem + buf * STAGE + col * WSTAGE + warp * CPAIR;
      scales[col] = block_scales<false>(smem + buf * STAGE + col * WSTAGE, ktab + col * 1024 + it * 32, warp, lane);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int mf = 0; mf < 2; ++mf)
          codes[col][h][mf] = lds128_volatile(wsb + mf * CODEG + h * 512 + lane * 16);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int kk = 0; kk < 4; kk += 2) {
        uint32_t a[2][2][2][4];
#pragma unroll
        for (int col = 0; col < 2; ++col)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int ks = h * 4 + kk + j;
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) {
              uint32_t* f = a[col][j][mf];
              dequant8((&codes[col][h][mf].x)[kk + j], f);
              const uint32_t sr = (&scales[col].x)[mf * 2 + (ks >> 2)];
              f[0] = bmul2_lo(f[0], sr);
              f[2] = bmul2_lo(f[2], sr);
              f[1] = bmul2_hi(f[1], sr);
              f[3] = bmul2_hi(f[3], sr);
            }
          }
        wgmma_fence();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int ks = h * 4 + kk + j;
          const uint64_t desc = xdesc + (((ks >> 2) * XNT * 128 + (ks & 3) * 32) >> 4);
#pragma unroll
          for (int col = 0; col < 2; ++col)
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) wgmma_rs<NFU>(accs[col][mf], a[col][j][mf], desc);
        }
        wgmma_commit();
        wgmma_wait<1>();
      }
    }
    // The next stage's copies overwrite this stage's buffer.
    if constexpr (!MMA_SYNC && !DRAIN_AT_BAR) wgmma_wait<0>();
    buf = buf == ST - 1 ? 0 : buf + 1;
  }
  if constexpr (DRAIN_AT_BAR) wgmma_wait<0>();
#pragma unroll
  for (int col = 0; col < 2; ++col) {
  auto& acc = accs[col];
#pragma unroll
  for (int mf = 0; mf < 2; ++mf)
#pragma unroll
    for (int i = 0; i < NFU * 4; ++i) fence_operand(acc[mf][i]);

  if constexpr (S > 1) {
    // Partial q = (mf, nf) of thread tid at float4 q * 128 + tid, kept only where the thread's
    // columns 8 nf + 2 t, + 1 hold a token. Slices 0 to S - 2 publish theirs and exit without waiting for
    // the add's result; slice S - 1, the item's highest blockIdx, waits for them and sums the slices in
    // order. It waits only on lower-numbered CTAs, as a staged W2 unit does (few-expert classes x1.02-1.05).
    if (slice != S - 1) {
      float4* part = wsp + static_cast<size_t>(w.unit) * PARTQ;
#pragma unroll
      for (int q = 0; q < 2 * NFU; ++q) {
        const float* a = &acc[q / NFU][(q % NFU) * 4];
        if ((q % NFU) * 8 + 2 * t < w.nt) __stcg(&part[q * 128 + tid], make_float4(a[0], a[1], a[2], a[3]));
      }
      named_sync(128);
      if (tid == 0) {
        fence_acq_rel();
        red_relaxed_add(&ctr[w.item], 1);
      }
      return;
    }
    if (tid == 0) {
      const int* r = ctr + w.item;
      if (ld_acquire(r) < S - 1) {
        while (ld_relaxed(r) < S - 1) __nanosleep(64);
        (void)ld_acquire(r);
      }
      ctr[w.item] = 0;
    }
    named_sync(128);
    const float4* p0 = wsp + static_cast<size_t>(w.item * S) * PARTQ;
#pragma unroll
    for (int q = 0; q < 2 * NFU; ++q) {
      if ((q % NFU) * 8 + 2 * t >= w.nt) continue;
      float* a = &acc[q / NFU][(q % NFU) * 4];
      const float4 own = make_float4(a[0], a[1], a[2], a[3]);
      float4 sum = __ldcg(&p0[q * 128 + tid]);
#pragma unroll
      for (int j = 1; j < S; ++j) {
        const float4 v = j == S - 1 ? own : __ldcg(&p0[static_cast<size_t>(j) * PARTQ + q * 128 + tid]);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      a[0] = sum.x;
      a[1] = sum.y;
      a[2] = sum.z;
      a[3] = sum.w;
    }
  }

  // Token column 8 nf + 2 t + tp: rows g and g + 8 (rh) of both m16 groups. _row_orders puts a thread's values of
  // one token side by side: W13's gate * up of rows g and g + 8 at inter positions 2 g and 2 g + 1 of the warp's 16,
  // W2's rows (g, mf 0), (g, mf 1), (g + 8, mf 0), (g + 8, mf 1) at y columns 4 g to 4 g + 3 of the warp's 32.
  const float gs = gscale[w.e];
  auto token_values = [&](int nf, int tp, float* v) {
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int i = tp + 2 * rh;
      if (gated) {
        const float gate = acc[0][nf * 4 + i] * gs, up = acc[1][nf * 4 + i] * gs;
        v[rh] = gate / (1.f + __expf(-gate)) * up;
      } else {
        v[2 * rh] = acc[0][nf * 4 + i] * gs;
        v[2 * rh + 1] = acc[1][nf * 4 + i] * gs;
      }
    }
  };
  if constexpr (NT >= 48) {
    // The bs 33-256 bodies compute both tokens of a pair before either store and predicate each store on its token,
    // so no branch splits the math and ptxas overlaps it across tokens (dense bs 128 / 256 x1.002 / x1.003, 11
    // held-out classes x1.002-1.023 over the per-token branch below, 700 and 650 W; k-loops byte-identical). The
    // bs 2-32 bodies keep the branch.
#pragma unroll
    for (int nf = 0; nf < NFU; ++nf) {
      const int2 pp = *reinterpret_cast<const int2*>(prs + nf * 8 + 2 * t);
      uint32_t u[2][2];
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        float v[4];
        token_values(nf, tp, v);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
        u[tp][0] = *reinterpret_cast<const uint32_t*>(&lo);
        u[tp][1] = *reinterpret_cast<const uint32_t*>(&hi);
      }
      if (gated) {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          const int p = tp ? pp.y : pp.x;
          if (p >= 0)
            *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(p) * K + (w.c + col) * 64 + warp * 16 + 2 * g) = u[tp][0];
        }
      } else {
#pragma unroll
        for (int tp = 0; tp < 2; ++tp) {
          const int p = tp ? pp.y : pp.x;
          if (p >= 0)
            *reinterpret_cast<uint2*>(out + static_cast<size_t>(p) * K + (w.c + col) * 128 + warp * 32 + 4 * g) =
                make_uint2(u[tp][0], u[tp][1]);
        }
      }
    }
  } else {
#pragma unroll
    for (int nf = 0; nf < NFU; ++nf) {
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        const int p = prs[nf * 8 + 2 * t + tp];
        if (p < 0) continue;
        float v[4];
        token_values(nf, tp, v);
        if (gated) {
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(p) * K + (w.c + col) * 64 + warp * 16 + 2 * g) =
              __floats2bfloat162_rn(v[0], v[1]);
        } else {
          const __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
          *reinterpret_cast<uint2*>(out + static_cast<size_t>(p) * K + (w.c + col) * 128 + warp * 32 + 4 * g) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
      }
    }
  }
  }  // epilogues of both adjacent output-column tiles
  if (STAGED && gated) {
    // Publish the item: the barrier orders every thread's stores before thread 0's fence, which makes
    // the relaxed add a release.
    named_sync(128);
    if (tid == 0) {
      fence_acq_rel();
      red_relaxed_add(rdy + w.e * 4 + (w.c >> 4), 2);
    }
  }
}

// Staged W2 units with at most 8 tokens and K split at most 4 ways (bs 2-32) run the k-loop on per-warp mma.sync
// m16n8k16, with B from ldmatrix of the swizzled X tile, so the 4 warps no longer meet at warpgroup-collective HGMMAs:
// their stages measured 4-12% faster at the 1-3 CTAs per SM of the staged launch's tail and 8-16% slower at 4-5. The
// rest keep wgmma. 9-16-token units on mma.sync gained nothing on dense inputs and cost 2-4.5% on few-expert ones;
// 8-way split units run their few stages while W13 still fills the GPU (2 experts at bs 8: x0.985-1.010 on mma.sync).
// The body stays out of line: inlined, its loop made ptxas reallocate every wgmma body in the kernel, which cost
// 1.6-2.6% on bs 16 few-expert inputs that never ran it. w is by value: a reference would need the caller's item in
// local memory.
template <int S, int NT, int ST>
__device__ __noinline__ void wgsplit_body_mma_sync(const WgItem w, const uint8_t* __restrict__ wpack, int nctiles,
                                                   const __nv_bfloat16* __restrict__ X, const int* __restrict__ pairs,
                                                   const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out,
                                                   int* __restrict__ ctr, float4* __restrict__ wsp, int* __restrict__ rdy) {
  wgsplit_body<1, S, NT, ST, 2, true>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
}

template <int NFU, int S, int NT, int ST, int MODE>
__device__ __forceinline__ void wgsplit_dispatch(int nfu, const WgItem& w, const uint8_t* wpack, int nctiles,
                                                 const __nv_bfloat16* X, const int* pairs, const float* gscale,
                                                 __nv_bfloat16* out, int* ctr, float4* wsp, int* rdy) {
  if constexpr (NFU < NT / 8) {
    if (nfu > NFU)
      return wgsplit_dispatch<NFU + 1, S, NT, ST, MODE>(nfu, w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
  }
  if constexpr (USE_MMA_TAIL && MODE == 2 && NFU == 1 && NT <= 16 && S <= 4) {
    if (!w.gated) return wgsplit_body_mma_sync<S, NT, ST>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
  }
  if constexpr (MODE == 2 && NT == 48 && NFU == 1 && S == 1) {
    if (w.gated) {
      if (w.c & 1) return;
      return wgsplit_column_pair<3>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
    }
  }
  if constexpr (MODE == 2 && NT == 48 && NFU <= 3 && S == 1) {
    return wgsplit_body<NFU, S, NT, (NFU == 1 ? 3 : 2), MODE, false, true>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
  }
  wgsplit_body<NFU, S, NT, ST, MODE>(w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, rdy);
}

// NTH > 0: an expert with more than NT tokens takes chunks of up to NTH tokens instead (multiples of 8 but
// the last), so its weights go through dequant once per NTH tokens, not once per NT. Those items run the
// k-loop with NTH-token stages and STH stages, which fit the same smem and registers per CTA.
template <int NT, int ST, bool GATED, int GS, int NTH = 0, int STH = 2>
__global__ void __launch_bounds__(128) wgsplit_gemm_kernel(
    const uint8_t* __restrict__ wpack, int nctiles, const __nv_bfloat16* __restrict__ X,
    const int* __restrict__ counts, const int* __restrict__ offsets, const int* __restrict__ pairs,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, int slots, int* __restrict__ ctr,
    float4* __restrict__ wsp) {
  constexpr unsigned FULL = 0xffffffffu;
  static_assert(ST - 1 <= NKT / GS, "a split slice must cover the prologue");
  static_assert(NTH == 0 || (GS == 1 && NTH > NT && NTH % 8 == 0), "hot chunks run unsplit");
  if (GATED) grid_dep_wait();
  const int lane = threadIdx.x & 31;
  const int cnt_l = __ldca(counts + lane);
  int nch_l = (cnt_l + NT - 1) / NT, cs_l = NT;
  if constexpr (NTH > 0) {
    auto plan = [&](int tile) {
      if (cnt_l > NT) {
        nch_l = (cnt_l + tile - 1) / tile;
        cs_l = ((cnt_l + nch_l - 1) / nch_l + 7) & ~7;
      }
    };
    plan(NTH);
    // Fewer, longer items underfill the GPU: if they fill under 3/4 of the resident slots, hot experts
    // take balanced NT-token chunks instead, which run 3 stages on more CTAs.
    if (nctiles * __reduce_add_sync(FULL, nch_l) * 4 < slots * 3) plan(NT);
  }
  // Items are (expert, tile, chunk), chunk fastest. With NTH, hot experts' items come first, since they
  // run longest; incl is the end of the lane's items in that order.
  const bool hot_l = NTH > 0 && cnt_l > NT;
  int incl = NTH == 0 || hot_l ? nch_l : 0;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int o = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += o;
  }
  int nchunks = __shfl_sync(FULL, incl, 31);
  if constexpr (NTH > 0) {
    int rest = hot_l ? 0 : nch_l;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(FULL, rest, d);
      if (lane >= d) rest += o;
    }
    if (!hot_l) incl = nchunks + rest;
    nchunks += __shfl_sync(FULL, rest, 31);
  }
  const int total = nctiles * nchunks;
  WgItem w;
  const int S = pick_split(total, slots, GS);
  w.item = blockIdx.x / S;
  w.slice = blockIdx.x % S;
  w.unit = blockIdx.x;
  if (w.item >= total) return;
  grid_dep_launch();
  w.e = __ffs(__ballot_sync(FULL, w.item < nctiles * incl && (NTH == 0 || w.item >= nctiles * (incl - nch_l)))) - 1;
  const int nch = __shfl_sync(FULL, nch_l, w.e);
  const int local = w.item - nctiles * (__shfl_sync(FULL, incl, w.e) - nch);
  const int chunk = local % nch;
  w.c = local / nch;
  const int cs = NTH > 0 ? __shfl_sync(FULL, cs_l, w.e) : NT;
  w.nt = min(cs, __shfl_sync(FULL, cnt_l, w.e) - chunk * cs);
  w.base = offsets[w.e] + chunk * cs;
  const int nfu = (w.nt + 7) >> 3;
  if constexpr (NTH > 0) {
    if (nfu > NT / 8)
      return wgsplit_dispatch<NT / 8 + 1, 1, NTH, STH, GATED ? 1 : 0>(nfu, w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, nullptr);
  }
  if (GS >= 8 && S == 8)
    wgsplit_dispatch<1, GS >= 8 ? 8 : 1, NT, ST, GATED ? 1 : 0>(nfu, w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, nullptr);
  else if (GS >= 4 && S == 4)
    wgsplit_dispatch<1, GS >= 4 ? 4 : 1, NT, ST, GATED ? 1 : 0>(nfu, w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, nullptr);
  else if (GS >= 2 && S == 2)
    wgsplit_dispatch<1, GS >= 2 ? 2 : 1, NT, ST, GATED ? 1 : 0>(nfu, w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, nullptr);
  else
    wgsplit_dispatch<1, 1, NT, ST, GATED ? 1 : 0>(nfu, w, wpack, nctiles, X, pairs, gscale, out, ctr, wsp, nullptr);
}

// bs > 1: W13 and W2 in one launch. CTAs below W13's unit count take W13 (expert, tile, chunk, slice)
// units, the rest W2 units, each in kernel 0's order: experts in turn, so the first experts' W13 items
// finish first. A W2 unit streams its first weight stages, then waits until W13 has finished the K
// quarters of inter it reads, while W13's last wave drains on the other slots. W2 units wait only on
// lower-numbered CTAs, which the GPU dispatches first, as CUB's single-pass scan also assumes
// (cub/agent/agent_scan.cuh); W13 units wait on nothing. Both GEMMs keep kernel 0's k-loop bodies,
// one instantiation per (NFU, S) for both.
// MINB caps registers at the CTAs per SM that shared memory allows: with 16-token tiles ptxas gives
// the kernel 102 registers, against 88 for either GEMM's bodies alone, and the cap of 96 (5 CTAs per
// SM) spills only outside the k-loops.
// NTH > 0 (bs > 32): kernel 0's hot chunks, in one plan for both GEMMs, since a W2 item waits on its
// expert's W13 chunks. route_kernel writes that plan as a per-expert table, so the head runs no scans or runtime
// divisions before its weight prologue (x1.010 / x1.009 at bs 128 / 256). At NTH == 0 the plan code repeats
// kernel 0's, so the bs 8-32 instances stay SASS-identical.
// TAIL > 0 (bs > 32): W2's last TAIL light items split K in TS pieces, with kernel 0's last-slice reducer.
template <int NT, int ST, int GS, int NTH = 0, int STH = 2, int TAIL = 0, int TS = 2, int MINB = 233472 / (ST * WgLayout<NT>::STAGE + (SCOMP ? KTAB_OFF + KTAB_BYTES : NT * 4) + 1024)>
__global__ void __launch_bounds__(128, MINB) staged_gemm_kernel(
    const uint8_t* __restrict__ w13p, const uint8_t* __restrict__ w2p, const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y, const int* __restrict__ counts,
    const int* __restrict__ offsets, const int* __restrict__ pairs, const float* __restrict__ gs13,
    const float* __restrict__ gs2, int slots, int* __restrict__ ctr, float4* __restrict__ wsp, int* __restrict__ rdy,
    const int* __restrict__ units) {
  constexpr unsigned FULL = 0xffffffffu;
  constexpr int PARTQ = 2 * (NT / 8) * 128;
  static_assert(ST - 1 <= NKT / GS, "a split slice must cover the prologue");
  static_assert(TAIL == 0 || GS == 1, "tail splits need unsplit GEMMs");
  static_assert(TS * TAIL * PARTQ <= WSP_GEMM, "tail partials must fit W13's half of wsp");
  grid_dep_wait();
  const int lane = threadIdx.x & 31;
  int cnt_l, nch_l, cs_l = NT, incl, nchunks, light, mg_l = 0, off_l = 0;
  if constexpr (NTH > 0) {
    // route_kernel's plan: units holds {unit count, chunks, light chunks}, units + 4 per expert {item end in
    // dispatch order | nch << 16, 2^31 / nch + 1, count, offset | cs << 24}. Both loads must follow the PDL wait:
    // a stale table gives W2 units readiness targets that no counter reaches, so the call hangs.
    const int4 hd = __ldca(reinterpret_cast<const int4*>(units));
    const int4 te = __ldca(reinterpret_cast<const int4*>(units + 4) + lane);
    cnt_l = te.z;
    // The CTAs past this call's units, about 4,600 of 7,248 in a dense bs 256 call, exit at once and stop holding
    // back finalize's launch (bs 256 x1.005). The test reads both loads (counts are never negative), so they issue
    // together and the CTAs with work pay no extra round trip; ptxas otherwise moves the table load below the exit.
    if (blockIdx.x >= hd.x && cnt_l >= 0) return;
    incl = te.x & 0xffff;
    nch_l = static_cast<int>(static_cast<unsigned>(te.x) >> 16);
    mg_l = te.y;
    off_l = te.w & 0xffffff;
    cs_l = static_cast<int>(static_cast<unsigned>(te.w) >> 24);
    nchunks = hd.y;
    light = hd.z;
  } else {
    cnt_l = __ldca(counts + lane);
    nch_l = (cnt_l + NT - 1) / NT;
    incl = nch_l;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(FULL, incl, d);
      if (lane >= d) incl += o;
    }
    nchunks = __shfl_sync(FULL, incl, 31);
    light = nchunks;
  }
  // Splitting W13 against its 1-1.5-wave tail only adds partials once W2 fills it (dense bs 16: x1.044
  // against x1.004).
  const int s13 = pick_split(64 * nchunks, slots, GS, false), s2 = staged_split2<NT>(nchunks, slots, GS);
  const int u13 = 64 * nchunks * s13;
  // TAIL: W2's last ntail items (all light, since hot items come first) run as TS K pieces each, so
  // the call's last wave drains sooner. Their units follow the unsplit W2 units, slice 0 first: slice
  // s waits for lower slices' partials, so it too waits only on a lower-numbered CTA.
  const int ntail = TAIL > 0 ? min(TAIL, 32 * light) : 0, t0 = 32 * nchunks - ntail;
  if (blockIdx.x >= u13 + 32 * nchunks * s2 + (TS - 1) * ntail) return;
  grid_dep_launch();
  const bool gated = blockIdx.x < u13;
  int S = gated ? s13 : s2;
  const int nct = gated ? 64 : 32;
  WgItem w;
  w.unit = gated ? blockIdx.x : blockIdx.x - u13;
  if (TAIL > 0 && !gated && w.unit >= t0) {
    S = TS;
    w.item = t0 + (w.unit - t0) / TS;
    w.slice = (w.unit - t0) % TS;
  } else {
    w.item = w.unit / S;
    w.slice = w.unit % S;
  }
  w.e = __ffs(__ballot_sync(FULL, w.item < nct * incl && (NTH == 0 || w.item >= nct * (incl - nch_l)))) - 1;
  const int local = w.item - nct * (__shfl_sync(FULL, incl, w.e) - __shfl_sync(FULL, nch_l, w.e));
  const int nch = __shfl_sync(FULL, nch_l, w.e);
  int chunk, cs, base0;
  if constexpr (NTH > 0) {
    // local < 64 nch, so the high product with 2^31 / nch + 1 is local / nch exactly for nch <= 5842 (top-k ids give
    // an expert at most bs tokens: nch <= 911 up to bs 65,535). The plain (local * m) >> s form re-rolls the k-loops.
    w.c = static_cast<int>(__umulhi(static_cast<unsigned>(local) << 1, __shfl_sync(FULL, mg_l, w.e)));
    chunk = local - w.c * nch;
    cs = __shfl_sync(FULL, cs_l, w.e);
    base0 = __shfl_sync(FULL, off_l, w.e);
  } else {
    chunk = local % nch;
    w.c = local / nch;
    cs = NT;
    base0 = offsets[w.e];
  }
  w.nt = min(cs, __shfl_sync(FULL, cnt_l, w.e) - chunk * cs);
  w.base = base0 + chunk * cs;
  w.need = 16 * nch;
  w.gated = gated;
  const int nfu = (w.nt + 7) >> 3;
  // W2's split counters and partials sit past W13's: a split launch has at most SPLIT_CTAS units per GEMM.
  const uint8_t* wp = gated ? w13p : w2p;
  const __nv_bfloat16* xin = gated ? X : inter;
  const float* gs = gated ? gs13 : gs2;
  __nv_bfloat16* o = gated ? inter : y;
  int* c = gated ? ctr : ctr + SPLIT_CTAS / 2;
  float4* ws = gated ? wsp : wsp + static_cast<size_t>(SPLIT_CTAS) * PARTQ;
  if constexpr (NTH > 0) {
    if (nfu > NT / 8)
      return wgsplit_dispatch<NT / 8 + 1, 1, NTH, STH, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
  }
  if constexpr (TAIL > 0) {
    // Split counters and partials are indexed from the first tail item, in W13's half of wsp (unused at
    // GS = 1): ws, W2's half sized for 16-token partials, starts past the buffer at NT = 48.
    if (S == TS) {
      w.item -= t0;
      w.unit = TS * w.item + w.slice;
      return wgsplit_dispatch<1, TS, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, ctr + SPLIT_CTAS / 2, wsp, rdy);
    }
  }
  if (GS >= 8 && S == 8)
    wgsplit_dispatch<1, GS >= 8 ? 8 : 1, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
  else if (GS >= 4 && S == 4)
    wgsplit_dispatch<1, GS >= 4 ? 4 : 1, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
  else if (GS >= 2 && S == 2)
    wgsplit_dispatch<1, GS >= 2 ? 2 : 1, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
  else
    wgsplit_dispatch<1, 1, NT, ST, 2>(nfu, w, wp, nct, xin, pairs, gs, o, c, ws, rdy);
}

// Also zeroes the staged kernel's per-call counters. NT > 0: also writes staged_gemm_kernel's plan for a row of
// NT / NTH / TAIL at GS = 1 on `slots` resident CTAs: the unit count, so the staged CTAs past it exit at once, and
// the per-expert table the staged head maps its unit with.
// The CTAs past the first write this call's hidden_states X to Xp in the LPS column order, xchunks 16 B chunks, one
// per thread: W13 reads Xp.
template <int NT = 0, int NTH = 0, int TAIL = 0, int TS = 2>
__global__ void route_kernel(const int* __restrict__ ids, int npairs, int lo, int* __restrict__ counts,
                             int* __restrict__ offsets, int* __restrict__ pairs, int* __restrict__ rdy,
                             int* __restrict__ units, int slots, const __nv_bfloat16* __restrict__ X,
                             __nv_bfloat16* __restrict__ Xp, int xchunks) {
  static_assert(NT == 0 || NTH > NT, "the unit count follows the plan of rows with hot chunks");
  __shared__ int cnt[32], off[32], cur[32];
  const int tid = threadIdx.x;
  grid_dep_launch();
  if (blockIdx.x > 0) {
    // Chunk i (columns 8u .. 8u + 7 of a 128-column block) goes to positions lps_pos(8u + 2v), v = 0-3, as 4-byte
    // column pairs.
    const int i = (blockIdx.x - 1) * blockDim.x + tid;
    if (i < xchunks) {
      // Xp's chunk i (positions 8u .. 8u + 7 of its block, u = i % 16) is X's column pairs 2u + 32v, v = 0-3.
      const uint32_t* src = reinterpret_cast<const uint32_t*>(X) + (static_cast<size_t>(i >> 4) << 6) + (i & 15);
      reinterpret_cast<uint4*>(Xp)[i] = make_uint4(__ldg(src), __ldg(src + 16), __ldg(src + 32), __ldg(src + 48));
    }
    return;
  }
  if (tid < RDY_INTS) rdy[tid] = 0;
  if (tid < 32) {
    cnt[tid] = 0;
    cur[tid] = 0;
  }
  __syncthreads();
  // Up to two pairs per thread keep their expert and rank from the counting pass for the pair lists below.
  const bool keep = npairs <= 2 * static_cast<int>(blockDim.x);
  int ke[2] = {-1, -1}, kr[2] = {0, 0};
  if (keep) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = tid + j * static_cast<int>(blockDim.x);
      const int e = i < npairs ? __ldg(ids + i) - lo : -1;
      if (static_cast<unsigned>(e) < 32u) {
        ke[j] = e;
        kr[j] = atomicAdd(&cnt[e], 1);
      }
    }
  } else {
    for (int i = tid; i < npairs; i += blockDim.x) {
      const int e = ids[i] - lo;
      if (e >= 0 && e < 32) atomicAdd(&cnt[e], 1);
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int v = cnt[tid];
    int s = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, s, d);
      if (tid >= d) s += o;
    }
    off[tid] = s - v;
    counts[tid] = v;
    offsets[tid] = s - v;
  } else if (NT > 0 && tid < 64) {
    // Warp 1, beside warp 0's scan: the plan's chunks are hot experts' NTH-token chunks unless those fill under
    // 3/4 of the slots (then NT-token chunks, as for light experts); 64 W13 and 32 W2 units per chunk, plus the
    // tail split's extra slices. Items run hot experts first, then light ones, each in expert order.
    const int l = tid - 32;
    const int v = cnt[l];
    const int nch = (v + NT - 1) / NT, nhot = v > NT ? (v + NTH - 1) / NTH : nch;
    const bool hot = v > NT, fallback = 32 * __reduce_add_sync(0xffffffffu, nhot) * 4 < slots * 3;
    const int nc = hot && !fallback ? nhot : nch;
    const int cs = hot ? ((v + nc - 1) / nc + 7) & ~7 : NT;
    int h = hot ? nc : 0, r = hot ? 0 : nc, s = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int oh = __shfl_up_sync(0xffffffffu, h, d), orr = __shfl_up_sync(0xffffffffu, r, d),
                os = __shfl_up_sync(0xffffffffu, s, d);
      if (l >= d) {
        h += oh;
        r += orr;
        s += os;
      }
    }
    const int nh = __shfl_sync(0xffffffffu, h, 31), light = __shfl_sync(0xffffffffu, r, 31);
    // Item ends and nch stay below 2^16, offsets below 2^24, for every bs below 393,000.
    reinterpret_cast<int4*>(units + 4)[l] = make_int4((hot ? h : nh + r) | nc << 16,
                                                      nc > 0 ? static_cast<int>((1u << 31) / nc + 1) : 0, v,
                                                      (s - v) | cs << 24);
    if (l == 0)
      *reinterpret_cast<int4*>(units) = make_int4(96 * (nh + light) + (TS - 1) * min(TAIL, 32 * light), nh + light, light, 0);
  }
  __syncthreads();
  if (keep) {
#pragma unroll
    for (int j = 0; j < 2; ++j)
      if (ke[j] >= 0) pairs[off[ke[j]] + kr[j]] = tid + j * static_cast<int>(blockDim.x);
  } else {
    for (int i = tid; i < npairs; i += blockDim.x) {
      const int e = ids[i] - lo;
      if (e >= 0 && e < 32) pairs[off[e] + atomicAdd(&cur[e], 1)] = i;
    }
  }
}

// One CTA of 256 threads per token; each thread owns 16 of the 4096 columns. ids, tw and normw are
// inputs, so they load before the PDL wait, with an L2 prefetch of the token's y rows (no L1 fill,
// so nothing stale is cached). After the wait, the local slots' y rows load up to 4 at a time and
// one barrier per 4 slots reduces their sums of squares.
// WARM (bs 1): pass 0 runs the body on normw before the PDL wait, stores off, so the body's code is in the
// instruction caches when pass 1 runs it on y after the wait. pass comes from an opaque register, so both passes run
// one copy of the code.
template <bool WARM = false, bool PACK_SLOTS = false>
__global__ void __launch_bounds__(256) finalize_kernel(const __nv_bfloat16* __restrict__ Y, const int* __restrict__ ids,
                                                       const float* __restrict__ tw, const float* __restrict__ normw,
                                                       int lo, float eps, __nv_bfloat16* __restrict__ out) {
  constexpr int GS = 4;
  __shared__ float red[2][GS][8];
  const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float nw[16];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int i = 0; i < 8; ++i) nw[h * 8 + i] = normw[h * 2048 + tid * 8 + i];
  int nloc = 0, sl[8];
  uint32_t packed_slots = 0;
  int idv[8];
  if constexpr (PACK_SLOTS) {
    const int4 i0 = __ldg(reinterpret_cast<const int4*>(ids + m * 8)), i1 = __ldg(reinterpret_cast<const int4*>(ids + m * 8 + 4));
    idv[0] = i0.x; idv[1] = i0.y; idv[2] = i0.z; idv[3] = i0.w; idv[4] = i1.x; idv[5] = i1.y; idv[6] = i1.z; idv[7] = i1.w;
  }
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    const int e = (PACK_SLOTS ? idv[slot] : ids[m * 8 + slot]) - lo;
    if (e >= 0 && e < 32) {
      if constexpr (PACK_SLOTS) packed_slots |= static_cast<uint32_t>(slot) << (4 * nloc);
      else sl[nloc] = slot;
      ++nloc;
    }
  }
  auto slot_at = [&](int i) {
    if constexpr (PACK_SLOTS) return static_cast<int>((packed_slots >> (4 * i)) & 15u);
    else return sl[i];
  };
  if constexpr (!WARM && PACK_SLOTS) {
    // No local route: the row is zero whatever the GEMMs write, so it needs no wait.
    if (nloc == 0) {
      *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + tid * 8) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + 2048 + tid * 8) = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
  }
  const __nv_bfloat16* yrow = Y + static_cast<size_t>(m) * 8 * K + tid * 8;
  for (int j = 0; j < nloc; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(yrow + slot_at(j) * K + h * 2048));
  // The same body in both branches: a shared lambda changed the plain instance's SASS.
  if constexpr (!WARM) {
    grid_dep_wait();
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
    for (int g0 = 0, par = 0; g0 < nloc; g0 += GS, par ^= 1) {
      uint4 raw[GS][2];
      float w[GS];
#pragma unroll
      for (int j = 0; j < GS; ++j)
        if (g0 + j < nloc) {
          const int slot = slot_at(g0 + j);
          w[j] = tw[m * 8 + slot];
#pragma unroll
          for (int h = 0; h < 2; ++h) raw[j][h] = __ldca(reinterpret_cast<const uint4*>(yrow + slot * K + h * 2048));
        }
      auto raw_val = [&](int j, int i) {
        const uint32_t wd = reinterpret_cast<const uint32_t*>(&raw[j][i >> 3])[(i & 7) >> 1];
        return __uint_as_float((i & 1) ? (wd & 0xffff0000u) : (wd << 16));
      };
#pragma unroll
      for (int j = 0; j < GS; ++j) {
        if (g0 + j >= nloc) continue;
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float v = raw_val(j, i) * nw[i];
          ss += v * v;
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
        if (lane == 0) red[par][j][warp] = ss;
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < GS; ++j) {
        if (g0 + j >= nloc) continue;
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) tot += red[par][j][k];
        const float scale = w[j] * rsqrtf(tot / K + eps);
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] += scale * raw_val(j, i);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint4 r;
      __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        p2[i] = __floats2bfloat162_rn(o[h * 8 + 2 * i] * nw[h * 8 + 2 * i], o[h * 8 + 2 * i + 1] * nw[h * 8 + 2 * i + 1]);
      *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + h * 2048 + tid * 8) = r;
    }
  } else {
    float o[16];
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      int real;
      asm volatile("mov.b32 %0, %1;" : "=r"(real) : "r"(pass));
      if (real) grid_dep_wait();
      __syncthreads();
      const __nv_bfloat16* src = real ? yrow : reinterpret_cast<const __nv_bfloat16*>(normw) + tid * 8;
      const int stride = real ? K : 0;
#pragma unroll
      for (int i = 0; i < 16; ++i) o[i] = 0.f;
      for (int g0 = 0, par = 0; g0 < nloc; g0 += GS, par ^= 1) {
        uint4 raw[GS][2];
        float w[GS];
#pragma unroll
        for (int j = 0; j < GS; ++j)
          if (g0 + j < nloc) {
            const int slot = sl[g0 + j];
            w[j] = tw[m * 8 + slot];
#pragma unroll
            for (int h = 0; h < 2; ++h) raw[j][h] = __ldca(reinterpret_cast<const uint4*>(src + slot * stride + h * 2048));
          }
        auto value = [&](int j, int i) {
          const float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&raw[j][i >> 3])[(i & 7) >> 1]);
          return ((i & 1) ? f.y : f.x) * nw[i];
        };
#pragma unroll
        for (int j = 0; j < GS; ++j) {
          if (g0 + j >= nloc) continue;
          float ss = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const float v = value(j, i);
            ss += v * v;
          }
#pragma unroll
          for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
          if (lane == 0) red[par][j][warp] = ss;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < GS; ++j) {
          if (g0 + j >= nloc) continue;
          float tot = 0.f;
#pragma unroll
          for (int k = 0; k < 8; ++k) tot += red[par][j][k];
          const float scale = w[j] * rsqrtf(tot / K + eps);
#pragma unroll
          for (int i = 0; i < 16; ++i) o[i] += scale * value(j, i);
        }
      }
      if (real) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint4 r;
          __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
          for (int i = 0; i < 4; ++i) p2[i] = __floats2bfloat162_rn(o[h * 8 + 2 * i], o[h * 8 + 2 * i + 1]);
          *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * K + h * 2048 + tid * 8) = r;
        }
      }
    }
  }
}

// Programmatic dependent launch: the kernel may start once every CTA of the previous kernel in
// the stream has called grid_dep_launch() or exited, and must call grid_dep_wait() before reading
// that kernel's outputs.
template <typename... Params, typename... Args>
cudaError_t launch(void (*kernel)(Params...), dim3 grid, dim3 block, int smem, cudaStream_t stream, Args... args) {
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...);
}

// The host functions return 0, a CUDA error code, or a negative code of their own (see _ERRORS in Python).
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) return static_cast<int>(e_); } while (0)

template <typename T>
T* ptr(long long a) { return reinterpret_cast<T*>(static_cast<uintptr_t>(a)); }

// One bs > 1 call: entry()'s arguments a[0..18] in _staged_forward's order. meta holds counts, offsets, rdy, the
// staged kernel's plan (16 B header, then 32 x 16 B per expert) and pairs.
struct StagedCall {
  explicit StagedCall(const long long* a)
      : m(static_cast<int>(a[1])), lo(static_cast<int>(a[2])), x(ptr<const __nv_bfloat16>(a[3])),
        ids(ptr<const int>(a[4])), tw(ptr<const float>(a[5])), w13p(ptr<const uint8_t>(a[6])),
        w2p(ptr<const uint8_t>(a[7])), gs13(ptr<const float>(a[8])), gs2(ptr<const float>(a[9])),
        normw(ptr<const float>(a[10])), ctr(ptr<int>(a[11])), meta(ptr<int>(a[12])),
        inter(ptr<__nv_bfloat16>(a[13])), y(ptr<__nv_bfloat16>(a[14])), out(ptr<__nv_bfloat16>(a[15])),
        wsp(ptr<float4>(a[16])), xin(ptr<__nv_bfloat16>(a[17])), stream(ptr<CUstream_st>(a[18])) {}
  int m, lo;
  const __nv_bfloat16* x; const int* ids; const float* tw; const uint8_t* w13p; const uint8_t* w2p;
  const float* gs13; const float* gs2; const float* normw; int* ctr; int* meta;
  __nv_bfloat16* inter; __nv_bfloat16* y; __nv_bfloat16* out; float4* wsp; __nv_bfloat16* xin;
  cudaStream_t stream;
};
constexpr int META_INTS = 196 + RDY_INTS;  // meta's ints before pairs

// Route, then both GEMMs of a bs > 1 call in staged_gemm_kernel; the grid covers the most units either GEMM's
// split rule can produce, and the CTAs past this call's units exit at once.
template <int NT, int WARPS, int KS, int ST, int NTH = 0, int STH = 2, int TAIL = 0, int TS = 2>
int launch_staged(const StagedCall& c) {
  static_assert(WARPS == 4 && (KS == 1 || KS == 2 || KS == 4 || KS == 8), "one warpgroup per CTA, K splits of 1-8");
  static_assert(NTH == 0 || KS == 1, "hot chunks run unsplit");
  // SCOMP bodies keep KTAB past their ring and prs.
  constexpr int SX = SCOMP ? KTAB_OFF + KTAB_BYTES : 0;
  constexpr int SMEM = std::max(std::max(ST * WgLayout<NT>::STAGE + std::max(NT * 4, SX),
                                         NTH > 0 ? STH * WgLayout<NTH>::STAGE + std::max(NTH * 4, SX) : 0),
                                NT == 48 ? 67584 + std::max(32, SX) : 0);  // the 3-stage KPAIR body, 67584 B of ring
  auto kern = staged_gemm_kernel<NT, ST, KS, NTH, STH, TAIL, TS>;
  static int slots = 0;
  if (!slots) {
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int dev, sms, per_sm;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 128, SMEM));
    slots = sms * per_sm;
  }
  // Upper bound on (expert, chunk) items: each of the 32 experts has at most m tokens, 8m in total.
  const int m = c.m, npairs = 8 * m;
  const int max_chunks = std::min(32 * ((m + NT - 1) / NT), (8 * m + NT - 1) / NT + 32);
  int grid = 0;
  for (int t = 1; t <= max_chunks; ++t)
    grid = std::max(grid, 64 * t * pick_split(64 * t, slots, KS, false) + 32 * t * staged_split2<NT>(t, slots, KS));
  grid += (TS - 1) * TAIL;
  // Rows with hot chunks run unsplit, the plan route_kernel can count. W13 reads X in the LPS column order, which
  // route's extra CTAs write to xin.
  const int xchunks = m * (K / 8);
  int *counts = c.meta, *offsets = c.meta + 32, *rdy = c.meta + 64, *units = rdy + RDY_INTS, *pairs = c.meta + META_INTS;
  route_kernel<(NTH > 0 ? NT : 0), NTH, TAIL, TS><<<1 + (xchunks + 1023) / 1024, 1024, 0, c.stream>>>(
      c.ids, npairs, c.lo, counts, offsets, pairs, rdy, units, slots, c.x, c.xin, xchunks);
  CK(cudaGetLastError());
  CK(launch(kern, dim3(grid), dim3(128), SMEM, c.stream, c.w13p, c.w2p, c.xin, c.inter, c.y, counts, offsets, pairs,
            c.gs13, c.gs2, slots, c.ctr, c.wsp, rdy, units));
  return 0;
}

// bs 1 GEMM over every resident CTA slot. CAP > 1 pads shared memory so at most CAP CTAs fit per
// SM and caps registers for that many. GRID > 0: the instance with that constant grid runs when the resident grid
// equals GRID (an MPS share, a green context or another GPU can make it differ), the run-time-grid one otherwise.
template <int CAP, int KS, int ST, bool GATED, int GRID = 0>
int launch_bs1(const uint8_t* wpack, const __nv_bfloat16* X, const int* ids, int lo, const float* gscale,
               __nv_bfloat16* out, cudaStream_t stream) {
  constexpr int SMEM0 = ST * KS * (2 * GROUP + 256) + KS * 32 * 4;
  constexpr int SMEM = CAP > 1 && SMEM0 < 233472 / CAP - 1024 ? 233472 / CAP - 1024 : SMEM0;
  constexpr int MINB = CAP > 1 ? CAP : 1;
  static auto kern = bs1_gemm_kernel<KS, ST, GATED, MINB>;
  static int resident = 0;
  if (!resident) {
    auto run_time = bs1_gemm_kernel<KS, ST, GATED, MINB>, fixed = bs1_gemm_kernel<KS, ST, GATED, MINB, GRID>;
    int dev, sms, per_sm, per_sm_fixed = 0;
    CK(cudaFuncSetAttribute(run_time, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, run_time, 32 * KS, SMEM));
    const int r = sms * per_sm;
    if (GATED && r < W13_SHIFT) return -1;  // gemm13's grid must cover W13_SHIFT
    if (GRID > 0 && r == GRID) {
      CK(cudaFuncSetAttribute(fixed, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_fixed, fixed, 32 * KS, SMEM));
    }
    kern = sms * per_sm_fixed == GRID ? fixed : run_time;
    resident = r;
  }
  CK(launch(kern, dim3(resident), dim3(32 * KS), SMEM, stream, wpack, X, ids, lo, gscale, out));
  return 0;
}
}  // namespace
"""

# A module's entry point: op 0 answers a query, op 1 launches a call (see _staged_forward and _bs1_forward).
STAGED_ENTRY = r"""
// op 0: meta's ints before pairs (a[0] = 0) or wsp's floats (a[0] = 1). op 1: one bs > 1 call of row a[0], a
// GEMM_CONFIGS index (StagedCall); route, the staged GEMMs, then finalize.
int entry(int op, const long long* a, int n) {
  if (op == 0) return a[0] == 0 ? META_INTS : 2 * WSP_GEMM * 4;
  if (op != 1 || n != 19) return -2;
  const StagedCall c(a);
  int r;
  switch (a[0]) {
@DISPATCH_STAGED@
    default: return -3;
  }
  if (r) return r;
  CK(launch(finalize_kernel<false, true>, dim3(c.m), dim3(256), 0, c.stream, c.y, c.ids, c.tw, c.normw, c.lo, 1e-8f, c.out));
  return 0;
}
"""

BS1_ENTRY = r"""
// op 1: one bs 1 call, W13 and W2 as bs1_gemm_kernel on constant grids of SMs x CAP CTAs when they are resident, then
// finalize with its code warm-up; inter and y have one row per top-k slot.
// a = {lo, x, ids, tw, w13p, w2p, gs13, gs2, normw, inter, y, out, stream}.
int entry(int op, const long long* a, int n) {
  if (op != 1 || n != 13) return -2;
  const int lo = static_cast<int>(a[0]);
  const auto x = ptr<const __nv_bfloat16>(a[1]);
  const auto ids = ptr<const int>(a[2]);
  const auto inter = ptr<__nv_bfloat16>(a[9]), y = ptr<__nv_bfloat16>(a[10]);
  const auto stream = ptr<CUstream_st>(a[12]);
  if (const int r = launch_bs1<@W13@, true, @G13@>(ptr<const uint8_t>(a[4]), x, ids, lo, ptr<const float>(a[6]), inter, stream))
    return r;
  if (const int r = launch_bs1<@W2@, false, @G2@>(ptr<const uint8_t>(a[5]), inter, ids, lo, ptr<const float>(a[7]), y, stream))
    return r;
  CK(launch(finalize_kernel<true>, dim3(1), dim3(256), 0, stream, y, ids, ptr<const float>(a[3]), ptr<const float>(a[8]), lo,
            1e-8f, ptr<__nv_bfloat16>(a[11])));
  return 0;
}
"""

# Every module's C++ side: Python.h only (no torch, no pybind11), so it compiles in a fraction of a second.
# call(op, *ints) runs the module's entry() with the GIL released and returns its int.
BIND_CPP = r"""
#include <Python.h>

int entry(int op, const long long* a, int n);

static PyObject* call(PyObject*, PyObject* args) {
  const Py_ssize_t n = PyTuple_GET_SIZE(args);
  long long a[33];
  if (n < 1 || n > 33) {
    PyErr_SetString(PyExc_TypeError, "call(op, *ints) takes 1 to 33 integers");
    return nullptr;
  }
  for (Py_ssize_t i = 0; i < n; ++i) a[i] = PyLong_AsLongLong(PyTuple_GET_ITEM(args, i));
  if (PyErr_Occurred()) return nullptr;
  int r;
  Py_BEGIN_ALLOW_THREADS
  r = entry(static_cast<int>(a[0]), a + 1, static_cast<int>(n - 1));
  Py_END_ALLOW_THREADS
  return PyLong_FromLong(r);
}

static PyMethodDef methods[] = {{"call", call, METH_VARARGS, "call(op, *ints) -> int"}, {nullptr, nullptr, 0, nullptr}};
#define MOE_CAT_(a, b) a##b
#define MOE_CAT(a, b) MOE_CAT_(a, b)
#define MOE_STR_(a) #a
#define MOE_STR(a) MOE_STR_(a)
static PyModuleDef module = {PyModuleDef_HEAD_INIT, MOE_STR(TORCH_EXTENSION_NAME), nullptr, -1, methods};
PyMODINIT_FUNC MOE_CAT(PyInit_, TORCH_EXTENSION_NAME)(void) { return PyModule_Create(&module); }
"""

# Negative codes of the modules' host functions.
_ERRORS = {-1: "bs 1 gemm13 grid below W13_SHIFT", -2: "bad call", -3: "unsupported config",
           -1000: "cuTensorMapEncodeTiled failed", -1001: "moe_bs8_kernel: the grid does not fit on the device at once"}


def _check(rc, what):
    if rc:
        raise RuntimeError(f"{what}: " + (f"CUDA error {rc}" if rc > 0 else _ERRORS.get(rc, f"error {rc}")))


def _wgmma_specs(max_nf):
    """wgmma_rs<NF> for NF = 1..max_nf: m64n(8 NF)k16, f32 += bf16 registers x bf16 smem (K-major)."""
    specs = []
    for nf in range(1, max_nf + 1):
        nd = 4 * nf
        d = ",".join(f"%{i}" for i in range(nd))
        a = ",".join(f"%{nd + i}" for i in range(4))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
        specs.append(
            f"template <>\n__device__ __forceinline__ void wgmma_rs<{nf}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{8 * nf}k16.f32.bf16.bf16 {{{d}}}, {{{a}}}, %{nd + 4}, 1, 1, 1, 0;\\n"\n'
            f'               : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}}')
    return "\n".join(specs)


def _load(name, cuda, flags):
    """One torch-free load_inline module: no torch headers in either source (no_implicit_headers), so it builds in
    seconds, against about 80 s with torch/extension.h. Named by its sources, so a changed source never loads a stale
    build."""
    from torch.utils.cpp_extension import load_inline

    tag = hashlib.sha1("\0".join((BIND_CPP, cuda, *flags)).encode()).hexdigest()[:10]
    return load_inline(name=f"{name}_{tag}", cpp_sources=BIND_CPP, cuda_sources=cuda, extra_cuda_cflags=flags,
                       no_implicit_headers=True, verbose=False)


# One module per group of CONFIG_BY_BS rows, by bs upper bound: bs 1, the bs 2-8 fallback and bs 9-32 rows, bs > 32.
# Each instantiates only its rows' kernels. bs 2-8 normally run moe_bs8_kernel's own module (_bs8_ext).
MODULES = {"muse_moe_bs1": (1,), "muse_moe_bs32": (8, 16, 32), "muse_moe_big": (128, 1 << 30)}
# wgmma needs the arch-specific sm_90a target. An explicit -gencode also stops torch from adding the arch flags it
# would otherwise derive from TORCH_CUDA_ARCH_LIST or the device.
CUDA_FLAGS = ["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"]
_EXT = None
# Diagnostic arm OKC_MOE_SCMODE: 0 keeps _pack_matrix's bytes (and the PRMT scale decode), 1 = _pack_scomp's 5-bit scales.
_SC_MODE = int(os.environ.get("OKC_MOE_SCMODE", "1"))


def _module_src(limits, scomp=True):
    rows = [cs for limit, *cs in CONFIG_BY_BS if limit in limits]
    max_nf = max(max([nt, *hot[:1]]) // 8 for nt, w, ks, st, kind, *hot in GEMM_CONFIGS)
    src = CUDA_SRC.replace("@WGMMA@", _wgmma_specs(max_nf)).replace(
        "USE_MMA_TAIL = true;", f"USE_MMA_TAIL = {str(_USE_MMA_TAIL).lower()};").replace(
        "constexpr bool SCOMP = true;", f"constexpr bool SCOMP = {str(bool(scomp)).lower()};")
    if rows[0][0][4] == 3:
        (c13, c2), = rows
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        return (src + BS1_ENTRY.replace("@W13@", ", ".join(map(str, c13[1:4]))).replace("@W2@", ", ".join(map(str, c2[1:4])))
                .replace("@G13@", str(sms * c13[1])).replace("@G2@", str(sms * c2[1])))
    assert all(c13[4] == 5 and c13 == c2 for c13, c2 in rows), "rows past bs 1 run the staged kernel"
    uniq = tuple(dict.fromkeys(c13 for c13, _ in rows))
    cases = "\n".join(
        f"    case {GEMM_CONFIGS.index(c13)}: r = launch_staged<{nt}, {w}, {ks}, {st}{''.join(f', {h}' for h in hot)}>(c); break;"
        for c13 in uniq for nt, w, ks, st, kind, *hot in (c13,))
    return src + STAGED_ENTRY.replace("@DISPATCH_STAGED@", cases)


# Modules that stream _pack_scomp's 5-bit scales when prepare() could pack them: bs 2-32. The bs 1 kernel (issue-bound
# W2 and four scattered pieces per warp copy: x0.964) and the bs > 32 rows (not bandwidth-bound: x0.992-0.995) keep
# _pack_matrix's bytes.
SCOMP_MODULES = ("muse_moe_bs32",)


def _ext(scomp=True):
    """MODULES' modules by CONFIG_BY_BS row limit, built once per process for the weight format (scomp: _pack_scomp)."""
    global _EXT
    if _EXT is None:
        _EXT = {}
    if scomp not in _EXT:
        mods = {name: _load(name, _module_src(limits, scomp and name in SCOMP_MODULES), CUDA_FLAGS)
                for name, limits in MODULES.items()}
        _EXT[scomp] = {limit: mods[name] for name, limits in MODULES.items() for limit in limits}
    return _EXT[scomp]


# bs 2 to BS8_MAX run moe_bs8_kernel when prepare() finds every CTA of its grid resident at once; otherwise, and at
# every other bs, CONFIG_BY_BS's rows run.
BS8_MAX = 8

BS8_SRC = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
constexpr int D = 4096;
constexpr int NCW = 8;                     // consumer warps per CTA; each owns K / NCW of every tile
constexpr int NSLOT = 4;                    // shared-memory reduction slots, one reducer warp each
constexpr int NWORK = (NCW + NSLOT) * 32;  // consumer warps and one reducer warp per reduction slot
constexpr int NTHREADS = NWORK + 32;       // plus the signaller warp
constexpr int KBW = 64 / NCW;
// A tile is one m16 group of prepare()'s packed weights over the full K: its 32 k-stage chunks of 1024 code bytes and
// 128 scale bytes, which lie 9216 B apart there (_pack_matrix) and side by side in a ring stage. One TMA copy moves
// it (weight_map).
constexpr int CHUNK = 1152;
constexpr int TILE_BYTES = 32 * CHUNK;
// SCOMP8: prepare()'s tiles carry 5-bit scales (_pack_scomp8): 35456 B (277 whole 128 B lines) = the 32 chunks' codes
// (32 KB), per consumer warp and lane a uint2 A and a u16 G (its 4 k-stages' 16 scale offsets, as _pack_scomp's pair
// words), and the 32 chunks' K words. One bulk copy moves a tile into a TILE_BYTES ring stage.
constexpr bool SCOMP8 = false;
constexpr int TILE_COPY = SCOMP8 ? 35456 : TILE_BYTES;
constexpr int NSTAGE = 4;
constexpr int TILES13 = 2 * D / 16;
constexpr int ITEMS13 = TILES13 / 2;       // a W13 item is a gate group and the up group of the same inter columns
constexpr int TILES2 = D / 16;
constexpr int NLOCAL = 32;
// Last expert slots of the phase-1 order, placed at the end of every CTA's phase-2 list. The slots before them must
// cover one gpu-scope fence (about 3 us) plus the phase-1 end spread across CTAs.
constexpr int TAIL_SLOTS = 2;
// From TN_MIN active experts on, the tail takes one slot more and phase 2 keeps NSTAGE tiles in flight. Phase 1 keeps
// NSTAGE - 1: pool A's publish fence waits behind the SM's copies in flight, and one fewer moves it about 2 us
// earlier (x1.020-1.028 at bs 8 against 4 in flight throughout).
constexpr int TN_MIN = 7;
constexpr int NRED = 2 * NSLOT;            // reduction slots; reducer r owns slots 2 r and 2 r + 1
constexpr int RED_BYTES = NRED * NCW * 32 * 16;
constexpr int SMEM_BYTES = NSTAGE * TILE_BYTES + RED_BYTES + (NSTAGE + 2 * NRED + 4) * 8;

// sync: [0, 2) the grid barrier's 64-bit arrival count, G per call; [32, 64) per-slot W13 tiles published this call
// (CTA 0 resets them after the grid barrier). gs13 / gs2 / normw are main's state: gs * 128 and 1 + post_norm_w, FP32.
struct Params {
  CUtensorMap w13m, w2m;  // prepare()'s w13p and w2p, see weight_map
  const uint8_t* w13r; const uint8_t* w2r;  // SCOMP8: the same tiles, plain addresses for the bulk copies
  const __nv_bfloat16* x; const int* ids; const float* tw;
  const float* gs13; const float* gs2; const float* normw;
  __nv_bfloat16* inter; float* ybuf; float* ssq; unsigned* sync;
  __nv_bfloat16* out; int bs; int local_start; int local_count;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n B8_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra B8_WAIT;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_relaxed_add(unsigned* p, unsigned v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void work_sync() {
  asm volatile("bar.sync 1, %0;" :: "r"(NWORK) : "memory");
}
// Tiles b, b + G, b + 2G, ... below x: CTA b's share of a round-robin deal of x tiles.
__device__ __forceinline__ int rr_count(int x, int b, int G) {
  return x > b ? (x - b + G - 1) / G : 0;
}
__device__ __forceinline__ void bulk_copy(uint32_t dst, const void* src, int bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, int c1, int c2, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(m)), "r"(0), "r"(c1), "r"(c2), "r"(bar), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 8 codes -> the 4 bf16x2 A registers of one k-step, each value = e2m1 * 2^-126: an E2M1 code
// whose (m, e0, e1, s) bits sit at bf16 bits (6, 7, 8, 15) reads as that (bf16 subnormal for
// 0.5). Three outputs are shifted copies of mask P; the fourth gathers the 8 leftover bits.
// Shifts and LOP3 only: PRMT issues at a quarter of the LOP3 rate on sm_90.
__device__ __forceinline__ void unpack8(uint32_t q, uint32_t (&o)[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  o[0] = q & P;
  o[1] = (q << 4) & P;
  o[2] = __funnelshift_r(q, q, 6) & P;
  o[3] = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
}
// Both rows' scales of one 16-k group as bf16x2 {row g, row g + 8} of scale * 2^119, from the E5M3 bytes of
// fp16(scale * 2^7): one prmt zero-extends the byte pair, one IMAD moves each byte to bits 4-11 of its half and
// adds the exponent offset (15 + gridDim.y keeps it an IMAD on the FMA pipe, not an ALU LEA).
__device__ __forceinline__ uint32_t scale_word(uint32_t w, int odd) {
  return __byte_perm(w, 0, 0x4040 + odd * 0x202 + 0x100) * (15u + gridDim.y) + 0x70007000u;
}
// SCOMP8: four scale words from 5-bit offsets, as scomp_words in CUDA_SRC (see _pack_scomp).
__device__ __forceinline__ uint4 scomp_words(uint32_t a, uint32_t gb, uint2 kw) {
  const uint32_t m16 = 15u + gridDim.y;
  const uint32_t t3 = ((gb * (gridDim.y * 0x1001u)) & 0x000F000Fu) | ((a >> 11) & 0x00100010u);
  return make_uint4((a & 0x001F001Fu) * m16 + kw.x, ((a >> 5) & 0x001F001Fu) * m16 + kw.x,
                    ((a >> 10) & 0x001F001Fu) * m16 + kw.y, t3 * m16 + kw.y);
}
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {l, l};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t x, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 b;\nmov.b32 {l, h}, %2;\nmov.b32 b, {h, h};\nmul.rn.bf16x2 %0, %1, b;\n}\n"
      : "=r"(d) : "r"(x), "r"(s));
  return d;
}

// The count only grows, G per call, so no CTA resets it (it wraps after 2^64 / G calls; a 32-bit count would break
// after 2^32 / G, as 2^32 is no multiple of G). bar.sync orders the CTA's writes before thread 0's release; the acquire
// orders the reads after.
__device__ __forceinline__ void grid_barrier(unsigned long long* ctr) {
  work_sync();
  if (threadIdx.x == 0) {
    const unsigned long long g = gridDim.x;
    unsigned long long old, v;
    asm volatile("atom.add.release.gpu.global.u64 %0, [%1], 1;" : "=l"(old) : "l"(ctr) : "memory");
    const unsigned long long target = (old / g + 1) * g;
    do {
      asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ctr) : "memory");
    } while (v < target);
  }
  work_sync();
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ int lps_k(int p) {
  return ((p >> 1) & 3) << 5 | ((p >> 4) & 7) << 2 | ((p >> 3) & 1) << 1 | (p & 1);
}
// Where inter column j goes in inter's row: lane t's 16 columns 128 kt + 32 t + 16 h + [0, 16) of W2's LPS order land
// at 128 kt + 64 h + 16 t + [0, 16), so each W2 B load of a lane is one 32 B run and a warp's loads one 128 B line.
__device__ __forceinline__ int inter_pos(int j) {
  return (j & ~127) | ((j >> 4) & 1) << 6 | ((j >> 5) & 3) << 4 | (j & 15);
}

// One tile: this warp's K / NCW slice (k-stages 4 w to 4 w + 3), all 8 token columns, two accumulator chains. Each
// k-stage chunk holds lane L's A words of k half h at h * 512 + 16 L and its scale word at 1024 + 4 L (_pack_matrix).
// One ldmatrix gives each lane its scale word of all four k-stages: matrix j is k-stage 4 w + j's 128 scale bytes,
// and lane 4 g + t receives row g's word t, the lane's own.
__device__ __forceinline__ void tile_mma(const uint8_t* stage, int w, int lane, const uint32_t (&breg)[KBW][8],
                                         float (&acc)[4]) {
  constexpr int CS = SCOMP8 ? 1024 : CHUNK;  // k-stage stride of the codes
  const uint8_t* wq = stage + 4 * w * CS + lane * 16;
  uint32_t sc[4], sw8[KBW];
  if constexpr (SCOMP8) {
    // Word kb = 2 (k-stage 4 w + j) + odd: words 0-3 from A.x and G's low byte, 4-7 from A.y and its high byte.
    const uint2 av = *reinterpret_cast<const uint2*>(stage + 32768 + w * 256 + lane * 8);
    const uint32_t gv = *reinterpret_cast<const uint16_t*>(stage + 34816 + w * 64 + lane * 2);
    const uint4 kv = *reinterpret_cast<const uint4*>(stage + 35328 + w * 16);
    const uint4 s0 = scomp_words(av.x, gv & 0xFFu, make_uint2(kv.x, kv.y));
    const uint4 s1 = scomp_words(av.y, gv >> 8, make_uint2(kv.z, kv.w));
    sw8[0] = s0.x; sw8[1] = s0.y; sw8[2] = s0.z; sw8[3] = s0.w;
    sw8[4] = s1.x; sw8[5] = s1.y; sw8[6] = s1.z; sw8[7] = s1.w;
  } else {
    ldmatrix_x4(sc, smem_u32(stage + (4 * w + (lane >> 3)) * CHUNK + 1024 + (lane & 7) * 16));
  }
  float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < KBW; ++kb) {
    const uint4 q = *reinterpret_cast<const uint4*>(wq + (kb >> 1) * CS + (kb & 1) * 512);
    const uint32_t sw = SCOMP8 ? sw8[kb] : scale_word(sc[kb >> 1], kb & 1);
    const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      uint32_t a[4];
      unpack8(qq[jj], a);
      a[0] = bmul2_lo(a[0], sw); a[1] = bmul2_hi(a[1], sw);
      a[2] = bmul2_lo(a[2], sw); a[3] = bmul2_hi(a[3], sw);
      if (jj & 1) mma16816(a1, a, breg[kb][2 * jj], breg[kb][2 * jj + 1]);
      else        mma16816(a0, a, breg[kb][2 * jj], breg[kb][2 * jj + 1]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i] = a0[i] + a1[i];
}

// B fragments for this lane: token g's columns of the warp's k-blocks kb in the weights' LPS order, lane t's being
// k = 128 (4 w + kb / 2) + 32 t + 16 (kb % 2) + [0, 16). inter (X = false) is stored at inter_pos, so a lane reads
// 64 kb + 16 t + [0, 16) of its row there. x (X = true) is in natural order: each load touches two 128 B lines per row
// and every CTA loads the same rows at once, so the loads go through L1 and each pair makes one L2 request per line.
// inter is written by other CTAs during the call, so its loads stay L2-only.
template <bool X>
__device__ __forceinline__ void load_b(const __nv_bfloat16* row, bool valid, int w, int t, uint32_t (&breg)[KBW][8]) {
#pragma unroll
  for (int kb = 0; kb < KBW; ++kb) {
    uint4 lo = make_uint4(0, 0, 0, 0), hi = lo;
    if (valid) {
      if constexpr (X) {
        const uint4* p = reinterpret_cast<const uint4*>(row + 128 * (4 * w + (kb >> 1)) + 32 * t + 16 * (kb & 1));
        lo = __ldca(p); hi = __ldca(p + 1);
      } else {
        const uint4* p = reinterpret_cast<const uint4*>(row + 64 * (w * KBW + kb) + 16 * t);
        lo = __ldcg(p); hi = __ldcg(p + 1);
      }
    }
    breg[kb][0] = lo.x; breg[kb][1] = lo.y; breg[kb][2] = lo.z; breg[kb][3] = lo.w;
    breg[kb][4] = hi.x; breg[kb][5] = hi.y; breg[kb][6] = hi.z; breg[kb][7] = hi.w;
  }
}

template <int GRID = 0>
__global__ void __launch_bounds__(NTHREADS, 1) moe_bs8_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ uint32_t s_mask;
  __shared__ int s_slot_exp[32];
  __shared__ int s_rslot[8][8];
  __shared__ float s_rw[8][8];
  __shared__ float s_ssq[32 * 8];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t bar_full = smem_u32(smem + NSTAGE * TILE_BYTES + RED_BYTES);
  const uint32_t red_full = bar_full + NSTAGE * 8;
  const uint32_t red_empty = red_full + NRED * 8;
  // Pool A is the slots [0, nact - TAIL), pool B the last TAIL. pub_*: this CTA's W13 tiles of the
  // pool are stored (one arrival per reducer); rdy_*: every CTA's W13 tiles of this CTA's phase-2
  // slots in the pool are published (the signaller's arrival). An mbarrier.init waits behind the
  // TMA copies in flight, so all of them happen here, before the first copy, and there are only four.
  const uint32_t pub_a = red_empty + NRED * 8, pub_b = pub_a + 8, rdy_a = pub_a + 16, rdy_b = pub_a + 24;
  float4* red = reinterpret_cast<float4*>(smem + NSTAGE * TILE_BYTES);
  unsigned* done13 = p.sync + 32;
  const int G = GRID > 0 ? GRID : gridDim.x, b = blockIdx.x;
  // A lane's two routes (rows lane / 8 and lane / 8 + 4 of ids): its local expert bit and slot weight.
  auto routes = [&](int (&e)[2], float (&w)[2]) {
    uint32_t m = 0u;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = lane + 32 * j;
      const bool in = (i >> 3) < p.bs;
      e[j] = in ? p.ids[i] - p.local_start : -1;
      w[j] = in ? p.tw[i] : 0.f;
      if (e[j] < 0 || e[j] >= p.local_count) e[j] = -1;
      else m |= 1u << e[j];
    }
    return __reduce_or_sync(0xffffffffu, m);
  };
  if (warp == NCW + NSLOT) {
    // The signaller has nothing to do before its first publish: it starts the L2 fill of this CTA's first W13 tile
    // (the lowest active expert's item b), so the reducer's first copy finds it on the way.
    int e[2];
    float w[2];
    const uint32_t m = routes(e, w);
    if constexpr (SCOMP8) {
      if (lane == 0 && m && b < ITEMS13) {
        const int ti = ((__ffs(m) - 1) * 64 + (b >> 2)) * 8 + 2 * (b & 3);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.w13r + static_cast<size_t>(ti) * TILE_COPY),
                     "r"(TILE_COPY) : "memory");
      }
    } else if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&p.w13m)) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&p.w2m)) : "memory");
    }
  } else if (warp == 0) {
    // The routing tables from one OR-reduction over the 64 routes, ready at the one CTA barrier below.
    int e[2];
    float w[2];
    const uint32_t m = routes(e, w);
    if (lane == 0) s_mask = m;
    if ((m >> lane) & 1u) s_slot_exp[__popc(m & ((1u << lane) - 1u))] = lane;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = lane + 32 * j;
      s_rslot[i >> 3][i & 7] = e[j] >= 0 ? __popc(m & ((1u << e[j]) - 1u)) : -1;
      s_rw[i >> 3][i & 7] = w[j];
    }
  } else if (warp == 1) {
    // One mbarrier per lane: ring stages, then reduction full / empty, then the four pool barriers.
    if (lane == 0 && (smem_u32(smem) & 127u)) __trap();  // TMA destinations need 128 B alignment
    if (lane < NSTAGE) mbar_init(bar_full + 8 * lane, 1);
    else if (lane < NSTAGE + NRED) mbar_init(red_full + 8 * (lane - NSTAGE), NCW);
    else if (lane < NSTAGE + 2 * NRED) mbar_init(red_empty + 8 * (lane - NSTAGE - NRED), 1);
    else if (lane < NSTAGE + 2 * NRED + 4) mbar_init(pub_a + 8 * (lane - NSTAGE - 2 * NRED), lane < NSTAGE + 2 * NRED + 2 ? NSLOT : 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < 256) s_ssq[tid] = 0.f;
  // Ordered before every CTA's ssq atomics: those follow a slot-ready wait, which follows CTA 0's publish.
  if (b == 0 && tid < 256) p.ssq[tid] = 0.f;
  __syncthreads();
  const uint32_t mask = s_mask;

  const int nact = __popc(mask);
  if (nact == 0) {
    if (warp < NCW)
      for (int it = b * (NCW * 32) + tid; it < p.bs * (D / 8); it += G * NCW * 32)
        *reinterpret_cast<uint4*>(p.out + static_cast<size_t>(it) * 8) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  // Phase 1 deals W13 items round-robin; this CTA's item i is its tiles 2 i (gate group) and 2 i + 1 (up group).
  const int nt1 = 2 * rr_count(nact * ITEMS13, b, G);
  // Phase 2 list: [loA, loA + nA) of the slots [0, nact - TAIL), then [loB, loB + n2 - nA) of the
  // last TAIL slots, whose W13 tiles complete last. idx2(j) is the j-th W2 tile (slot * TILES2 + T).
  const int tail = min(nact, max(2, nact / 2)), tA = (nact - tail) * TILES2, tB = tail * TILES2;
  // Pool A's W2 tiles go so that CTAs below c hold c / G of all tiles in total: the pool-A start of CTA c is its share
  // of every tile, minus the phase-1 tiles of CTAs below c (round-robin items, two tiles each) and their pool-B share.
  // With at least 5 pool-A tiles per CTA every CTA's share is positive; below that, the even deal.
  const int n13 = nact * ITEMS13, ntot = 2 * n13 + tA + tB;
  auto start_a = [&](int c) { return ntot * c / G - 2 * ((n13 / G) * c + min(c, n13 % G)) - tB * c / G; };
  const bool bal = tA >= 5 * G;
  const int loA = bal ? start_a(b) : tA * b / G, nA = (bal ? start_a(b + 1) : tA * (b + 1) / G) - loA;
  const int loB = tA + tB * b / G, n2 = nA + tA + tB * (b + 1) / G - loB;
  const int nt = nt1 + n2;
  auto idx2 = [&](int j) { return j < nA ? loA + j : loB + (j - nA); };
  // The deal is slot-major, so this CTA's pool-A W13 tiles are its first nt1A.
  const int sA = nact - tail, nt1A = 2 * rr_count(ITEMS13 * sA, b, G);

  if (warp == NCW + NSLOT) {
    auto count = [&](int s) { return 2 * (rr_count(ITEMS13 * (s + 1), b, G) - rr_count(ITEMS13 * s, b, G)); };
    // A gpu-scope fence waits behind the SM's TMA loads in flight, microseconds while the stream
    // is busy. So this CTA publishes all of its tiles of pool A with one fence, then pool B with
    // another, and marks each pool ready once all G CTAs have published this CTA's phase-2 slots
    // in it. Publishing never waits on other CTAs, and the cooperative launch keeps every CTA
    // resident.
    if (lane == 0) {
      auto publish = [&](uint32_t pub, int s0, int s1) {
        if (s0 >= s1) return;
        mbar_wait(pub, 0);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        for (int s = s0; s < s1; ++s) red_relaxed_add(done13 + s, count(s));
      };
      auto ready = [&](uint32_t rdy, int lo, int n) {
        if (n == 0) return;
        for (int s = lo / TILES2; s <= (lo + n - 1) / TILES2; ++s) {
          while (ld_acquire(done13 + s) < (unsigned)TILES13) {
          }
        }
        mbar_arrive(rdy);
      };
      publish(pub_a, 0, sA);
      ready(rdy_a, loA, nA);
      publish(pub_b, sA, nact);
      ready(rdy_b, loB, n2 - nA);
    }
    return;
  }

  // Tile tl counts this CTA's phase-1 tiles, then its phase-2 tiles. It uses ring stage tl % NSTAGE
  // and reduction slot tl % NRED.
  auto put = [&](int tl, const float (&acc)[4]) {
    const int r = tl % NRED;
    mbar_wait(red_empty + 8 * r, ((tl / NRED) & 1) ^ 1);
    red[(r * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncwarp();
    if (lane == 0) mbar_arrive(red_full + 8 * r);
  };
  auto take = [&](int tl) {
    const int r = tl % NRED;
    mbar_wait(red_full + 8 * r, (tl / NRED) & 1);
    float4 v = red[(r * NCW) * 32 + lane], v1 = red[(r * NCW + 1) * 32 + lane];
#pragma unroll
    for (int j = 2; j < NCW; j += 2) {
      const float4 u = red[(r * NCW + j) * 32 + lane], u1 = red[(r * NCW + j + 1) * 32 + lane];
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      v1.x += u1.x; v1.y += u1.y; v1.z += u1.z; v1.w += u1.w;
    }
    v.x += v1.x; v.y += v1.y; v.z += v1.z; v.w += v1.w;
    __syncwarp();
    if (lane == 0) mbar_arrive(red_empty + 8 * r);
    return v;
  };
  // W13 item idx is m16 groups 2 w (gate) and 2 w + 1 (up) of main's row tile c (idx % ITEMS13 = 4 c + w): their
  // rows g and g + 8 are inter columns j and j + 1, j = 128 (c / 2) + lps_k(64 (c % 2) + 16 w + 2 g) (_row_orders).
  auto epi13 = [&](int i, const float4 vg, const float4 vu) {
    const int idx = b + i * G, slot = idx / ITEMS13, cw = idx % ITEMS13, e = s_slot_exp[slot];
    const float gs = p.gs13[e];
    auto act = [&](float gate, float up) {
      gate *= gs;
      return gate / (1.f + __expf(-gate)) * (up * gs);
    };
    __nv_bfloat16* o = p.inter + (size_t)(slot * 8 + 2 * t) * D + 16 * cw + 2 * g;
    *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(act(vg.x, vu.x), act(vg.z, vu.z));
    *reinterpret_cast<__nv_bfloat162*>(o + D) = __floats2bfloat162_rn(act(vg.y, vu.y), act(vg.w, vu.w));
  };
  // W2 tile T is m16 group T % 8 = 2 w + mf of main's row tile c = T / 8: rows g and g + 8 are y columns
  // n0 = 128 c + 32 w + 4 g + mf and n0 + 2 (_row_orders).
  auto epi2 = [&](int tl, const float4 v) {
    const int idx = idx2(tl - nt1), slot = idx / TILES2, T = idx % TILES2, e = s_slot_exp[slot];
    const float gs = p.gs2[e];
    const int n0 = 128 * (T >> 3) + 32 * ((T >> 1) & 3) + 4 * g + (T & 1), n1 = n0 + 2;
    const float s0 = gs * p.normw[n0], s1 = gs * p.normw[n1];
    const float y00 = v.x * s0, y01 = v.y * s0, y10 = v.z * s1, y11 = v.w * s1;
    float* yb = p.ybuf + (size_t)(slot * 8 + 2 * t) * D;
    yb[n0] = y00; yb[D + n0] = y01; yb[n1] = y10; yb[D + n1] = y11;
    float q0 = y00 * y00 + y10 * y10, q1 = y01 * y01 + y11 * y11;
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      q0 += __shfl_xor_sync(0xffffffffu, q0, o);
      q1 += __shfl_xor_sync(0xffffffffu, q1, o);
    }
    if (g == 0) { atomicAdd(&s_ssq[slot * 8 + 2 * t], q0); atomicAdd(&s_ssq[slot * 8 + 2 * t + 1], q1); }
  };

  if (warp >= NCW) {
    // Reducer r (warp NCW + r, so one per scheduler) owns reduction slots 2 r and 2 r + 1: it takes the W13 items
    // i = r (mod NSLOT), both tiles of each, and the W2 tiles in its slots, refills each tile's ring stage and runs
    // the epilogues.
    const int r = warp - NCW;
    // Tiles in flight in phase 2. One more than phase 1's only when pool A's tiles cover pool B's publish,
    // whose fence waits behind this SM's copies in flight.
    const int d2 = NSTAGE - 1;
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    auto issue = [&](int tl) {
      if (lane != 0 || tl >= nt) return;
      const int s = tl % NSTAGE;
      const uint32_t dst = smem_u32(smem + s * TILE_BYTES), bar = bar_full + 8 * s;
      mbar_expect_tx(bar, TILE_COPY);
      if (tl < nt1) {
        const int idx = b + (tl >> 1) * G, cw = idx % ITEMS13;
        const int ti = (s_slot_exp[idx / ITEMS13] * 64 + (cw >> 2)) * 8 + 2 * (cw & 3) + (tl & 1);
        if constexpr (SCOMP8) bulk_copy(dst, p.w13r + static_cast<size_t>(ti) * TILE_COPY, TILE_COPY, bar, pol);
        else tma3(dst, &p.w13m, 0, ti, bar, pol);
      } else {
        const int idx = idx2(tl - nt1), T = idx % TILES2;
        const int ti = (s_slot_exp[idx / TILES2] * 32 + (T >> 3)) * 8 + (T & 7);
        if constexpr (SCOMP8) bulk_copy(dst, p.w2r + static_cast<size_t>(ti) * TILE_COPY, TILE_COPY, bar, pol);
        else tma3(dst, &p.w2m, 0, ti, bar, pol);
      }
    };
    auto published = [&](uint32_t pub) {
      __syncwarp();
      if (lane == 0) mbar_arrive(pub);
    };
    auto item = [&](int i) {
      const float4 vg = take(2 * i);
      issue(2 * i + NSTAGE - 1);
      const float4 vu = take(2 * i + 1);
      issue(2 * i + NSTAGE);
      if (2 * i + 2 == nt1 && d2 == NSTAGE) issue(nt1 + NSTAGE - 1);
      epi13(i, vg, vu);
    };
    if (r == 0)
      for (int tl = 0; tl < NSTAGE - 1; ++tl) issue(tl);
    int i = r;
    for (; 2 * i < nt1A; i += NSLOT) item(i);
    published(pub_a);
    for (; 2 * i < nt1; i += NSLOT) item(i);
    published(pub_b);
    for (int tl = nt1; tl < nt; ++tl) {
      if ((tl % NRED) >> 1 != r) continue;
      const float4 v = take(tl);
      issue(tl + d2);
      epi2(tl, v);
    }
  } else {
    uint32_t breg[KBW][8];
    load_b<true>(p.x + g * D, g < p.bs, warp, t, breg);
    for (int tl = 0; tl < nt1; ++tl) {
      const int s = tl % NSTAGE;
      mbar_wait(bar_full + 8 * s, (tl / NSTAGE) & 1);
      float acc[4];
      tile_mma(smem + s * TILE_BYTES, warp, lane, breg, acc);
      put(tl, acc);
    }
    // Phase 2 slot by slot: pool A's run [loA, loA + nA), then pool B's [loB, loB + n2 - nA), each split at slot ends.
    for (int pool = 0, tl = nt1; pool < 2; ++pool) {
      const int lo = pool ? loB : loA, hi = lo + (pool ? n2 - nA : nA);
      for (int i = lo; i < hi;) {
        const int slot = i / TILES2, end = min(hi, (slot + 1) * TILES2);
        mbar_wait(pool ? rdy_b : rdy_a, 0);
        // Only the rows of tokens routed to the slot's expert: the others load as zeros (their outputs are
        // never read). s_rslot gives the answer without a mask built at routing time.
        bool routed = false;
#pragma unroll
        for (int k = 0; k < 8; ++k) routed |= s_rslot[g][k] == slot;
        load_b<false>(p.inter + (size_t)(slot * 8 + g) * D, routed, warp, t, breg);
        for (; i < end; ++i, ++tl) {
          const int s = tl % NSTAGE;
          mbar_wait(bar_full + 8 * s, (tl / NSTAGE) & 1);
          float acc[4];
          tile_mma(smem + s * TILE_BYTES, warp, lane, breg, acc);
          put(tl, acc);
        }
      }
    }
  }
  work_sync();
  if (tid < 256 && s_ssq[tid] != 0.f) atomicAdd(&p.ssq[tid], s_ssq[tid]);

  // The finalize needs every CTA's ybuf and ssq, but only nfin CTAs to run it: one block of 8 columns per thread each.
  // The CTAs that arrive before the last nfin exit at once; the last nfin wait for the rest (the count only grows, G
  // per call, as in grid_barrier), and the first of them resets done13 once no CTA reads it any more.
  constexpr int FCOLS = 8;
  const int nfin = p.bs * (D / (FCOLS * NCW * 32));
  __shared__ int s_fin;
  work_sync();
  if (tid == 0) {
    const unsigned long long g = G;
    unsigned long long old, v;
    asm volatile("atom.add.release.gpu.global.u64 %0, [%1], 1;" : "=l"(old) : "l"(reinterpret_cast<unsigned long long*>(p.sync)) : "memory");
    const int rank = static_cast<int>(old % g);
    s_fin = rank - (G - nfin);
    if (s_fin >= 0) {
      const unsigned long long target = old - rank + g;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(reinterpret_cast<unsigned long long*>(p.sync)) : "memory");
      } while (v < target);
    }
  }
  work_sync();
  if (s_fin < 0) return;
  if (s_fin == 0 && tid < NLOCAL) done13[tid] = 0u;
  if (warp < NCW) {
    const int it = s_fin * (NCW * 32) + tid;
    const int tok = it / (D / FCOLS), n = (it % (D / FCOLS)) * FCOLS;
    float q[8];
    float4 y[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int slot = s_rslot[tok][k];
      q[k] = 0.f;
      y[k][0] = y[k][1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (slot >= 0) {
        q[k] = __ldcg(p.ssq + slot * 8 + tok);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)(slot * 8 + tok) * D + n);
        y[k][0] = __ldcg(src);
        y[k][1] = __ldcg(src + 1);
      }
    }
    float o[FCOLS] = {};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (s_rslot[tok][k] < 0) continue;
      const float c = s_rw[tok][k] * rsqrtf(q[k] * (1.f / D) + 1e-8f);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        o[4 * h] += c * y[k][h].x; o[4 * h + 1] += c * y[k][h].y;
        o[4 * h + 2] += c * y[k][h].z; o[4 * h + 3] += c * y[k][h].w;
      }
    }
    uint4 r;
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) r2[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
    *reinterpret_cast<uint4*>(p.out + (size_t)tok * D + n) = r;
  }
}
PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static void* fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess) fn = nullptr;
  }
  return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
}

// A packed matrix, tile-major for the bs8 kernel's 3D TMA: one 36.9 KB tile (one m16 group's 32 k-stage
// chunks, codes then scales) is one contiguous global run, so every TMA copy is a single 36.9 KB burst
// instead of 32 chunks of 1.1 KB 9.2 KB apart. Tiles in flat order (expert, row tile, m16 group):
// 8-byte elements, dims (element in a chunk, chunk, tile), box {144, 32, 1}. Maps hold the raw address,
// so they are encoded per call (graph replays keep the captured ones), never stored in a state.
bool weight_map(CUtensorMap* m, void* w, long long numel) {
  const cuuint64_t dim[3] = {CHUNK / 8, 32, static_cast<cuuint64_t>(numel / TILE_BYTES)};
  const cuuint64_t stride[2] = {CHUNK, TILE_BYTES};
  const cuuint32_t box[3] = {CHUNK / 8, 32, 1}, ones[3] = {1, 1, 1};
  const auto enc = encode_fn();
  return enc && enc(m, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w, dim, stride, box, ones, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <typename T>
T* ptr(long long a) { return reinterpret_cast<T*>(static_cast<uintptr_t>(a)); }
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) return static_cast<int>(e_); } while (0)

// The grid barrier and the W2 readiness waits need every CTA resident at once: one CTA per SM, launched cooperatively,
// so a launch that cannot fit fails instead of hanging. Returns the grid, 0 when the device cannot hold it, or minus a
// CUDA error code.
int bs8_grid() {
  int dev, sms, coop, per_sm = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
  const auto kern = sms == 132 ? moe_bs8_kernel<132> : moe_bs8_kernel<0>;
  if (e == cudaSuccess) e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
  if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NTHREADS, SMEM_BYTES);
  if (e != cudaSuccess) return -static_cast<int>(e);
  // Every CTA holds a W13 item of every slot: ssq's zeroing by CTA 0 is ordered by its publish.
  // The finalize runs on the last 2 bs arrivers, so the grid needs at least 16 CTAs.
  return coop && per_sm >= 1 && sms <= ITEMS13 && sms >= 16 ? sms : 0;
}
}  // namespace

// op 0: bs8_grid(). op 1: one bs 1-8 call; a = {device, bs, local_start, local_count, w13p, its numel, w2p, its numel,
// x, ids, tw, gs13, gs2, normw, inter, ybuf, ssq, sync, out, stream}. Returns 0 or an error code.
int entry(int op, const long long* a, int n) {
  if (op == 0) return bs8_grid();
  if (op != 1 || n != 20) return -2;
  static const int grid = bs8_grid();
  if (grid <= 0) return -1001;
  const int bs = static_cast<int>(a[1]);
  if (bs < 1 || bs > 8) return -2;
  // The map encoding is a driver call: it needs a current context, which a thread that made no runtime call yet lacks.
  CK(cudaSetDevice(static_cast<int>(a[0])));
  Params p{};
  if (SCOMP8) {
    p.w13r = ptr<const uint8_t>(a[4]); p.w2r = ptr<const uint8_t>(a[6]);
  } else if (!weight_map(&p.w13m, ptr<void>(a[4]), a[5]) || !weight_map(&p.w2m, ptr<void>(a[6]), a[7])) {
    return -1000;
  }
  p.x = ptr<const __nv_bfloat16>(a[8]); p.ids = ptr<const int>(a[9]); p.tw = ptr<const float>(a[10]);
  p.gs13 = ptr<const float>(a[11]); p.gs2 = ptr<const float>(a[12]); p.normw = ptr<const float>(a[13]);
  p.inter = ptr<__nv_bfloat16>(a[14]); p.ybuf = ptr<float>(a[15]); p.ssq = ptr<float>(a[16]);
  p.sync = ptr<unsigned>(a[17]); p.out = ptr<__nv_bfloat16>(a[18]);
  p.bs = bs; p.local_start = static_cast<int>(a[2]); p.local_count = static_cast<int>(a[3]);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NTHREADS);
  cfg.dynamicSmemBytes = SMEM_BYTES;
  cfg.stream = ptr<CUstream_st>(a[19]);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;
  attr[0].val.cooperative = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, grid == 132 ? moe_bs8_kernel<132> : moe_bs8_kernel<0>, p));
  return 0;
}
"""

_BS8_EXT = None


def _bs8_ext(scomp=False):
    """moe_bs8_kernel's module, for _pack_scomp8's tiles when scomp."""
    global _BS8_EXT
    if _BS8_EXT is None:
        _BS8_EXT = {}
    if scomp not in _BS8_EXT:
        src = BS8_SRC.replace("constexpr bool SCOMP8 = false;", f"constexpr bool SCOMP8 = {str(bool(scomp)).lower()};")
        _BS8_EXT[scomp] = _load("muse_moe_bs8", src, ["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _BS8_EXT[scomp]


def _bs8_forward(x, ids, tw, w13p, w2p, gs13, gs2, normw, inter, ybuf, ssq, sync, local_start, local_count, scomp=False):
    bs = x.shape[0]
    if not 1 <= bs <= BS8_MAX:
        raise RuntimeError("moe_bs8_kernel: bs 1-8 only")
    out = torch.empty((bs, D), dtype=x.dtype, device=x.device)
    rc = _bs8_ext(scomp).call(1, x.get_device(), bs, local_start, local_count, w13p.data_ptr(), w13p.numel(), w2p.data_ptr(),
                         w2p.numel(), *(t.data_ptr() for t in (x, ids, tw, gs13, gs2, normw, inter, ybuf, ssq, sync, out)),
                         torch.cuda.current_stream().cuda_stream)
    _check(rc, "moe_bs8_kernel")
    return out


def _bs8_state(state, device):
    """moe_bs8_kernel's per-state buffers (inter, ybuf, ssq, sync), or None when its grid cannot be resident at once.
    It reads the packed weights in state. A trial call on an input with no local pair checks that the cooperative
    launch runs here."""
    grid = _bs8_ext(state["scomp"]).call(0)
    if grid < 0:
        _check(-grid, "moe_bs8_kernel grid")
    if not grid:
        return None
    bufs = (torch.empty((LOCAL * 8, D), dtype=torch.bfloat16, device=device),
            torch.empty((LOCAL * 8, D), dtype=torch.float32, device=device),
            torch.empty(LOCAL * 8, dtype=torch.float32, device=device), torch.zeros(64, dtype=torch.int32, device=device))
    x = torch.zeros((2, D), dtype=torch.bfloat16, device=device)
    ids = torch.full((2, TOP_K), N_EXPERTS - 1, dtype=torch.int32, device=device)
    tw = torch.zeros((2, TOP_K), dtype=torch.float32, device=device)
    w = (state["w13p8"], state["w2p8"], state["gs13"], state["gs2"], state["normw"])
    try:
        out = _bs8_forward(x, ids, tw, *w, *bufs, 0, LOCAL, state["scomp"])
        torch.cuda.synchronize()
    except RuntimeError:
        return None
    return bufs if not out.any() else None


def _staged_forward(ext, x, ids, tw, w, ctr, lo, cfg):
    """Route, the staged GEMMs and finalize of one bs > 1 call on the staged row GEMM_CONFIGS[cfg]."""
    m = x.shape[0]
    npairs = m * TOP_K
    meta = torch.empty(ext.call(0, 0) + npairs, dtype=torch.int32, device=x.device)
    inter = torch.empty((npairs, D), dtype=x.dtype, device=x.device)
    y = torch.empty((npairs, D), dtype=x.dtype, device=x.device)
    out = torch.empty((m, D), dtype=x.dtype, device=x.device)
    # K-split partials: fp32, at most SPLIT_CTAS CTAs of 16 tokens per GEMM, both GEMMs at once.
    wsp = torch.empty(ext.call(0, 1), dtype=torch.float32, device=x.device)
    xin = torch.empty_like(x)
    rc = ext.call(1, cfg, m, lo, *(t.data_ptr() for t in (x, ids, tw, *w, ctr, meta, inter, y, out, wsp, xin)),
                  torch.cuda.current_stream().cuda_stream)
    _check(rc, "staged call")
    return out


def _bs1_forward(ext, x, ids, tw, w, lo):
    """W13 and W2 as bs1_gemm_kernel, then finalize; inter and y have one row per top-k slot."""
    if x.shape[0] != 1:
        raise RuntimeError("bs 1 call: bs 1 only")
    inter = torch.empty((TOP_K, D), dtype=x.dtype, device=x.device)
    y = torch.empty((TOP_K, D), dtype=x.dtype, device=x.device)
    out = torch.empty((1, D), dtype=x.dtype, device=x.device)
    rc = ext.call(1, lo, *(t.data_ptr() for t in (x, ids, tw, *w, inter, y, out)), torch.cuda.current_stream().cuda_stream)
    _check(rc, "bs 1 call")
    return out


# Bit position in the packed uint32 of each (A register, bf16 half, nibble bit), matching
# dequant8: nibble bit 0 (mantissa) goes to bf16 bit 6, bits 1-2 (exponent) to bits 7-8 and bit 3
# (sign) to bit 15, so each bf16 equals the E2M1 value times 2^-126.
def _bitpos():
    table = {}
    for r in range(4):
        for half in range(2):
            for b in range(4):
                t = (6, 7, 8, 15)[b] + 16 * half
                table[(r, half, b)] = (t, t - 4, (t + 6) % 32, t + 2 if t in (8, 24) else t - 6)[r]
    assert sorted(table.values()) == list(range(32))
    return table


_BITPOS = _bitpos()


def _pack_matrix(codes, sf, row_order, kperm):
    """codes uint8 [R, K/2], sf float8_e4m3fn [R, K/16], row_order [R] (m16 groups in CTA order:
    ctile, warp, m-fragment) -> uint8 [R/128, K/128, 9216], the per-stage blocks the kernel copies.
    kperm [K]: MMA column j takes the codes of column kperm[j] (the LPS order); the scale bytes keep their layout."""
    R, K = codes.shape[0], codes.shape[1] * 2
    G, KT = R // 16, K // 128
    c = codes[row_order]
    nib = torch.stack((c & 0xF, c >> 4), dim=-1).reshape(R, K).to(torch.int32)[:, kperm]
    # [G, rh, g, s, ch, t, e] -> [G, kt, h, g, t, ks4, ch, rh, e]
    nib = nib.view(G, 2, 8, KT, 2, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 6, 1, 8)
    word = torch.zeros(nib.shape[:6], dtype=torch.int32, device=codes.device)
    for (r, half, b), pos in _BITPOS.items():
        ch, rh = r >> 1, r & 1
        word |= ((nib[..., ch, rh, half] >> b) & 1) << pos
    code_bytes = word.contiguous().view(torch.uint8).view(G, KT, 1024)

    s = sf[row_order].float()
    assert (s >= 0).all(), "negative block scales"
    enc = (((s * 128.0).half().view(torch.int16).to(torch.int32) >> 7) & 0xFF).to(torch.uint8)
    # [G, rh, g, kt, ks8] -> [G, kt, g, ks8, rh]: each lane's rows g and g + 8 alternate per scale group
    enc = enc.view(G, 2, 8, KT, 8).permute(0, 3, 2, 4, 1).reshape(G, KT, 128)

    blocks = torch.cat((code_bytes, enc), dim=-1)  # [G, KT, 1152]
    return blocks.view(R // 128, 8, KT, 1152).permute(0, 2, 1, 3).contiguous().view(R // 128, KT, 9216)


def _pack_scomp(packed):
    """_pack_matrix's blocks (packed, [T, KT, 9216]) with 5-bit scales (SCOMP): uint8 [T, KT * 8832 + KT * 32] per
    128-row tile, or None when some chunk's E5M3 scale codes span more than 32 values. Stage block kt (8832 B at
    8832 kt): the 8 m16 groups' codes (8192 B, as _pack_matrix), then per warp pair w (m16 groups 2w and 2w + 1) a u32 A
    per lane (512 B) and a byte G per lane (128 B). The tile's K table follows its blocks: 32 B per stage, one u32 per
    m16 group, (16 base + 0x7000) in both halves. A chunk (m16 group, k-stage) stores its 128 scales as offsets
    o = enc - base, 0 <= o < 32. Lane L's scale word k = 2 mf + (scale group odd) has its offsets for rows g / g + 8 at
    A bits 5k / 5k + 16 for k < 3; word 3's low nibbles are G bits 0-3 / 4-7, their high bits A bits 15 / 31."""
    T, KT = packed.shape[0], packed.shape[1]
    old = packed.view(T, KT, 8, 1152)
    enc = old[..., 1024:].to(torch.int64)  # [T, KT, gi, (g, ks8, rh)] as _pack_matrix's bytes
    base = enc.amin(dim=-1, keepdim=True)
    if int((enc.amax(dim=-1, keepdim=True) - base).max()) > 31:
        return None
    o = (enc - base).view(T, KT, 4, 2, 8, 4, 2, 2)  # [T, KT, w, mf, g, t, odd, rh]
    o = o.permute(0, 1, 2, 4, 5, 3, 6, 7).reshape(T, KT, 4, 32, 4, 2)  # [T, KT, w, lane, k, rh]
    a = (o[..., 0, 0] | o[..., 0, 1] << 16 | o[..., 1, 0] << 5 | o[..., 1, 1] << 21 | o[..., 2, 0] << 10
         | o[..., 2, 1] << 26 | (o[..., 3, 0] >> 4) << 15 | (o[..., 3, 1] >> 4) << 31)
    a = torch.where(a >= 1 << 31, a - (1 << 32), a).to(torch.int32)
    gb = ((o[..., 3, 0] & 15) | (o[..., 3, 1] & 15) << 4).to(torch.uint8)
    kh = base.view(T, KT, 8) * 16 + 0x7000
    kw = kh | kh << 16
    kw = torch.where(kw >= 1 << 31, kw - (1 << 32), kw).to(torch.int32)
    blocks = torch.cat((old[..., :1024].reshape(T, KT, 8192), a.contiguous().view(torch.uint8).view(T, KT, 512),
                        gb.view(T, KT, 128)), dim=-1)
    return torch.cat((blocks.reshape(T, KT * 8832), kw.contiguous().view(torch.uint8).view(T, KT * 32)), dim=-1)


def _pack_scomp8(packed):
    """moe_bs8_kernel's tiles of _pack_matrix's blocks (packed, [T, KT, 9216]) with 5-bit scales (SCOMP8): uint8
    [T, 8, 35456], one per (row tile, m16 group), or None as _pack_scomp. A tile: the 32 k-stage chunks' codes (32 KB),
    then per consumer warp w (k-stages 4 w to 4 w + 3) and lane a uint2 A (2048 B) and a u16 G (512 B), then the 32
    chunks' K words (128 B). A.x and G's low byte hold words 0-3 (k-stages 4 w, 4 w + 1; scale groups 2t, 2t + 1) in
    _pack_scomp's pair layout, A.y and the high byte words 4-7."""
    T, KT = packed.shape[0], packed.shape[1]
    old = packed.view(T, KT, 8, 1152)
    enc = old[..., 1024:].to(torch.int64)
    base = enc.amin(dim=-1, keepdim=True)
    if int((enc.amax(dim=-1, keepdim=True) - base).max()) > 31:
        return None
    o = (enc - base).view(T, 8, 4, 8, 8, 4, 2, 2)  # [T, w, j, gi, g, t, odd, rh]
    o = o.permute(0, 3, 1, 4, 5, 2, 6, 7).reshape(T, 8, 8, 32, 2, 4, 2)  # [T, gi, w, lane, half, k, rh]
    a = (o[..., 0, 0] | o[..., 0, 1] << 16 | o[..., 1, 0] << 5 | o[..., 1, 1] << 21 | o[..., 2, 0] << 10
         | o[..., 2, 1] << 26 | (o[..., 3, 0] >> 4) << 15 | (o[..., 3, 1] >> 4) << 31)  # [T, gi, w, lane, half]
    a = torch.where(a >= 1 << 31, a - (1 << 32), a).to(torch.int32)
    gb = (o[..., 3, 0] & 15) | (o[..., 3, 1] & 15) << 4  # [T, gi, w, lane, half]
    g16 = gb[..., 0] | gb[..., 1] << 8
    g16 = torch.where(g16 >= 1 << 15, g16 - (1 << 16), g16).to(torch.int16)
    kh = base.view(T, KT, 8).permute(0, 2, 1) * 16 + 0x7000  # [T, gi, kt]
    kw = kh | kh << 16
    kw = torch.where(kw >= 1 << 31, kw - (1 << 32), kw).to(torch.int32)
    codes = old[..., :1024].permute(0, 2, 1, 3).reshape(T, 8, KT * 1024)
    return torch.cat((codes, a.contiguous().view(torch.uint8).view(T, 8, 2048),
                      g16.contiguous().view(torch.uint8).view(T, 8, 512),
                      kw.contiguous().view(torch.uint8).view(T, 8, 128)), dim=-1).contiguous()


def _lps_k(p):
    """lps_k in CUDA_SRC: the original k (or inter column) at LPS position p of a 128-wide block."""
    return ((p >> 1) & 3) << 5 | ((p >> 4) & 7) << 2 | ((p >> 3) & 1) << 1 | (p & 1)


def _row_orders(device):
    """Source row of each packed row slot (column tile c, warp w, m16 group mf, row r), in that order. The epilogues
    of wgsplit_body and bs1_gemm_kernel store by slot, so the two must change together:
    - W13 slot (c, w, mf, r) holds gate (mf 0) or up (mf 1) row of inter column j = 128 (c // 2) + lps_k(p),
      p = 64 (c % 2) + 16 w + 2 (r % 8) + r // 8. Its LPS position 128 (j // 128) + lps_pos(j % 128) is then
      64 c + 16 w + 2 (r % 8) + r // 8: rows g and g + 8 are neighbours, and tile c still writes positions 64 c to
      64 c + 63, so W13 tiles 16 q to 16 q + 15 write K quarter q of inter, as W2's readiness wait assumes.
    - W2 slot (c, w, mf, r) holds row 128 c + 32 w + 4 (r % 8) + 2 (r // 8) + mf of the same tile."""
    c, w, mf, r = torch.meshgrid(torch.arange(64), torch.arange(4), torch.arange(2), torch.arange(16), indexing="ij")
    w13 = (mf * D + (c >> 1) * 128 + _lps_k((c & 1) * 64 + w * 16 + 2 * (r & 7) + (r >> 3))).flatten()
    c, w, mf, r = torch.meshgrid(torch.arange(32), torch.arange(4), torch.arange(2), torch.arange(16), indexing="ij")
    w2 = (c * 128 + w * 32 + 4 * (r & 7) + 2 * (r >> 3) + mf).flatten()
    return w13.to(device), w2.to(device)


def _bs8_rows13(device):
    """W13 row order of moe_bs8_kernel's tiles: slot (c, w, mf, r) holds the gate (mf 0) or up (mf 1) row of the inter
    column whose inter position (inter_pos in BS8_SRC) is 16 (4 c + w) + 2 (r % 8) + r // 8."""
    c, w, mf, r = torch.meshgrid(torch.arange(64), torch.arange(4), torch.arange(2), torch.arange(16), indexing="ij")
    q = 16 * (4 * c + w) + 2 * (r & 7) + (r >> 3)
    j = (q & ~127) | ((q >> 6) & 1) << 4 | ((q >> 4) & 3) << 5 | (q & 15)
    return (mf * D + j).flatten().to(device)


def prepare(weights):
    device = weights["w13"].device
    o13, o2 = _row_orders(device)
    w13p = torch.empty((LOCAL, 64, 32, 9216), dtype=torch.uint8, device=device)
    w2p = torch.empty((LOCAL, 32, 32, 9216), dtype=torch.uint8, device=device)
    # K in the LPS order inside every 128-k block.
    kp = (torch.arange(D // 128)[:, None] * 128 + _lps_k(torch.arange(128))[None, :]).flatten().to(device)
    for e in range(LOCAL):
        w13p[e] = _pack_matrix(weights["w13"][e], weights["w13_sf"][e], o13, kp)
        w2p[e] = _pack_matrix(weights["w2"][e], weights["w2_sf"][e], o2, kp)
    # The bs8 kernel's TMA copies whole tiles as one contiguous burst: the same packed data, tile-major
    # (expert, row tile, m16 group, k-stage), beside the k-stage-major copy the other kernels stream.
    # bs8's W13 copy: item cw's rows are the inter columns at inter positions 16 cw .. 16 cw + 15 (_bs8_rows13).
    w13r8 = torch.empty_like(w13p)
    o13b = _bs8_rows13(device)
    for e in range(LOCAL):
        w13r8[e] = _pack_matrix(weights["w13"][e], weights["w13_sf"][e], o13b, kp)
    w13p8 = w13r8.view(LOCAL, 64, 32, 8, 1152).permute(0, 1, 3, 2, 4).contiguous()
    w2p8 = w2p.view(LOCAL, 32, 32, 8, 1152).permute(0, 1, 3, 2, 4).contiguous()
    # SCOMP_MODULES' kernels stream a copy with 5-bit scales (_pack_scomp: 3.8% fewer bytes, 8832 B line-aligned
    # blocks) unless some chunk's scales span more than 32 codes; then they too read _pack_matrix's bytes, built with
    # SCOMP = false.
    c13 = torch.empty((LOCAL, 64, 32 * 8864), dtype=torch.uint8, device=device)
    c2 = torch.empty((LOCAL, 32, 32 * 8864), dtype=torch.uint8, device=device)
    scomp = _SC_MODE > 0
    c13_8 = torch.empty((LOCAL, 64, 8, 35456), dtype=torch.uint8, device=device)
    c2_8 = torch.empty((LOCAL, 32, 8, 35456), dtype=torch.uint8, device=device)
    for e in range(LOCAL):
        for dst, dst8, src in ((c13, c13_8, w13p), (c2, c2_8, w2p)):
            # The bs8 copy's 16-row groups differ from the staged copy's, so each packing checks its own span.
            blk = _pack_scomp(src[e]) if scomp else None
            blk8 = _pack_scomp8(w13r8[e] if src is w13p else src[e]) if blk is not None else None
            if blk8 is None:
                scomp = False
                break
            dst[e] = blk
            dst8[e] = blk8
    state = {
        "w13p": w13p,
        "w2p": w2p,
        "scomp": scomp,
        "w13c": c13 if scomp else None,
        "w2c": c2 if scomp else None,
        # moe_bs8_kernel reads the 5-bit tiles too when scomp (_pack_scomp8, built with SCOMP8).
        "w13p8": c13_8 if scomp else w13p8,
        "w2p8": c2_8 if scomp else w2p8,
        "gs13": (weights["w13_gs"][:LOCAL].float() * 128.0).contiguous(),
        "gs2": (weights["w2_gs"][:LOCAL].float() * 128.0).contiguous(),
        "normw": (weights["post_norm_w"].float() + 1.0).contiguous(),
        # K-split arrival counters; each call's last arrivers reset them to 0.
        "ctr": torch.zeros(4096, dtype=torch.int32, device=device),
    }
    _ext(scomp)
    torch.cuda.synchronize()
    state["bs8"] = _bs8_state(state, device)
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    assert cfg["local_start"] == 0 and cfg["local_count"] == LOCAL
    bs = cfg["bs"]
    limit, c13, _ = next(row for row in CONFIG_BY_BS if bs <= row[0])
    x, ids = data["hidden_states"].contiguous(), data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].float().contiguous()
    sc = state["scomp"] and any(limit in MODULES[name] for name in SCOMP_MODULES)
    w = (state["w13c" if sc else "w13p"], state["w2c" if sc else "w2p"], state["gs13"], state["gs2"], state["normw"])
    if 2 <= bs <= BS8_MAX and state["bs8"] is not None:
        w8 = (state["w13p8"], state["w2p8"], state["gs13"], state["gs2"], state["normw"])
        return _bs8_forward(x, ids, tw, *w8, *state["bs8"], cfg["local_start"], LOCAL, state["scomp"])
    ext = _ext(state["scomp"])[limit]
    if c13[4] == 3:
        return _bs1_forward(ext, x, ids, tw, w, cfg["local_start"])
    if bs * TOP_K >= 1 << 16:
        raise RuntimeError("staged call: bs * top_k must stay below 65,536 (16-bit row ids in the hot bodies)")
    return _staged_forward(ext, x, ids, tw, w, state["ctr"], cfg["local_start"], GEMM_CONFIGS.index(c13))
# resubmit r3 of muse_moe_w4a16 #244 (main 75a220701): same kernels as check d6910740cab34445 and submission 437bf3ce18b34d07
